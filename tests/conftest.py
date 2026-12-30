"""Shared pieces of the tests of workflow.py, daemon.py and cli.py: an input
for a small run, a fake cluster that plays SLURM and pw.x, and a fake Popen
so that no test ever starts a real daemon (adapted from XBulk's conftest.py).

pytest reads conftest.py by itself; its fixtures (functions marked with
@pytest.fixture) are given to every test that names them as arguments.

The fake pw.x reads the .pwi file the workflow wrote (kind, cell, atoms, grid)
and answers with a short output that the real parser reads, following a known
physics (Model):
- scf (the oriented bulk): E = n eps, pressure `pressure`;
- relax (a slab): the planes are found from the heights of the atoms (0.3 A
  apart at least: also with the rattle), the vacuum is c minus the thickness,
  the supercell from the area. The surface energy per surface atom is
  e_surface + offset(layers, vacuum, supercell) / 1000 eV, so that
  E = n eps + 2 (atoms per layer) e; the first scf is higher by
  2 (atoms per layer) relax_energy (the relaxation energy). The relaxed positions:
  the outermost plane of each face moved towards the centre so that the first
  spacing is `contraction` times the second one (the same answer if the input
  is already relaxed: the relaxes of the vacuum sweep start from relaxed slabs).
- a relax that runs out of time (kind "timeout"): only its first energy and
  "Maximum CPU time exceeded", as pw.x at max_seconds; a restart
  (restart_mode = 'restart') starts from the middle of the relax: its first
  energy is only a tenth of relax_energy above the final one.
- an input with a starting_magnetization: an absolute magnetization,
  Model.bulk_moment (scf) or Model.slab_moment (relax), both 0 by default (Au).
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.units import Bohr, Ry

from XSurf import mlip
from XSurf.config import load_config
from XSurf.log import Log
from XSurf.slurm import write_job_script
from XSurf.workflow import advance

DATA = Path(__file__).parent / "data"

# A small Au(111) run: layers 3..7, all in the cell of the 7-layer slab with 12 A
# of vacuum (the thinner slabs have more); vacuum descent by 1 A down to 8 A
RUN_YAML = {
    "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"}, "dual": 4, "spin": "none",
    "ecutwfc": 50, "kpoints": [8, 8, 8],
    "surface": {"miller": [1, 1, 1]},
    # 0.5 meV/A^2 = 3.6 meV per surface atom on Au(111): the offsets of the
    # tests (10-20 meV per surface atom) are above it
    "convergence": {"layers": {"start": 3, "step": 1, "nstep": 4},
                    "starting_vacuum": 12.0, "minimum_vacuum": 8.0, "vacuum_step": 1.0,
                    "sigma_meV_A2": 0.5},
    "cluster": "#!/bin/bash\n#SBATCH --time=02:00:00\npw.x -in $XSURF_NAME.pwi > $XSURF_NAME.pwo\n",
    "run_dir": "runs",
    "outdir": "scratch",
}
AREA_111 = 4.08 ** 2 * np.sqrt(3) / 4            # the 1x1 Au(111) cell, A^2


@pytest.fixture
def make_config(tmp_path, monkeypatch):
    """make_config(**changes) -> Config of RUN_YAML with the top-level entries
    changed, in tmp_path (fake Au.upf); the global log goes to tmp_path too
    (XSURF_HOME), and job.sh is written as "XSurf run" will."""
    monkeypatch.setenv("XSURF_HOME", str(tmp_path / "home"))
    (tmp_path / "Au.upf").write_text("fake")

    def make(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**RUN_YAML, **changes}))
        config = load_config(path)
        write_job_script(config)
        return config
    return make


# ------------------------------------------------------------------ fake pw.x

class Model:
    """The physics of the fake pw.x (module docstring).
    offset(layers, vacuum, supercell) -> meV per surface atom added to e_surface
    (supercell: s1 * s2, 1 for the 1x1 cell)."""

    def __init__(self, eps=-3.2, e_surface=0.35, relax_energy=0.02, contraction=0.98,
                 pressure=0.3, area=AREA_111, offset=None, bulk_moment=0.0, slab_moment=0.0,
                 bulk_total=None, slab_total=None, bulk_sites=None, slab_sites=None, rattled=None):
        # rattled(name of the calculation) -> meV per surface atom added to a supercell
        self.rattled = rattled or (lambda name: 0.0)
        # moments per atom: slab_sites(species of the atoms, layers) -> one per atom
        self.bulk_sites, self.slab_sites = bulk_sites, slab_sites
        # total magnetizations: printed only if given (slab_total: of the layers)
        self.bulk_total, self.slab_total = bulk_total, slab_total
        self.eps, self.e_surface, self.relax_energy = eps, e_surface, relax_energy
        self.bulk_moment, self.slab_moment = bulk_moment, slab_moment
        self.contraction, self.pressure, self.area = contraction, pressure, area
        self.offset = offset or (lambda layers, vacuum, supercell: 0.0)


def read_input(path):
    """What the fake pw.x needs from a .pwi written by ASE."""
    text = path.read_text()
    cell = text.split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]
    atoms = []
    for line in text.split("ATOMIC_POSITIONS crystal\n")[1].splitlines():
        if not line.strip():
            break
        label, *xyz = line.split()[:4]
        atoms.append((label, [float(x) for x in xyz]))
    return {"prefix": re.search(r"prefix\s*=\s*'([^']+)'", text)[1],
            "calculation": re.search(r"calculation\s*=\s*'([\w-]+)'", text)[1],
            "restart": "restart_mode     = 'restart'" in text,
            "magnetic": "starting_magnetization" in text,
            "kpoints": tuple(int(n) for n in text.split("K_POINTS automatic\n")[1].split()[:3]),
            "cell": np.array([[float(x) for x in row.split()] for row in cell]),
            "atoms": atoms}


def planes_of(z, tolerance=0.3):
    """Indices of the atoms of each plane, from the bottom (heights z)."""
    order = np.argsort(z)
    planes = [[order[0]]]
    for i in order[1:]:
        if z[i] - z[planes[-1][-1]] > tolerance:
            planes.append([])
        planes[-1].append(i)
    return planes


def site_report(sites):
    """pw.x's report of the moments per atom with nspin = 2."""
    return ["     Magnetic moment per site  (integrated on atomic sphere of radius R)",
            *(f"     atom {i:3d} (R=0.412)  charge=  9.4064  magn= {m:7.4f}"
              for i, m in enumerate(sites, start=1))]


def scf_that_swings(iterations=40, energy=-100.0, swing=1e-3):
    """An scf whose energy (Ry) swings by +-swing around a fixed value, never converged."""
    lines = ["     scf convergence threshold =      1.0E-08", "     Self-consistent Calculation"]
    for i in range(iterations):
        lines += [f"     total energy              = {energy + (-1) ** i * swing:16.8f} Ry",
                  "     estimated scf accuracy    <       0.00000600 Ry"]
    return lines + [f"     convergence NOT achieved after {iterations} iterations: stopping",
                    "   JOB DONE."]


def relax_that_stops(steps=20):
    """A relax that reaches nstep: the energy fixed, the largest force swinging around
    3e-3 Ry/bohr."""
    lines = []
    for i in range(steps):
        lines += [f"!    total energy              = {-100.0:20.10f} Ry",
                  "     Energy error            =      1.0E-06 Ry",
                  f"     Gradient error          =      {3e-3 + (-1) ** i * 1e-3:.1E} Ry/Bohr"]
    return lines + ["     The maximum number of steps has been reached.", "   JOB DONE."]


def fake_output(model, inp, kind="ok"):
    """Text of a pw.x output for the input inp, following model.
    kind: "ok", "error" (a pw.x error, tests/data/input_error.pwo) or
    "timeout" (a relax stopped by max_seconds), "unconverged" (the second scf of a relax
    swings for 40 iterations and stops: scf_that_swings) or "nstep" (a relax whose forces
    stay above forc_conv_thr) or "stuck" (max_seconds in the middle of the first scf,
    which does not improve: 300 iterations)."""
    if kind == "error":
        return (DATA / "input_error.pwo").read_text()
    cell = inp["cell"]
    n = len(inp["atoms"])
    frac = np.array([x for _, x in inp["atoms"]])
    lines = [f"     number of atoms/cell      =            {n}",
             f"     celldm(1)=  {1 / Bohr:.10f}  celldm(2)=   0.000000  celldm(3)=   0.000000",
             *(f"               a({i}) = ( {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} )"
               for i, r in enumerate(cell, start=1))]
    if kind in ("unconverged", "nstep"):
        return "\n".join(lines[:1] + (scf_that_swings() if kind == "unconverged" else
                                      relax_that_stops())) + "\n"
    if kind == "stuck":
        return "\n".join(lines[:1] + scf_that_swings(300)[:-2]
                         + ["     Maximum CPU time exceeded", "   JOB DONE."]) + "\n"
    if inp["calculation"] == "scf" and kind == "timeout":
        lines += ["     Maximum CPU time exceeded", "   JOB DONE."]
        return "\n".join(lines) + "\n"
    if inp["calculation"] == "scf":
        energy = n * model.eps
        if inp["magnetic"]:
            if model.bulk_sites is not None:
                lines += site_report(model.bulk_sites)
            if model.bulk_total is not None:
                lines.append(f"     total magnetization       =     {model.bulk_total:.2f} Bohr mag/cell")
            lines.append(f"     absolute magnetization    =     {model.bulk_moment:.2f} Bohr mag/cell")
        lines += [f"!    total energy              = {energy / Ry:20.10f} Ry",
                  f"          total   stress  (Ry/bohr**3)    (kbar)     P= {model.pressure:12.4f}"]
    else:
        z = frac @ cell[:, 2]
        planes = planes_of(z)
        layers = len(planes)
        vacuum = cell[2, 2] - (z.max() - z.min())
        supercell = int(round(abs(np.linalg.det(cell[:2, :2])) / model.area))
        layer_atoms = n / layers
        e = model.e_surface + model.offset(layers, round(vacuum, 1), supercell) / 1000
        if supercell > 1:
            e += model.rattled(inp["prefix"]) / 1000
        energy = n * model.eps + 2 * layer_atoms * e
        first = energy + 2 * layer_atoms * model.relax_energy * (0.1 if inp["restart"] else 1.0)
        if kind == "timeout":
            lines += [f"!    total energy              = {first / Ry:20.10f} Ry",
                      "     Maximum CPU time exceeded", "   JOB DONE."]
            return "\n".join(lines) + "\n"
        # relaxed: d12 = contraction * d23 on both faces
        new = z.copy()
        if layers >= 3:
            for outer, second, third in ((planes[-1], planes[-2], planes[-3]),
                                         (planes[0], planes[1], planes[2])):
                z2, z3 = z[second].mean(), z[third].mean()
                target = z2 + (z2 - z3) * model.contraction
                new[outer] += target - z[outer].mean()
        frac[:, 2] = new / cell[2, 2]
        if inp["magnetic"]:
            if model.slab_sites is not None:
                lines += site_report(model.slab_sites([a for a, _ in inp["atoms"]], layers))
            if model.slab_total is not None:
                lines.append("     total magnetization       =     "
                             f"{model.slab_total(layers):.2f} Bohr mag/cell")
            lines.append(f"     absolute magnetization    =     {model.slab_moment:.2f} Bohr mag/cell")
        lines += [f"!    total energy              = {first / Ry:20.10f} Ry",
                  f"!    total energy              = {energy / Ry:20.10f} Ry",
                  "     bfgs converged in   2 scf cycles and   1 bfgs steps",
                  "Begin final coordinates", "", "ATOMIC_POSITIONS (crystal)",
                  *(f"{label} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}"
                    for (label, _), x in zip(inp["atoms"], frac)),
                  "End final coordinates"]
    lines += ["   JOB DONE."]
    return "\n".join(lines) + "\n"


def _answer(stdout="", code=0, stderr=""):
    """What subprocess.run returns, for the fakes."""
    return type("Done", (), {"returncode": code, "stdout": stdout, "stderr": stderr})()


class FakeCluster:
    """Stands in for subprocess.run (sbatch, squeue, scancel) and for the
    compute nodes, as in XBulk. finish(...) runs the pending tasks: writes
    their .pwo with fake_output and removes them from the queue.
    Engine mlip (the group's inputs are <name>.json, 2026-12-27, as XBulk): ONE task
    "<job>_0" for the whole group, as slurm.submit(one_task=True); finish runs
    the real mlip.compute on it (the model of the inputs: EMT in the tests)."""

    def __init__(self):
        self.next_id = 1000
        self.queue = {}                    # "<job>_<task>" -> state
        self.tasks = {}                    # "<job>_<task>" -> folder of the calculation
        self.submitted = []                # (job name, [names])
        self.cancelled = []
        self.squeue_fails = False
        self.sbatch = []                   # what the next sbatch do, one each: "ok", "slow" (the job
                                           # is taken but sbatch does not answer in time), "lost"
                                           # (no answer and no job), "killed" (taken, then the
                                           # daemon is killed); empty: "ok"
        self.names = {}                    # job -> its name, for squeue --name
        self.groups = {}                   # "<job>_0" -> (phase folder, names): engine mlip

    def __call__(self, command, **kwargs):
        if command[0] == "squeue":
            if self.squeue_fails:
                return _answer(code=1, stderr="slurm_load_jobs error: Socket timed out")
            name = next((a[len("--name="):] for a in command if a.startswith("--name=")), None)
            if name is not None:                                      # slurm.find
                return _answer("".join(f"{k}\n" for k in self.queue
                                       if self.names[k.split("_")[0]] == name))
            return _answer("".join(f"{k}|{v}\n" for k, v in self.queue.items()))
        if command[0] == "scancel":
            self.cancelled += command[1:]
            self.queue = {k: v for k, v in self.queue.items()
                          if k.split("_")[0] not in command[1:]}
            return _answer()
        assert command[0] == "sbatch", command
        how = self.sbatch.pop(0) if self.sbatch else "ok"
        if how == "lost":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        answer = self.take(command)
        if how == "slow":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if how == "killed":
            raise KeyboardInterrupt
        return answer

    def take(self, command):
        """An sbatch that SLURM accepts: the job in the queue, its id as answer."""
        options = dict(a[2:].split("=", 1) for a in command[1:-1] if "=" in a)
        names = options["export"].split("XSURF_NAMES=")[1].split(":")
        job = str(self.next_id)
        self.next_id += 1
        self.names[job] = options["job-name"]
        folder = Path(options["chdir"])
        if (folder / names[0] / f"{names[0]}.json").exists():     # engine mlip
            assert options["array"] == "0-0"
            self.queue[f"{job}_0"] = "PENDING"
            self.groups[f"{job}_0"] = (folder, names)
            self.submitted.append((options["job-name"], names))
            return _answer(f"{job}\n")
        for task, name in enumerate(names):
            self.queue[f"{job}_{task}"] = "PENDING"
            self.tasks[f"{job}_{task}"] = Path(options["chdir"]) / name
        self.submitted.append((options["job-name"], names))
        return _answer(f"{job}\n")

    def finish(self, model, kind=lambda folder: "ok"):
        """Run every task in the queue: kind(folder) -> "ok" | "error" | "lost" (no
        output) | "node" (MPI did not start: an empty output) | the others of fake_output."""
        for key in list(self.queue):
            job, task = key.split("_")
            place = self.groups[key][0] if key in self.groups else self.tasks[key].parent
            said = place / f"slurm-{job}_{task}.out"               # SLURM's own output
            said.write_text("")
            if key in self.groups:                 # engine mlip: the whole group
                phase, names = self.groups[key]
                if kind(phase / names[0]) != "lost":
                    mlip.compute(phase, names, out=lambda line: None)
                del self.queue[key]
                continue
            folder = self.tasks[key]
            what = kind(folder)
            if what == "node":
                said.write_text((DATA / "mpi_not_started.txt").read_text())
                (folder / f"{folder.name}.pwo").write_text("")
            elif what != "lost":
                inp = read_input(folder / f"{folder.name}.pwi")
                (folder / f"{folder.name}.pwo").write_text(fake_output(model, inp, what))
            del self.queue[key]


@pytest.fixture
def cluster():
    return FakeCluster()


class FakePopen:
    """Stands in for subprocess.Popen in daemon.start (daemon.spawn): no real
    daemon is ever started by the tests. FakePopen.calls: the commands."""
    calls = []

    def __init__(self, command, **kwargs):
        FakePopen.calls.append(command)


class FakeChild:
    """Stands in for subprocess.run in daemon.child_beat: records the commands
    (calls) and answers with `code` (negative: killed by that signal), `stderr`,
    `stdout` (e.g. daemon.MLIP_MARK: an mlip run is active), or raises
    subprocess.TimeoutExpired if timeout is True."""

    def __init__(self, code=0, stderr="", timeout=False, stdout=""):
        self.calls, self.code, self.stderr, self.timeout = [], code, stderr, timeout
        self.stdout = stdout

    def __call__(self, command, **kwargs):
        import subprocess
        self.calls.append(command)
        if self.timeout:
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        return _answer(stdout=self.stdout, code=self.code, stderr=self.stderr)


@pytest.fixture(autouse=True)
def no_real_daemon(tmp_path, monkeypatch):
    """Every test: daemon.spawn is FakePopen, daemon.run_child FakeChild, and ~/.xsurf is tmp_path/home
    (the global log never goes to the real home)."""
    from XSurf import daemon
    FakePopen.calls = []
    monkeypatch.setattr(daemon, "spawn", FakePopen)
    # the child of a beat (daemon.child_beat): never a real process in the tests
    monkeypatch.setattr(daemon, "run_child", FakeChild())
    monkeypatch.setenv("XSURF_HOME", str(tmp_path / "home"))


def run_to_end(config, cluster, model, beats=100, kind=lambda folder: "ok"):
    """Beats of the daemon until the run is done or failed: advance, then the
    fake nodes compute what was submitted. Returns (status, result or why, beats)."""
    for beat in range(1, beats + 1):
        status, detail = advance(config, Log(), dict(cluster.queue), run=cluster)
        if status != "running":
            return status, detail, beat
        cluster.finish(model, kind)
    raise AssertionError("the run did not end")
