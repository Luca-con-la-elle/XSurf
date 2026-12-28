"""Tests of XSurf/mlip.py (engine mlip, ported from XBulk on 2026-12-27): names,
inputs, the calculations of compute on a bulk reference and on slabs, and the
reading of their outputs into parser.PwOutput.

The model is ASE's EMT (config.EMT_MODEL: Au in milliseconds, no torch): what is
tested is the chain and the criteria, not the physics of a model. The slabs are
Au(111) built by XSurf itself (slab.build_slab), as the workflow does.
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import spglib
import yaml
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.units import Bohr, GPa, Ry

from XSurf import mlip
from XSurf.config import load_config
from XSurf.parser import PwOutput
from XSurf.slab import build_slab, orient_config, oriented_bulk
from XSurf.structure import labels

A0_EMT = 4.056                     # Angstrom, fcc Au of EMT (to 1e-3)

MLIP_YAML = {
    "engine": "mlip", "prefix": "Au",
    "structure": {"bravais": "fcc", "a": A0_EMT, "positions_crystal": [["Au", 0, 0, 0]]},
    "surface": {"miller": [1, 1, 1]},
    "convergence": {"layers": {"start": 3, "step": 1, "nstep": 5},
                    "starting_vacuum": 10, "minimum_vacuum": 8},
    "mlip": {"model": "emt", "cluster": "#!/bin/bash\n#SBATCH --time=00:30:00\n"},
}


@pytest.fixture
def config(tmp_path):
    """config(**changes) -> a Config of engine mlip, from MLIP_YAML with changes."""
    def _config(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**MLIP_YAML, **changes}))
        return load_config(path)
    return _config


@pytest.fixture
def calc(tmp_path):
    """calc(config, kind, atoms, name=...) -> write the input of one calculation in
    tmp_path/phase/<name>/, as the workflow does (labels: structure.labels)."""
    def _calc(config, kind, atoms, name="c"):
        folder = tmp_path / "phase" / name
        folder.mkdir(parents=True, exist_ok=True)
        mlip.write_input(folder / f"{name}.json", config, kind, atoms, labels(atoms))
        return name
    return _calc


def results(tmp_path, names, kinds, **kwargs):
    """compute the group, then read every output; [PwOutput], in order."""
    lines = []
    mlip.compute(tmp_path / "phase", names, out=lines.append, **kwargs)
    # the model, then one line each (backend torchsim: also one line per batch)
    assert len(lines) >= len(names) + 1
    return [mlip.read_output(tmp_path / "phase" / n / f"{n}.mlo", k) for n, k in zip(names, kinds)]


def slab(config, layers=5, vacuum=10.0):
    """An ideal Au(111) slab of XSurf (termination 0, 1x1)."""
    return build_slab(orient_config(config), 0, layers, vacuum)


# ------------------------------------------------------------------ names, inputs

def test_calculation_names(config):
    """As pw.x's names, with "mlip" in place of "k_<grid>"."""
    c = config()
    assert mlip.calculation_name(c, "scf") == "Au_111_bulk_mlip"
    assert mlip.calculation_name(c, "relax", 7, 31.784) == "Au_111_t0_N_7_c_31.7840_1x1_mlip_relax"
    assert mlip.calculation_name(c, "relax", 7, 31.784, (2, 2), (3, "top")) == \
        "Au_111_t0_N_7_c_31.7840_2x2_r3_top_mlip_relax"
    primitive = config(surface={"miller": [1, 1, 1], "bulk_reference": "primitive"})
    assert mlip.calculation_name(primitive, "scf") == "Au_111_bulk_primitive_mlip"
    with pytest.raises(ValueError):
        mlip.calculation_name(c, "vc-relax")           # XSurf has no vc-relax


def test_criteria_are_pw_x_thresholds_in_ase_units(config):
    """forc_conv_thr (Ry/bohr) -> eV/A, etot_conv_thr (Ry) -> eV; no press (no
    vc-relax in XSurf); nstep from qe.control (default 200)."""
    got = mlip.criteria(config())
    assert got["fmax"] == pytest.approx(1.0e-3 * Ry / Bohr)
    assert got["etot"] == pytest.approx(1.0e-4 * Ry)
    assert (got["press"], got["max_steps"]) == (None, 200)
    assert mlip.criteria(config(qe={"control": {"nstep": 50}}))["max_steps"] == 50


def test_input_of_a_slab(config, calc, tmp_path):
    """The slab with its cell (vacuum included), periodic in 3D as for pw.x."""
    c = config(mlip={**MLIP_YAML["mlip"], "optimizer": "fire"})
    atoms = slab(c)
    name = calc(c, "relax", atoms)
    data = json.loads((tmp_path / "phase" / name / f"{name}.json").read_text())
    assert data["kind"] == "relax" and data["labels"] == ["Au"] * 5 and data["pbc"] is True
    assert np.allclose(data["cell"], atoms.cell.array)
    assert data["model"]["model"] == "emt" and data["model"]["optimizer"] == "fire"


# ------------------------------------------------------------------ the calculations

def test_bulk_reference_scf(config, calc, tmp_path):
    """The oriented bulk at EMT's a0: one evaluation, the energy per atom is EMT's
    bulk energy (the same crystal in another cell), the pressure ~0 with pw.x's sign."""
    c = config()
    name = calc(c, "scf", oriented_bulk(orient_config(c)))
    out, = results(tmp_path, [name], ["scf"])
    reference = bulk("Au", "fcc", a=A0_EMT)
    reference.calc = EMT()
    assert out.ok and out.relax_converged is None and out.positions is None
    assert out.energy / out.n_atoms == pytest.approx(reference.get_potential_energy(), abs=1e-6)
    assert abs(out.pressure) < 1.0                     # kbar: a0 of EMT to 1e-3 A
    assert out.engine == "mlip" and out.n_kpoints is None and out.abs_magnetization is None


def test_pressure_sign(config, calc, tmp_path):
    """Compressed (a < a0) the pressure is positive, as pw.x prints it."""
    small = calc(config(), "scf", bulk("Au", "fcc", a=3.9), name="small")
    out, = results(tmp_path, [small], ["scf"])
    reference = bulk("Au", "fcc", a=3.9)
    reference.calc = EMT()
    assert out.pressure == pytest.approx(-np.trace(reference.get_stress(voigt=False)) / 3 * 10 / GPa)
    assert out.pressure > 0


def test_slab_relax(config, calc, tmp_path):
    """A 5-layer Au(111) slab: the relax lowers the energy, keeps the cell and the
    labels, moves the outer planes along z only (FixSymmetry keeps P-3m1: the
    atoms stay on their 3-fold axes), and the first energy is the ideal slab's
    (the relaxation energy of workflow.Point)."""
    c = config()
    atoms = slab(c)
    name = calc(c, "relax", atoms)
    out, = results(tmp_path, [name], ["relax"])
    assert out.ok and out.relax_converged
    assert np.allclose(out.cell, atoms.cell.array)
    assert [label for label, _ in out.positions] == ["Au"] * 5
    ideal = atoms.copy()
    ideal.calc = EMT()
    assert out.first_energy == pytest.approx(ideal.get_potential_energy())
    assert out.energy < out.first_energy
    moved = np.array([x for _, x in out.positions]) - atoms.get_scaled_positions(wrap=False)
    assert np.abs(moved[:, :2]).max() < 1e-6 and np.abs(moved[:, 2]).max() > 1e-4
    cell = (out.cell, [x for _, x in out.positions], [79] * 5)
    assert spglib.get_symmetry_dataset(cell, symprec=1e-3).number == \
        spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(), [79] * 5),
                                    symprec=1e-3).number


def test_not_converged_relax(config, calc, tmp_path):
    """max_steps 1 (qe.control.nstep): the output says why, PwOutput.problems
    reports it as a bfgs of pw.x that did not converge."""
    c = config(qe={"control": {"nstep": 1}})
    name = calc(c, "relax", slab(c))
    out, = results(tmp_path, [name], ["relax"])
    assert out.relax_converged is False and not out.ok
    assert "not converged in 1 steps" in out.relax_detail and "max stress" not in out.relax_detail
    assert out.problems == [f"the geometry optimization did not converge ({out.relax_detail})"]


def test_one_error_does_not_stop_the_others(config, calc, tmp_path):
    """Fe has no EMT potential: that calculation ends with an error, the next one
    is computed."""
    c = config()
    bad = calc(c, "scf", bulk("Fe", "bcc", a=2.87), name="bad")
    good = calc(c, "scf", bulk("Au", "fcc", a=4.1), name="good")
    out_bad, out_good = results(tmp_path, [bad, good], ["scf", "scf"])
    assert out_bad.problems == ["mlip error: NotImplementedError: No EMT-potential for Fe"]
    assert out_good.ok


def test_torchsim_refuses_emt(config, calc, tmp_path):
    """The backend torchsim refuses the model emt (an ASE calculator), before
    importing torch: every output of the group has the error. (Its D3 is tested in
    XBulk's tests/test_mlip.py: the same mlip.d3_torchsim.)"""
    c = config(mlip={**MLIP_YAML["mlip"], "backend": "torchsim"})
    names = [calc(c, "scf", bulk("Au", "fcc", a=4.1), name=n) for n in ("x", "y")]
    for out in results(tmp_path, names, ["scf", "scf"]):
        assert not out.ok and "backend ase only" in out.error


def test_torchsim_slabs_as_the_backend_ase(config, calc, tmp_path):
    """Backend torchsim (2026-12-27), where torch-sim is installed (skipped elsewhere):
    a bulk reference and two slabs of argon(111), Lennard-Jones in both backends
    (torch-sim's model, ASE's LennardJones with smooth=False: the same forces), the
    slabs relaxed in ONE batch: the same relaxed heights as the backend ase (to 1e-3
    A), the cell fixed, the in-plane positions kept (FixSymmetry), the labels back."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    pytest.importorskip("moyopy")
    from ase.calculators.lj import LennardJones
    from torch_sim.models.lennard_jones import LennardJonesModel
    lj = {"sigma": 3.4, "epsilon": 0.0104}
    argon = {"bravais": "fcc", "a": 5.26, "positions_crystal": [["Ar", 0, 0, 0]]}
    outs = {}
    for backend in ("ase", "torchsim"):
        c = config(structure=argon, mlip={**MLIP_YAML["mlip"], "backend": backend})
        oriented = orient_config(c)
        names = [calc(c, "scf", oriented_bulk(oriented), name=f"{backend}_bulk")]
        names += [calc(c, "relax", build_slab(oriented, 0, n, 12.0), name=f"{backend}_{n}")
                  for n in (4, 5)]
        given = (LennardJones(**lj, rc=8.5, smooth=False) if backend == "ase" else
                 LennardJonesModel(**lj, cutoff=8.5, device=torch.device("cpu"),
                                   dtype=torch.float64, compute_stress=True))
        outs[backend] = results(tmp_path, names, ["scf", "relax", "relax"], calculator=given)
    for a, t in zip(outs["ase"][1:], outs["torchsim"][1:]):
        assert t.ok and t.relax_converged and np.allclose(t.cell, a.cell)
        za, zt = (np.array([x for _, x in o.positions]) for o in (a, t))
        assert np.abs(zt[:, 2] - za[:, 2]).max() * t.cell[2, 2] < 1e-3
        assert np.abs(zt[:, :2] - za[:, :2]).max() < 1e-6
        assert {label for label, _ in t.positions} == {"Ar"}
    assert outs["torchsim"][0].pressure == pytest.approx(outs["ase"][0].pressure, abs=1e-6)


# ------------------------------------------------------------------ outputs

def test_output_records_the_model_and_the_times(config, calc, tmp_path):
    name = calc(config(), "scf", bulk("Au", "fcc", a=4.1))
    results(tmp_path, [name], ["scf"])
    path = tmp_path / "phase" / name / f"{name}.mlo"
    data = json.loads(path.read_text())
    assert data["model"]["model"] == "emt" and data["model"]["device"] == "cpu"
    assert data["model"]["sha256"] is None and data["model"]["versions"]["ase"] is not None
    begin, end, approximate = mlip.run_interval(path)
    assert isinstance(begin, datetime) and end >= begin and not approximate


def test_unreadable_output(tmp_path):
    path = tmp_path / "x.mlo"
    path.write_text('{"kind": "scf", "fini')             # half a file
    out = mlip.read_output(path)
    assert isinstance(out, PwOutput) and not out.finished and not out.ok
    assert out.problems == [f"mlip error: {out.error}"]
    assert mlip.run_interval(path) == (None, None, True)


def test_problems_of_a_broken_output(tmp_path):
    """Without an error: a run that did not finish, an scf (the bulk reference)
    without pressure, are reported in the terms of the engine mlip. A relax needs
    no pressure (a slab has none that means something)."""
    path = tmp_path / "x.mlo"
    path.write_text(json.dumps({"kind": "scf", "finished": False, "error": None}))
    assert mlip.read_output(path).problems == [
        "the calculation did not finish (the job crashed or was killed)"]
    path.write_text(json.dumps({"kind": "scf", "finished": True, "error": None,
                                "energies": [-1.0], "pressure": None, "n_atoms": 1}))
    assert mlip.read_output(path).problems == ["no final energy or pressure in the output"]
    path.write_text(json.dumps({"kind": "relax", "finished": True, "error": None,
                                "converged": True, "energies": [-1.0], "pressure": None,
                                "n_atoms": 1, "positions": [["Au", [0, 0, 0]]]}))
    assert mlip.read_output(path, "relax").ok


# ------------------------------------------------------------------ the job

def test_main_computes_the_group_and_frees_the_threads(config, calc, tmp_path, monkeypatch):
    """main: the names from XSURF_NAMES, the phase folder = the working folder; the
    thread variables that XSurf/__init__.py set for itself are removed, a variable
    of the user stays."""
    import XSurf
    from XSurf import THREAD_MARK
    c = config()
    names = [calc(c, "scf", bulk("Au", "fcc", a=a), name=f"p{i}") for i, a in enumerate((4.0, 4.1))]
    monkeypatch.chdir(tmp_path / "phase")
    computed = []
    monkeypatch.setattr(mlip, "compute", lambda folder, n, out: computed.append((folder, n)))
    monkeypatch.setattr(XSurf, "THREAD_VARIABLES_SET", ("OMP_NUM_THREADS",))
    environ = {"XSURF_NAMES": ":".join(names), "OMP_NUM_THREADS": "1",
               THREAD_MARK: "OMP_NUM_THREADS", "MKL_NUM_THREADS": "4"}
    mlip.main(environ)
    assert computed == [(tmp_path / "phase", names)]
    assert environ == {"XSURF_NAMES": "p0:p1", "MKL_NUM_THREADS": "4"}


def test_job_script_runs_the_group(config, calc, tmp_path):
    """job.sh as XSurf writes it for the engine mlip, run by bash as SLURM would
    (working folder = phase folder, XSURF_NAMES set): every .mlo is written by the
    real "python -m XSurf.mlip", its report in the job's output."""
    from XSurf.slurm import write_job_script
    c = config()
    names = [calc(c, "scf", bulk("Au", "fcc", a=a), name=f"p{i}") for i, a in enumerate((4.0, 4.1))]
    script = write_job_script(c)
    environment = {**os.environ, "XSURF_NAMES": ":".join(names),
                   "PYTHONPATH": str(Path(__file__).parents[1])}
    done = subprocess.run(["bash", str(script)], cwd=tmp_path / "phase", env=environment,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("model emt on cpu") and "p1: scf, E = " in done.stdout
    for name in names:
        assert mlip.read_output(tmp_path / "phase" / name / f"{name}.mlo").ok
