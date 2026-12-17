"""The sequence of the calculations of a run, REPLAYED from the files at every
beat of the daemon (as XBulk, decision of 2026-12-12: no state file).

advance(config, log, states) starts from the beginning every time and walks
the sequence: each step asks for a group of calculations (Replay.group); a
group whose outputs are all there and good gives its results, and the walk
goes on; a group with calculations still missing submits them (one job array
per phase folder, slurm.submit) and the walk stops there until the next beat.
The same files always give the same walk.

The sequence (PLAN.md, section 2):
  0. scf of the bulk reference: eps_bulk per atom                         0_bulk
     surface.bulk_reference "oriented" (default): the oriented bulk
     (slab.oriented_bulk) with the slab's in-plane k-points; "primitive": the
     primitive cell of "structure" with the user's grid (config.BULK_REFERENCES)
  1. layer sweep: a relax per number of layers, at V_ref = the middle
     of the vacuum sweep (config.Sweep.middle)                              1_layers
  2. vacuum sweep at the chosen N*, each relax from the relaxed (N*, V_ref)  2_vacuum
     (each sweep: the surface energy sigma in meV/A^2 within sigma_meV_A2;
     the layers: every slab from N* on within the tolerance of sigma(last)
     (convergence.converged_index; the fit through N*..last only reported);
     the vacuum: convergence.converged_index;
     a point added with the same step while none is converged, at most max_extra)
  3. recheck: (N_max, V*) against (N*, V*); lost -> the layer sweep again at
     V* from N*, then the vacuum sweep at the new N*                         3_check_p<n>,
                                                                             3_vacuum_p<n>
  4. supercell (only if surface.supercell is not [1, 1]), DETECTION only
     (2026-12-16): N4 = the first N >= N* whose faces are images through an
     involution (slab.symmetric_layers: the rattle then studies ONE face);
     (N4, V*) in the s1 x s2 cell from the relaxed 1x1 (N4, V*), outer layers
     rattled (slab.rattle), relaxed; RECONSTRUCTION if its sigma is lower than
     the 1x1's by more than the tolerance. Its convergence in layers and
     vacuum is not checked: a separate study, later                         4_super
  -> Result, written by output.write in <run folder>/<prefix>_results.txt; DONE

Which calculation is which: a slab is identified by (layers, vacuum,
supercell); the first phase that asks for it computes it, and a later phase
that needs the same slab reuses it (Replay.calc): e.g. the point V_ref of the
vacuum sweep is the point N* of the layer sweep. Where a relax starts
(Replay.start): from the relaxed 1x1 slab with the same layers (the one at the
same vacuum if computed, otherwise the first computed), recentred with the new
vacuum (the user's choice, 2026-12-14: shorter relaxes); without one, from the
ideal slab (slab.build_slab). A supercell starts from that 1x1 slab repeated
and rattled. Deterministic: the walk always meets the calculations in the same
order, so the replay writes the same inputs.

Restarts (the user's true_restart.sh, 2026-12-15: short jobs wait little in the
queue): a calculation that pw.x stopped at max_seconds ("Maximum CPU time
exceeded"; for a relax also no "bfgs converged") is submitted again with the same input and
restart_mode = 'restart', so that pw.x goes on from the files it left in its
outdir (one per calculation, never removed). The output of each stopped part
is kept as <name>.part<k>.pwo (the relaxation energy takes the first energy of
part 1). The log says "SUBMIT <job>_<task> restart <k>": at most
config.Config.max_restarts restarts per start of the run (log.Log.restarts);
then the run stops, and a new "XSurf run" (e.g. with more time in the job
script) goes on restarting the same calculation from where it is. Restarts do not
count in the 1 + max_extra submissions from scratch. Both kinds are restarted:
the relaxes and the scf of the oriented bulk (user, 2026-12-15: e.g. the
9x22x74 grid without symmetry of Au(211)); pw.x restarts an scf from its charge
density and wavefunctions in outdir.

Each calculation lives in <run folder>/<phase>/<name>/ (<name>.pwi, <name>.pwo),
its pw.x outdir in <outdir>/<prefix>/<phase>/<name>/ (never removed);
<name> is qe_input.calculation_name. Every event goes to the global log (log.Log).

Records (2026-12-17, as XBulk): every complete group adds a Record (a sweep with
its points and status; the converged slabs of the Fiorentini-Methfessel
fit); a group with anything missing adds nothing, so the plots (plots.write)
never mix done and pending slabs. Replay(dry=True) reads only the files: no
squeue, no log, no submission ("XSurf plot", cli.cmd_plot).
Used by daemon.beat (advance) and cli.cmd_plot.
"""

import subprocess
from dataclasses import dataclass, replace

import numpy as np

from . import output, plots, slurm
from .convergence import converged_index, next_step
from .parser import read_output
from .qe_input import calculation_name, pw_input
from .slab import (build_slab, kpoint_grids, orient, oriented_bulk, rattle, repeat,
                   symmetric_layers)
from .structure import build_atoms
from .surface import fit, per_surface_atom, surface_energy

# Most passes of the recheck (step 3) before the run stops.
MAX_PASSES = 3


@dataclass(frozen=True)
class Record:
    """A complete group of slabs, for the plots (plots.write).
    kind: "layers_sigma" or "vacuum_sigma" (a sweep: points, chosen index or
    None while it extends, tolerance meV/A^2), or "layers_fit" (the converged
    slabs and surface.fit through them)."""
    phase: str
    kind: str
    points: tuple                  # Point, in sweep order
    chosen: int | None = None
    tolerance: float | None = None
    fit: object = None


class Wait(Exception):
    """Some calculation of the current group is not done: stop the walk here."""


class Failed(Exception):
    """The run cannot go on: a calculation failed, a sweep did not converge.
    The message goes to the log ("FAILED <why>")."""


@dataclass(frozen=True)
class Calc:
    """One calculation: phase folder, name (qe_input.calculation_name), kind
    ("scf" or "relax"), the starting atoms (ASE Atoms), the k-point grid; for a
    slab also its layers, vacuum and supercell; nosym for the oriented bulk."""
    phase: str
    name: str
    kind: str
    atoms: object
    kpoints: tuple
    layers: int | None = None
    vacuum: float | None = None
    supercell: tuple = (1, 1)
    nosym: bool = False
    ideal: bool = False            # the relax starts from the ideal slab (bulk positions)


@dataclass(frozen=True)
class Point:
    """A relaxed slab and its surface energies. Made by Replay.points."""
    layers: int
    vacuum: float                  # Angstrom, the gap of the starting slab
    supercell: tuple
    phase: str                     # where it was computed
    name: str
    n_atoms: int
    energy: float                  # eV, relaxed
    start: object                  # ASE Atoms before the relax
    relaxed: object                # ASE Atoms after the relax (same order, tags, cell)
    per_atom: float                # meV per surface atom, relaxed (only reported)
    sigma: float                   # eV/A^2, relaxed
    relaxation: float | None       # eV/A^2 per face gained by the relax, (E_first - E) / (2 A);
                                   # only for a relax from the ideal slab, otherwise None
    magnetization: float | None = None   # absolute magnetization of the relaxed slab (Bohr
                                   # mag. per cell), None if not computed (output.magnetization_lines)


@dataclass(frozen=True)
class Result:
    """What the run found. Made by Replay.walk; written by output.write."""
    eps_bulk: float                # eV per atom, bulk reference (surface.bulk_reference)
    bulk_pressure: float           # kbar, bulk reference
    bulk_grid: tuple
    bulk_nosym: bool
    grid: tuple                    # 1x1 slabs
    grid_super: tuple              # supercell slabs
    area: float                    # 1x1 surface cell, A^2
    layer_points: tuple            # Point of the last layer sweep (at layer_vacuum)
    layer_vacuum: float
    vacuum_points: tuple           # Point of the last vacuum sweep (at layers)
    layers: int                    # N*
    vacuum: float                  # V*
    layers_max: int                # most converged N computed
    vacuum_max: float              # most converged V computed
    final: Point                   # the 1x1 slab at (N*, V*)
    check: Point                   # the last recheck (N_max, V*)
    fit: object                    # surface.SlabFit through the converged layer points, or None
    passes: int                    # passes of step 3
    super_final: Point | None      # the supercell at (super_layers, V*), or None
    super_reference: Point | None  # the 1x1 at (super_layers, V*): the comparison (final
                                   # if super_layers == N*), or None
    super_delta: float | None      # meV/A^2: sigma(supercell) - sigma(super_reference)
    reconstruction: bool           # super_delta < -tolerance
    super_layers: int | None       # N4 = slab.symmetric_layers from N*; None without a
                                   # supercell, or when no slab has a face involution
    bulk_magnetization: float | None = None   # absolute magnetization of the bulk reference
                                   # (Bohr mag. per cell), None if not computed


def recentre(atoms, vacuum):
    """The slab with `vacuum` Angstrom between its outermost atoms and their
    images: c = thickness + vacuum, the slab centred in c, x and y unchanged.
    Used by Replay.start (a relaxed slab reused at another vacuum)."""
    out = atoms.copy()
    z = out.positions[:, 2]
    c = float(z.max() - z.min()) + vacuum
    out.positions[:, 2] += c / 2 - (z.max() + z.min()) / 2
    cell = out.cell.array.copy()
    cell[2] = (0.0, 0.0, c)
    out.set_cell(cell)
    out.info.update(atoms.info, vacuum=float(vacuum))
    return out


class Replay:
    """One walk of the sequence of a run (see the module docstring).

    config: config.Config; log: log.Log; states: slurm.queue() of this beat;
    run: subprocess.run (the tests give a fake cluster)."""

    def __init__(self, config, log, states, run=subprocess.run, dry=False):
        self.config, self.log, self.states, self.run = config, log, states, run
        self.folder = config.run_folder
        self.dry = dry                 # read only (XSurf plot): no squeue, log, submission
        self.records = []              # complete groups, for plots.write (Record)
        self.pending = None            # dry: (phase, done, of) where the walk stopped
        surface = config.surface
        self.oriented = orient(config.structure, surface.miller)
        self.bulk_atoms = oriented_bulk(self.oriented)
        primitive = build_atoms(config.structure)
        probe = build_slab(self.oriented, surface.termination, config.layers.start,
                           config.vacuum.middle)
        self.grid, self.grid_super, self.bulk_grid, self.bulk_nosym = kpoint_grids(
            primitive.cell.array, config.kpoints, probe.cell.array,
            self.bulk_atoms.cell.array, surface.supercell)
        if surface.bulk_reference == "primitive":
            # the user's own calculation (XBulk's cell and grid, already checked
            # by config.load_config): cheap, but its k-point error does not cancel
            # with the slabs' (config.BULK_REFERENCES)
            self.bulk_atoms, self.bulk_grid, self.bulk_nosym = primitive, config.kpoints, False
        self.area = self.oriented.area
        self.calcs = {}            # (layers, vacuum, supercell) -> Calc, first request wins
        self.relaxed = {}          # (layers, vacuum) -> relaxed 1x1 Atoms, in walk order
        self.eps = None            # eV per atom, set by bulk()

    # ----------------------------------------------------- one group of calculations

    def outdir(self, phase, name):
        """pw.x's outdir of a calculation: <outdir>/<prefix>/<phase>/<name>
        (config.Config.scratch_folder), as XBulk. Used by _submit."""
        return self.config.scratch_folder / phase / name

    def group(self, calcs):
        """The outputs (parser.PwOutput) of calcs, in order, once all are good.
        As XBulk's Replay.group (same states, same log events, at most
        1 + max_extra submissions), with each calculation in its own phase
        folder: the missing ones are submitted as one job array per phase.
        A calculation stopped by max_seconds is restarted (module docstring)."""
        if self.dry:
            return self._read_only(calcs)
        prefix = self.config.prefix
        outputs, missing, waiting = {}, [], False
        restarts = set()                   # keys of the calculations to restart
        for calc in calcs:
            key = (calc.phase, calc.name)
            if key in outputs:
                continue
            pwo = self.folder / calc.phase / calc.name / f"{calc.name}.pwo"
            submit = self.log.last_submit(prefix, calc.phase, calc.name)
            state = None if submit is None else slurm.task_state(self.states, submit[1], submit[2])
            last = self.log.last_event(prefix, calc.phase, calc.name)
            if state is not None:
                if state == "RUNNING" and last.startswith("SUBMIT"):
                    self.log.write(self.config, calc.phase, calc.name, "RUNNING")
                waiting = True
                continue
            output = read_output(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                if last != "OK":
                    self.log.write(self.config, calc.phase, calc.name, "OK")
                outputs[key] = output
            elif output is not None and output.time_limit and not output.relax_converged:
                done = self.log.restarts(prefix, calc.phase, calc.name, self.log.last_start(prefix))
                if done >= self.config.max_restarts:
                    why = f"stopped by max_seconds after {done} restarts (max_restarts)"
                    if not (last or "").startswith("FAILED"):
                        self.log.write(self.config, calc.phase, calc.name, f"FAILED {why}")
                    raise Failed(f"{calc.phase}/{calc.name}: {why}")
                restarts.add(key)
                missing.append(calc)
            elif submit is None or submit[0] < self.log.last_start(prefix):
                times = self.log.submissions(prefix, calc.phase, calc.name)
                if times > self.config.max_extra:
                    raise Failed(f"{calc.phase}/{calc.name}: submitted {times} times "
                                 f"(at most 1 + max_extra = {1 + self.config.max_extra})")
                if all((c.phase, c.name) != key for c in missing):
                    missing.append(calc)
            else:
                why = "; ".join(output.problems) if output else \
                    f"no output (see {calc.phase}/slurm-{submit[1]}_{submit[2]}.out)"
                if output is None or not output.finished:
                    # what SLURM said about the task (time limit, memory, crash)
                    said = slurm.task_report(self.folder / calc.phase, submit[1], submit[2])
                    if said:
                        why += f"; slurm: {said}"
                if not (last or "").startswith("FAILED"):
                    self.log.write(self.config, calc.phase, calc.name, f"FAILED {why}")
                raise Failed(f"{calc.phase}/{calc.name}: {why}")
        if missing:
            self._submit(missing, restarts)
            waiting = True
        if waiting:
            raise Wait
        return [outputs[(c.phase, c.name)] for c in calcs]

    def _read_only(self, calcs):
        """group for a dry replay: the outputs if every calculation has a good
        .pwo, otherwise Wait (self.pending says where). Nothing is written."""
        outputs = {}
        for calc in calcs:
            pwo = self.folder / calc.phase / calc.name / f"{calc.name}.pwo"
            output = read_output(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                outputs[(calc.phase, calc.name)] = output
        keys = {(c.phase, c.name) for c in calcs}
        if len(outputs) < len(keys):
            self.pending = (calcs[0].phase, len(outputs), len(keys))
            raise Wait
        return [outputs[(c.phase, c.name)] for c in calcs]

    def parts(self, calc):
        """How many stopped parts of a relax are kept (<name>.part<k>.pwo): the
        restarts already made. Used by group and _submit."""
        folder = self.folder / calc.phase / calc.name
        return sum(1 for _ in folder.glob(f"{calc.name}.part*.pwo")) if folder.exists() else 0

    def _submit(self, missing, restarts=()):
        """Write the inputs of the missing calculations and submit them, one
        job array per phase; SUBMIT <job>_<task> in the log for each.
        restarts: keys (phase, name) of calculations stopped by max_seconds: their
        output becomes <name>.part<k>.pwo and their input gets
        restart_mode = 'restart' (log: "SUBMIT <job>_<task> restart <k>"). The
        others start from scratch: an old output and old parts are removed (a
        new start, e.g. after a FAILED and a new "XSurf run")."""
        phases = list(dict.fromkeys(c.phase for c in missing))
        for phase in phases:
            names, notes = [], []
            for calc in (c for c in missing if c.phase == phase):
                folder = self.folder / phase / calc.name
                folder.mkdir(parents=True, exist_ok=True)
                pwo = folder / f"{calc.name}.pwo"
                restart = (phase, calc.name) in restarts
                if restart:
                    part = self.parts(calc) + 1
                    pwo.rename(folder / f"{calc.name}.part{part}.pwo")
                    notes.append(f" restart {part}")
                else:
                    pwo.unlink(missing_ok=True)                       # an old, failed output
                    for old in folder.glob(f"{calc.name}.part*.pwo"):
                        old.unlink()
                    notes.append("")
                outdir = self.outdir(phase, calc.name)
                outdir.mkdir(parents=True, exist_ok=True)
                (folder / f"{calc.name}.pwi").write_text(
                    pw_input(self.config, calc.atoms, calc.kpoints, calc.kind, calc.name,
                             outdir=outdir, nosym=calc.nosym, restart=restart))
                names.append(calc.name)
            job = slurm.submit(self.folder / slurm.JOB_SCRIPT, self.folder / phase,
                               f"XS_{self.config.prefix}_{phase}", names, run=self.run)
            for task, (name, note) in enumerate(zip(names, notes)):
                self.log.write(self.config, phase, name, f"SUBMIT {job}_{task}{note}")

    # ------------------------------------------------------------- the calculations

    def bulk(self):
        """Step 0: the bulk reference (oriented or primitive cell,
        surface.bulk_reference). Sets self.eps (eV per atom); returns its
        pressure (kbar)."""
        name = calculation_name(self.config, "scf", self.bulk_grid)
        output, = self.group([Calc("0_bulk", name, "scf", self.bulk_atoms, self.bulk_grid,
                                   nosym=self.bulk_nosym)])
        self.eps = output.energy / output.n_atoms
        self.bulk_magnetization = output.abs_magnetization     # for the Result
        return output.pressure

    def start(self, layers, vacuum, supercell):
        """The starting atoms of a relax (module docstring), and whether they
        are the ideal slab (bulk positions, not rattled): only then the first
        scf of the relax is the unrelaxed slab (Point.relaxation)."""
        base = self.relaxed.get((layers, vacuum))
        if base is None:
            base = next((a for (n, _), a in self.relaxed.items() if n == layers), None)
        surface = self.config.surface
        if base is None:
            atoms = build_slab(self.oriented, surface.termination, layers, vacuum)
        else:
            atoms = recentre(base, vacuum)
        if tuple(supercell) != (1, 1):
            atoms = rattle(repeat(atoms, supercell), surface.rattle, surface.rattle_layers)
        return atoms, base is None and tuple(supercell) == (1, 1)

    def calc(self, phase, layers, vacuum, supercell=(1, 1)):
        """The relax of the slab (layers, vacuum, supercell): the one already
        asked for by an earlier phase, or a new one in `phase`."""
        key = (layers, round(float(vacuum), 6), tuple(supercell))
        if key not in self.calcs:
            grid = self.grid if tuple(supercell) == (1, 1) else self.grid_super
            name = calculation_name(self.config, "relax", grid, layers, vacuum, supercell)
            atoms, ideal = self.start(layers, vacuum, supercell)
            self.calcs[key] = Calc(phase, name, "relax", atoms, grid, layers, float(vacuum),
                                   tuple(supercell), ideal=ideal)
        return self.calcs[key]

    def points(self, calcs):
        """Relax the slabs of calcs (one group) and return their Point. The
        relaxed 1x1 slabs are kept (self.relaxed) as starts of later relaxes."""
        out = []
        for calc, output in zip(calcs, self.group(calcs)):
            relaxed = calc.atoms.copy()
            labels = [label for label, _ in output.positions]
            if labels != relaxed.get_chemical_symbols():
                raise Failed(f"{calc.phase}/{calc.name}: the relaxed atoms do not match the input")
            relaxed.set_scaled_positions(np.array([x for _, x in output.positions]))
            s1, s2 = calc.supercell
            area = self.area * s1 * s2
            layer_atoms = output.n_atoms / calc.layers
            first = output.first_energy
            part1 = self.folder / calc.phase / calc.name / f"{calc.name}.part1.pwo"
            if part1.exists():                     # restarted: the start is in part 1
                first = read_output(part1, "relax").first_energy
            out.append(Point(
                calc.layers, calc.vacuum, calc.supercell, calc.phase, calc.name, output.n_atoms,
                output.energy, calc.atoms, relaxed,
                per_surface_atom(output.energy, output.n_atoms, self.eps, layer_atoms) * 1000,
                surface_energy(output.energy, output.n_atoms, self.eps, area),
                (first - output.energy) / (2 * area) if calc.ideal else None,
                output.abs_magnetization))
            if calc.supercell == (1, 1):
                self.relaxed.setdefault((calc.layers, calc.vacuum), relaxed)
        return out

    def point(self, phase, layers, vacuum, supercell=(1, 1)):
        """One slab: its Point."""
        return self.points([self.calc(phase, layers, vacuum, supercell)])[0]

    def sweep(self, phase, parameter, fixed, start, supercell=(1, 1)):
        """A convergence sweep of `parameter` ("layers" or "vacuum") from `start`,
        the other one `fixed`, with the step and nstep of the input. Returns
        (points, index of the chosen one). The rule, for both, on the direct
        sigma in meV/A^2 with tolerance config.Config.sigma_tol:
        convergence.converged_index (every slab from N on within the tolerance
        of sigma(last); user, 2026-12-17: the fit is only reported)."""
        config = self.config
        sweep = replace(config.layers if parameter == "layers" else config.vacuum, start=start)
        n_initial = n = sweep.nstep + 1
        while True:
            values = [sweep.value(i) for i in range(n)]
            if parameter == "layers":
                calcs = [self.calc(phase, v, fixed, supercell) for v in values]
            else:
                calcs = [self.calc(phase, fixed, v, supercell) for v in values]
            points = self.points(calcs)
            sigmas = [p.sigma * 1000 for p in points]
            index = converged_index([sigmas], [config.sigma_tol])
            action, detail = next_step(index, n, n_initial, config.max_extra)
            # one record per sweep: the last complete iteration replaces the others
            kind = f"{parameter}_sigma"
            self.records = [r for r in self.records if (r.phase, r.kind) != (phase, kind)]
            self.records.append(Record(phase, kind, tuple(points),
                                       detail if action == "done" else None,
                                       tolerance=config.sigma_tol))
            if action == "done":
                return points, detail
            if action == "failed":
                raise Failed(f"{phase}: {parameter} {detail}")
            n += 1

    def lost(self, a, b):
        """Two slabs differ in sigma by more than the tolerance (meV/A^2)."""
        return abs(a.sigma - b.sigma) * 1000 > self.config.sigma_tol

    # ------------------------------------------------------------------- the walk

    def walk(self):
        """The whole sequence (module docstring); returns a Result."""
        config = self.config
        pressure = self.bulk()

        # 1-2. layers at V_ref, then vacuum at N*
        layer_vacuum = config.vacuum.middle
        layer_points, i = self.sweep("1_layers", "layers", layer_vacuum, config.layers.start)
        n_star, n_max = layer_points[i].layers, layer_points[-1].layers
        vacuum_points, j = self.sweep("2_vacuum", "vacuum", n_star, config.vacuum.start)
        v_star, v_max = vacuum_points[j].vacuum, vacuum_points[-1].vacuum

        # 3. recheck: the most converged number of layers at the chosen vacuum
        for passes in range(1, MAX_PASSES + 1):
            check = self.point(f"3_check_p{passes}", n_max, v_star)
            final = self.point(f"3_check_p{passes}", n_star, v_star)
            if not self.lost(check, final):
                break
            layer_vacuum = v_star
            layer_points, i = self.sweep(f"3_check_p{passes}", "layers", v_star, n_star)
            n_star, n_max = layer_points[i].layers, layer_points[-1].layers
            vacuum_points, j = self.sweep(f"3_vacuum_p{passes}", "vacuum", n_star,
                                          config.vacuum.start)
            v_star, v_max = vacuum_points[j].vacuum, vacuum_points[-1].vacuum
        else:
            raise Failed(f"convergence in the layers lost at every recheck ({MAX_PASSES} passes)")
        converged = layer_points[i:]
        slab_fit = fit([p.n_atoms for p in converged], [p.energy for p in converged],
                       self.area)
        self.records.append(Record(layer_points[i].phase, "layers_fit", tuple(converged),
                                   fit=slab_fit))

        # 4. the supercell: detection only (user, 2026-12-16; the old step 5, a
        # convergence in the supercell, was removed: each N relaxed into another
        # minimum, prove_XSurf/Si_001). At the first N >= N* whose faces are images
        # through an involution (slab.symmetric_layers), so that the rattle
        # studies ONE face; its 1x1 at (N4, V*) is the reference of the comparison.
        supercell = tuple(config.surface.supercell)
        super_final = super_reference = delta = super_n = None
        reconstruction = False
        if supercell != (1, 1):
            super_n = symmetric_layers(self.oriented, config.surface.termination, n_star,
                                       supercell)
            if super_n is not None:
                super_reference = final if super_n == n_star else \
                    self.point("4_super", super_n, v_star)
                super_final = self.point("4_super", super_n, v_star, supercell)
                delta = (super_final.sigma - super_reference.sigma) * 1000
                reconstruction = delta < -config.sigma_tol

        return Result(
            eps_bulk=self.eps, bulk_pressure=pressure, bulk_grid=self.bulk_grid,
            bulk_nosym=self.bulk_nosym, grid=self.grid, grid_super=self.grid_super,
            area=self.area, layer_points=tuple(layer_points), layer_vacuum=layer_vacuum,
            vacuum_points=tuple(vacuum_points), layers=n_star, vacuum=v_star,
            layers_max=n_max, vacuum_max=v_max, final=final, check=check, fit=slab_fit,
            passes=passes, super_final=super_final, super_reference=super_reference,
            super_delta=delta, reconstruction=reconstruction, super_layers=super_n,
            bulk_magnetization=self.bulk_magnetization)


def advance(config, log, states, run=subprocess.run):
    """One beat for one run: replay its sequence and act. Returns
    ("running", None), ("failed", why) or ("done", Result); on failed / done
    the run event (FAILED <why> / DONE <results file>) is written in the log,
    on done after the results file (output.write). Used by daemon.beat."""
    replay = Replay(config, log, states, run)
    try:
        result = replay.walk()
    except Wait:
        return "running", None
    except Failed as failure:
        log.run_event(config, f"FAILED {failure}")
        return "failed", str(failure)
    try:
        made = plots.write(config, replay.records, replay.oriented)
    except Exception as error:                       # a plot never blocks DONE
        made = f"not made ({type(error).__name__}: {error})"
    path = output.write(config, result, made)        # before DONE: a failure here is retried
    log.run_event(config, f"DONE {path}")
    return "done", result
