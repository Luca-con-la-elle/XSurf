"""The sequence of the calculations of a run, REPLAYED from the files at every
beat of the daemon (as XBulk, decision of 2026-12-12: no state file).

advance(config, log, states) starts from the beginning every time and walks
the sequence: each step asks for a group of calculations (Replay.group); a
group whose outputs are all there and good gives its results, and the walk
goes on; a group with calculations still missing submits them (one job array
per phase folder, slurm.submit) and the walk stops there until the next beat.
The same files always give the same walk.

The sequence (PLAN.md, section 2; the user's design of 2026-12-18):
  0. scf of the bulk reference: eps_bulk per atom                         0_bulk
     surface.bulk_reference "oriented" (default): the oriented bulk
     (slab.oriented_bulk) with the slab's in-plane k-points; "primitive": the
     primitive cell of "structure" with the user's grid (config.BULK_REFERENCES)
  1. layer sweep in ONE cell: height c = thickness of the thickest slab N_max
     + starting_vacuum; every N from N_min to N_max relaxed in that same cell
     (the same FFT grid for all: its discretization error cancels in the
     differences of sigma). sigma_fit = Fiorentini-Methfessel through the
     thickest 2/3 of the slabs; N* by convergence.converged_layers (every slab
     from N* on within the tolerance of sigma(N_max) and of sigma_fit, >= 3
     after N*). No N*: the sweep again, from N_min to N_max + 3 steps, in the
     taller cell of the new N_max (every slab recomputed, each relax from the
     relaxed slab with the same N of the previous sweep); at most max_extra
     extra sweeps                                                      1_layers_p<k>
  2. vacuum descent at N*: the cell shrunk by vacuum_step at a time from the
     vacuum of N* in the sweep's cell (V0, that slab reused) down to
     minimum_vacuum, all in ONE job array (user, 2026-12-21), each relax from
     the relaxed (N*, V0); a point passes if within the tolerance of
     sigma(N*, V0) and of sigma_fit (convergence.first_failure); V* = the last
     vacuum before the first that does not (the smallest one computed if all
     pass, with a note). Skipped, V* = V0, only if one step from V0 is already
     below minimum_vacuum. A relax that fails AFTER the convergence was lost
     does not stop the run: it cannot change V*                         2_vacuum
  3. supercell (only if surface.supercell is not [1, 1]; user, 2026-12-21): the
     final slab (N*, V*), never another N, repeated s1 x s2 and rattled
     surface.rattles times (default 5) with different seeds, all in one job
     array, relaxed. Faces images through an involution: both rattled as
     images; different faces: one at a time, the same seeds (slab.rattle_modes).
     Delta sigma against the 1x1 (surface.reconstruction_energy); equal minima
     grouped (surface.group_minima); RECONSTRUCTION for every minimum lower than
     the 1x1 by more than the tolerance. A rattle that fails is reported, the
     run stops only if all fail. No convergence in layers and vacuum in the
     supercell: DETECTION only                                              3_super
  -> Result, written by output.write in <run folder>/<prefix>_results.txt; DONE
The recheck of the old step 3 ((N_max, V*) against (N*, V*)) was removed by the
user on 2026-12-18: the descent already compares every vacuum with the largest one
and with the fit.

Which calculation is which: a slab is identified by (layers, height of the
cell, supercell); the first phase that asks for it computes it, and a later
phase that needs the same slab reuses it (Replay.calc): e.g. the point V0 of
the vacuum descent is the point N* of the last layer sweep. Where a relax
starts (Replay.start): from a given relaxed slab (the vacuum descent: the
relaxed (N*, V0)), else from the relaxed 1x1 slab with the same layers and
height if computed, else the LAST computed one with the same layers (an extra
sweep: the previous sweep's), placed in the new cell (place); without one,
from the ideal slab (slab.build_slab) in the cell. A supercell starts from that
1x1 slab repeated and rattled. Deterministic: the walk always meets the
calculations in the same order, so the replay writes the same inputs.

Restarts (the user's true_restart.sh, 2026-12-15: short jobs wait little in the
queue): a calculation that pw.x stopped at max_seconds ("Maximum CPU time
exceeded"; for a relax also no "bfgs converged") is submitted again with the same input and
restart_mode = 'restart', so that pw.x goes on from the files it left in its
outdir (one per calculation, never removed). The output of each stopped part
is kept as <name>.part<k>.pwo (the relaxation energy takes the first energy of
the parts). The log says "SUBMIT <job>_<task> restart <k>": at most
config.Config.max_restarts restarts per start of the run (log.Log.restarts);
then the run stops, and a new "XSurf run" (e.g. with more time in the job
script) goes on restarting the same calculation from where it is. Restarts do not
count in the MAX_SUBMISSIONS submissions from scratch. Both kinds are restarted:
the relaxes and the scf of the oriented bulk (user, 2026-12-15: e.g. the
9x22x74 grid without symmetry of Au(211)); pw.x restarts an scf from its charge
density and wavefunctions in outdir.
A calculation whose restarts lead nowhere (the same scf, stagnating, over
electron_maxstep iterations in all: diagnosis.no_progress) is not restarted again: the
run stops, max_restarts or not (Replay.stalled; user, 2026-12-30).

A job array SLURM may or may not have (sbatch too slow, daemon killed before it wrote the
SUBMIT lines): the log has its SENDING line, written before sbatch, and the next beats
look for the job before anything else (Replay.recover; user, 2026-12-30).

Each calculation lives in <run folder>/<phase>/<name>/ (<name>.pwi, <name>.pwo),
its pw.x outdir in <outdir>/<prefix>/<phase>/<name>/ (never removed);
<name> is Calc.name. Every event goes to the global log (log.Log).

Engine mlip (config.ENGINES; 2026-12-27, as XBulk): the same walk with the
calculations made by a machine-learning potential (mlip.py). What changes:
  - each calculation has <name>.json / <name>.mlo (mlip.write_input,
    mlip.read_output, which gives a parser.PwOutput as pw.x's), the same
    names (the k-point grids are None); a group is ONE task of a job array per phase
    (slurm.submit, one_task: the model loaded once), every name logged as
    SUBMIT <job>_0; no outdir, no restarts (time_limit is never set);
  - nothing else: bulk reference, layer sweeps, vacuum descent, supercell and
    their rules are the same (the bulk reference has no k-point error to cancel:
    oriented and primitive give the same eps_bulk, up to the model's precision).

Records (2026-12-17, as XBulk): every complete group adds a Record (a sweep with
its points and status; the converged slabs of the Fiorentini-Methfessel
fit); a group with anything missing adds nothing, so the plots (plots.write)
never mix done and pending slabs. Replay(dry=True) reads only the files: no
squeue, no log, no submission ("XSurf plot", cli.cmd_plot).
Used by daemon.beat (advance) and cli.cmd_plot.
"""

import subprocess
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np

from . import diagnosis, mlip, output, plots, slurm
from . import output as output_module      # `output` is also a pw.x output in Replay's methods
from .convergence import converged_layers, first_failure, fit_window, next_sweep
from .parser import read_output
from .qe_input import DEFAULTS, pw_input, slab_name
from .slab import (RATTLE_SEED, build_slab, kpoint_grids, orient_config, oriented_bulk, rattle,
                   rattle_modes, repeat)
from .structure import build_atoms, labels as species_labels
from .surface import (fit, group_minima, per_surface_atom, reconstruction_energy, relaxation,
                      surface_energy)

# Most submissions from scratch of one calculation (a failed calculation is
# submitted again by a new "XSurf run"; restarts after max_seconds do not count).
# 11 = the old 1 + max_extra with max_extra 10 (max_extra now counts the extra
# layer sweeps, user 2026-12-18).
MAX_SUBMISSIONS = 11

# Steps of the layer sweep added on top of N_max by an extra sweep (user,
# 2026-12-18): 3, so that a candidate N that had too few thicker slabs gets its
# 3 (convergence.MIN_AFTER). Defined in output.py, which writes it in the results
# file (output cannot import workflow: workflow imports output).
EXTRA_STEPS = output.EXTRA_LAYER_STEPS

# Height of the cell when the thickness of an ideal slab is measured
# (Replay.ideal_thickness): any vacuum > 0 does (build_slab needs one).
PROBE_VACUUM = 10.0

# Seconds after the SENDING line of a job array that nobody can find before it counts as
# never submitted (Replay.recover): well over slurm.SBATCH_TIMEOUT, so that a slow sbatch
# has long ended and squeue shows its job.
LOST_AFTER = 300


@dataclass(frozen=True)
class Record:
    """A complete group of slabs, for the plots (plots.write).
    kind: "layers_sigma" (a layer sweep), "vacuum_sigma" (the vacuum descent),
    or "layers_fit" (the slabs of the fit window and surface.fit through them).
    chosen: index of N* / V* (None while a layer sweep has no N*);
    tolerance: meV/A^2; references: ((label, sigma in eV/A^2), ...), the
    centres of the tolerance bands of the rule (sigma(N_max) or sigma(N*, V0),
    and sigma_fit)."""
    phase: str
    kind: str
    points: tuple                  # Point, in sweep order
    chosen: int | None = None
    tolerance: float | None = None
    fit: object = None
    references: tuple = ()


class Wait(Exception):
    """Some calculation of the current group is not done: stop the walk here."""


class Failed(Exception):
    """The run cannot go on: a calculation failed, a sweep did not converge.
    The message goes to the log ("FAILED <why>"); the rest to <prefix>_failed.txt
    (output.failed_text). failures: the Failure of every calculation that failed."""

    def __init__(self, message, failures=()):
        super().__init__(message)
        self.failures = tuple(failures)


@dataclass(frozen=True)
class Failure:
    """One calculation that failed (Replay.group)."""
    phase: str
    name: str
    output: object                 # parser.PwOutput, or None: no output at all
    why: str
    area: float | None             # A^2, surface of the cell of a slab; None for the bulk
    advice: str = ""               # what the user can do, for <prefix>_failed.txt only


@dataclass(frozen=True)
class Calc:
    """One calculation: phase folder, name (qe_input.slab_name; the
    bulk: surface.bulk_reference), kind
    ("scf" or "relax"), the starting atoms (ASE Atoms), the k-point grid; for a
    slab also its layers, the height of its cell, its vacuum (height minus the
    thickness of the starting atoms) and supercell; nosym for the oriented bulk."""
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
    height: float | None = None    # Angstrom, c of the cell


@dataclass(frozen=True)
class Point:
    """A relaxed slab and its surface energies. Made by Replay.points."""
    layers: int
    vacuum: float                  # Angstrom, the gap of the starting slab (c - its thickness)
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
    height: float | None = None    # Angstrom, c of the cell
    total: float | None = None     # total magnetization (its length in noncollinear), as
                                   # magnetization; for output.lost_order
    sites: tuple | None = None     # moment of each atom of `relaxed` (parser._site_moments)


@dataclass(frozen=True)
class Rattle:
    """A rattled and relaxed supercell. Made by Replay.reconstruction."""
    number: int                    # k = 1, 2, ...: seed slab.RATTLE_SEED + k - 1
    face: str                      # "both", "top" or "bottom" (slab.rattle_modes)
    point: Point
    delta: float                   # meV/A^2 of ONE face against the 1x1 (surface.reconstruction_energy)
    group: str                     # space group of the relaxed supercell (output.space_group)
    minimum: int                   # number of its minimum, 1 = the lowest (surface.group_minima)
    other_face: float              # Angstrom: largest lateral displacement, against the 1x1, of
                                   # the face that was NOT rattled (0 for "both")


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
    layer_points: tuple            # Point of the last layer sweep (all in one cell)
    layer_height: float            # Angstrom, c of that cell
    sweeps: int                    # layer sweeps made (1 + extra sweeps)
    fit: object                    # surface.SlabFit through the fit window of the last sweep
    fit_points: int                # slabs in the fit window (the thickest ones)
    vacuum_points: tuple           # Point of the vacuum descent, V0 first (largest vacuum)
    vacuum_failed: int | None      # index in vacuum_points of the first vacuum out of the
                                   # tolerance; None: none (V* = the smallest one, a note)
    layers: int                    # N*
    vacuum: float                  # V*
    layers_max: int                # N_max of the last sweep
    final: Point                   # the 1x1 slab at (N*, V*)
    rattles: tuple = ()            # Rattle, the relaxed supercells of step 3 (no supercell: ())
    rattle_errors: tuple = ()      # ((number, face, why), ...): the rattles that failed
    vacuum_errors: tuple = ()      # ((vacuum, height, why), ...): the relaxes of the descent that
                                   # failed after the loss (not in vacuum_points; only reported)
    bulk_magnetization: float | None = None   # absolute magnetization of the bulk reference
                                   # (Bohr mag. per cell), None if not computed
    bulk_total: float | None = None   # its total magnetization (output.lost_order)
    bulk_sites: tuple | None = None   # the moment of each of its atoms


def thickness(atoms):
    """Height of a slab, Angstrom: from its lowest to its highest atom."""
    z = atoms.positions[:, 2]
    return float(z.max() - z.min())


def place(atoms, height):
    """The slab in a cell of height c = `height`, centred in it, x and y
    unchanged; info["vacuum"] = c - thickness. Used by Replay.start (a relaxed
    slab reused in another cell) and recentre."""
    out = atoms.copy()
    z = out.positions[:, 2]
    out.positions[:, 2] += height / 2 - (z.max() + z.min()) / 2
    cell = out.cell.array.copy()
    cell[2] = (0.0, 0.0, height)
    out.set_cell(cell)
    out.info.update(atoms.info, vacuum=float(height - thickness(atoms)))
    return out


def recentre(atoms, vacuum):
    """The slab with `vacuum` Angstrom between its outermost atoms and their
    images: c = thickness + vacuum, the slab centred in c, x and y unchanged."""
    return place(atoms, thickness(atoms) + vacuum)


def job_name(config, phase):
    """The name of the job arrays of a phase, as squeue shows it. Used by
    Replay._submit and confirm."""
    return f"XS_{config.prefix}_{phase}"


def confirm(config, log, phase, sending, run):
    """Look for the job of a SENDING line without its SUBMIT lines (log.Sending), and if
    SLURM has it (slurm.find) write them. Returns True if they are written. Used by
    Replay.recover and by cli.cmd_stop."""
    job = sending.job or slurm.find(job_name(config, phase), config.run_folder / phase,
                                    sending.time, sending.newest, run)
    if job is None:
        return False
    for name, (task, note) in sending.tasks.items():
        task = 0 if config.engine == "mlip" else task    # engine mlip: one task for all
        log.write(config, phase, name, f"SUBMIT {job}_{task}{note}")
    return True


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
        self.oriented = orient_config(config)
        self.bulk_atoms = oriented_bulk(self.oriented)
        primitive = build_atoms(config.structure)
        self.mlip = config.engine == "mlip"    # engine mlip (module docstring)
        if self.mlip:                          # no k-points: every grid None
            self.grid = self.grid_super = self.bulk_grid = None
            self.bulk_nosym = False
        else:
            probe = build_slab(self.oriented, surface.termination, config.layers.start,
                               config.starting_vacuum)
            self.grid, self.grid_super, self.bulk_grid, self.bulk_nosym = kpoint_grids(
                primitive.cell.array, config.kpoints, probe.cell.array,
                self.bulk_atoms.cell.array, surface.supercell)
        if surface.bulk_reference == "primitive":
            # the user's own calculation (XBulk's cell and grid, already checked
            # by config.load_config): cheap, but its k-point error does not cancel
            # with the slabs' (config.BULK_REFERENCES)
            self.bulk_atoms, self.bulk_grid, self.bulk_nosym = primitive, config.kpoints, False
            # (engine mlip: config.kpoints is None, so the grid stays None)
        self.area = self.oriented.area
        self.calcs = {}            # (layers, height) -> Calc of a 1x1 slab, first request wins
        self.relaxed = {}          # (layers, height) -> relaxed 1x1 Atoms, in walk order
        self.thick = {}            # layers -> thickness of the ideal slab (ideal_thickness)
        self.eps = None            # eV per atom, set by bulk()
        self.failures = {}         # (phase, name) -> why, the failures tolerated by group
        self.failed = {}           # (phase, name) -> Failure, the same (not in a dry replay)
        self.outputs = {}          # (phase, name) -> PwOutput of every good calculation read
        self.bulk_pressure = None  # kbar, set by bulk()
        self.unreconstructed = None    # Result without the supercell, once V* is found

    # ----------------------------------------------------- one group of calculations

    def outdir(self, phase, name):
        """pw.x's outdir of a calculation: <outdir>/<prefix>/<phase>/<name>
        (config.Config.scratch_folder), as XBulk. Used by _submit."""
        return self.config.scratch_folder / phase / name

    def output_path(self, calc):
        """The output file of a calculation: <name>.pwo, or <name>.mlo with engine
        mlip (mlip.OUTPUT). Used by group and _read_only."""
        suffix = mlip.OUTPUT if self.mlip else ".pwo"
        return self.folder / calc.phase / calc.name / f"{calc.name}{suffix}"

    def read(self, path, kind):
        """An output as a parser.PwOutput: parser.read_output for pw.x,
        mlip.read_output for the engine mlip. Used by group and _read_only."""
        return (mlip.read_output if self.mlip else read_output)(path, kind)

    def group(self, calcs, tolerate=False):
        """The outputs (parser.PwOutput) of calcs, in order, once all are good.
        As XBulk's Replay.group (same states, same log events, at most
        MAX_SUBMISSIONS submissions), with each calculation in its own phase
        folder: the missing ones are submitted as one job array per phase.
        A calculation stopped by max_seconds is restarted (module docstring).
        A failed one stops the run (Failed): nothing else is submitted, and the run
        stops when the others of the group have left the queue (user, 2026-12-29: they run
        anyway, and <prefix>_failed.txt has them all). With tolerate=True (the vacuum
        descent and the rattles; user, 2026-12-21) its output is None instead, the
        reason in self.failures (self.failed) and in the log (FAILED, as always), and
        the caller decides when the WHOLE group has ended."""
        if self.dry:
            return self._read_only(calcs, tolerate)
        prefix = self.config.prefix
        outputs, missing, failures, waiting = {}, [], {}, False
        restarts = set()                   # keys of the calculations to restart
        for phase in dict.fromkeys(calc.phase for calc in calcs):
            self.recover(phase, calcs)

        def failed(calc, output, why, advice=""):
            """One calculation cannot give its result: noted, tolerated or not."""
            key = (calc.phase, calc.name)
            s1, s2 = calc.supercell
            area = None if calc.kind == "scf" else self.area * s1 * s2
            failure = Failure(*key, output, why, area, advice)
            if tolerate:
                outputs[key] = None
                self.failures[key], self.failed[key] = why, failure
            else:
                failures[key] = failure

        for calc in calcs:
            key = (calc.phase, calc.name)
            if key in outputs or key in failures:
                continue
            pwo = self.output_path(calc)
            submit = self.log.last_submit(prefix, calc.phase, calc.name)
            state = None if submit is None else slurm.task_state(self.states, submit[1], submit[2])
            last = self.log.last_event(prefix, calc.phase, calc.name)
            if state is not None:
                if state == "RUNNING" and last.startswith("SUBMIT"):
                    self.log.write(self.config, calc.phase, calc.name, "RUNNING")
                waiting = True
                continue
            output = self.read(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                if last != "OK":
                    self.log.write(self.config, calc.phase, calc.name, "OK")
                outputs[key] = output
            elif output is not None and output.time_limit and not output.relax_converged:
                done = self.log.restarts(prefix, calc.phase, calc.name, self.log.last_start(prefix))
                stalled = self.stalled(calc, output)
                if stalled or done >= self.config.max_restarts:
                    why, output = stalled or (
                        f"stopped by max_seconds after {done} restarts (max_restarts)", output)
                    if not (last or "").startswith("FAILED"):
                        self.log.write(self.config, calc.phase, calc.name, f"FAILED {why}")
                    failed(calc, output, why)
                    continue
                restarts.add(key)
                missing.append(calc)
            elif submit is None or submit[0] < self.log.last_start(prefix):
                times = self.log.submissions(prefix, calc.phase, calc.name)
                if times >= MAX_SUBMISSIONS:
                    failed(calc, output, f"submitted {times} times (at most {MAX_SUBMISSIONS})")
                    continue
                if all((c.phase, c.name) != key for c in missing):
                    missing.append(calc)
            else:
                why = "; ".join(output.problems) if output else \
                    f"no output (see {calc.phase}/slurm-{submit[1]}_{submit[2]}.out)"
                advice, where = "", (self.folder / calc.phase, submit[1], submit[2])
                empty = not self.mlip and (output is None or pwo.stat().st_size == 0)
                if empty and (unstarted := slurm.start_failure(*where)):
                    why, advice = unstarted
                elif output is None or not output.finished:
                    # what SLURM said about the task (time limit, memory, crash)
                    said = slurm.task_report(*where)
                    if said:
                        why += f"; slurm: {said}"
                if not (last or "").startswith("FAILED"):
                    self.log.write(self.config, calc.phase, calc.name, f"FAILED {why}")
                failed(calc, output, why, advice)
        self.outputs.update({key: o for key, o in outputs.items() if o is not None})
        if failures:
            if waiting:
                raise Wait
            first, *others = failures.values()
            raise Failed(f"{first.phase}/{first.name}: {first.why}"
                         + (f" (failed too: {', '.join(f.name for f in others)})" if others else ""),
                         failures.values())
        if missing:
            self._submit(missing, restarts)
            waiting = True
        if waiting:
            raise Wait
        return [outputs[(c.phase, c.name)] for c in calcs]

    def recover(self, phase, calcs):
        """Before anything else in a phase: a job array given to sbatch without an answer
        (log.Log.unconfirmed). Submitting it again at once would put two pw.x in the same
        files if SLURM had taken it, so:
          SLURM has it (confirm)       -> its SUBMIT lines are written; Wait, because the
                                          queue of this beat may be older than the job;
          squeue fails, or not found   -> Wait: a slow sbatch may still end;
          not found after LOST_AFTER s -> never submitted: the same calculations again,
                                          with the same restarts (their outputs are already
                                          .part<k>.pwo: group could not tell).
        calcs: those of the group; the ones of other phases, or of an input changed since,
        are left to group. Used by group."""
        sending = self.log.unconfirmed(self.config.prefix).get(phase)
        if sending is None:
            return
        try:
            found = confirm(self.config, self.log, phase, sending, self.run)
        except slurm.SlurmError:
            raise Wait from None
        if found or (datetime.now() - sending.time).total_seconds() < LOST_AFTER:
            raise Wait
        again = {c.name: c for c in calcs if c.phase == phase and c.name in sending.tasks}
        if again:
            self._submit(list(again.values()),
                         {(phase, name) for name in again if sending.tasks[name][1]})
            raise Wait

    def stalled(self, calc, output):
        """(why, output for the statistics) if the jobs of this calculation since the last
        "XSurf run" are getting nowhere (diagnosis.no_progress), else None. Only those jobs:
        after a change of the mixing the count starts again. output: the last one, the
        others are its last parts. Used by group."""
        prefix = self.config.prefix
        jobs = self.log.jobs(prefix, calc.phase, calc.name, self.log.last_start(prefix))
        if jobs == 0:
            return None
        parts = self.part_paths(calc)[-(jobs - 1):] if jobs > 1 else []
        electrons = {**DEFAULTS["electrons"], **self.config.qe.get("electrons", {})}
        return diagnosis.no_progress([self.read(p, calc.kind) for p in parts] + [output],
                                     int(electrons["electron_maxstep"]))

    def _read_only(self, calcs, tolerate=False):
        """group for a dry replay: the outputs if every calculation has a good
        .pwo, otherwise Wait (self.pending says where). Nothing is written.
        tolerate, as group: None for a calculation that has certainly ended badly.
        Without the log and squeue that is an output with a pw.x error or JOB DONE
        (not a stop by max_seconds, which is restarted), or any bad or missing
        one when the results file exists (the run went on without it)."""
        outputs = {}
        over = output_module.results_path(self.config).exists()
        for calc in calcs:
            pwo = self.output_path(calc)
            output = self.read(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                outputs[(calc.phase, calc.name)] = output
            elif tolerate and (over or (output is not None and not output.time_limit
                                        and (output.error or output.finished))):
                outputs[(calc.phase, calc.name)] = None
                self.failures[(calc.phase, calc.name)] = \
                    "; ".join(output.problems) if output else "no output"
        keys = {(c.phase, c.name) for c in calcs}
        if len(outputs) < len(keys):
            self.pending = (calcs[0].phase, len(outputs), len(keys))
            raise Wait
        return [outputs[(c.phase, c.name)] for c in calcs]

    def parts(self, calc):
        """How many stopped parts of a relax are kept (<name>.part<k>.pwo): the
        restarts already made. Used by part_paths and _submit."""
        folder = self.folder / calc.phase / calc.name
        return sum(1 for _ in folder.glob(f"{calc.name}.part*.pwo")) if folder.exists() else 0

    def part_paths(self, calc):
        """The stopped parts of a calculation, in the order they ran (part 10 after part 9).
        Used by stalled and points."""
        folder = self.folder / calc.phase / calc.name
        return [folder / f"{calc.name}.part{k}.pwo" for k in range(1, self.parts(calc) + 1)]

    def _submit(self, missing, restarts=()):
        """Write the inputs of the missing calculations and submit them, one
        job array per phase; SENDING <names> in the log before anything is touched
        (recover), SUBMIT <job>_<task> for each when sbatch has answered.
        restarts: keys (phase, name) of calculations stopped by max_seconds: their
        output becomes <name>.part<k>.pwo and their input gets
        restart_mode = 'restart' (log: "SUBMIT <job>_<task> restart <k>"). The
        others start from scratch: an old output and old parts are removed (a
        new start, e.g. after a FAILED and a new "XSurf run").
        Engine mlip: <name>.json (mlip.write_input: the atoms and their labels)
        instead of the .pwi, an old .mlo removed, no outdir, no restarts; the
        group of a phase is ONE task (slurm.submit, one_task), so every name gets
        "SUBMIT <job>_0"."""
        phases = list(dict.fromkeys(c.phase for c in missing))
        for phase in phases:
            calcs = [c for c in missing if c.phase == phase]
            # restart k = the parts already kept + the output that becomes one now (already
            # done if this is a job sent and lost: recover)
            notes = {c.name: f" restart {self.parts(c) + self.output_path(c).exists()}"
                     if (phase, c.name) in restarts else "" for c in calcs}
            self.log.sending(self.config, phase, notes)
            for calc in calcs:
                folder = self.folder / phase / calc.name
                folder.mkdir(parents=True, exist_ok=True)
                if self.mlip:
                    (folder / f"{calc.name}{mlip.OUTPUT}").unlink(missing_ok=True)
                    mlip.write_input(folder / f"{calc.name}{mlip.INPUT}", self.config, calc.kind,
                                     calc.atoms, species_labels(calc.atoms))
                    continue
                pwo = folder / f"{calc.name}.pwo"
                restart = (phase, calc.name) in restarts
                if restart:
                    if pwo.exists():
                        pwo.rename(folder / f"{calc.name}.part{self.parts(calc) + 1}.pwo")
                else:
                    pwo.unlink(missing_ok=True)                       # an old, failed output
                    for old in folder.glob(f"{calc.name}.part*.pwo"):
                        old.unlink()
                outdir = self.outdir(phase, calc.name)
                outdir.mkdir(parents=True, exist_ok=True)
                (folder / f"{calc.name}.pwi").write_text(
                    pw_input(self.config, calc.atoms, calc.kpoints, calc.kind, calc.name,
                             outdir=outdir, nosym=calc.nosym, restart=restart))
            job = slurm.submit(self.folder / slurm.JOB_SCRIPT, self.folder / phase,
                               job_name(self.config, phase), notes, run=self.run,
                               one_task=self.mlip)
            for task, (name, note) in enumerate(notes.items()):
                task = 0 if self.mlip else task          # engine mlip: one task for all
                self.log.write(self.config, phase, name, f"SUBMIT {job}_{task}{note}")

    # ------------------------------------------------------------- the calculations

    def bulk(self):
        """Step 0: the bulk reference (oriented or primitive cell,
        surface.bulk_reference). Sets self.eps (eV per atom); returns its
        pressure (kbar)."""
        output, = self.group([Calc("0_bulk", self.config.surface.bulk_reference, "scf", self.bulk_atoms, self.bulk_grid,
                                   nosym=self.bulk_nosym)])
        self.eps = output.energy / output.n_atoms
        self.bulk_magnetization = output.abs_magnetization     # for the Result
        self.bulk_total, self.bulk_sites = output.magnetization, output.site_moments
        self.bulk_pressure = output.pressure
        return output.pressure

    def ideal_thickness(self, layers):
        """Thickness (Angstrom) of the ideal slab of `layers` layers (bulk
        positions, slab.build_slab): sets the height of the cell of a layer
        sweep (layer_sweep) and the start of a slab never relaxed (start)."""
        if layers not in self.thick:
            slab = build_slab(self.oriented, self.config.surface.termination, layers,
                              PROBE_VACUUM)
            self.thick[layers] = thickness(slab)
        return self.thick[layers]

    def last_relaxed(self, layers):
        """The relaxed 1x1 slab with `layers` layers computed LAST in the walk
        (an extra sweep starts from the previous sweep's), or None."""
        return next((atoms for (n, _), atoms in reversed(list(self.relaxed.items()))
                     if n == layers), None)

    def start(self, layers, height, base=None):
        """The starting atoms of the relax of a 1x1 slab in a cell of height
        `height` (module docstring), whether they are the ideal slab (bulk
        positions: only then the first scf of the relax is the unrelaxed slab,
        Point.relaxation), and the vacuum (c - its thickness).
        base: a relaxed slab to start from (the vacuum descent); otherwise the last
        relaxed one with the same layers (last_relaxed), else the ideal slab. The
        supercells: reconstruction."""
        if base is None:
            base = self.last_relaxed(layers)
        if base is None:
            atoms = build_slab(self.oriented, self.config.surface.termination, layers,
                               height - self.ideal_thickness(layers))
        else:
            atoms = place(base, height)
        return atoms, base is None, height - thickness(atoms)

    def calc(self, phase, layers, height, base=None):
        """The relax of the 1x1 slab (layers, height of the cell): the one already
        asked for by an earlier phase, or a new one in `phase`."""
        key = (layers, round(float(height), 4))
        if key not in self.calcs:
            atoms, ideal, vacuum = self.start(layers, height, base)
            self.calcs[key] = Calc(phase, slab_name(layers, height), "relax", atoms, self.grid, layers, float(vacuum),
                                   ideal=ideal, height=float(height))
        return self.calcs[key]

    def points(self, calcs, tolerate=False):
        """Relax the slabs of calcs (one group) and return their Point. The
        relaxed 1x1 slabs are kept (self.relaxed) as starts of later relaxes.
        Point.vacuum: the gap of the RELAXED slab (c - its thickness), so that
        the vacua of the descent, all started from one relaxed slab, differ by
        exactly vacuum_step. tolerate: as group, None for a failed relax."""
        out = []
        for calc, output in zip(calcs, self.group(calcs, tolerate)):
            if output is None:
                out.append(None)
                continue
            relaxed = calc.atoms.copy()
            # pw.x writes back the species of the input: the tags
            if [label for label, _ in output.positions] != species_labels(relaxed):
                raise Failed(f"{calc.phase}/{calc.name}: the relaxed atoms do not match the input")
            relaxed.set_scaled_positions(np.array([x for _, x in output.positions]))
            s1, s2 = calc.supercell
            area = self.area * s1 * s2
            layer_atoms = output.n_atoms / calc.layers
            # restarted: the start is in the first part that finished an scf (part 1,
            # unless the first scf took more than one job)
            first = next((e for path in self.part_paths(calc)
                          if (e := read_output(path, "relax").first_energy) is not None),
                         output.first_energy)
            out.append(Point(
                calc.layers, calc.height - thickness(relaxed), calc.supercell, calc.phase,
                calc.name, output.n_atoms, output.energy, calc.atoms, relaxed,
                per_surface_atom(output.energy, output.n_atoms, self.eps, layer_atoms) * 1000,
                surface_energy(output.energy, output.n_atoms, self.eps, area),
                (first - output.energy) / (2 * area) if calc.ideal else None,
                output.abs_magnetization, calc.height, output.magnetization, output.site_moments))
            if calc.supercell == (1, 1):
                self.relaxed.setdefault((calc.layers, round(calc.height, 4)), relaxed)
        return out

    def layer_sweep(self, extra):
        """Layer sweep number extra + 1 (0: the first): N = start + i * step for
        nstep + 1 + EXTRA_STEPS * extra slabs, ALL in the cell of height
        thickness(N_max) + starting_vacuum (the same FFT grid). The fit through
        the thickest convergence.fit_window(n) slabs gives sigma_fit; N* by
        convergence.converged_layers. Returns (points, index of N* or None,
        fit, slabs in the fit window, height). Records: the sweep and its fit."""
        config = self.config
        n = config.layers.nstep + 1 + EXTRA_STEPS * extra
        values = [config.layers.value(i) for i in range(n)]
        height = self.ideal_thickness(values[-1]) + config.starting_vacuum
        phase = f"1_layers_p{extra + 1}"
        points = self.points([self.calc(phase, v, height) for v in values])
        window = fit_window(n)
        tail = points[-window:]
        slab_fit = fit([p.n_atoms for p in tail], [p.energy for p in tail], self.area)
        sigmas = [p.sigma * 1000 for p in points]
        index = converged_layers(sigmas, slab_fit.sigma * 1000, config.sigma_tol)
        self.records.append(Record(phase, "layers_sigma", tuple(points), index,
                                   tolerance=config.sigma_tol, fit=slab_fit,
                                   references=(("σ(N_max)", points[-1].sigma),
                                               ("σ_fit", slab_fit.sigma))))
        self.records.append(Record(phase, "layers_fit", tuple(tail), fit=slab_fit))
        return points, index, slab_fit, window, height

    def vacuum_descent(self, reference, slab_fit):
        """Step 2: the vacuum of N* reduced by vacuum_step at a time, from the
        slab `reference` (N* in the cell of the last layer sweep, vacuum V0,
        reused) down to minimum_vacuum (V0 - k step >= minimum_vacuum), every
        vacuum in ONE group: one job array, one wait in the queue (user,
        2026-12-21). Each relax starts from the relaxed reference placed in
        the smaller cell. Judged from the largest vacuum down
        (convergence.first_failure: sigma(reference) and sigma_fit), when the whole
        group has ended. A failed relax before the convergence is lost stops the
        run, V* would depend on it; after the loss it is only reported.
        If not even one step fits above minimum_vacuum nothing is computed.
        Returns (points, V0 first, without the failed relaxes; index of V*;
        index of the first vacuum out of the tolerance or None; the failed
        relaxes as Result.vacuum_errors)."""
        config = self.config
        tol, step = config.sigma_tol, config.vacuum_step
        base = reference.relaxed
        v0 = reference.height - thickness(base)
        n = max(0, int(np.floor((v0 - config.minimum_vacuum) / step + 1e-9)))
        if n == 0:
            return [reference], 0, None, ()
        calcs = [self.calc("2_vacuum", reference.layers, reference.height - k * step, base=base)
                 for k in range(1, n + 1)]
        found = self.points(calcs, tolerate=True)
        f = first_failure([None if p is None else p.sigma * 1000 for p in found],
                          reference.sigma * 1000, slab_fit.sigma * 1000, tol)
        if f is not None and found[f] is None:
            if self.dry:                       # its state is not certain without the log
                self.pending = ("2_vacuum", sum(p is not None for p in found), n)
                raise Wait
            key = (calcs[f].phase, calcs[f].name)
            raise Failed(f"{key[0]}/{key[1]}: {self.failures[key]} (needed: every larger "
                         "vacuum is within the tolerance)", [self.failed[key]])
        # every None is after f: the indices up to the loss are those of `found` + 1
        points = [reference] + [p for p in found if p is not None]
        errors = tuple((v0 - k * step, calc.height, self.failures[(calc.phase, calc.name)])
                       for k, (calc, p) in enumerate(zip(calcs, found), start=1) if p is None)
        failed = None if f is None else f + 1
        chosen = len(points) - 1 if failed is None else failed - 1
        self.records.append(Record("2_vacuum", "vacuum_sigma", tuple(points), chosen,
                                   tolerance=tol,
                                   references=((f"σ({reference.layers}, V0)", reference.sigma),
                                               ("σ_fit", slab_fit.sigma))))
        return points, chosen, failed, errors

    def reconstruction(self, final):
        """Step 3 (user, 2026-12-21): the final slab `final` (N*, V*) repeated
        surface.supercell and rattled surface.rattles times, seeds
        slab.RATTLE_SEED, + 1, ..., for each entry of slab.rattle_modes (both faces
        together, or one at a time with the same seeds), all relaxed in one group.
        Same layers and cell height as `final`, k-points folded exactly
        (slab.kpoint_grids): the difference is the reconstruction. A failed rattle is
        noted; all failed: the run stops.
        Returns (Rattles, in the order of the seeds; ((number, face, why), ...))."""
        surface = self.config.surface
        s1, s2 = supercell = tuple(surface.supercell)
        start = repeat(place(final.relaxed, final.height), supercell)
        asked = [(k, face) for face in rattle_modes(start) for k in range(1, surface.rattles + 1)]
        calcs = []
        for k, face in asked:
            atoms = rattle(start, surface.rattle, surface.rattle_layers,
                           seed=RATTLE_SEED + k - 1, face=face)
            name = slab_name(final.layers, final.height, supercell, rattled=(k, face))
            calcs.append(Calc("3_super", name, "relax", atoms, self.grid_super, final.layers,
                              final.vacuum, supercell, height=final.height))
        points = self.points(calcs, tolerate=True)
        errors = tuple((k, face, self.failures[(calc.phase, calc.name)])
                       for (k, face), calc, p in zip(asked, calcs, points) if p is None)
        if len(errors) == len(calcs):
            if self.dry:                       # not certain without the log
                self.pending = ("3_super", 0, len(calcs))
                raise Wait
            raise Failed(f"3_super: every rattle failed; {calcs[0].name}: {errors[0][2]}",
                         [self.failed[(c.phase, c.name)] for c in calcs])
        done = [(k, face, p) for (k, face), p in zip(asked, points) if p is not None]
        deltas = [1000 * reconstruction_energy(p.energy, s1 * s2, final.energy, self.area,
                                               2 if face == "both" else 1) for _, face, p in done]
        groups = [output.space_group(p.relaxed) for _, _, p in done]
        minima = group_minima([(face, d, g) for (_, face, _), d, g in zip(done, deltas, groups)])
        out = []
        for (k, face, p), delta, group, minimum in zip(done, deltas, groups, minima):
            other = 0.0
            if face != "both":                 # did the face left alone move sideways too?
                moved = relaxation(start, p.relaxed)
                planes = moved.bottom if face == "top" else moved.planes
                other = max(plane.lateral for plane in planes[:max(1, len(planes) - 1)])
            out.append(Rattle(k, face, p, delta, group, minimum, other))
        return tuple(out), errors

    # ------------------------------------------------------------------- the walk

    def walk(self):
        """The whole sequence (module docstring); returns a Result."""
        config = self.config
        pressure = self.bulk()

        # 1. layer sweeps, each in its own cell, until one finds N*
        for extra in range(config.max_extra + 1):
            layer_points, i, slab_fit, window, height = self.layer_sweep(extra)
            action, detail = next_sweep(i, extra, config.max_extra)
            if action == "done":
                break
            if action == "failed":
                raise Failed(f"1_layers_p{extra + 1}: {detail}")
        n_star = layer_points[i].layers

        # 2. the vacuum descent at N*
        vacuum_points, j, failed, errors = self.vacuum_descent(layer_points[i], slab_fit)
        final = vacuum_points[j]
        v_star = final.vacuum

        # kept without the supercell: if every rattle fails, <prefix>_failed.txt still has
        # the results of the 1x1
        self.unreconstructed = Result(
            eps_bulk=self.eps, bulk_pressure=pressure, bulk_grid=self.bulk_grid,
            bulk_nosym=self.bulk_nosym, grid=self.grid, grid_super=self.grid_super,
            area=self.area, layer_points=tuple(layer_points), layer_height=height,
            sweeps=extra + 1, fit=slab_fit, fit_points=window,
            vacuum_points=tuple(vacuum_points), vacuum_failed=failed, vacuum_errors=errors, layers=n_star,
            vacuum=v_star, layers_max=layer_points[-1].layers, final=final,
            bulk_magnetization=self.bulk_magnetization, bulk_total=self.bulk_total,
            bulk_sites=self.bulk_sites)

        # 3. the supercell: is there a reconstruction?
        if tuple(config.surface.supercell) == (1, 1):
            return self.unreconstructed
        rattles, rattle_errors = self.reconstruction(final)
        return replace(self.unreconstructed, rattles=rattles, rattle_errors=rattle_errors)


def advance(config, log, states, run=subprocess.run):
    """One beat for one run: replay its sequence and act. Returns
    ("running", None), ("failed", why) or ("done", Result); on failed / done
    the run event (FAILED <why> / DONE <results file>) is written in the log,
    after <prefix>_failed.txt (output.write_failed) / the results file (output.write). Used by daemon.beat."""
    replay = Replay(config, log, states, run)
    try:
        result = replay.walk()
    except Wait:
        return "running", None
    except Failed as failure:
        try:
            where = f"see {output.write_failed(config, replay, failure).name}"
        except Exception as error:                   # the report never blocks FAILED
            where = f"report not made ({type(error).__name__}: {error})"
        log.run_event(config, f"FAILED {failure} ({where})")
        return "failed", str(failure)
    try:
        made = plots.write(config, replay.records, replay.oriented)
    except Exception as error:                       # a plot never blocks DONE
        made = f"not made ({type(error).__name__}: {error})"
    path = output.write(config, result, made)        # before DONE: a failure here is retried
    log.run_event(config, f"DONE {path}")
    return "done", result
