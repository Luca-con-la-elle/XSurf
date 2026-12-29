"""The results file of a run: <run folder>/<prefix>_results.txt.

Written once, when the walk of workflow.py reaches its end (workflow.advance,
before "DONE" in the log), as in XBulk. Plain text, for a person to read:
  1. the run: the version of XSurf that wrote the file (code_version), surface, bulk, pseudopotentials, spin, and the magnetization of
     the oriented bulk and of the final slab(s), with a note on the rule of
     PLAN.md (magnetization_lines, as XBulk's);
  2. the slab: surface cell, stacking, termination, layers, symmetry of the faces;
  3. the result: N*, V*, the surface energy (meV/A^2, J/m^2, meV per surface
     atom) and the fit through the thickest slabs of the last layer sweep (the
     fit window, convergence.fit_window), compared with it (docs/surface_energy.md,
     sections 1-4, 6);
  4. the last layer sweep (one cell for every slab): per slab its vacuum, the
     direct sigma and its distance from the two references of the rule
     (sigma(N_max), sigma_fit), Boettger's sigma, the relaxation energy (relaxes
     from the ideal slab only, user 2026-12-15), and the first two interlayer
     relaxations Dd12, Dd23 (surface.relaxation);
  5. the vacuum descent at N*: per vacuum sigma and its distance from
     sigma(N*, V0) and sigma_fit, where the convergence was lost, or a NOTE
     when no vacuum lost it (user, 2026-12-18);
  6. the final slab, ready for pw.x (CELL_PARAMETERS, ATOMIC_POSITIONS in
     Angstrom), and its relaxation plane by plane (docs/surface_energy.md, section 8);
  7. the supercell, if any (step 3, supercell_lines): how its faces were rattled,
     a row per rattle, the structure of every distinct minimum lower than the 1x1
     (reconstructions), or of the lowest supercell if there is none;
  8. the plots (plots.write: their folder and number, or why not made) and the
     cost (cost_lines: elapsed, running and compute time per phase, as XBulk);
  9. the parameters: k-point grids, ecutwfc, dual with the UPF note,
     tolerance, thresholds, the energy and pressure of the bulk reference
     (oriented or primitive cell, surface.bulk_reference; bulk_label).

Engine mlip (2026-12-27, as XBulk): the same sections, without what belongs to
pw.x: section 1 names the model (mlip_lines, from the outputs: model_record)
instead of the pseudopotentials and has no magnetism; section 9 gives the
criteria of the optimizer instead of cutoff, k-points and pw.x thresholds; the
cost is that of the mlip runs (cost_lines).

A run that stops writes <prefix>_failed.txt instead (failed_text).

The UPF files are read here and only here, for the notes on dual and on spin and
relativity (relativity_lines), as XBulk.
"""

import json
import re
import subprocess
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import spglib

from . import log as run_log
from . import diagnosis, mlip
from .config import by_tag, element_of, start_moments
from .kpoints import spacings
from .parser import run_interval
from .slab import build_slab, face_exchange, orient_config, repeat, surface_groups
from .structure import labels
from .surface import EV_PER_A2_IN_J_PER_M2, SAME_MINIMUM, boettger, relaxation

# Steps added on top of N_max by an extra layer sweep (workflow.EXTRA_STEPS; not
# imported: workflow imports this module).
EXTRA_LAYER_STEPS = 3

# Usual ecutrho / ecutwfc per kind of pseudopotential (UPF pseudo_type), as XBulk.
USUAL_DUAL = {"NC": "4", "SL": "4", "US": "8-12", "PAW": "8-12"}


def upf_note(path):
    """What a UPF file says about its cutoffs, in one line (copied from XBulk's
    output.upf_note): its kind with the usual dual, and the suggested cutoffs if
    the file gives them. Used by text."""
    try:
        content = path.read_text(errors="replace")
    except OSError as error:
        return f"{path.name}: not readable ({error.strerror})"
    kind = re.search(r'pseudo_type\s*=\s*"\s*(\w+)', content)
    if kind is None:                                   # UPF v1: "  US  ..." in PP_HEADER
        kind = re.search(r"<PP_HEADER>\s*\n.*\n\s*(NC|US|PAW|SL)\b", content)
    kind = kind[1].upper() if kind else "?"
    note = f"{path.name}: {kind}"
    if kind in USUAL_DUAL:
        note += f" (usual dual {USUAL_DUAL[kind]})"
    wfc = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([\d.]+)", content)
    rho = re.search(r"Suggested minimum cutoff for charge density:\s*([\d.]+)", content)
    if wfc is None:
        header_wfc = re.search(r'wfc_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', content)
        header_rho = re.search(r'rho_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', content)
        if header_wfc and float(header_wfc[1].replace("D", "e")) > 0:
            wfc, rho = header_wfc, header_rho
    if wfc is None:
        return note + "; no suggested cutoffs in the file"
    ecut = float(wfc[1].replace("D", "e"))
    note += f"; suggested ecutwfc {ecut:g} Ry"
    if rho is not None:
        ecutrho = float(rho[1].replace("D", "e"))
        note += f", ecutrho {ecutrho:g} Ry (dual {ecutrho / ecut:.1f})"
    return note


# What a UPF file says of its relativity -> how the results file calls it
RELATIVITY = {"no": "non-relativistic (nr)", "scalar": "scalar relativistic (sr)",
              "full": "fully relativistic (fr)"}


def upf_relativity(path):
    """"no", "scalar" or "full" (spin-orbit) from a UPF file, or None if it cannot be
    read or does not say: has_so and relativistic of PP_HEADER (UPF v2), else
    PP_ADDINFO (UPF v1, only with spin-orbit) or the words of PP_INFO. Used by
    relativity_lines."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    if re.search(r'has_so\s*=\s*"\s*\.?T', text, re.I) or "<PP_ADDINFO>" in text:
        return "full"
    kind = re.search(r'relativistic\s*=\s*"\s*(\w+)', text) or \
        re.search(r"generated with an? (\w+)[- ]relativistic", text, re.I)
    kind = kind[1].lower() if kind else None
    return {"non": "no", "nonrelativistic": "no", "fully": "full"}.get(kind, kind) \
        if kind in ("no", "non", "nonrelativistic", "scalar", "full", "fully") else None


def relativity_lines(config):
    """Do the spin of the run and its pseudopotentials go together? Always written
    (user, 2026-12-29), and only a note: nr or sr <-> spin none or collinear, fr <->
    spin noncollinear (XBulk's noncollinear always asks for spin-orbit, lspinorb).
    Why: with fr pseudopotentials and spin none every scf of XBulk's lim_Au_minimal
    crashed in c_bands. Used by settings_lines."""
    out = ["spin and pseudopotentials (the rule: nr or sr with spin none / collinear, fr with "
           "spin noncollinear):"]
    for element in config.elements:
        name = config.pseudos[element]
        kind = upf_relativity(config.pseudo_dir / name)
        if kind is None:
            verdict = "relativity not found in the file: check it"
        elif (kind == "full") == (config.spin == "noncollinear"):
            verdict = f"{RELATIVITY[kind]}, spin {config.spin}: compatible"
        else:
            verdict = f"NOTE: {RELATIVITY[kind]} with spin {config.spin}: NOT compatible"
        out.append(f"  {element} {name}: {verdict}")
    return out


def _check(value, tolerance):
    """"within" or "ABOVE" a tolerance (as XBulk)."""
    return "within" if abs(value) <= tolerance else "ABOVE"


def _sigma(value):
    """sigma in eV/A^2 -> "xx.xxx meV/A^2 = x.xxxx J/m^2"."""
    return f"{value * 1000:.3f} meV/A^2 = {value * EV_PER_A2_IN_J_PER_M2:.4f} J/m^2"


def ideal_slab(config, oriented, point):
    """The slab of a Point at bulk positions (same atoms, order and tags as
    its relax: slab.build_slab, repeated for a supercell): the reference of
    surface.relaxation. Used by text."""
    slab = build_slab(oriented, config.surface.termination, point.layers, point.vacuum)
    return slab if point.supercell == (1, 1) else repeat(slab, point.supercell)


# Tolerance (Angstrom) of the space groups of the supercell (space_group): the
# relaxed positions carry the noise of the relax.
SYMPREC = 0.01


def space_group(atoms):
    """The space group of a slab, e.g. "Pmmm (47)" (spglib, SYMPREC), or "?"
    if spglib cannot tell. Used by supercell_lines and
    workflow.Replay.reconstruction (equal minima have the same one)."""
    try:
        name = spglib.get_spacegroup((atoms.cell.array, atoms.get_scaled_positions(),
                                      atoms.numbers), symprec=SYMPREC)
    except Exception:                       # noqa: BLE001 - only a label
        return "?"
    return name or "?"


def _structure(add, atoms):
    """The cards of pw.x for a slab: CELL_PARAMETERS and ATOMIC_POSITIONS, Angstrom."""
    add("CELL_PARAMETERS angstrom")
    for row in atoms.cell.array:
        add("  " + "  ".join(f"{x:14.8f}" for x in row))
    add("ATOMIC_POSITIONS angstrom")
    for symbol, r in zip(labels(atoms), atoms.positions):
        add(f"  {symbol:3s}" + "".join(f"{x:14.8f}" for x in r))


def _relaxation(add, result):
    """The table of surface.relaxation (top face) and the asymmetry."""
    add(f"{'plane':>5s} {'z_ideal':>9s} {'z_relaxed':>9s} {'dz_out':>8s} {'d_next':>8s}"
        f" {'Dd (%)':>8s} {'rumpling':>8s} {'lateral':>8s}   (Angstrom from the slab centre;"
        " plane 1 = outermost)")
    for p in result.planes:
        spacing = f"{p.spacing:8.4f}" if p.spacing is not None else f"{'-':>8s}"
        change = f"{p.spacing_change:+8.2f}" if p.spacing_change is not None else f"{'-':>8s}"
        add(f"{p.number:5d} {p.z_ideal:9.4f} {p.z_relaxed:9.4f} {p.outward:+8.4f} {spacing}"
            f" {change} {p.rumpling:8.4f} {p.lateral:8.4f}")
    add(f"top/bottom asymmetry of the spacings: {result.asymmetry:.3f} %"
        "   (~0 for a symmetric slab relaxed well)")


# Bohr magnetons per cell: an absolute magnetization below this, after a start
# with some starting_magnetization, means that the moment vanished (as XBulk's
# output.VANISHED_MOMENT; user, 2026-12-15). Used by magnetization_lines.
VANISHED_MOMENT = 0.05


def bulk_label(config):
    """The name of the bulk reference in the results (surface.bulk_reference,
    config.BULK_REFERENCES). Used by text."""
    if config.surface.bulk_reference == "primitive":
        return "primitive bulk"
    return "oriented bulk"


def magnetization_lines(spin, starting_magnetization, moments):
    """The lines on the magnetization for the results file, with the rule of
    PLAN.md (user, 2026-12-15; XBulk's output.magnetization_lines for many
    systems): in doubt, start magnetic. Every starting_magnetization 0 is a
    constraint (a magnetic state cannot appear), not a starting point. A
    magnetic start can lose its moment: if it vanished in every system, the
    same result comes faster without it; if it vanished in the bulk but not
    in the slab, the surface is magnetic and the magnetic start is needed.
    moments: [(what, absolute magnetization in Bohr mag. per cell or None)],
    the oriented bulk first, then the slabs. [] for spin none. Used by text."""
    if spin == "none":
        return []
    if not any(value for value in starting_magnetization.values()):
        return ["magnetization: not computed (every starting_magnetization 0: non-magnetic "
                "by construction, a magnetic state cannot appear)"]
    lines = ["magnetization (absolute, Bohr mag per cell): " + ";  ".join(
        f"{what} {'?' if m is None else f'{m:.2f}'}" for what, m in moments)]
    found = [m for _, m in moments if m is not None]
    if found and all(m < VANISHED_MOMENT for m in found):
        faster = ("starting_magnetization 0 (no magnetization density, time reversal: "
                  "~10x faster, and no scf noise of m(r) in the vacuum)"
                  if spin == "noncollinear" else "spin: none (about 2x faster)")
        lines.append(f"NOTE: the magnetization vanished everywhere (absolute < "
                     f"{VANISHED_MOMENT:g}): bulk and surface are non-magnetic with these "
                     "settings. Starting magnetic was right (in doubt, start magnetic); for "
                     f"this system {faster} gives the same result.")
    bulk = moments[0][1]
    slabs = [m for _, m in moments[1:] if m is not None]
    if bulk is not None and bulk < VANISHED_MOMENT and any(m >= VANISHED_MOMENT for m in slabs):
        lines.append("NOTE: the surface is magnetic while the bulk is not: keep the magnetic "
                     "start for this surface.")
    return lines


# (Only when the output has no moments per atom.) An antiferromagnet whose total magnetization, as a fraction of the absolute one,
# ends more than this above the fraction it started with has lost its order
# (lost_order; as in XBulk, user 2026-12-21).
LOST_ORDER = 0.5


def compensated(config):
    """True if the bulk starts as an antiferromagnet: some moment, and zero sum
    over the atoms of EACH element (config.start_moments; per element because
    starting_magnetization is a fraction of the valence electrons, as in XBulk). Used by lost_order."""
    moments = start_moments(config)
    if not moments:
        return False
    sums = {}
    for tag, _ in config.structure.positions:
        element = element_of(tag)
        sums[element] = sums.get(element, 0.0) + np.atleast_1d(moments[tag])
    return all(np.linalg.norm(total) < 1e-6 for total in sums.values())


def changed_order(species, sites, moments):
    """How the moments of the atoms (sites: parser.PwOutput.site_moments) differ from
    the order of the start (moments: config.start_moments, by tag). Returns
    (turned, vanished), numbers of atoms from 1, only atoms that started magnetic:
    - vanished: |m| < VANISHED_MOMENT;
    - turned: atoms whose moment is parallel to one it should be opposite to, or
      the contrary. Only RELATIVE orientations count (the sign of m_i . m_j against
      s_i . s_j): with every spin reversed, or all turned together as spin-orbit can
      do, the order is the same. Reference: the atom that agrees with most others.
    Used by lost_order."""
    start = np.array([np.atleast_1d(moments[s]) for s in species], float)
    found = np.array([np.atleast_1d(m) for m in sites], float)
    magnetic = np.linalg.norm(start, axis=1) > 0
    alive = magnetic & (np.linalg.norm(found, axis=1) >= VANISHED_MOMENT)
    vanished = [int(i) + 1 for i in np.flatnonzero(magnetic & ~alive)]
    index = np.flatnonzero(alive)
    if len(index) < 2:
        return [], vanished
    wanted, real = start[index] @ start[index].T, found[index] @ found[index].T
    agree = wanted * real >= 0                      # perpendicular at the start: anything goes
    reference = int(np.argmax(agree.sum(axis=1)))
    return [int(i) + 1 for i, ok in zip(index, agree[reference]) if not ok], vanished


def lost_order(config, systems):
    """The NOTEs on the magnetic order of an input with tags (or of an
    antiferromagnet), a list of lines, [] if every calculation kept it. systems:
    [(name, species of its atoms, absolute, total magnetization, moments per
    atom or None)]. Every slab matters: sigma(N) compares slabs in the same state.
    - With the moments per atom (always, from a complete pw.x output): changed_order.
    - Without: the total magnetization of an antiferromagnet. A slab with
      uncompensated faces keeps a net moment (Cr(001), N = 3: up, down, up: 1/3 of
      the absolute one), so total / absolute is compared with the same fraction
      of the starting moments. A small total would not prove the order.
    Used by text."""
    moments = start_moments(config)
    if not moments or not (compensated(config) or config.species != config.elements):
        return []
    if not any((absolute or 0.0) >= VANISHED_MOMENT for _, _, absolute, _, _ in systems):
        return []                                   # vanished everywhere: magnetization_lines
    lost, dead = [], []
    for name, species, absolute, total, sites in systems:
        if absolute is not None and absolute < VANISHED_MOMENT:
            dead.append(f"{name} (no moment at all)")
        elif sites is not None:
            turned, vanished = changed_order(species, sites, moments)
            if turned:
                lost.append(f"{name} (atoms {', '.join(map(str, turned))} against the others)")
            if vanished:
                dead.append(f"{name} (atoms {', '.join(map(str, vanished))})")
        elif absolute is not None and total is not None and compensated(config):
            start = np.array([np.atleast_1d(moments[s]) for s in species])
            size = np.linalg.norm(start, axis=1).sum()
            expected = np.linalg.norm(start.sum(axis=0)) / size if size else 0.0
            if total / absolute - expected > LOST_ORDER:
                lost.append(f"{name} (total {total:.2f} of {absolute:.2f})")
    lines = []
    if lost:
        lines.append("NOTE: the magnetic order of the start was LOST in: " + "; ".join(lost)
                     + ". Their energies are those of another magnetic state, and a sigma that "
                     "mixes the two has no meaning.")
    if dead:
        lines.append(f"NOTE: moments vanished (< {VANISHED_MOMENT:g} Bohr mag) in: "
                     + "; ".join(dead) + ".")
    return lines


def site_lines(config, atoms, sites, bulk_sites):
    """The table of the moments per atom of the final slab, from the top plane
    down (tag of the plane, species, moment; x y z and length in noncollinear),
    with the bulk's for comparison. [] if there is nothing magnetic. Used by text."""
    def norm(m):
        return float(np.linalg.norm(np.atleast_1d(m)))

    def show(m):
        if np.ndim(m) == 0:
            return f"{m:+9.4f}"
        return " ".join(f"{x:+9.4f}" for x in m) + f"   |m| {norm(m):.4f}"
    if sites is None or max(map(norm, sites)) < VANISHED_MOMENT:
        return []
    lines = ["magnetic moments per atom (Bohr mag, integrated by pw.x on a sphere: their "
             "sum is not exactly the total), from the top plane:"]
    names, planes = labels(atoms), atoms.get_tags()
    for i in sorted(range(len(atoms)), key=lambda i: (-planes[i], i)):
        lines.append(f"  plane {planes.max() - planes[i] + 1:3d}  atom {i + 1:3d}  {names[i]:3s} "
                     f"{show(sites[i])}")
    if bulk_sites is not None:
        species = [tag for tag, _ in config.structure.positions]
        lines.append(f"  {bulk_label(config)}: " + ";  ".join(
            f"{s} {show(m).strip()}" for s, m in zip(species, bulk_sites)))
    return lines


def species_line(config):
    """"species (tags): Cr1 (Cr, start 0.5), ..." (as XBulk's results); used by text
    when the input has tags."""
    out = []
    for tag in config.species:
        start = by_tag(config.starting_magnetization, tag)
        angles = by_tag(config.magnetization_angles, tag)
        out.append(f"{tag} ({element_of(tag)}"
                   + (f", start {start:g}" if start is not None else "")
                   + (f", angles {angles[0]:g} {angles[1]:g}"
                      if angles is not None and config.spin == "noncollinear" else "") + ")")
    return "species (tags): " + ", ".join(out)


def code_version():
    """The version of XSurf that runs, for the results file (text): the package
    version (pyproject.toml) and, when the package is a git clone, the branch,
    the commit and its date, and "uncommitted changes" if tracked files differ
    from it. E.g. "XSurf 0.1.0, git master 1a2b3c4 (2026-12-16)". As XBulk's
    output.code_version (user, 2026-12-16: results of different versions, or of
    clones on different clusters, must not be confused). It is the version that
    WROTE the file; the calculations of a long run may come from an earlier one.
    Never raises: without git, or outside a clone, only the package version.
    """
    try:
        text = f"XSurf {version('xsurf')}"
    except PackageNotFoundError:            # run from the sources, not installed
        text = "XSurf (version unknown)"
    folder = Path(__file__).resolve().parent

    def git(*args):
        result = subprocess.run(["git", "-C", str(folder), *args], capture_output=True,
                                text=True, timeout=10)
        if result.returncode != 0:
            raise OSError(result.stderr)
        return result.stdout.strip()

    try:
        commit = git("log", "-1", "--format=%h (%cd)", "--date=short")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return text
    return f"{text}, git {branch} {commit}" + (", uncommitted changes" if dirty else "")


def _union(intervals):
    """Seconds covered by at least one of the intervals [(start, end)]: the
    time with at least one pw.x run active (parallel runs counted once)."""
    total, current = 0.0, None
    for start, end in sorted(intervals):
        if current is None or start > current[1]:
            if current is not None:
                total += (current[1] - current[0]).total_seconds()
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    if current is not None:
        total += (current[1] - current[0]).total_seconds()
    return total


def cost_lines(config, log_path=None):
    """The cost of the run, per phase and in all (user, 2026-12-17: the
    calculations of a phase run in parallel, so its time is not the sum):
      elapsed  first SUBMIT of the phase (log.times) -> end of its last pw.x
               run: the time to solution, queue included;
      running  the union of the [start, end] of its pw.x runs (parser.run_interval;
               every .pwo and .part<k>.pwo is one run): time with one running;
      compute  the sum of the pw.x runs: what the allocation pays (x the GPUs or
               cores the job script asks for).
    The run's line: elapsed from the first RUN START.
    Engine mlip: the same from the .mlo outputs (mlip.run_interval: the times
    written by mlip.compute); the calculations of a group run one after the
    other in one task, so there running = compute. Used by text."""
    folder = Path(config.run_folder)
    started, submits = run_log.times(config.prefix, log_path)
    phases = {}                            # phase -> [(start, end)], calculations, parts
    approximate = False
    engine = "mlip" if config.engine == "mlip" else "pw.x"
    pattern, interval = (f"*/*/*{mlip.OUTPUT}", mlip.run_interval) if engine == "mlip" \
        else ("*/*/*.pwo", run_interval)
    for pwo in folder.glob(pattern):
        phase = pwo.parent.parent.name
        begin, end, approx = interval(pwo)
        if begin is None:
            continue
        approximate |= approx
        runs, calcs, parts = phases.setdefault(phase, ([], set(), [0]))
        runs.append((begin, end))
        calcs.add(pwo.parent.name)
        parts[0] += ".part" in pwo.name
    if not phases:
        return []
    order = sorted(phases, key=lambda ph: min(s for s, _ in phases[ph][0]))
    clock = lambda seconds: f"{duration(seconds):>10s}"      # noqa: E731
    out = ["", f"== Cost (time of the {engine} runs, h:mm:ss) ==",
           f"{'phase':14s} {'calcs':>5s} {'restarts':>8s} {'elapsed':>10s} {'running':>10s} "
           f"{'compute':>10s}"]
    every = []
    for phase in order:
        runs, calcs, parts = phases[phase]
        every += runs
        last = max(e for _, e in runs)
        first = submits.get(phase, min(s for s, _ in runs))
        out.append(f"{phase:14s} {len(calcs):5d} {parts[0]:8d} "
                   f"{clock((last - first).total_seconds())} {clock(_union(runs))} "
                   f"{clock(sum((e - s).total_seconds() for s, e in runs))}")
    last = max(e for _, e in every)
    first = started or min(s for s, _ in every)
    out.append(f"{'run':14s} {sum(len(phases[p][1]) for p in order):5d} "
               f"{sum(phases[p][2][0] for p in order):8d} "
               f"{clock((last - first).total_seconds())} {clock(_union(every))} "
               f"{clock(sum((e - s).total_seconds() for s, e in every))}")
    out.append("elapsed: first submission -> last end (queue included; the run: from RUN "
               f"START, pauses after a FAILED too); running: at least one {engine} run active; "
               "compute: sum of the runs (x the resources of your job script)")
    if approximate:
        out.append("~ some run has no end stamp (killed or still running): it ends at the "
                   "time its output was last written")
    return out


def duration(seconds):
    """Seconds as hours:minutes:seconds, e.g. 3725.4 -> "1:02:05" (user,
    2026-12-22, as XBulk: minutes and seconds too, not only hours with 2
    decimals). Hours are not limited to 24 ("26:00:00"). Rounded to the second.
    Used by cost_lines."""
    total = int(round(seconds))
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def model_record(config):
    """What identifies the model of an engine-mlip run, as mlip.compute wrote it in
    the outputs (mlip.model_info): its settings, the sha256 of the model file, the
    library versions; and the devices the jobs ran on (all of them: "auto" may
    have given cuda to a job and cpu to another). From the outputs in their
    order of phase and name; None if none can be read. As XBulk. Used by mlip_lines."""
    record, devices = None, []
    for path in sorted(Path(config.run_folder).glob(f"*/*/*{mlip.OUTPUT}")):
        try:
            model = json.loads(path.read_text()).get("model") or {}
        except (OSError, ValueError):
            continue
        record = record or model
        if model.get("device") and model["device"] not in devices:
            devices.append(model["device"])
    return None if record is None else {**record, "devices": devices}


def mlip_lines(config):
    """Section 1 of the results file with the engine mlip: the model (path, sha256,
    devices, versions: model_record), its settings, and how it is used: as it is
    (its training limits are not corrected), without magnetism, the bulk of
    "structure" to be the equilibrium of the SAME model (XBulk with the engine
    mlip). Used by text."""
    m = config.mlip
    out = [f"model: {m.model}"]
    record = model_record(config)
    if record is not None:
        if record.get("sha256"):
            out.append(f"  sha256 {record['sha256']}")
        versions = ", ".join(f"{k} {v}" for k, v in (record.get("versions") or {}).items() if v)
        out.append(f"  devices: {', '.join(record['devices']) or '?'};  {versions}")
    out.append(f"  backend {m.backend}, dtype {m.dtype}, device {m.device}, "
               f"D3 dispersion {'on' if m.dispersion else 'off'}, optimizer {m.optimizer}"
               + (f", launcher '{config.launcher}'" if config.launcher else ""))
    out.append("  the model is used as it is (its training limits are not corrected); no "
               "magnetism; the lattice of structure must be the equilibrium of this same "
               "model (XBulk, engine mlip): see the pressure of the bulk reference below")
    return out


def plots_line(made):
    """One line on the plots: their folder and how many, or why not made."""
    if isinstance(made, str):
        return f"plots: {made}"
    if not made:
        return "plots: none (no complete sweep or fit)"
    return f"plots: {Path(made[0]).parent}  ({len(made)} files)"


def text(config, result, plots=None):
    """The text of the results file (see the module docstring). Used by write."""
    oriented = orient_config(config)
    out = [f"XSurf results: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})",
           f"written by: {code_version()}", f"input: {config.source}"]
    out += settings_lines(config, oriented) + result_lines(config, oriented, result)
    # the plots and the cost (both after everything else: they describe the run)
    out += ["", plots_line(plots) if plots is not None else "plots: XSurf plot <file>.yaml"]
    return "\n".join(out + cost_lines(config)) + "\n"


def settings_lines(config, oriented):
    """Section 1, what the input says: surface, bulk, model or pseudopotentials (with
    relativity_lines), species. Used by text and failed_text."""
    surface = config.surface
    out = []
    add = out.append
    structure = config.structure
    bulk = (f"bravais {structure.bravais}: " + ", ".join(f"{k} = {v:g}" for k, v in
                                                         structure.parameters.items())
            if structure.bravais else "cell_vectors")
    engine = config.engine == "mlip"
    if engine:
        add(f"surface {tuple(surface.miller)} of the bulk {bulk};  engine: mlip")
        out.extend(mlip_lines(config))
    else:
        add(f"surface {tuple(surface.miller)} of the bulk {bulk};  spin: {config.spin}")
        add("pseudopotentials: " + ", ".join(f"{e} {config.pseudos[e]}" for e in config.elements)
            + f"  (folder {config.pseudo_dir})")
        out.extend(relativity_lines(config))
    if config.species != config.elements:
        add(species_line(config))
    if surface.miller_cell is not None:
        add("the Miller indices refer to surface.miller_cell; on the primitive vectors of "
            f"structure: {tuple(oriented.p)}")
    return out


def result_lines(config, oriented, result):
    """Every section on the results, from the magnetization to the parameters. Used by
    text, and by failed_text when only the supercell failed (result without rattles)."""
    out = magnetic_lines(config, result)
    out += slab_lines(config, oriented, result)
    out += sigma_lines(config, oriented, result)
    out += vacuum_lines(config, result)
    out += final_lines(config, oriented, result)
    if result.rattles:
        out += supercell_lines(config, oriented, result)
    return out + parameter_lines(config, result)


def magnetic_lines(config, result):
    """Section 1, the magnetization of the bulk and of the slabs, and the NOTEs on their
    magnetic order. Used by result_lines."""
    surface, final = config.surface, result.final
    out = []
    add = out.append
    moments = [(bulk_label(config), result.bulk_magnetization),
               (f"slab {final.layers} layers {final.vacuum:.2f} A", final.magnetization)]
    if result.rattles:
        s1, s2 = surface.supercell
        lowest = min(result.rattles, key=lambda r: r.delta)
        moments.append((f"slab {s1}x{s2} (the lowest)", lowest.point.magnetization))
    for line in magnetization_lines(config.spin, config.starting_magnetization, moments):
        add(line)
    # every relaxed slab, each once (V0 of the descent is a slab of the layer sweep)
    slabs = {p.name: p for p in (*result.layer_points, *result.vacuum_points,
                                 *(r.point for r in result.rattles))}
    systems = [(bulk_label(config), [tag for tag, _ in config.structure.positions],
                result.bulk_magnetization, result.bulk_total, result.bulk_sites)]
    systems += [(name, labels(p.relaxed), p.magnetization, p.total, p.sites) for name, p in slabs.items()]
    return out + lost_order(config, systems)


def slab_lines(config, oriented, result):
    """Section 2: the slab. Used by result_lines."""
    surface, final, area = config.surface, result.final, result.area
    layer_atoms = final.n_atoms / final.layers
    out = []
    add = out.append
    ideal = ideal_slab(config, oriented, final)
    add("\n== The slab ==")
    add(f"1x1 surface cell: |u| = {np.linalg.norm(oriented.vectors[0]):.4f} A, "
        f"|v| = {np.linalg.norm(oriented.vectors[1]):.4f} A, angle {oriented.gamma:.2f} deg, "
        f"area {area:.4f} A^2")
    add("stacking: " + " ".join(f"{p.letter}({p.composition})" for p in oriented.stacking)
        + f";  one period of w: {oriented.spacing:.4f} A")
    add(f"termination {surface.termination};  a layer = {ideal.info['planes_per_layer']} "
        f"plane(s), {layer_atoms:g} atom(s) in the 1x1 cell")
    if face_exchange(ideal) is None:
        add("NOTE: the two faces are NOT equivalent: sigma is the average of two different "
            "faces; if the slab is polar, add a dipole correction (qe.control: tefield, dipfield; "
            "qe.system: edir, emaxpos, eopreg)")
    groups = surface_groups(oriented)
    if len(groups) > 1:
        add(f"NOTE: {surface.miller} has {len(groups)} inequivalent terminations "
            f"({'; '.join(str(g) for g in groups)}): this run studied termination "
            f"{surface.termination}; sigma and reconstruction of the others need their own runs "
            "(surface.termination, a new prefix)")
    return out


def sigma_lines(config, oriented, result):
    """Sections 3 and 4: the surface energy with its fit, and the last layer sweep. Used
    by result_lines."""
    tol, final, area = config.sigma_tol, result.final, result.area
    layer_atoms = final.n_atoms / final.layers
    out = []
    add = out.append
    add("\n== Surface energy ==")
    add(f"converged: {final.layers} layers, vacuum {final.vacuum:.2f} A   (cell c = "
        f"{final.height:.4f} A)")
    first, last = result.layer_points[0].layers, result.layers_max
    add(f"layer sweeps: {result.sweeps} (the last: {first}-{last} layers, all in one cell, "
        f"c = {result.layer_height:.4f} A = {last} layers + {config.starting_vacuum:g} A)")
    add(f"sigma = {_sigma(final.sigma)}   ({final.per_atom:.2f} meV per surface atom)")
    fit = result.fit
    sigma_fit = fit.sigma * 1000
    window = result.layer_points[-result.fit_points:]
    error = f" +- {fit.sigma_error * 1000:.3f}" if fit.sigma_error is not None else ""
    add(f"fit (Fiorentini-Methfessel) through the thickest {result.fit_points} of "
        f"{len(result.layer_points)} slabs ({window[0].layers}-{window[-1].layers} layers): "
        f"sigma_fit = {sigma_fit:.3f}{error} meV/A^2")
    difference = final.sigma * 1000 - sigma_fit
    add(f"  sigma(N*, V*) - sigma_fit: {difference:+.3f} meV/A^2   tolerance {tol:g}   "
        f"{_check(difference, tol)}")
    slope = (fit.eps - result.eps_bulk) * 1000
    # sigma(N) = (E - N_at eps_bulk) / 2A drifts by N_at (eps_fit - eps_bulk) / 2A:
    # per layer, layer_atoms of them (docs/surface_energy.md, section 2)
    drift = layer_atoms * slope / (2 * area)
    add(f"  slope - eps_bulk: {slope:+.3f} meV/atom -> sigma drifts by {drift:+.3f} "
        f"meV/A^2 per layer   (large: slabs and {bulk_label(config)} are not consistent)")

    # 4. the last layer sweep
    points = result.layer_points
    sigma_b = boettger([p.n_atoms for p in points], [p.energy for p in points], area)
    sigma_last = points[-1].sigma * 1000
    add(f"\n== Layer sweep {result.sweeps} (one cell, c = {result.layer_height:.4f} A) ==")
    add(f"{'N':>3s} {'atoms':>5s} {'vac (A)':>7s} {'E (eV)':>16s} {'sigma meV/A^2':>13s}"
        f" {'J/m^2':>7s} {'-s(Nmax)':>8s} {'-s_fit':>8s} {'fit':>3s} {'Boettger':>9s}"
        f" {'E_relax':>8s} {'Dd12 %':>7s} {'Dd23 %':>7s}")
    for k, (p, b) in enumerate(zip(points, sigma_b)):
        planes = relaxation(ideal_slab(config, oriented, p), p.relaxed).planes
        d12 = f"{planes[0].spacing_change:+7.2f}" if len(planes) > 1 and \
            planes[0].spacing_change is not None else f"{'-':>7s}"
        d23 = f"{planes[1].spacing_change:+7.2f}" if len(planes) > 2 and \
            planes[1].spacing_change is not None else f"{'-':>7s}"
        boett = f"{b * 1000:9.3f}" if b is not None else f"{'-':>9s}"
        relax = f"{p.relaxation * 1000:8.3f}" if p.relaxation is not None else f"{'-':>8s}"
        in_fit = "x" if k >= len(points) - result.fit_points else ""
        mark = " <" if p.layers == final.layers else ""
        add(f"{p.layers:3d} {p.n_atoms:5d} {p.vacuum:7.2f} {p.energy:16.6f}"
            f" {p.sigma * 1000:13.3f} {p.sigma * EV_PER_A2_IN_J_PER_M2:7.4f}"
            f" {p.sigma * 1000 - sigma_last:+8.3f} {p.sigma * 1000 - sigma_fit:+8.3f}"
            f" {in_fit:>3s} {boett} {relax} {d12} {d23}{mark}")
    add(f"rule: N* = first N with >= 3 slabs after it and every slab from N on within "
        f"{tol:g} meV/A^2 of sigma(N_max) and of sigma_fit; fit: the slabs marked x")
    add("E_relax: (E_first - E_final) / 2A, meV/A^2, only for relaxes from the ideal slab")
    if result.sweeps > 1:
        add(f"the earlier sweeps (1_layers_p1 ... 1_layers_p{result.sweeps - 1}) found no N*: "
            "see their plots")
    return out


def vacuum_lines(config, result):
    """Section 5: the vacuum descent. Used by result_lines."""
    tol, final = config.sigma_tol, result.final
    sigma_fit = result.fit.sigma * 1000
    out = []
    add = out.append
    v_points = result.vacuum_points
    reference = v_points[0].sigma * 1000
    add(f"\n== Vacuum descent ({final.layers} layers, step {config.vacuum_step:g} A) ==")
    add(f"{'vacuum (A)':>10s} {'c (A)':>9s} {'E (eV)':>16s} {'sigma meV/A^2':>13s}"
        f" {'-s(V0)':>8s} {'-s_fit':>8s} {'meV/atom':>9s}")
    for k, p in enumerate(v_points):
        if result.vacuum_failed is not None and k >= result.vacuum_failed:
            status = "  LOST" if k == result.vacuum_failed else "  (after the loss)"
        else:
            status = "  <" if p is final else ""
        add(f"{p.vacuum:10.2f} {p.height:9.4f} {p.energy:16.6f} {p.sigma * 1000:13.3f}"
            f" {p.sigma * 1000 - reference:+8.3f} {p.sigma * 1000 - sigma_fit:+8.3f}"
            f" {p.per_atom:9.2f}{status}")
    for vacuum, height, why in result.vacuum_errors:
        add(f"{vacuum:10.2f} {height:9.4f}  FAILED, not needed (after the loss): {why}")
    if len(v_points) == 1:
        add(f"NOTE: no vacuum descent: one step of {config.vacuum_step:g} A below V0 = "
            f"{final.vacuum:.2f} A is already under minimum_vacuum ({config.minimum_vacuum:g} A): "
            "V* = V0")
    elif result.vacuum_failed is None:
        add("NOTE: no vacuum lost convergence: V* is the smallest vacuum of the descent "
            f"(minimum_vacuum {config.minimum_vacuum:g} A)")
    else:
        add(f"V* = {final.vacuum:.2f} A: the last vacuum within {tol:g} meV/A^2 of "
            "sigma(V0) and of sigma_fit before the first one outside")
    return out


def final_lines(config, oriented, result):
    """Section 6: the final slab and its relaxation. Used by result_lines."""
    final = result.final
    out = []
    add = out.append
    add(f"\n== Final slab: {final.layers} layers, vacuum {final.vacuum:.2f} A, relaxed ==")
    _structure(add, final.relaxed)
    for line in site_lines(config, final.relaxed, final.sites, result.bulk_sites):
        add(line)
    add("relaxation (against the bulk positions):")
    _relaxation(add, relaxation(ideal_slab(config, oriented, final), final.relaxed))
    return out


def parameter_lines(config, result):
    """Section 9: the parameters of the run. Used by result_lines."""
    tol, final = config.sigma_tol, result.final
    engine = config.engine == "mlip"
    out = []
    add = out.append
    add("\n== Parameters ==")
    if engine:
        add("engine mlip: no cutoff, no k-points (the model needs neither)")
    else:
        add(f"ecutwfc = {config.ecutwfc:g} Ry, ecutrho = {config.dual * config.ecutwfc:g} Ry "
            f"(dual = {config.dual:g}, your choice)")
        for element in config.elements:
            add(f"  note: {upf_note(config.pseudo_dir / config.pseudos[element])}")
        grid = " ".join(map(str, result.grid))
        add(f"k-points: bulk {' '.join(map(str, config.kpoints))} -> slab 1x1 {grid}"
            + (f", supercell {' '.join(map(str, result.grid_super))}"
               if result.rattles else "")
            + f", {bulk_label(config)} {' '.join(map(str, result.bulk_grid))}"
            + (" (nosym)" if result.bulk_nosym else "") + ";  no shift")
        add("  slab spacings: " + ", ".join(f"{s:.4f}" for s in
                                            spacings(final.relaxed.cell.array, result.grid)[:2])
            + " 1/A")
    add(f"{bulk_label(config)}: eps = {result.eps_bulk:.6f} eV/atom, P = {result.bulk_pressure:.2f} kbar"
        "   (~0 if a is the equilibrium of these settings)")
    if config.surface.bulk_reference == "primitive":
        add("  note: eps_bulk from the primitive cell with your grid (bulk_reference primitive): "
            "its k-point error does not cancel with the slabs'; the drift per layer is above")
    add(f"tolerance: {tol:g} meV/A^2 on sigma (layers: every slab from N* on within it of "
        f"sigma(N_max) and sigma_fit; vacuum: within it of sigma(N*, V0) and sigma_fit);  "
        f"max_extra = {config.max_extra} extra layer sweeps (each {EXTRA_LAYER_STEPS} steps "
        f"thicker, in a taller cell); starting_vacuum {config.starting_vacuum:g} A, "
        f"minimum_vacuum {config.minimum_vacuum:g} A, vacuum_step {config.vacuum_step:g} A")
    if engine:
        c = mlip.criteria(config)
        add(f"optimizer criteria (as a relax of pw.x): every force component <= {c['fmax']:.3g} "
            f"eV/A (forc_conv_thr {config.thresholds['relax']['forc_conv_thr']:g} Ry/bohr), "
            f"energy change <= {c['etot']:.3g} eV (etot_conv_thr "
            f"{config.thresholds['relax']['etot_conv_thr']:g} Ry), at most {c['max_steps']} steps")
    else:
        add("pw.x thresholds: " + "; ".join(
            f"{group}: " + ", ".join(f"{k} = {v:g}" for k, v in values.items())
            for group, values in config.thresholds.items()))
    if config.qe and not engine:
        add("qe settings: " + "; ".join(
            f"{namelist}: " + ", ".join(f"{k} = {v}" for k, v in values.items())
            for namelist, values in config.qe.items()))
    return out


# Angstrom: a face that was not rattled and moved sideways by more than this may have
# reconstructed by itself (supercell_lines): the energy gain is then of two faces.
OTHER_FACE = 0.1

# What the rattles of each face are, for the results (slab.rattle_modes).
FACES = {"both": "both faces, as images of each other", "top": "the top face only",
         "bottom": "the bottom face only"}


def supercell_lines(config, oriented, result):
    """The section on the supercell (user, 2026-12-21): how the faces were rattled,
    a row per rattle whatever its energy, then every distinct minimum lower than the
    1x1 by more than the tolerance (RECONSTRUCTION) with its structure; if there is
    none, only the lowest relaxed supercell. Used by text."""
    out = []
    add = out.append
    surface, tol, final = config.surface, config.sigma_tol, result.final
    s1, s2 = surface.supercell
    rattles = result.rattles
    faces = list(dict.fromkeys([r.face for r in rattles] + [f for _, f, _ in result.rattle_errors]))
    add(f"\n== Supercell {s1}x{s2}: is there a reconstruction? ==")
    add(f"start: the final slab ({final.layers} layers, vacuum {final.vacuum:.2f} A), {surface.rattles} "
        f"rattles{' per face' if len(faces) > 1 else ''} with different seeds: the outer "
        f"{surface.rattle_layers} layers displaced by up to {surface.rattle:g} A")
    if "both" in faces:
        add("the two faces are equivalent: rattled as images of each other (the same reconstruction "
            "on both); Dsigma = [E - n E(1x1)] / (2 n A)")
    elif len(faces) > 1:
        add("the two faces are NOT equivalent: rattled one at a time with the same seeds; Dsigma = "
            "[E - n E(1x1)] / (n A) is the gain of that face alone")
    else:
        add("the two faces are equivalent, but not through an involution: only the top one rattled; "
            "Dsigma = [E - n E(1x1)] / (n A) is the gain of that face")
    add(f"  (n = {s1 * s2} cells, A = area of the 1x1; same layers, cell height and k-points)")
    add(f"1x1: sigma = {_sigma(final.sigma)};  space group {space_group(final.relaxed)} "
        f"(spglib, {SYMPREC:g} A)")
    add(f"{'rattle':>6s} {'face':>6s} {'Dsigma meV/A^2':>14s} {'slab sigma':>10s} {'minimum':>7s}  space group")
    for r in rattles:
        add(f"{r.number:6d} {r.face:>6s} {r.delta:+14.3f} {r.point.sigma * 1000:10.3f} {r.minimum:7d}"
            f"  {r.group}" + ("  <- lower than the 1x1" if r.delta < -tol else ""))
    for number, face, why in result.rattle_errors:
        add(f"{number:6d} {face:>6s}  FAILED: {why}")
    add(f"minimum: rattles with the same face and space group and Dsigma within {SAME_MINIMUM:g} "
        "meV/A^2 are one minimum (1 = the lowest)")
    moved = [r for r in rattles if r.other_face > OTHER_FACE]
    if moved:
        add("NOTE: the face that was not rattled moved sideways too (more than "
            f"{OTHER_FACE:g} A) in: " + ", ".join(f"{r.number} {r.face} ({r.other_face:.2f} A)"
                                                 for r in moved)
            + ". It may have reconstructed by itself: that Dsigma is then the gain of two faces")
    if all(r.delta > tol for r in rattles):
        add("NOTE: every supercell is HIGHER than the 1x1 slab: the rattled relaxes did not go back "
            "to the 1x1 minimum (look at them)")

    # the lowest rattle of each minimum
    best = {}
    for r in sorted(rattles, key=lambda r: r.delta):
        best.setdefault(r.minimum, r)
    lower = [r for r in best.values() if r.delta < -tol]
    if lower:
        add(f"RECONSTRUCTION: {len(lower)} distinct minim{'um' if len(lower) == 1 else 'a'} lower than "
            f"the 1x1 by more than {tol:g} meV/A^2. Convergence in layers and vacuum NOT verified in "
            f"the supercell; {surface.rattles} rattles do not prove that a lower minimum does not exist")
    else:
        add(f"no reconstruction found: no supercell is lower than the 1x1 by more than {tol:g} "
            "meV/A^2 (a smaller difference is in the table). The lowest one:")
        lower = [min(rattles, key=lambda r: r.delta)]
    for r in lower:
        seeds = ", ".join(str(x.number) for x in rattles if x.minimum == r.minimum)
        add(f"\n-- minimum {r.minimum}: Dsigma = {r.delta:+.3f} meV/A^2, {FACES[r.face]}; found by "
            f"rattle {seeds}; {r.point.name}")
        _structure(add, r.point.relaxed)
        for line in site_lines(config, r.point.relaxed, r.point.sites, result.bulk_sites):
            add(line)
        change = relaxation(ideal_slab(config, oriented, r.point), r.point.relaxed)
        if r.face == "bottom":
            add("relaxation of the bottom face (against the bulk positions):")
            change = replace(change, planes=change.bottom)
        else:
            add("relaxation (against the bulk positions):")
        _relaxation(add, change)
    return out


def progress_lines(replay, sweeps=True):
    """What a run that failed had found: the bulk reference, every complete layer sweep
    and vacuum descent (Replay.records; sweeps False: already written by result_lines),
    then the energy of every good calculation, by phase (Replay.outputs). Used by
    failed_text."""
    config = replay.config
    out = ["\n== Completed before the failure =="]
    add = out.append
    if replay.eps is not None:
        add(f"{bulk_label(config)}: eps = {replay.eps:.6f} eV/atom, "
            f"P = {replay.bulk_pressure:.2f} kbar")
    for r in replay.records if sweeps else ():
        if r.kind == "layers_fit":
            continue
        chosen = None if r.chosen is None else r.points[r.chosen]
        if r.kind == "layers_sigma":
            found = "no converged number of layers" if chosen is None else f"N* = {chosen.layers}"
            fit = r.fit.sigma * 1000
            add(f"\n{r.phase}: {found};  sigma_fit = {fit:.3f} meV/A^2, slope - eps_bulk = "
                f"{(r.fit.eps - replay.eps) * 1000:+.3f} meV/atom")
        else:
            fit = dict(r.references)["σ_fit"] * 1000
            add(f"\n{r.phase}: V* = {chosen.vacuum:.2f} A")
        add(f"{'N':>3s} {'vac (A)':>7s} {'c (A)':>9s} {'sigma meV/A^2':>13s} {'-s_fit':>8s}"
            f"   (tolerance {r.tolerance:g})")
        for p in r.points:
            add(f"{p.layers:3d} {p.vacuum:7.2f} {p.height:9.4f} {p.sigma * 1000:13.3f} "
                f"{p.sigma * 1000 - fit:+8.3f}" + (" <" if p is chosen else ""))
    if not replay.outputs:
        add("no good calculation")
        return out
    add("")
    width = max(len(name) for _, name in replay.outputs)
    current = None
    for (phase, name), o in replay.outputs.items():
        if phase != current:
            add(f"{phase:{width + 2}s} {'atoms':>5s} {'E (eV/cell)':>16s}")
            current = phase
        add(f"  {name:{width}s} {o.n_atoms:5d} {o.energy:16.6f}")
    return out


def failed_text(config, replay, failure):
    """The text of <prefix>_failed.txt (user, 2026-12-29, as XBulk), for a run that
    stopped: the cause, with the diagnosis of every calculation that failed
    (diagnosis.py); the settings; what was completed (progress_lines), with all the
    results of the 1x1 slab if only the supercell failed; the cost. XSurf changes
    nothing: the choice is the user's.
    replay: the workflow.Replay that stopped; failure: its workflow.Failed. Used by
    write_failed."""
    force_tol = config.thresholds["relax"]["forc_conv_thr"]
    out = [f"XSurf FAILED: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})",
           f"written by: {code_version()}", f"input: {config.source}", "\n== Cause =="]
    # one calculation: the message names it, with its reason; several: one by one below
    out += [str(failure)] if len(failure.failures) < 2 else [
        f"{len(failure.failures)} calculations of the same group failed:"]
    explained = False
    for f in failure.failures:
        if len(failure.failures) > 1:
            out.append(f"{f.phase}/{f.name}: {f.why}")
        found = diagnosis.lines(f.output, f.area, config.sigma_tol, force_tol)
        explained |= bool(found)
        out += found
    if explained:
        out += ["", "statistics on the last quarter of the values. std: standard deviation; "
                "drift: mean of the second half of that window minus mean of the first half, "
                "i.e. whether the mean itself is still moving"]
    oriented = replay.oriented
    out += ["\n== Settings =="] + settings_lines(config, oriented)
    result = replay.unreconstructed
    if result is not None:
        out += ["\nThe results of the 1x1 slab are complete: only the supercell failed."]
        out += result_lines(config, oriented, result)
    out += progress_lines(replay, sweeps=result is None)
    out += ["", f"plots of what is complete: XSurf plot {config.run_folder}"]
    return "\n".join(out + cost_lines(config)) + "\n"


def failed_path(config):
    """<run folder>/<prefix>_failed.txt. Removed by "XSurf run" (cli.cmd_run): it is
    there only while the last start of the run is a failure."""
    return config.run_folder / f"{config.prefix}_failed.txt"


def write_failed(config, replay, failure):
    """Write <prefix>_failed.txt (failed_text) and return its path. Used by
    workflow.advance."""
    path = failed_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(failed_text(config, replay, failure))
    return path


def results_path(config):
    """<run folder>/<prefix>_results.txt."""
    return config.run_folder / f"{config.prefix}_results.txt"


def write(config, result, plots=None):
    """Write the results file and return its path. Used by workflow.advance."""
    path = results_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(config, result, plots))
    return path
