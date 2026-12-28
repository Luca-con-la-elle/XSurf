"""Write pw.x input files with ASE, and name each calculation.

Adapted from XBulk's qe_input.py. XSurf has two kinds of calculation:
- "scf":   the oriented bulk (step 0_bulk, the reference energy per atom);
- "relax": every slab (layer sweeps, vacuum descent, supercell): the
           atoms move, the cell is fixed (the in-plane lattice is the bulk's,
           c is set by the vacuum).
No &CELL: XSurf never moves the cell. No dipole correction by default (the
slabs are symmetric; a note in the results otherwise): add it in the "qe"
section (tefield, dipfield, edir, emaxpos, eopreg) if needed; it goes to the
slabs only, never to the bulk reference (DIPOLE_KEYS).

pw_input writes the text, calculation_name gives the name used as pw.x prefix
and as name of the folder and of the .pwi / .pwo files (workflow.Replay).
"""

import io
import re

from ase.io.espresso import write_espresso_in

from .config import NAMELISTS, SPIN, by_tag, element_of
from .kpoints import check_grid
from .structure import labels

# XSurf's kinds of calculation (the same names as pw.x's "calculation").
CALCULATIONS = ("scf", "relax")

# pw.x settings used when the "qe" section does not give them: XBulk's
# defaults, with tstress only where a pressure means something.
# - control: disk_io = 'low'; tprnfor prints the forces; nstep = at most 200
#   ionic steps of a relax; tstress: False here, so that the user can see and
#   change it in the "qe" section as in XBulk, but _settings always sets it True
#   for the oriented bulk (its pressure tells whether the lattice parameter is
#   the equilibrium one of these settings, a note in the results); a slab with
#   vacuum has no meaningful pressure (the vacuum enters the volume), so the
#   stress of every ionic step would only cost time.
# - system: smearing for metals (degauss in Ry); no van der Waals correction.
# - electrons: Davidson, at most 500 scf iterations (a cap, not a cost: an scf
#   stops when it converges; 500 as XBulk, user 2026-12-16, after
#   prove_XBulk/mixing_tests_Ni, where the Ni atom needed 205-266), local-TF
#   mixing (good for slabs: it damps the charge sloshing across the vacuum), beta 0.33.
# - ions: BFGS for the atoms; written only in the relaxes.
DEFAULTS = {
    "control": {"restart_mode": "from_scratch", "disk_io": "low", "tstress": False,
                "tprnfor": True, "nstep": 200},
    "system": {"occupations": "smearing", "smearing": "gauss", "degauss": 0.02},
    "electrons": {"diagonalization": "david", "electron_maxstep": 500,
                  "mixing_mode": "local-TF", "mixing_beta": 0.33},
    # upscale 1 (user, 2026-12-16): pw.x keeps the user's conv_thr for the
    # whole relax. Its default (100) lowers conv_thr near the minimum down to
    # conv_thr / 100, below the noise floor of noncollinear slabs with a
    # vanished moment (prove_XSurf/Au_111_smoke_v2: 1e-8 -> 1e-10, stuck at
    # ~1e-9 for 500 iterations): the precision is the user's choice.
    "ions": {"ion_dynamics": "bfgs", "upscale": 1},
}

# Group of config.THRESHOLDS -> (namelist, calculations that use it).
THRESHOLD_PLACE = {
    "scf": ("electrons", ("scf", "relax")),
    "relax": ("control", ("relax",)),
}

# Namelists written only for the calculations that read them.
ONLY_FOR = {"ions": ("relax",)}

# The dipole correction of a polar slab (2026-12-27): the user writes it in qe.system
# (template, section qe), and it must reach the slabs only. The bulk reference (the
# only "scf" of XSurf) is periodic in 3D, with no vacuum where the sawtooth potential
# could go: its "dipole" would depend on where the sawtooth falls, an arbitrary field
# acting on the crystal (and atoms inside the region of emaxpos / eopreg), so its
# energy per atom, and every sigma, would be wrong. Removed by _settings for "scf".
DIPOLE_KEYS = ("tefield", "dipfield", "edir", "emaxpos", "eopreg", "eamp")


def miller_text(hkl):
    """(1, -1, 0) -> "1m10": the indices in a name of a folder (a minus sign
    would be read as an option by some commands). Used by calculation_name."""
    return "".join(str(i) if i >= 0 else f"m{-i}" for i in hkl)


def calculation_name(config, calculation, kpoints, layers=None, height=None, supercell=(1, 1),
                     rattled=None):
    """Name of one calculation: pw.x prefix, folder and file names
    (workflow.Replay.calc, workflow.Replay.bulk). It contains what changes from one calculation to the next
    in a run:
      slab:  <prefix>_<hkl>_t<termination>_N_<layers>_c_<height>_<s1>x<s2>_k_<grid>_relax
      bulk:  <prefix>_<hkl>_bulk_k_<grid>             (surface.bulk_reference oriented)
             <prefix>_<hkl>_bulk_primitive_k_<grid>   (surface.bulk_reference primitive)
      supercell: ..._<s1>x<s2>_r<k>_k_<grid>_relax   (rattle k; ..._r<k>_top / _bottom when one
                 face is rattled: rattled = (k, face), slab.rattle_modes)
    kpoints None (engine mlip, mlip.calculation_name): "mlip" in place of
    "k_<grid>", e.g. "Au_111_t0_N_7_c_31.7840_1x1_mlip_relax", "Au_111_bulk_mlip".
    e.g. "Au_111_t0_N_7_c_31.7840_1x1_k_16_16_1_relax". A slab is named by the
    HEIGHT of its cell (Angstrom, 4 decimals), not by its vacuum (user's design of
    2026-12-18): every slab of a layer sweep is in the same cell, so the vacuum of
    the thin ones is not a round number, while the height is the same for all of
    them; the same N in two cells (an extra sweep, the vacuum descent) has two
    names. ecutwfc, positions, spin and "qe" are the same for the whole run (a new
    input needs a new prefix)."""
    if calculation not in CALCULATIONS:
        raise ValueError(f"calculation must be one of {CALCULATIONS}, got {calculation!r}")
    surface = config.surface
    grid = "mlip" if kpoints is None else "k_" + "_".join(str(n) for n in kpoints)
    start = f"{config.prefix}_{miller_text(surface.miller)}"
    if layers is None:
        kind = "_primitive" if surface.bulk_reference == "primitive" else ""
        return f"{start}_bulk{kind}_{grid}"
    s1, s2 = supercell
    which = ""
    if rattled is not None:
        number, face = rattled
        which = f"_r{number}" + ("" if face == "both" else f"_{face}")
    return (f"{start}_t{surface.termination}_N_{layers}_c_{height:.4f}_{s1}x{s2}{which}_{grid}"
            f"_{calculation}")


def _settings(config, calculation, prefix, outdir, nosym, restart=False):
    """The pw.x settings, grouped by namelist. Used by pw_input.
    Later steps win, as in XBulk: DEFAULTS, max_seconds (config.Config.max_seconds),
    the "qe" section, the "thresholds" section, then XSurf's own keys
    (calculation, prefix, outdir, pseudo_dir, ecutwfc, ecutrho, spin, tstress
    and no dipole correction (DIPOLE_KEYS) for the bulk, nosym when kpoint_grids
    asks for it, restart_mode = 'restart' for the restart of a calculation
    stopped by max_seconds)."""
    settings = {name: dict(DEFAULTS.get(name, {})) for name in NAMELISTS}
    if config.max_seconds is not None:
        settings["control"]["max_seconds"] = config.max_seconds
    for namelist, values in config.qe.items():
        settings[namelist].update(values)
    for group, values in config.thresholds.items():
        namelist, used_by = THRESHOLD_PLACE[group]
        if calculation in used_by:
            settings[namelist].update(values)
    for namelist, used_by in ONLY_FOR.items():
        if calculation not in used_by:
            settings[namelist] = {}
    settings["control"].update(calculation=calculation, prefix=prefix, outdir=str(outdir),
                               pseudo_dir=str(config.pseudo_dir))
    if calculation == "scf":
        settings["control"]["tstress"] = True
        for key in DIPOLE_KEYS:                    # the bulk has no vacuum (DIPOLE_KEYS)
            settings["system"].pop(key, None)
            settings["control"].pop(key, None)     # tefield / dipfield are &CONTROL keys in pw.x
    settings["system"].update(ecutwfc=config.ecutwfc, ecutrho=config.dual * config.ecutwfc)
    settings["system"].update(SPIN[config.spin])
    if nosym:
        settings["system"]["nosym"] = True
    if restart:
        settings["control"]["restart_mode"] = "restart"
    return settings


def _set_species(text, config, atoms):
    """Write the user's tags into the pw.x input text (as XBulk). Used by pw_input.
    ASE knows only elements; pw.x needs one species per tag (config.TAG):
    1. ATOMIC_SPECIES: one row per tag, in config.Config.species order, with the mass
       and the pseudopotential of its element; only the tags that this cell
       has (a one-layer slab may lack one: pw.x wants no species without atoms);
    2. ntyp = the number of these rows;
    3. ATOMIC_POSITIONS: the first column is the atom's tag (structure.labels).
    Without tags ASE's text is returned as it is."""
    tags = labels(atoms)
    if tags == atoms.get_chemical_symbols():
        return text
    present = [tag for tag in config.species if tag in tags]
    head, rest = text.split("ATOMIC_SPECIES\n")
    rows, tail = rest.split("\n\n", 1)
    by_element = {row.split()[0]: row.split()[1:] for row in rows.splitlines()}
    species = "\n".join(f"{tag} {' '.join(by_element[element_of(tag)])}" for tag in present)
    head = re.sub(r"^(\s*ntyp\s*=\s*)\d+", rf"\g<1>{len(present)}", head, flags=re.M)
    before, positions = tail.split("ATOMIC_POSITIONS crystal\n")
    lines = positions.split("\n")
    for i, tag in enumerate(tags):
        lines[i] = tag + " " + lines[i].split(None, 1)[1]
    return (head + "ATOMIC_SPECIES\n" + species + "\n\n" + before
            + "ATOMIC_POSITIONS crystal\n" + "\n".join(lines))


def _set_magnetization(text, config):
    """Put the user's starting magnetization (and, with spin noncollinear, its
    direction) in the input text. Used by pw_input, after _set_species.

    Needed because ASE replaces it with 0.0 without any warning.
    config.starting_magnetization and config.magnetization_angles are keyed by
    tag or by element (config.by_tag: {"Fe": 0.5} for every Fe, {"Fe1": 0.5,
    "Fe2": -0.5} for an antiferromagnet). The index i of starting_magnetization(i),
    angle1(i), angle2(i) is the position (from 1) of the tag in ATOMIC_SPECIES.
    angle1: degrees between the moment and z (the surface normal); angle2: degrees of its projection
    in the xy plane from x (pw.x's meaning); only with noncolin, as pw.x reads them.
    """
    # 1. Remove the lines written by ASE. flags=re.M makes ^ match at the start
    #    of every line, not only at the start of the text.
    text = re.sub(r"^\s*starting_magnetization\(\d+\).*\n", "", text, flags=re.M)
    # 2. Read the species (the tags, _set_species): their order is the index
    species = [row.split()[0] for row in
               text.split("ATOMIC_SPECIES\n")[1].split("\n\n")[0].splitlines()]
    # 3. One line per species that has a value
    lines = ""
    for i, tag in enumerate(species, start=1):
        value = by_tag(config.starting_magnetization, tag)
        if value is not None:
            lines += f"   starting_magnetization({i}) = {value}\n"
        angles = by_tag(config.magnetization_angles, tag)
        if angles is not None and config.spin == "noncollinear":
            lines += f"   angle1({i}) = {angles[0]:g}\n   angle2({i}) = {angles[1]:g}\n"
    return text.replace("&SYSTEM\n", "&SYSTEM\n" + lines)


# Namelists that ASE (3.29) writes even when empty, and that neither XBulk nor
# XSurf ever fills: &FCP (fictitious charge particle) and &RISM (solvation)
# exist only since QE 7.1, so an empty one is at best useless and at worst an
# error ("reading namelist ...") for an older pw.x (user, 2026-12-16).
UNUSED_NAMELISTS = ("FCP", "RISM")


def _drop_unused_namelists(text):
    """The pw.x input `text` without the EMPTY namelists UNUSED_NAMELISTS
    ("&FCP" followed directly by its closing "/"). A namelist with content is
    kept. Used by pw_input on ASE's text."""
    names = "|".join(UNUSED_NAMELISTS)
    return re.sub(rf"^&(?:{names})[ \t]*\n\s*/[ \t]*\n", "", text, flags=re.M | re.I)


def pw_input(config, atoms, kpoints, calculation, prefix, outdir="./tmp", nosym=False,
             restart=False):
    """The text of one pw.x input file.

    config:      from config.load_config
    atoms:       the slab (slab.build_slab, slab.rattle) or the oriented bulk
                 (slab.oriented_bulk), ASE Atoms in Angstrom
    kpoints:     (n1, n2, n3), from slab.kpoint_grids
    calculation: "scf" or "relax"
    prefix:      pw.x prefix (calculation_name)
    outdir:      pw.x's outdir (workflow.Replay.outdir: the calculation's folder in the user's outdir)
    nosym:       the fourth result of slab.kpoint_grids, for the oriented bulk
    restart:     restart_mode = 'restart': pw.x goes on from the files it left in
                 outdir when max_seconds stopped it (workflow.Replay._submit)
    The grid is checked (kpoints.check_grid) unless nosym. Used by workflow.Replay._submit.
    """
    if not nosym:
        check_grid(atoms.cell.array, kpoints)
    buffer = io.StringIO()
    # No constraints: in a relax every atom is free (symmetric slab, user 2026-12-14)
    write_espresso_in(
        buffer, atoms,
        input_data=_settings(config, calculation, prefix, outdir, nosym, restart),
        pseudopotentials=config.pseudos,
        kpts=kpoints, koffset=(0, 0, 0),     # no shift: the grid contains Gamma
        crystal_coordinates=True)
    text = _set_species(_drop_unused_namelists(buffer.getvalue()), config, atoms)
    return _set_magnetization(text, config)
