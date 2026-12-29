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

pw_input writes the text; slab_name gives the name of a slab: pw.x prefix, folder
and .pwi / .pwo files (workflow.Calc.name).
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


def slab_name(layers, height, supercell=(1, 1), rattled=None):
    """Name of the relax of a slab: folder, files and pw.x prefix (workflow.Calc.name),
    e.g. "N_7_c_31.7840"; a rattled supercell "N_7_c_31.7840_2x2_r1" (rattle 1), with
    "_top" / "_bottom" when one face is rattled: rattled = (number, face),
    slab.rattle_modes. The bulk reference is named "oriented" / "primitive"
    (surface.bulk_reference). The same for both engines.

    Short (user, 2026-12-29, as XBulk): the phase folder already says the phase, and pw.x
    cuts its paths at 256 characters. HEIGHT of the cell (Angstrom, 4 decimals), not
    vacuum (user's design of 2026-12-18): the same for every slab of a layer sweep. It
    stays in the name so that a longer sweep with the same prefix, in a taller cell,
    never takes the slabs of the old cell. Everything else (surface, termination,
    k-points, cutoff, spin, "qe", model) is the same for the whole run: a changed input
    needs a new prefix (the user's care: nothing is checked).
    Used by workflow.Replay.calc and reconstruction."""
    name = f"N_{layers}_c_{height:.4f}"
    if rattled is not None:
        number, face = rattled
        name += f"_{supercell[0]}x{supercell[1]}_r{number}" + ("" if face == "both" else f"_{face}")
    return name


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
    prefix:      pw.x prefix (workflow.Calc.name)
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
