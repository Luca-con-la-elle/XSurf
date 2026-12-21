"""Read the YAML input file into a Config.

Same rules as XBulk (decision of 2026-12-12, kept for XSurf on 2026-12-14): XSurf
does NOT check the input. load_config only checks that everything NEEDED is there
(the required entries, a pseudopotential file for every element, the Miller
indices, the layer sweep, the starting and minimum vacuum, in this order of size) and that the user's bulk k-point grid respects the
symmetry of the lattice (kpoints.check_grid). Everything else is read as it is.

The constants and helpers marked "as XBulk" are copied from XBulk's config.py;
what is new is the "surface" section, the layer sweep, the vacuum (starting_vacuum,
minimum_vacuum, vacuum_step) and the tolerance on the surface energy.

Who uses this module:
- load_config: the commands of cli.py and every beat of the daemon (daemon.beat)
- structure.build_atoms reads Config.structure; slab.py reads Config.surface;
  qe_input.py reads most of Config
- structure.py, kpoints.py and slab.py raise ConfigError

An entry left empty in the YAML ("spin:" with nothing after it) counts as not
given: an optional one gets its default, a required one is reported missing.
This is what makes input_template.yaml usable as it is.
"""

import os
import re
from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path

import yaml

# ------------------------------------------------------------------- constants

# Lattice name -> parameters the user gives (lengths in Angstrom, angles in
# degrees), as XBulk. The same names are the keys of lattice.CENTRING.
LATTICE_PARAMETERS = {
    "sc": ("a",),
    "bcc": ("a",),
    "fcc": ("a",),
    "tet": ("a", "c"),
    "bct": ("a", "c"),
    "ortho": ("a", "b", "c"),
    "ortho_c": ("a", "b", "c"),
    "ortho_bc": ("a", "b", "c"),
    "ortho_fc": ("a", "b", "c"),
    "hex": ("a", "c"),
    "rhombo": ("a", "alpha"),
    "mono": ("a", "b", "c", "beta"),
    "mono_c": ("a", "b", "c", "beta"),
    "tric": ("a", "b", "c", "alpha", "beta", "gamma"),
}

# Values of "spin" -> what qe_input writes in &SYSTEM, as XBulk.
# noncollinear always includes spin-orbit (lspinorb).
SPIN = {
    "none": {},                                         # nspin = 1, pw.x default
    "collinear": {"nspin": 2},
    "noncollinear": {"noncolin": True, "lspinorb": True},
}

# The two ways to write the atoms, as XBulk: crystal coordinates of the
# primitive cell, or Cartesian coordinates in Angstrom.
POSITION_KEYS = {"positions_crystal": "crystal", "positions_angstrom": "angstrom"}

# Tags of the atoms (user, 2026-12-18): in the positions an atom is written with
# its element ("Fe") or with a TAG as pw.x allows it, the element followed by a
# suffix ("Fe1", "Fe2", "Fe_", "Cr-a"), at most 3 characters in all. Every tag is
# one pw.x species (ATOMIC_SPECIES): e.g. the two sublattices of an
# antiferromagnet, Fe1 with starting magnetization +0.5 and Fe2 with -0.5. The
# suffix must start with a digit, "_" or "-", so that "Co" is cobalt and not
# C + "o" (pw.x would read it the same way; a letter right after the symbol is
# refused here). element_of reads the element of a tag with this pattern.
TAG = re.compile(r"^([A-Z][a-z]?)([0-9_-][0-9A-Za-z_-]*)?$")
TAG_LENGTH = 3                 # pw.x's limit on the length of a species label

# pw.x namelists of the "qe" section. No &CELL: XSurf never moves the cell
# (every relax is at fixed cell: the vacuum and the in-plane bulk lattice are given).
NAMELISTS = ("control", "system", "electrons", "ions")

# Convergence thresholds of pw.x used when the "thresholds" section does not
# give them (XBulk's values). qe_input puts each one in its namelist and only in
# the calculations it concerns: scf -> every calculation; relax -> the relaxes.
# conv_thr 1e-8 as XBulk (user, 2026-12-15; was 1e-10): the energy error is
# quadratic in the density error, ~4 orders below 1 meV/atom. 1e-10 was below
# the noise floor of the noncollinear slabs of the first cluster test (they
# stagnated at 0.6-2e-9 Ry: prove_XSurf/debug_noncolin).
THRESHOLDS = {
    "scf": {"conv_thr": 1.0e-8},                                  # Ry, &ELECTRONS
    "relax": {"etot_conv_thr": 1.0e-4, "forc_conv_thr": 1.0e-3},   # Ry, Ry/bohr, &CONTROL
}

# pw.x's max_seconds = this fraction of the time of the job, as XBulk.
MAX_SECONDS_FRACTION = 0.9

# Defaults of the optional entries (written also in input_template.yaml).
# meV/A^2 on sigma. 1 since 2026-12-21 (user; was 3 since 2026-12-15): the layer
# sweep in one cell is meant to allow it, to be tested on the cluster
# (docs/surface_energy.md, section 6; prove_XSurf/Au_111_us_v3).
DEFAULT_SIGMA_TOL = 1.0
# Extra layer sweeps, each in a taller cell (workflow.Replay.walk, user 2026-12-18:
# the name of XBulk's entry, a new meaning: a sweep that finds no N* is done again
# from N_min with 3 more steps on top, every slab recomputed in the new cell).
DEFAULT_MAX_EXTRA = 3
DEFAULT_VACUUM_STEP = 1.0      # Angstrom, the step of the vacuum descent (user, 2026-12-18)
DEFAULT_RATTLE = 0.05          # Angstrom, largest random displacement in the supercell
DEFAULT_RATTLES = 5            # rattles of the supercell, each with its own seed (user, 2026-12-21)
DEFAULT_RATTLE_LAYERS = 2      # outer layers per face that are rattled (at most N // 2)

# Values of surface.bulk_reference: the cell of the scf that gives eps_bulk, the
# energy per atom of the surface energy (workflow.Replay.__init__, user 2026-12-16):
# - "oriented": the bulk in the slab's own cell (u, v, w) with the slab's in-plane
#   k-points: their k-point errors cancel in sigma (docs/surface_energy.md,
#   section 2); expensive on high-index faces (a long w, nosym when the grid
#   breaks the symmetry of the cell: Au(211) 9x22x74 points without symmetry);
# - "primitive": the primitive cell of "structure" with the user's bulk grid
#   (cheap: XBulk's calculation); the k-point errors do not cancel, sigma(N)
#   drifts linearly with N by N_atoms (eps_prim - eps_oriented) / (2 A),
#   estimated in the results from the slope of the fit (output.text).
BULK_REFERENCES = ("oriented", "primitive")
DEFAULT_BULK_REFERENCE = "oriented"
DEFAULT_MAX_RESTARTS = 10      # restarts after max_seconds (user, 2026-12-17; was 20, the user's true_restart.sh):
                               # ~20 h of one calculation with 2-hour jobs


class ConfigError(ValueError):
    """Something needed is missing from the input (or the k-point grid breaks
    the symmetry, or the termination does not exist). Raised here, in
    structure.build_atoms, kpoints.check_grid and slab.py; the CLI shows its
    message without a traceback."""


# ------------------------------------------------------------- data containers
# @dataclass writes __init__ from the list of fields; frozen=True forbids
# changing a field by accident.

@dataclass(frozen=True)
class Structure:
    """The bulk crystal, as XBulk. Made by _structure, used by
    structure.build_atoms and slab.conventional_cell. Either bravais +
    parameters are filled, or cell_vectors."""
    bravais: str | None            # lattice name; None if cell_vectors is given
    parameters: dict               # e.g. {"a": 4.08}; {} if cell_vectors is given
    cell_vectors: tuple | None     # three rows, Angstrom
    positions: tuple               # ((symbol, (x, y, z)), ...), in `units`
    units: str = "crystal"         # "crystal" or "angstrom"; see POSITION_KEYS


@dataclass(frozen=True)
class Surface:
    """The "surface" section. Used by slab.py and workflow.py."""
    miller: tuple                  # (h, k, l) on the conventional cell (4 indices converted)
    termination: int               # index of the plane where the slab starts (slab.terminations)
    supercell: tuple               # (s1, s2): (1, 1) = the primitive 1x1 cell
    rattle: float                  # Angstrom, supercell only
    rattle_layers: int             # outer layers per face that are rattled
    rattles: int = DEFAULT_RATTLES # how many rattles, each its own seed (per face when the two
                                   # faces are different: slab.rattle_modes)
    bulk_reference: str = DEFAULT_BULK_REFERENCE   # one of BULK_REFERENCES (workflow.Replay)
    miller_cell: tuple | None = None   # three rows, Angstrom: the cell the indices refer to when
                                   # it is not the one of "structure" (a magnetic cell: slab.miller_reference)


@dataclass(frozen=True)
class Sweep:
    """The layer sweep: value(i) = start + i * step, nstep + 1 slabs in the first
    sweep; an extra sweep (workflow.Replay.layer_sweep) goes 3 steps further,
    value(i) with i > nstep."""
    start: float
    step: float
    nstep: int

    def value(self, i):
        """Point number i (from 0); i may exceed nstep (added points)."""
        return self.start + i * self.step

    @property                      # sweep.values, without ()
    def values(self):
        """The nstep + 1 points of the initial sweep."""
        return [self.value(i) for i in range(self.nstep + 1)]


@dataclass(frozen=True)
class Config:
    """The whole input: the result of load_config."""
    structure: Structure           # the bulk -> structure.build_atoms, slab.py
    prefix: str                    # start of every calculation name
    pseudo_dir: Path               # -> qe_input
    pseudos: dict                  # element -> file name
    dual: float                    # ecutrho / ecutwfc
    spin: str                      # key of SPIN
    starting_magnetization: dict   # {} if not given
    ecutwfc: float                 # Ry, converged on the bulk (XBulk)
    kpoints: tuple                 # (n1, n2, n3) of the bulk primitive cell (XBulk) -> slab.kpoint_grids
    surface: Surface
    layers: Sweep                  # number of layers (slab.py: a layer = a stoichiometric block)
    starting_vacuum: float         # Angstrom: the gap of the THICKEST slab of a layer sweep;
                                   # every slab of the sweep is in that cell (workflow.Replay.layer_sweep)
    minimum_vacuum: float          # Angstrom, 0 <= minimum <= starting: the vacuum descent never goes
                                   # below it (room for a molecule; user, 2026-12-21)
    vacuum_step: float             # Angstrom: step of the vacuum descent at N* (workflow.Replay.vacuum_descent)
    sigma_tol: float               # meV/A^2: tolerance on sigma (convergence.py)
    max_extra: int                 # extra layer sweeps, each in a taller cell
    thresholds: dict               # {"scf": {...}, "relax": {...}}, see THRESHOLDS
    qe: dict                       # {namelist: {key: value}}: free pw.x settings
    cluster: str                   # the job script, as written by the user
    max_restarts: int              # restarts of a calculation stopped by max_seconds (workflow.Replay.group)
    run_dir: Path                  # parent of the run folder
    outdir: Path                   # parent of pw.x's outdirs (e.g. on $SCRATCH)
    source: Path | None = None     # the YAML file that was read
    # tag or element -> (angle1, angle2) in degrees, as XBulk (noncollinear only), but
    # here z is the surface normal and x is u (start_moments); {} if not given
    magnetization_angles: dict = field(default_factory=dict)

    @property
    def elements(self):
        """The elements of the crystal (tags read by element_of), in order of
        first appearance: the keys of pseudos."""
        # dict.fromkeys removes repeated elements and keeps the order
        return tuple(dict.fromkeys(element_of(tag) for tag, _ in self.structure.positions))

    @property
    def species(self):
        """The tags of the crystal in order of first appearance (as XBulk): one
        pw.x species each (qe_input._set_species). Without tags: elements."""
        return tuple(dict.fromkeys(tag for tag, _ in self.structure.positions))

    @property
    def run_folder(self):
        """<run_dir>/<prefix>: the folders of the calculations, job.sh, the results."""
        return self.run_dir / self.prefix

    @property
    def scratch_folder(self):
        """<outdir>/<prefix>: pw.x's files of the run, as XBulk (never removed)."""
        return self.outdir / self.prefix

    @property
    def max_seconds(self):
        """pw.x's max_seconds: the time of the job script times
        MAX_SECONDS_FRACTION, in whole seconds; None if the script gives no
        time. Used by qe_input._settings, where the user's own
        control.max_seconds wins."""
        seconds = walltime_seconds(self.cluster)
        return None if seconds is None else int(seconds * MAX_SECONDS_FRACTION)


# --------------------------------------------------------------------- helpers

def element_of(tag):
    """The element of an atom's tag: "Fe1" -> "Fe", "Cr-a" -> "Cr", "Co" -> "Co"
    (TAG). ConfigError if the tag is longer than TAG_LENGTH or its symbol is not
    an element. As XBulk. Used by Config.elements,
    load_config, structure.build_atoms, qe_input._set_species, slab.py."""
    from ase.data import chemical_symbols
    match = TAG.match(str(tag))
    if len(str(tag)) > TAG_LENGTH or match is None or match[1] not in chemical_symbols[1:]:
        raise ConfigError(f"structure: {tag!r} is not an element or a tag of one (element + "
                          f"suffix starting with a digit, _ or -, at most {TAG_LENGTH} "
                          "characters, e.g. Fe1)")
    return match[1]


def by_tag(values, tag):
    """The value of a per-tag entry (starting_magnetization, magnetization_angles)
    for one tag: its own value, else the value of its element, else None
    ({"Fe": 0.5} applies to Fe1 and Fe2; {"Fe1": 0.5, "Fe2": -0.5} sets each).
    As XBulk. Used by qe_input._set_magnetization
    and start_moments."""
    if tag in values:
        return values[tag]
    return values.get(element_of(tag))


def start_moments(config):
    """{tag: starting moment} of the species that start magnetic: what tells two
    tags of one element apart for the symmetry of a slab (slab.magnetic_operations)
    and for the terminations (slab.surface_groups).
    collinear: a number, starting_magnetization (its sign is up / down);
    noncollinear: a vector (x, y, z), starting_magnetization along
    magnetization_angles (default z). In the frame of the slab: z is the surface
    normal, x is u. {} for spin none, or if nothing starts magnetic.
    Used by slab.orient_config and output.compensated."""
    if config.spin == "none":
        return {}
    out = {}
    for tag in config.species:
        value = by_tag(config.starting_magnetization, tag) or 0.0
        if config.spin == "noncollinear":
            polar, azimuth = (radians(a) for a in by_tag(config.magnetization_angles, tag) or (0, 0))
            out[tag] = (value * sin(polar) * cos(azimuth), value * sin(polar) * sin(azimuth),
                        value * cos(polar))
        else:
            out[tag] = float(value)
    return out if any(by_tag(config.starting_magnetization, t) for t in config.species) else {}


def walltime_seconds(script):
    """Seconds of the "#SBATCH --time=..." (or "-t ...") line of a job script,
    or None. As XBulk. Used by Config.max_seconds."""
    match = re.search(r"^#SBATCH\s+(?:--time[=\s]|-t\s*)\s*(\S+)", script, re.M)
    if match is None:
        return None
    text = match[1].strip("\"'")
    days, _, clock = text.rpartition("-")         # "1-12:00" -> "1", "12:00"
    parts = [int(p) for p in clock.split(":")]
    if days:
        # with days the first number is hours: d-h, d-h:m, d-h:m:s
        hours, minutes, seconds = (parts + [0, 0])[:3]
        return ((int(days) * 24 + hours) * 60 + minutes) * 60 + seconds
    # without days: m, m:s, h:m:s
    if len(parts) == 3:
        return (parts[0] * 60 + parts[1]) * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 60


def _given(data):
    """The entries of a mapping that are not empty (None = left empty). As XBulk."""
    return {k: v for k, v in (data or {}).items() if v is not None}


def _need(data, keys, where):
    """Raise ConfigError if one of keys is missing from data. As XBulk."""
    missing = [k for k in keys if k not in data]
    if missing:
        raise ConfigError(f"{where}: missing {', '.join(missing)}")


def _value(value):
    """A value of the YAML as pw.x needs it: PyYAML reads 1e-10 (and Fortran's
    1d-10) as text; make it a number. As XBulk."""
    if isinstance(value, str) and re.fullmatch(r"[+-]?[\d.]+[eEdD][+-]?\d+", value):
        return float(re.sub("[dD]", "e", value))
    return value


def _structure(data):
    """The "structure" section -> Structure, as XBulk (the same section, so
    the result of XBulk can be pasted here)."""
    data = _given(data)
    if "bravais" not in data and "cell_vectors" not in data:
        raise ConfigError("structure: give bravais (with its parameters) or cell_vectors")
    given = [key for key in POSITION_KEYS if key in data]
    if not given:
        raise ConfigError("structure: give positions_crystal or positions_angstrom")
    key = given[0]
    if "bravais" in data:
        bravais = data["bravais"]
        if bravais not in LATTICE_PARAMETERS:
            raise ConfigError(f"structure: bravais must be one of {', '.join(LATTICE_PARAMETERS)}")
        _need(data, LATTICE_PARAMETERS[bravais], f"structure ({bravais})")
        parameters = {p: float(data[p]) for p in LATTICE_PARAMETERS[bravais]}
        vectors = None
    else:
        bravais, parameters = None, {}
        vectors = tuple(tuple(float(x) for x in row) for row in data["cell_vectors"])
    # each row is [symbol, x, y, z]; the star collects the three numbers
    positions = tuple((symbol, tuple(float(x) for x in xyz)) for symbol, *xyz in data[key])
    return Structure(bravais, parameters, vectors, positions, POSITION_KEYS[key])


def miller_indices(values):
    """The Miller indices as (h, k, l). Four indices (h, k, i, l) of the
    hexagonal lattices are converted by dropping i, which must be -(h + k):
    with i = -(h + k) the plane is the same, so another i means a typing error
    that would silently give another surface. Used by _surface."""
    values = tuple(int(x) for x in values)
    if len(values) == 4:
        h, k, i, l = values
        if i != -(h + k):
            raise ConfigError(f"surface.miller {list(values)}: with four indices i must be -(h + k)")
        values = (h, k, l)
    if len(values) != 3 or not any(values):
        raise ConfigError("surface.miller: give three indices (h, k, l), not all zero, "
                          "or four (h, k, i, l) for hexagonal lattices")
    return values


def _surface(data):
    """The "surface" section -> Surface. Only miller is required;
    bulk_reference must be one of BULK_REFERENCES (a known value, as spin)."""
    data = _given(data)
    _need(data, ("miller",), "surface")
    supercell = tuple(int(s) for s in data.get("supercell", (1, 1)))
    reference = str(data.get("bulk_reference", DEFAULT_BULK_REFERENCE))
    if reference not in BULK_REFERENCES:
        raise ConfigError(f"surface.bulk_reference: choose one of {', '.join(BULK_REFERENCES)}")
    return Surface(miller=miller_indices(data["miller"]),
                   termination=int(data.get("termination", 0)),
                   supercell=supercell,
                   rattle=float(data.get("rattle", DEFAULT_RATTLE)),
                   rattle_layers=int(data.get("rattle_layers", DEFAULT_RATTLE_LAYERS)),
                   rattles=int(data.get("rattles", DEFAULT_RATTLES)),
                   bulk_reference=reference,
                   miller_cell=tuple(tuple(float(x) for x in row) for row in data["miller_cell"])
                   if "miller_cell" in data else None)


def _sweep(data, where, kind):
    """The layer sweep section {start, step, nstep} -> Sweep (kind int)."""
    data = _given(data)
    _need(data, ("start", "step", "nstep"), where)
    return Sweep(kind(data["start"]), kind(data["step"]), int(data["nstep"]))


def _folder(value, base):
    """A folder of the YAML: $VARIABLES and ~ expanded, a relative path starts
    from the YAML's folder (base). As XBulk."""
    return (base / os.path.expanduser(os.path.expandvars(str(value)))).resolve()


# ------------------------------------------------------------------ main function

REQUIRED = ("structure", "pseudo_dir", "pseudos", "dual", "spin", "ecutwfc", "kpoints",
            "surface", "convergence", "outdir", "cluster")


def load_config(path, check_pseudos=True):
    """Read a YAML file and return a Config.

    check_pseudos=False skips the one check on files outside the YAML (that
    each pseudopotential exists): "XSurf plot" (cli.cmd_plot) reads only the
    outputs, so it works on any machine, without the UPF files (user, 2026-12-17).

    Checks only that the needed entries are there (REQUIRED, surface.miller,
    the layer sweep, the starting and the minimum vacuum, a pseudopotential file per element, a known spin) and that
    the bulk k-point grid respects the lattice symmetry. Relative folders start
    from the folder of the YAML. Optional entries get their default: prefix
    (file name), starting_magnetization ({}), magnetization_angles ({}), surface.termination (0),
    supercell ([1, 1]), rattles (5), rattle, rattle_layers, bulk_reference (oriented),
    sigma_meV_A2 (1), vacuum_step (1 A), max_extra (3),
    max_restarts (10), thresholds (THRESHOLDS), qe ({}), run_dir (the
    YAML's folder). Used by cli.py and daemon.beat.
    """
    path = Path(path).resolve()
    base = path.parent
    data = _given(yaml.safe_load(path.read_text()))   # safe_load never runs code
    _need(data, REQUIRED, path.name)

    structure = _structure(data["structure"])
    # element_of: the element of each tag (ConfigError for a wrong one)
    elements = tuple(dict.fromkeys(element_of(tag) for tag, _ in structure.positions))

    # pseudopotentials: one existing file per element (the file is not read)
    pseudo_dir = _folder(data["pseudo_dir"], base)
    pseudos = _given(data["pseudos"])
    _need(pseudos, elements, "pseudos")
    for element in elements:
        if check_pseudos and not (pseudo_dir / pseudos[element]).is_file():
            raise ConfigError(f"pseudos.{element}: file not found: {pseudo_dir / pseudos[element]}")

    if data["spin"] not in SPIN:
        raise ConfigError(f"spin: choose one of {', '.join(SPIN)}")

    conv = _given(data["convergence"])
    _need(conv, ("layers", "starting_vacuum", "minimum_vacuum"), "convergence")
    # the range of the vacuum (user, 2026-12-21): equal is fine, the descent starts
    # from the vacuum of N* in the cell of the sweep, which is larger
    if not 0 <= float(conv["minimum_vacuum"]) <= float(conv["starting_vacuum"]):
        raise ConfigError("convergence.minimum_vacuum: it must be >= 0 and <= starting_vacuum "
                          f"({conv['starting_vacuum']}), got {conv['minimum_vacuum']}")

    # thresholds: the user's values over THRESHOLDS, group by group
    user = _given(data.get("thresholds"))
    thresholds = {group: {**defaults, **{k: _value(v) for k, v in _given(user.get(group)).items()}}
                  for group, defaults in THRESHOLDS.items()}
    qe = {namelist: {str(k).lower(): _value(v) for k, v in _given(values).items()}
          for namelist, values in _given(data.get("qe")).items()}

    config = Config(
        structure=structure,
        prefix=str(data.get("prefix", path.stem)),
        pseudo_dir=pseudo_dir,
        pseudos={element: pseudos[element] for element in elements},
        dual=float(data["dual"]),
        spin=data["spin"],
        starting_magnetization=_given(data.get("starting_magnetization")),
        magnetization_angles={k: tuple(float(a) for a in v) for k, v in
                              _given(data.get("magnetization_angles")).items()},
        ecutwfc=float(data["ecutwfc"]),
        kpoints=tuple(int(n) for n in data["kpoints"]),
        surface=_surface(data["surface"]),
        layers=_sweep(conv["layers"], "convergence.layers", int),
        starting_vacuum=float(conv["starting_vacuum"]),
        minimum_vacuum=float(conv["minimum_vacuum"]),
        vacuum_step=float(conv.get("vacuum_step", DEFAULT_VACUUM_STEP)),
        sigma_tol=float(conv.get("sigma_meV_A2", DEFAULT_SIGMA_TOL)),
        max_extra=int(conv.get("max_extra", DEFAULT_MAX_EXTRA)),
        thresholds=thresholds,
        qe=qe,
        cluster=str(data["cluster"]),
        max_restarts=int(data.get("max_restarts", DEFAULT_MAX_RESTARTS)),
        run_dir=_folder(data.get("run_dir", "."), base),
        outdir=_folder(data["outdir"], base),
        source=path,
    )
    # The bulk grid must respect the symmetry of the lattice: the slab grids
    # are derived from it (slab.kpoint_grids). Imported here: structure.py and
    # kpoints.py import this module.
    from .kpoints import check_grid
    from .structure import build_atoms
    check_grid(build_atoms(structure).cell.array, config.kpoints)
    return config
