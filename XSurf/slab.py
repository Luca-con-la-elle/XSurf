"""The slab of a surface (hkl): cell, planes, stacking, terminations, layers,
vacuum, supercell, rattle, k-point grids, and the checks on the result.

Physics and conventions: docs/slab_generation.md (the section numbers below
refer to it). Decisions of the user (2026-12-14): Miller indices on the
CONVENTIONAL cell; the 1x1 cell is the PRIMITIVE surface cell, Gauss-reduced,
with the angle between u and v in 90-120 degrees (120 for hexagonal nets); a layer
is the smallest stoichiometric block of atomic planes; symmetric slab, every
atom free; the supercell is rattled on the outer layers, the same way on the
two faces. ASE (cells, atoms) and spglib (symmetry) only, no pymatgen
(user, 2026-12-14: it would only give u and v, and not reliably).

The steps, for a structure (config.Structure) and indices (h, k, l):
 1. conventional_cell: the cell the indices refer to;
 2. primitive_miller: the same plane, with indices on the primitive vectors;
 3. lattice_basis: three integer vectors on the primitive cell, two in the
    plane and one (w) with w . p = 1, i.e. one plane spacing above it
    (the extended-Euclid algorithm of ase.build.general_surface);
 4. gauss_reduce + canonical_basis: the two shortest in-plane vectors (section 6),
    angle 90-120 degrees, u x v along +G_hkl;
 5. orient: the oriented bulk cell (u, v, w), its planes (find_planes), their
    types and stacking letters (section 8), the terminations (section 9);
 6. build_slab: N layers from a termination, c perpendicular, vacuum, centred,
    rotated so that u is along x and the surface normal along z; supercell;
 7. check_slab: the checks of section 7 on the result (a failure is a bug of
    XSurf, not an error of the input);
 8. rattle (supercell, section 11), kpoint_grids (PLAN.md, section 2).

Who uses this module: workflow.py (build_slab, oriented_bulk, kpoint_grids,
rattle, rattle_modes, repeat), cli.cmd_show (report, rattle_modes), output.py
(build_slab, repeat, face_exchange, face_involution).
"""

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, gcd

import numpy as np
import spglib
import spglib.error
from ase.build.general_surface import ext_gcd
from ase.cell import Cell

from .config import ConfigError, element_of, start_moments
from .kpoints import check_grid, reciprocal_vectors
from .lattice import CENTRING, PRIMITIVE, conventional_parameters, volume
from .structure import build_atoms, labels, make_atoms

# Two atoms are in the same plane if their heights differ by less than this (Angstrom).
PLANE_TOL = 0.01
# Two lateral positions (fractions of u, v) are the same if they differ by less than this.
SITE_TOL = 1e-3
# Integer coefficients, orthogonality, lengths: numerical noise allowed (Angstrom-like units).
LATTICE_TOL = 1e-6
# Seed of the random displacements of the first rattle (the k-th: RATTLE_SEED + k - 1): fixed, so that the replay of the
# daemon writes the same input every time (docs/slab_generation.md, section 11).
RATTLE_SEED = 20261214
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# spglib >= 2.5: errors as exceptions (SpglibError), not a None result; the
# old behaviour is deprecated. face_exchange catches the exception.
spglib.error.OLD_ERROR_HANDLING = False
# Most primitive periods searched for the stacking period (find_stacking): fcc(111)
# repeats after 3, fcc(100) after 2; high-index faces may need many more.
MAX_STACKING = 24


# ------------------------------------------------------------ 1-2. the plane

def conventional_cell(structure):
    """The cell on which the Miller indices are given: the conventional cell
    of the lattice (lattice.conventional_parameters, the same orientation as
    lattice.primitive_vectors, so primitive = CENTRING @ conventional), or the
    user's cell_vectors. Rows, Angstrom. Used by orient and check_slab."""
    if structure.cell_vectors is not None:
        return np.array(structure.cell_vectors, float)
    return Cell.fromcellpar(conventional_parameters(structure.bravais, structure.parameters)).array


# surface.miller_cell: its vectors are written on the primitive ones with
# coefficients that are multiples of 1/MILLER_FRACTION (centred lattices and
# magnetic cells: halves, thirds, quarters, ...), within MILLER_TOL.
MILLER_FRACTION, MILLER_TOL = 24, 0.01


def miller_reference(structure, primitive, miller_cell=None):
    """The cell on which the Miller indices are given: conventional_cell, or the
    user's surface.miller_cell (user, 2026-12-21). The latter is for a magnetic
    cell: "structure" is then the repeat of the MAGNETIC lattice, with both spin
    directions in it, whose axes may not be the crystallographic ones: NiO,
    antiferromagnetic along [111], has the primitive vectors (1, 1/2, 1/2)a, ...,
    on which the cubic (001) is (1, 1, 2). miller_cell gives the cubic a, b, c, in
    the same Cartesian frame as "structure".
    Its vectors are replaced by the nearest rational combinations of the primitive
    ones, so that a small distortion or rounding of the relaxed magnetic cell does
    not turn (001) into a plane with huge indices. ConfigError if one is not such
    a combination: another crystal, or another orientation. Used by orient."""
    if miller_cell is None:
        return conventional_cell(structure)
    exact = np.asarray(miller_cell, float) @ np.linalg.inv(primitive)
    rational = np.round(exact * MILLER_FRACTION) / MILLER_FRACTION
    if np.abs(exact - rational).max() > MILLER_TOL or abs(np.linalg.det(rational)) < 1e-6:
        raise ConfigError("surface.miller_cell: its vectors must be simple fractions of the "
                          "lattice vectors of structure, in the same Cartesian frame; on the "
                          f"primitive vectors they are {np.round(exact, 4).tolist()}")
    return rational @ primitive


def plane_normal(conventional, hkl):
    """G_hkl = h b1 + k b2 + l b3, with b the reciprocal vectors of the
    conventional cell (2 pi included), 1/Angstrom. Used by orient and check_slab."""
    return np.asarray(hkl, float) @ reciprocal_vectors(conventional)


def primitive_miller(hkl, conventional, primitive):
    """The indices of the same planes on the primitive vectors, as coprime
    integers. With T = primitive @ conventional^-1 (rows: each primitive vector
    as a combination of the conventional ones), a_prim_i . G = 2 pi (T @ hkl)_i,
    so p is proportional to T @ hkl. T has rational entries (halves for the
    centred lattices): Fraction makes them exact, the common denominator and the
    gcd make p the smallest integer vector in the same direction (same sign: the
    top face stays (hkl)). Used by orient."""
    t = primitive @ np.linalg.inv(conventional)
    values = [Fraction(float(x)).limit_denominator(1000) for x in t @ np.asarray(hkl, float)]
    denominator = int(np.lcm.reduce([f.denominator for f in values]))
    integers = [int(f * denominator) for f in values]
    divisor = gcd(gcd(integers[0], integers[1]), integers[2])
    return tuple(n // divisor for n in integers)


# ------------------------------------------------------------- 3. the lattice

def lattice_basis(p, primitive):
    """Three integer vectors (rows of coefficients on the primitive vectors):
    c1, c2 in the plane (c . p = 0) and c3 with c3 . p = 1, a basis of the
    lattice (|det| = 1). The algorithm of ase.build.general_surface.build
    (extended Euclid, ext_gcd(a, b) = (x, y) with a x + b y = gcd(a, b)):
    - c1 = (g, -p' h, -q h) with g = p' k + q l = gcd(k, l), and c2 = (0, l, -k)/g
      are orthogonal to p = (h, k, l) by construction;
    - c3 = (b, a p', a q) with a g + b h = gcd(g, h) = 1 gives c3 . p = 1;
    - the choice of p', q (shifted by multiples of (l, -k)) makes c1 as
      perpendicular to c2 as possible (only cosmetics: gauss_reduce follows).
    Two fixes to ASE: one non-zero index is treated apart (ext_gcd(0, 0)), and
    c3 is turned when ext_gcd returns gcd = -1 (h < 0): c3 . p = +1 always.
    Checked on every coprime p with indices in -7..7 (tests/test_slab.py).
    Used by orient."""
    h, k, l = p
    nonzero = [i for i in range(3) if p[i] != 0]
    if len(nonzero) == 1:
        i = nonzero[0]
        others = [j for j in range(3) if j != i]
        unit = np.eye(3, dtype=int)
        return unit[others[0]], unit[others[1]], unit[i] * int(np.sign(p[i]))
    a1, a2, a3 = primitive
    pp, q = ext_gcd(k, l)
    k1 = np.dot(pp * (k * a1 - h * a2) + q * (l * a1 - h * a3), l * a2 - k * a3)
    k2 = np.dot(l * (k * a1 - h * a2) - k * (l * a1 - h * a3), l * a2 - k * a3)
    if abs(k2) > LATTICE_TOL:
        i = -int(round(k1 / k2))
        pp, q = pp + i * l, q - i * k
    a, b = ext_gcd(pp * k + q * l, h)
    c1 = np.array((pp * k + q * l, -pp * h, -q * h))
    c2 = np.array((0, l, -k)) // abs(gcd(l, k))
    c3 = np.array((b, a * pp, a * q))
    if c3 @ np.array(p) < 0:
        c3 = -c3
    return c1, c2, c3


def gauss_reduce(cu, cv, primitive):
    """Lagrange-Gauss reduction (docs/slab_generation.md, section 6) of the 2D
    lattice spanned by cu, cv (integer coefficients on the primitive vectors):
      1. |u| <= |v|;  2. v <- v - m u, m = round(u . v / u . u);
      3. if now |v| < |u|, swap and go back to 2; otherwise stop.
    The result: u the shortest lattice vector of the plane, v the shortest one
    not parallel to u, 60 <= angle <= 120 degrees. Working on the integer
    coefficients keeps the vectors exactly on the lattice. Used by orient."""
    def length2(c):
        x = c @ primitive
        return x @ x
    cu, cv = np.array(cu), np.array(cv)
    if length2(cu) > length2(cv):
        cu, cv = cv, cu
    while True:
        u, v = cu @ primitive, cv @ primitive
        m = int(np.floor(u @ v / (u @ u) + 0.5))      # nearest integer (ties: up)
        cv = cv - m * cu
        if length2(cv) < length2(cu) * (1 - 1e-12):
            cu, cv = cv, cu
        else:
            return cu, cv


def canonical_basis(cu, cv, primitive, normal):
    """The convention of XSurf (the user's, 2026-12-14): after gauss_reduce the
    angle is 60-120 degrees; if it is below 90 (u . v > 0), v -> -v gives
    180 - angle, so 90-120 (hexagonal nets: 120, as ibrav = 4 of pw.x).
    Then, if u x v points against the normal G_hkl, u and v are swapped (the
    angle stays): the top face is (hkl). Used by orient."""
    u, v = cu @ primitive, cv @ primitive
    if u @ v > LATTICE_TOL * (u @ u):
        cv = -cv
        v = -v
    if np.cross(u, v) @ normal < 0:
        cu, cv = cv, cu
    return cu, cv


# ---------------------------------------------- 5. oriented cell, planes, stacking

@dataclass(frozen=True)
class Plane:
    """An atomic plane of the oriented bulk cell (one period along w).
    Made by find_planes; read by build_slab and report."""
    index: int             # 0, 1, ... from the bottom of the period
    height: float          # Angstrom above the bottom of the period (along the normal)
    atoms: tuple           # ((symbol, x, y), ...): lateral positions in fractions of u, v, mod 1
    kind: int              # 0, 1, ...: same kind = same motif up to an in-plane translation
    letter: str            # A, B, C, ...: lateral position of the motif (the stacking)

    @property
    def composition(self):
        """e.g. "Au" or "ClNa": the atoms of the plane in the 1x1 cell."""
        symbols = [s for s, _, _ in self.atoms]
        # a tag ends with a digit or a sign: "Cr1x2", not "Cr12", for two Cr1
        return "".join(s + (f"{'x' if not s.isalpha() else ''}{symbols.count(s)}"
                            if symbols.count(s) > 1 else "") for s in sorted(set(symbols)))


@dataclass(frozen=True)
class Oriented:
    """The bulk described in a cell with two vectors in the plane (section 5).
    Made by orient; used by build_slab, oriented_bulk, check_slab, report."""
    hkl: tuple             # the user's indices (conventional cell)
    p: tuple               # the same plane on the primitive cell
    primitive: np.ndarray  # bulk primitive vectors (rows, Angstrom, user's frame)
    coefficients: np.ndarray  # rows cu, cv, cw: integer coefficients on `primitive`
    normal: np.ndarray     # unit vector along G_hkl (user's frame)
    spacing: float         # w . normal = V_prim / A: one period along the normal, Angstrom
    symbols: tuple         # the atoms of the basis (tags or elements: structure.labels) ...
    fractions: np.ndarray  # ... in fractions of (u, v, w); the third may be slightly < 0 (a plane at 0)
    plane_of_atom: tuple   # plane index of each atom (in `planes`)
    planes: tuple          # Plane of ONE period (w), from the bottom: what a layer and a termination count
    stacking: tuple        # Plane of the stacking period (repeats periods, letters A, B, C...)
    repeats: int | None    # periods in the stacking period (fcc(111): 3); None: > MAX_STACKING
    rotation: np.ndarray   # rows e1, e2, e3: u along x, the normal along z (build_slab)
    moments: dict = field(default_factory=dict)   # tag -> starting moment (config.start_moments)

    @property
    def tagged(self):
        """Some atom is written with a tag: only then the moments enter the
        symmetry (magnetic_operations, surface_groups)."""
        return any(element_of(s) != s for s in self.symbols)

    @property
    def vectors(self):
        """u, v, w (rows, Angstrom, user's frame)."""
        return self.coefficients @ self.primitive

    @property
    def area(self):
        """|u x v|, Angstrom^2: the area of the 1x1 surface cell."""
        u, v, _ = self.vectors
        return float(np.linalg.norm(np.cross(u, v)))

    @property
    def gamma(self):
        """Angle between u and v, degrees."""
        u, v, _ = self.vectors
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


def _wrap(x):
    """x mod 1, with values within SITE_TOL of 1 taken as 0 (noise)."""
    x = np.mod(x, 1.0)
    return np.where(x > 1 - SITE_TOL, 0.0, x)


def _motif(atoms):
    """Sorted, rounded ((symbol, x, y), ...) mod 1: the exact lateral motif of a plane."""
    return tuple(sorted((s, round(float(_wrap(x)), 4) % 1.0, round(float(_wrap(y)), 4) % 1.0)
                        for s, x, y in atoms))


def _canonical(atoms):
    """(key, anchor) of a plane: the motif translated so that one atom of the
    first species (alphabetical) is at (0, 0), the smallest of these choices
    (key); anchor = the position of that atom. Two planes have the same key iff
    they are the same motif up to an in-plane translation (the same kind), and
    the anchor tells where the motif sits (its stacking letter). Used by find_planes."""
    first = min(s for s, _, _ in atoms)
    best = None
    for s0, x0, y0 in atoms:
        if s0 != first:
            continue
        key = _motif([(s, x - x0, y - y0) for s, x, y in atoms])
        anchor = (round(float(_wrap(x0)), 4) % 1.0, round(float(_wrap(y0)), 4) % 1.0)
        if best is None or (key, anchor) < best:
            best = (key, anchor)
    return best


def _same_site(a, b):
    """Two lateral positions (fractions) are the same modulo the 2D lattice."""
    d = np.subtract(a, b)
    d -= np.round(d)
    return bool(np.all(np.abs(d) < SITE_TOL))


def one_period(fractions, spacing):
    """The fractions of the basis atoms on (u, v, w) with the third in one
    period: f3 mod 1, and a plane just below the top of the period moved to
    the bottom (f3 - 1, slightly negative), so that every plane is found once.
    Used by orient."""
    fractions = np.array(fractions, float)
    fractions[:, 2] = np.mod(fractions[:, 2], 1.0)
    fractions[fractions[:, 2] * spacing > spacing - PLANE_TOL, 2] -= 1.0
    return fractions


def find_stacking(w_lateral):
    """The stacking period in primitive periods: the smallest m with m times
    the lateral shift of w a lattice vector of the plane (m w_lateral integer),
    i.e. after m periods the planes are back above the first one.
    fcc(111): w_lateral = (1/3, 2/3) -> 3 (ABC); fcc(100): 2 (AB).
    None if m > MAX_STACKING. Used by orient."""
    for m in range(1, MAX_STACKING + 1):
        x = m * np.asarray(w_lateral)
        if np.all(np.abs(x - np.round(x)) < SITE_TOL):
            return m
    return None


def _letter(n):
    """A, B, ..., Z, then A1, B1, ... (high-index faces have many lateral sites)."""
    return LETTERS[n % 26] + (str(n // 26) if n >= 26 else "")


def find_planes(symbols, fractions, w_lateral, spacing):
    """The atomic planes of the atoms given (section 8).

    symbols, fractions: the atoms, fractions (f1, f2, f3) of (u, v, w), f3
    from one_period (+ j for the copies in period j);
    w_lateral: the in-plane part of w in fractions of (u, v);
    spacing: w . normal (Angstrom).
    Heights z = f3 * spacing; atoms closer than PLANE_TOL in z are one plane.
    Lateral position of an atom: (f1 + f3 a, f2 + f3 b) mod 1, with
    w_lateral = (a, b). Kind: by _canonical key; letter: by anchor position,
    letters in order of first appearance from the bottom.
    Returns (plane index of each atom, planes). Used by orient."""
    fractions = np.asarray(fractions, float)
    order = np.argsort(fractions[:, 2])
    groups, last = [], None
    for i in order:
        z = fractions[i, 2] * spacing
        if last is None or z - last > PLANE_TOL:
            groups.append([])
        groups[-1].append(i)
        last = z
    plane_of_atom = [0] * len(symbols)
    planes, keys, anchors = [], [], []
    for index, group in enumerate(groups):
        atoms = []
        for i in group:
            plane_of_atom[i] = index
            f1, f2, f3 = fractions[i]
            atoms.append((symbols[i], f1 + f3 * w_lateral[0], f2 + f3 * w_lateral[1]))
        key, anchor = _canonical(atoms)
        kind = keys.index(key) if key in keys else len(keys)
        if kind == len(keys):
            keys.append(key)
        letter = next((_letter(j) for j, a in enumerate(anchors) if _same_site(a, anchor)), None)
        if letter is None:
            letter = _letter(len(anchors))
            anchors.append(anchor)
        height = float(np.mean([fractions[i, 2] for i in group]) * spacing)
        planes.append(Plane(index, height, _motif(atoms), kind, letter))
    return tuple(plane_of_atom), tuple(planes)


def orient_config(config):
    """orient for a run: its structure, Miller indices (and their cell) and
    starting moments. Used by workflow.Replay, output.text, cli.cmd_show."""
    return orient(config.structure, config.surface.miller, config.surface.miller_cell,
                  start_moments(config))


def orient(structure, hkl, miller_cell=None, moments=None):
    """The oriented bulk cell of surface hkl (steps 1-5 of the module docstring).
    miller_cell: miller_reference; moments: config.start_moments.
    Tags are different species here: with a magnetic cell the planes, the
    surface cell and the stacking are those of the MAGNETIC crystal (Cr(001):
    planes Cr1 and Cr2 in turn, two kinds).
    Used by orient_config."""
    bulk = build_atoms(structure)
    primitive = bulk.cell.array
    conventional = miller_reference(structure, primitive, miller_cell)
    normal_g = plane_normal(conventional, hkl)
    normal = normal_g / np.linalg.norm(normal_g)
    p = primitive_miller(hkl, conventional, primitive)
    c1, c2, c3 = lattice_basis(p, primitive)
    cu, cv = canonical_basis(*gauss_reduce(c1, c2, primitive), primitive, normal_g)
    u, v = cu @ primitive, cv @ primitive
    # w: the out-of-plane vector, with its in-plane part made as short as
    # possible (subtract the nearest lattice vector of the plane): the same
    # lattice, a less skewed cell
    w = c3 @ primitive
    lateral = np.linalg.lstsq(np.array([u, v]).T, w - (w @ normal) * normal, rcond=None)[0]
    cw = c3 - int(np.floor(lateral[0] + 0.5)) * cu - int(np.floor(lateral[1] + 0.5)) * cv
    coefficients = np.array([cu, cv, cw])
    vectors = coefficients @ primitive
    w = vectors[2]
    spacing = float(w @ normal)
    w_lateral = np.linalg.lstsq(np.array([u, v]).T, w - spacing * normal, rcond=None)[0]
    symbols = labels(bulk)
    fractions = one_period(bulk.positions @ np.linalg.inv(vectors), spacing)
    # the stacking: the atoms of `repeats` periods (copies shifted by w); the
    # planes of the first period are the first ones, with the same letters
    repeats = find_stacking(w_lateral)
    m = repeats or MAX_STACKING
    copies = np.concatenate([fractions + [0.0, 0.0, j] for j in range(m)])
    plane_of_copy, stacking = find_planes(symbols * m, copies, w_lateral, spacing)
    n_basis = len(symbols)
    plane_of_atom = plane_of_copy[:n_basis]
    planes = stacking[:max(plane_of_atom) + 1]
    e1 = u / np.linalg.norm(u)
    rotation = np.array([e1, np.cross(normal, e1), normal])
    return Oriented(tuple(hkl), p, primitive, coefficients, normal, spacing, tuple(symbols),
                    fractions, plane_of_atom, planes, stacking, repeats, rotation, dict(moments or {}))


# ------------------------------------------------- terminations and layers (section 9)

def _sequence(oriented, start):
    """(kind, spacing to the next plane) of the planes of one period from `start`."""
    planes = oriented.planes
    n = len(planes)
    out = []
    for j in range(n):
        a = planes[(start + j) % n]
        b = planes[(start + j + 1) % n]
        gap = b.height - a.height + (oriented.spacing if (start + j + 1) % n == 0 else 0.0)
        if n == 1:
            gap = oriented.spacing
        out.append((a.kind, round(gap, 3)))
    return tuple(out)


def terminations(oriented):
    """The distinct terminations: lists of equivalent plane indices. Two
    starting planes are equivalent if the slab grows the same way from both:
    the same kinds of planes at the same distances (letters are ignored: a
    lateral translation does not change the surface). Used by report and layer_planes."""
    groups = {}
    for start in range(len(oriented.planes)):
        groups.setdefault(_sequence(oriented, start), []).append(start)
    return list(groups.values())


def _moment_sequence(oriented, start, sign):
    """_sequence with every tag replaced by its element and starting moment times
    `sign`: what a termination is physically. sign -1: every spin reversed."""
    def physical(tag):
        moment = np.atleast_1d(oriented.moments.get(tag, 0.0)) * sign + 0.0      # + 0.0: no -0
        return f"{element_of(tag)} {np.round(moment, 6).tolist()}"
    planes = oriented.planes
    keys = [_canonical([(physical(s), x, y) for s, x, y in p.atoms])[0] for p in planes]
    gaps = [gap for _, gap in _sequence(oriented, start)]
    return tuple((keys[(start + j) % len(planes)], gaps[j]) for j in range(len(planes)))


def surface_groups(oriented):
    """terminations, with those of the same surface energy joined: also the
    ones that differ only by the reversal of EVERY spin (time reversal, the same
    energy without a magnetic field). Cr(001) antiferromagnetic: [[0], [1]], ends
    on Cr1 (up) or Cr2 (down), one surface: [[0, 1]]. A ferrimagnet keeps its
    terminations apart. Without tags: terminations. Used by report and output.text."""
    groups = terminations(oriented)
    if not oriented.tagged:
        return groups
    joined = []
    for group in groups:
        both = [_moment_sequence(oriented, group[0], sign) for sign in (1, -1)]
        same = next((j for j in joined if j[0] in both), None)
        if same is None:
            joined.append((both[0], list(group)))
        else:
            same[1].extend(group)
    return [sorted(group) for _, group in joined]


def _counts(symbols):
    """{element: number of atoms}: tags are counted with their element, so that a
    layer and the stoichiometry are chemical (user, 2026-12-21)."""
    out = {}
    for s in symbols:
        element = element_of(s)
        out[element] = out.get(element, 0) + 1
    return out


def layer_planes(oriented, termination):
    """How many consecutive planes, from `termination`, make one layer: the
    smallest block with the bulk composition (counts proportional to the
    bulk's). An element: 1, also when its planes carry different tags (user,
    2026-12-21: Cr(001) antiferromagnetic counts one plane as a layer; N odd
    has the same spin on both faces, N even opposite ones). Used by build_slab and report."""
    n = len(oriented.planes)
    if not 0 <= termination < n:
        raise ConfigError(f"surface.termination = {termination}: the planes of one period are "
                          f"0..{n - 1}; see `XSurf show`")
    bulk = _counts(oriented.symbols)
    total_bulk = sum(bulk.values())
    block = {}
    for k in range(1, n + 1):
        plane = oriented.planes[(termination + k - 1) % n]
        for s, _, _ in plane.atoms:
            block[element_of(s)] = block.get(element_of(s), 0) + 1
        total = sum(block.values())
        if set(block) == set(bulk) and all(block[s] * total_bulk == bulk[s] * total for s in bulk):
            return k
    return n                                      # not reached: a whole period is the bulk


# ------------------------------------------------------------ 6. the slab

def build_slab(oriented, termination, n_layers, vacuum, supercell=(1, 1)):
    """The slab: n_layers layers (layer_planes planes each) from plane
    `termination` of the period, `vacuum` Angstrom between the outermost atoms
    of two images, centred in c. Frame: u along x, the normal along z (rotation
    of Oriented), c = (0, 0, thickness + vacuum). Atoms tagged with their plane,
    1 = bottom. supercell (s1, s2): the 1x1 repeated. Checked by check_slab
    (RuntimeError if a check fails). info: hkl, termination, layers, planes per
    layer, vacuum, supercell, rotation, shift (z added to centre the slab).
    Used by cli.cmd_show and workflow.Replay.start."""
    if n_layers < 1 or vacuum < 0:
        raise ConfigError(f"a slab needs at least 1 layer and vacuum >= 0 (got {n_layers}, {vacuum})")
    per_layer = layer_planes(oriented, termination)
    n_planes = len(oriented.planes)
    vectors = oriented.vectors
    symbols, positions, tags = [], [], []
    for j in range(n_layers * per_layer):
        period, plane = divmod(termination + j, n_planes)
        for i, s in enumerate(oriented.symbols):
            if oriented.plane_of_atom[i] == plane:
                f = oriented.fractions[i] + np.array([0.0, 0.0, period])
                symbols.append(s)
                positions.append(f @ vectors)
                tags.append(j + 1)
    rotation = oriented.rotation
    positions = np.array(positions) @ rotation.T
    u, v = vectors[0] @ rotation.T, vectors[1] @ rotation.T
    z = positions[:, 2]
    thickness = float(z.max() - z.min())
    c = thickness + vacuum
    shift = c / 2 - (z.max() + z.min()) / 2
    positions[:, 2] += shift
    cell = np.array([u, v, [0.0, 0.0, c]])
    cell[np.abs(cell) < 1e-12] = 0.0
    slab = make_atoms(symbols, positions=positions, cell=cell, pbc=True, tags=tags)
    if oriented.tagged and oriented.moments:
        # the starting moments, for magnetic_operations (pw.x gets them by species)
        slab.set_array("moment", np.array([oriented.moments[s] for s in symbols], float))
    slab.wrap()
    slab.info.update(hkl=oriented.hkl, termination=termination, layers=n_layers,
                     planes_per_layer=per_layer, vacuum=float(vacuum), supercell=(1, 1),
                     rotation=rotation, shift=float(shift))
    problems = [f"{name}: {detail}" for name, ok, detail in check_slab(slab, oriented) if not ok]
    if problems:
        raise RuntimeError("XSurf bug, the slab fails its checks: " + "; ".join(problems))
    if tuple(supercell) != (1, 1):
        slab = repeat(slab, supercell)
    return slab


def repeat(slab, supercell):
    """The slab repeated s1 x s2 in the plane (tags and info kept)."""
    s1, s2 = supercell
    big = slab.repeat((s1, s2, 1))
    big.info.update(slab.info, supercell=(s1, s2))
    return big


def oriented_bulk(oriented):
    """The oriented bulk cell (u, v, w), rotated as the slab (u along x, the
    normal along z; w oblique), with the atoms of the basis: the bulk reference
    of the surface energy (docs/surface_energy.md, section 2).
    Used by workflow.Replay (step 0_bulk) and cli.cmd_show."""
    rotation = oriented.rotation
    cell = oriented.vectors @ rotation.T
    cell[np.abs(cell) < 1e-12] = 0.0
    atoms = make_atoms(oriented.symbols, scaled_positions=np.mod(oriented.fractions, 1.0),
                       cell=cell, pbc=True)
    atoms.info.update(hkl=oriented.hkl, rotation=rotation)
    return atoms


# ------------------------------------------------------------ 7. the checks

def check_slab(slab, oriented):
    """The checks of docs/slab_generation.md, section 7, on a 1x1 slab not yet
    relaxed nor rattled. Returns [(name, passed, detail), ...]. Independent of
    how the slab was made: only the user's bulk (oriented.primitive, symbols,
    the conventional cell through G_hkl) and the slab itself.
    Used by build_slab (raises on failure) and report."""
    out = []
    rotation = slab.info["rotation"]
    primitive = oriented.primitive
    a1, a2, c = slab.cell.array
    back = np.array([a1, a2]) @ rotation                  # u, v in the user's frame
    normal_back = np.array([0.0, 0.0, 1.0]) @ rotation    # the slab's z in the user's frame
    g = oriented.normal
    # 1. normal: u x v along +G_hkl
    cross = np.cross(back[0], back[1])
    ok = np.allclose(cross / np.linalg.norm(cross), g, atol=1e-8) and np.allclose(normal_back, g, atol=1e-8)
    out.append(("normal along +G_hkl", ok, f"n = {np.round(g, 4).tolist()}"))
    # 2. u, v are lattice vectors in the plane
    coefficients = back @ np.linalg.inv(primitive)
    integer = np.allclose(coefficients, np.round(coefficients), atol=LATTICE_TOL)
    in_plane = np.allclose(back @ g, 0, atol=LATTICE_TOL)
    out.append(("u, v lattice vectors in the plane", bool(integer and in_plane),
                f"coefficients {np.round(coefficients).astype(int).tolist()}"))
    # 3. primitive surface cell: area = V_prim / d, d = 2 pi / |sum p_i b_i|
    d = 2 * np.pi / np.linalg.norm(np.asarray(oriented.p, float) @ reciprocal_vectors(primitive))
    area = float(np.linalg.norm(np.cross(a1, a2)))
    expected = volume(primitive) / d
    out.append(("1x1 cell is primitive", bool(abs(area - expected) < 1e-6 * expected),
                f"area {area:.4f} A^2, V_prim/d = {expected:.4f} A^2, d = {d:.4f} A"))
    # 4. c perpendicular, vacuum as asked
    z = slab.positions[:, 2]
    perpendicular = np.allclose(c[:2], 0, atol=LATTICE_TOL) and abs(a1[2]) < LATTICE_TOL and abs(a2[2]) < LATTICE_TOL
    vacuum = c[2] - (z.max() - z.min())
    out.append(("c perpendicular, vacuum", bool(perpendicular and abs(vacuum - slab.info["vacuum"]) < 1e-6),
                f"vacuum {vacuum:.4f} A"))
    # 5. atoms on bulk sites (up to one translation), bulk composition
    basis = np.mod(build_frac(oriented), 1.0)
    symbols = labels(slab)
    user = (slab.positions - [0, 0, slab.info["shift"]]) @ rotation
    on_sites = False
    for b0 in range(len(oriented.symbols)):
        if oriented.symbols[b0] != symbols[0]:
            continue
        origin = user[0] - basis[b0] @ primitive
        rel = (user - origin) @ np.linalg.inv(primitive)
        on_sites = all(any(oriented.symbols[b] == s and _same_site3(rel[i], basis[b])
                           for b in range(len(oriented.symbols)))
                       for i, s in enumerate(symbols))
        if on_sites:
            break
    bulk, mine = _counts(oriented.symbols), _counts(symbols)
    ratio = sum(mine.values()) / sum(bulk.values())
    stoichiometric = set(bulk) == set(mine) and all(abs(mine[s] - ratio * bulk[s]) < 1e-9 for s in bulk)
    out.append(("atoms on bulk sites, bulk composition", bool(on_sites and stoichiometric),
                f"{len(symbols)} atoms"))
    # 6. the oriented cell is a basis of the lattice (|det| = 1)
    det = round(abs(np.linalg.det(oriented.coefficients)))
    out.append(("oriented cell (u, v, w) = a primitive cell", det == 1,
                f"w . n = {oriented.spacing:.4f} A = d"))
    return out


def build_frac(oriented):
    """Fractions of the basis atoms on the PRIMITIVE vectors (for check_slab)."""
    positions = oriented.fractions @ oriented.vectors
    return positions @ np.linalg.inv(oriented.primitive)


def _same_site3(a, b):
    d = np.asarray(a) - np.asarray(b)
    d -= np.round(d)
    return bool(np.all(np.abs(d) < 1e-5))


# ------------------------------------------------------------ 8. symmetry, rattle, k

def magnetic_operations(slab, symprec=1e-3):
    """(rotations, translations) of the symmetry of a slab from spglib, in
    fractional coordinates; None if spglib finds none.

    A slab with tags (array "moment", build_slab): the magnetic space group of
    the starting moments (spglib.get_magnetic_symmetry), operations combined with
    time reversal included. Time reversal turns every spin and leaves the energy
    and the forces as they are, so two faces that differ only by the direction of
    ALL their spins are the same surface: Cr(001) antiferromagnetic with N even
    (one face up, the other down). Moments: numbers (collinear, no spin-orbit:
    the spins do not follow the rotations of space, is_axial False) or axial vectors
    (noncollinear with spin-orbit). In collinear pw.x does not use the operations
    with time reversal: the relax starts symmetric and stays so up to noise.
    Without tags: the space group (spglib.get_symmetry). Used by face_exchange and
    face_involution."""
    cell = (slab.cell.array, slab.get_scaled_positions(), slab.numbers)
    try:
        if slab.has("moment"):
            moments = slab.get_array("moment")
            found = spglib.get_magnetic_symmetry((*cell, moments), symprec=symprec,
                                                 is_axial=moments.ndim == 2)
        else:
            found = spglib.get_symmetry(cell, symprec=symprec)
    except spglib.error.SpglibError:
        return None
    return None if found is None else (found["rotations"], found["translations"])


def face_exchange(slab, symprec=1e-3):
    """A symmetry operation of the slab that exchanges its two faces (rotation
    with z -> -z: an inversion, a mirror parallel to the surface or a 2-fold
    axis in the plane), from spglib, as (R, t): R Cartesian 3x3, t fractional.
    None if the two faces are not equivalent (then sigma from the slab is the
    average of two different faces: a note in the results).
    Used by report and output.py (the note on inequivalent faces); the rattle
    needs more: face_involution. Tags: magnetic_operations."""
    lattice = slab.cell.array
    operations = magnetic_operations(slab, symprec)
    if operations is None:
        return None
    to_cart = lattice.T                                  # columns a1, a2, a3
    for r, t in zip(*operations):
        cartesian = to_cart @ r @ np.linalg.inv(to_cart)
        if cartesian[2, 2] < -0.999:
            return cartesian, t
    return None


def face_involution(slab, symprec=1e-3):
    """A face-exchange operation S (z -> -z) of the slab with S^2 = identity in
    the slab's OWN cell (2026-12-16), as (R Cartesian 3x3, t fractional), or None.

    In fractional coordinates S x = r x + t, so S^2 x = r r x + r t + t: S is an
    involution if r r = 1 and r t + t is a lattice vector of this cell. Only
    then does S do nothing but exchange the faces: its orbits are {top atom,
    bottom atom}. An operation with S^2 != 1 also maps a face onto ITSELF (S^2 is
    an operation inside each face), and a rattle symmetrized with it imposes
    that symmetry on each face: on Si(001) 2x2 the 90-degree rotoinversion of
    the odd slabs (S^2 = C2 about z) gave no dimers for N = 1 mod 4 (in-plane
    displacements projected away) and flat dimers for N = 3 mod 4, while the
    inversion of the even slabs gave the buckled dimers (prove_XSurf/Si_001).
    Preference: inversion, then the mirror parallel to the surface, then a
    2-fold axis in the plane (all involutions). Used by rattle and
    rattle_modes (workflow, step 3); face_exchange (any operation) says only
    whether the faces are the same surface. Tags: magnetic_operations (S^2 = 1 holds
    for the spins too: time reversal twice is nothing)."""
    lattice = slab.cell.array
    operations = magnetic_operations(slab, symprec)
    if operations is None:
        return None
    to_cart = lattice.T                                  # columns a1, a2, a3
    found = {}
    for r, t in zip(*operations):
        cartesian = to_cart @ r @ np.linalg.inv(to_cart)
        if cartesian[2, 2] > -0.999 or not np.array_equal(r @ r, np.eye(3, dtype=int)):
            continue
        square = r @ t + t                               # the translation of S^2
        if np.abs(square - np.round(square)).max() > symprec:
            continue
        if np.allclose(cartesian, -np.eye(3), atol=1e-6):
            rank = 0                                     # inversion
        elif np.allclose(cartesian, np.diag([1.0, 1.0, -1.0]), atol=1e-6):
            rank = 1                                     # mirror parallel to the surface
        else:
            rank = 2                                     # 2-fold axis in the plane
        found.setdefault(rank, (cartesian, t))
    return found[min(found)] if found else None


# Tolerances (Angstrom) tried in order to find the symmetry of a RELAXED slab
# (relaxed_operation): exact within the noise of a relax. The last ones matter when
# pw.x does not impose the operation (an antiferromagnet with nspin = 2:
# magnetic_operations), so that the two faces are images only up to the
# convergence of the forces; two really different faces differ by far more.
SYMMETRY_TOLS = (1e-3, 1e-2, 0.05)


def relaxed_operation(find, slab):
    """find (face_involution or face_exchange) on a relaxed slab, with the first of
    SYMMETRY_TOLS that gives an operation; None if none does. Used by
    rattle_modes and rattle."""
    return next((found for tol in SYMMETRY_TOLS if (found := find(slab, tol)) is not None), None)


def rattle_modes(slab):
    """Which faces the rattles of a supercell move (user, 2026-12-21), by the symmetry
    of the slab (a supercell, ideal or relaxed):
      ("both",)          the faces are images through an involution: both move, as
                         images of each other, and the slab has the same reconstruction
                         twice; its energy gain is that of TWO faces;
      ("top", "bottom")  the faces are different surfaces (Si(111) or hcp(10-10) with N
                         odd, GaAs(001)): they may reconstruct differently, so one face
                         at a time, and the gain is that of ONE face;
      ("top",)           equivalent faces without an involution (GaAs(110) with N even: only
                         a glide): they cannot be moved as images without imposing a
                         symmetry inside a face (face_involution), and the bottom one
                         would give the same: one face.
    Used by workflow.Replay.reconstruction and cli.cmd_show."""
    if relaxed_operation(face_involution, slab) is not None:
        return ("both",)
    if relaxed_operation(face_exchange, slab) is not None:
        return ("top",)
    return ("top", "bottom")


def rattle(slab, amplitude, layers, seed=RATTLE_SEED, face="both"):
    """The slab (a supercell) with the atoms of its outer `layers` layers displaced at
    random (|d| <= amplitude, Angstrom; docs/slab_generation.md, section 11). Returns
    the new slab. Used by workflow.Replay.reconstruction (step 3).
    face: one of rattle_modes(slab).

    - Layers per face: min(layers, N // 2), at least 1 (N = 1: the only layer).
    - Random vectors from `seed`: the same result at every replay.
    - "both": S (r -> R r + t, S^2 = 1, face_involution) maps each top atom i on the
      bottom atom S i: d(i) random, d(S i) = R d(i), and the displaced slab keeps S:
          S(r_i + d_i) = r_(Si) + R d_i = r_(Si) + d_(Si).
      pw.x finds S and keeps it during the relax: the two faces end in the same
      reconstruction, and sigma = (E - N eps) / 2A is the sigma of ONE face.
      Nothing else is imposed: no symmetry inside a face (that is why S must be
      an involution). An atom that is its own image (N = 1) gets (d + R d) / 2.
      ValueError if the slab has no involution.
    - "top" / "bottom": only that face, no symmetry imposed. The vectors are given
      from the outermost plane inwards with z pointing out of the slab: one seed
      displaces the two faces in the same way.
    """
    n_layers = slab.info["layers"]
    per_layer = slab.info["planes_per_layer"]
    total = n_layers * per_layer
    k = max(1, min(layers, n_layers // 2)) * per_layer
    tags = slab.get_tags()
    rng = np.random.default_rng(seed)

    def vector():
        """A random vector, uniform in the sphere of radius amplitude."""
        direction = rng.normal(size=3)
        return direction / np.linalg.norm(direction) * amplitude * rng.random() ** (1 / 3)

    displacement = np.zeros((len(slab), 3))
    if face == "both":
        operation = relaxed_operation(face_involution, slab)
        if operation is None:
            raise ValueError("the slab has no face-exchange involution: its faces cannot be "
                             "rattled as one surface (slab.rattle_modes)")
        r_cart, tau = operation
        r_frac = np.linalg.inv(slab.cell.array.T) @ r_cart @ slab.cell.array.T
        frac = slab.get_scaled_positions()

        def image(i):
            """The atom nearest to S i, of the same element (a relaxed slab has its
            images only within SYMMETRY_TOLS)."""
            d = frac - (r_frac @ frac[i] + tau)
            distance = np.linalg.norm((d - np.round(d)) @ slab.cell.array, axis=1)
            return int(np.argmin(np.where(slab.numbers == slab.numbers[i], distance, np.inf)))
        for i in (i for i, t in enumerate(tags) if t > total - k):
            d = vector()
            j = image(i)
            if j == i:
                displacement[i] = (d + r_cart @ d) / 2
            else:
                displacement[i], displacement[j] = d, r_cart @ d
    elif face in ("top", "bottom"):
        outward = 1.0 if face == "top" else -1.0
        planes = range(total, total - k, -1) if face == "top" else range(1, k + 1)
        for plane in planes:
            for i in np.flatnonzero(tags == plane):
                displacement[i] = vector() * (1.0, 1.0, outward)
    else:
        raise ValueError(f"face must be both, top or bottom, got {face!r}")
    moved = slab.copy()
    moved.positions = slab.positions + displacement
    return moved


def kpoint_grids(bulk_cell, bulk_grid, slab_cell, oriented_cell, supercell=(1, 1)):
    """The k-point grids from the bulk one (PLAN.md, section 2):
    dk = min_i |b_i| / N_i of the bulk (the finest spacing of the user's grid);
    1x1 slab: N_i = ceil(|b_i| / dk) in the plane, rounded up to a multiple of
    s_i, and 1 along z; supercell: N_i / s_i (exactly the same k-points folded
    back); oriented bulk: the same N_1, N_2 (the cancellation of the in-plane
    k-point error, docs/surface_energy.md, section 2) and N_3 = ceil(|b_3| / dk).
    Returns (grid 1x1, grid supercell, grid oriented bulk, nosym of the
    oriented bulk). The slab grid is checked with kpoints.check_grid. The cell
    (u, v, w) of the oriented bulk keeps all the symmetries of the bulk lattice,
    which may mix w with u and v (fcc(100): its grid (14, 14, 19) breaks them):
    then the oriented bulk is computed with nosym = .true. (pw.x uses the whole
    grid, correct for any grid), instead of changing the in-plane numbers.
    Used by cli.cmd_show and workflow.Replay."""
    dk = float(np.min(np.linalg.norm(reciprocal_vectors(bulk_cell), axis=1) / np.array(bulk_grid)))
    b_slab = np.linalg.norm(reciprocal_vectors(slab_cell), axis=1)
    s1, s2 = supercell
    n1 = s1 * ceil(ceil(b_slab[0] / dk - 1e-9) / s1)
    n2 = s2 * ceil(ceil(b_slab[1] / dk - 1e-9) / s2)
    n3 = ceil(np.linalg.norm(reciprocal_vectors(oriented_cell), axis=1)[2] / dk - 1e-9)
    one, big, bulk = (n1, n2, 1), (n1 // s1, n2 // s2, 1), (n1, n2, n3)
    check_grid(slab_cell, one)
    try:
        check_grid(oriented_cell, bulk)
        nosym = False
    except ConfigError:
        nosym = True
    return one, big, bulk, nosym


def report(oriented, slab):
    """The text printed by `XSurf show` (cli.cmd_show): vectors, checks, planes and stacking,
    terminations, symmetry of the slab."""
    u, v, w = oriented.vectors
    lines = [f"Surface {oriented.hkl} (conventional cell); on the primitive cell {oriented.p}",
             f"  u = {np.round(u, 4).tolist()}  |u| = {np.linalg.norm(u):.4f} A",
             f"  v = {np.round(v, 4).tolist()}  |v| = {np.linalg.norm(v):.4f} A",
             f"  angle(u, v) = {oriented.gamma:.2f} deg, area = {oriented.area:.4f} A^2",
             f"  w = {np.round(w, 4).tolist()}  w . n = {oriented.spacing:.4f} A (one period)",
             "", f"Planes of the stacking period ({len(oriented.stacking)} planes, "
             + (f"{oriented.repeats} x w" if oriented.repeats else
                f"the stacking does not repeat within {MAX_STACKING} x w") + "), from the bottom;",
             f"  the first {len(oriented.planes)} are one period of w (index = termination):",
             "  index  height(A)  spacing(A)  kind  letter  composition  atoms (x, y in u, v)"]
    planes = oriented.stacking
    period = len(planes) * oriented.spacing / len(oriented.planes)
    for j, plane in enumerate(planes):
        nxt = planes[(j + 1) % len(planes)].height + (period if j + 1 == len(planes) else 0)
        atoms = ", ".join(f"{s}({x:.3f},{y:.3f})" for s, x, y in plane.atoms)
        lines.append(f"  {plane.index:5d}  {plane.height:9.4f}  {nxt - plane.height:10.4f}  "
                     f"{plane.kind:4d}  {plane.letter:>6}  {plane.composition:>11}  {atoms}")
    lines.append("  stacking: " + " ".join(p.letter for p in planes))
    lines.append("  inequivalent planes (kinds): " + "; ".join(
        f"kind {k}: {next(p.composition for p in planes if p.kind == k)}"
        for k in sorted({p.kind for p in planes})))
    groups = terminations(oriented)
    lines += ["", "Terminations (equivalent starting planes grouped): "
              + "; ".join(str(g) for g in groups)]
    joined = surface_groups(oriented)
    if len(joined) < len(groups):
        lines.append("  same surface energy" + (", every spin reversed: " if oriented.moments
                                                 else " (no starting moments): ")
                     + "; ".join(str(g) for g in joined))
    if oriented.moments and oriented.tagged:
        lines.append("Starting moments: " + ", ".join(
            f"{t} {np.round(m, 4).tolist() if np.ndim(m) else format(m, 'g')}"
            for t, m in oriented.moments.items())
            + ("   (vectors: z = surface normal, x = u)" if any(
                np.ndim(m) for m in oriented.moments.values()) else ""))
    lines += ["", f"Slab: {slab.info['layers']} layers x {slab.info['planes_per_layer']} plane(s), "
              f"vacuum {slab.info['vacuum']:.2f} A, termination {slab.info['termination']}, "
              f"{len(slab)} atoms, c = {slab.cell[2, 2]:.4f} A"]
    one = slab if slab.info["supercell"] == (1, 1) else None
    if one is not None:
        lines.append("Checks:")
        lines += [f"  [{'ok' if ok else 'FAILED'}] {name}: {detail}"
                  for name, ok, detail in check_slab(slab, oriented)]
    symmetric = face_exchange(slab) is not None
    lines.append("Faces equivalent (face-exchange symmetry): " + ("yes" if symmetric else
                 "NO: sigma would be the average of two different faces"))
    return "\n".join(lines)
