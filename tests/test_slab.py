"""Tests of XSurf/slab.py: the slab against what crystallography says
(docs/slab_generation.md, section 8 table), the extended-Euclid basis, the
Gauss reduction, the checks, terminations and layers, the supercell, the
symmetric rattle, the k-point grids."""

import itertools
from math import gcd, sqrt

import numpy as np
import pytest

from XSurf.config import ConfigError, Structure
from XSurf.slab import (build_slab, canonical_basis, check_slab, face_exchange, find_stacking,
                        gauss_reduce, kpoint_grids, lattice_basis, layer_planes, orient,
                        oriented_bulk, primitive_miller, rattle, report, terminations)
from XSurf.structure import build_atoms


def make(name, parameters, *atoms):
    """A config.Structure by hand: lattice name, parameters, atoms (symbol, x, y, z)."""
    return Structure(name, parameters, None, tuple((s, tuple(x)) for s, *x in atoms))


A_FCC, A_BCC, A_HCP, C_HCP, A_NACL = 4.08, 2.87, 2.70, 4.28, 5.64
AU = make("fcc", {"a": A_FCC}, ("Au", 0, 0, 0))
FE = make("bcc", {"a": A_BCC}, ("Fe", 0, 0, 0))
RU = make("hex", {"a": A_HCP, "c": C_HCP}, ("Ru", 1 / 3, 2 / 3, .25), ("Ru", 2 / 3, 1 / 3, .75))
NACL = make("fcc", {"a": A_NACL}, ("Na", 0, 0, 0), ("Cl", .5, .5, .5))

# docs/slab_generation.md, section 8: (structure, hkl, |u|, |v|, angle, plane spacing,
# stacking letters, number of kinds of plane)
TABLE = [
    (AU, (1, 1, 1), A_FCC / sqrt(2), A_FCC / sqrt(2), 120, A_FCC / sqrt(3), "ABC", 1),
    (AU, (1, 0, 0), A_FCC / sqrt(2), A_FCC / sqrt(2), 90, A_FCC / 2, "AB", 1),
    (AU, (1, 1, 0), A_FCC / sqrt(2), A_FCC, 90, A_FCC / (2 * sqrt(2)), "AB", 1),
    (FE, (1, 1, 0), A_BCC * sqrt(3) / 2, A_BCC * sqrt(3) / 2, 109.4712, A_BCC / sqrt(2), "AB", 1),
    (FE, (1, 0, 0), A_BCC, A_BCC, 90, A_BCC / 2, "AB", 1),
    (FE, (1, 1, 1), A_BCC * sqrt(2), A_BCC * sqrt(2), 120, A_BCC / (2 * sqrt(3)), "ABC", 1),
    (RU, (0, 0, 1), A_HCP, A_HCP, 120, C_HCP / 2, "AB", 1),
    (NACL, (1, 0, 0), A_NACL / sqrt(2), A_NACL / sqrt(2), 90, A_NACL / 2, "AB", 1),
    (NACL, (1, 1, 1), A_NACL / sqrt(2), A_NACL / sqrt(2), 120, A_NACL / (2 * sqrt(3)), "ABCABC", 2),
]


@pytest.mark.parametrize("structure, hkl, lu, lv, angle, spacing, stacking, kinds", TABLE)
def test_table_of_surfaces(structure, hkl, lu, lv, angle, spacing, stacking, kinds):
    oriented = orient(structure, hkl)
    u, v, _ = oriented.vectors
    assert sorted([np.linalg.norm(u), np.linalg.norm(v)]) == pytest.approx(sorted([lu, lv]))
    assert oriented.gamma == pytest.approx(angle, abs=1e-3)
    planes = oriented.stacking
    gaps = [b.height - a.height for a, b in zip(planes, planes[1:])]
    assert gaps == pytest.approx([spacing] * len(gaps), abs=1e-6)
    assert "".join(p.letter for p in planes) == stacking
    assert len({p.kind for p in planes}) == kinds


# fcc(111): the registry of the user's Au_111 notebook (hexagonal cell at 120 deg)
def test_fcc111_registry():
    planes = orient(AU, (1, 1, 1)).stacking
    sites = [p.atoms[0][1:] for p in planes]
    assert sites == [pytest.approx((0, 0)), pytest.approx((1 / 3, 2 / 3), abs=1e-4),
                     pytest.approx((2 / 3, 1 / 3), abs=1e-4)]


# NaCl(111): Na and Cl planes alternate (two kinds), sites A B C A B C
def test_nacl111_kinds():
    planes = orient(NACL, (1, 1, 1)).stacking
    assert [p.composition for p in planes] == ["Na", "Cl"] * 3
    assert [p.kind for p in planes] == [0, 1] * 3


# hexagonal four indices: (0001) = (001); (10-10) has two terminations
def test_hcp_surfaces():
    assert len(orient(RU, (0, 0, 1)).planes) == 2
    assert terminations(orient(RU, (0, 0, 1))) == [[0, 1]]
    assert terminations(orient(RU, (1, 0, 0))) == [[0], [1]]


def test_primitive_miller():
    conventional = np.eye(3) * A_FCC
    primitive = build_atoms(AU).cell.array
    assert primitive_miller((1, 1, 1), conventional, primitive) == (1, 1, 1)
    assert primitive_miller((1, 0, 0), conventional, primitive) == (0, 1, 1)
    assert primitive_miller((1, 1, 0), conventional, primitive) == (1, 1, 2)
    assert primitive_miller((-1, 0, 0), conventional, primitive) == (0, -1, -1)


# The extended-Euclid basis: unimodular, c1 and c2 in the plane, c3 . p = 1,
# for every coprime p with indices in -7..7 (ASE gives c3 . p = -1 for h < 0)
def test_lattice_basis_everywhere():
    primitive = build_atoms(AU).cell.array
    for p in itertools.product(range(-7, 8), repeat=3):
        if not any(p) or gcd(gcd(p[0], p[1]), p[2]) != 1:
            continue
        c1, c2, c3 = lattice_basis(p, primitive)
        assert round(abs(np.linalg.det(np.array([c1, c2, c3])))) == 1, p
        assert (c1 @ p, c2 @ p, c3 @ p) == (0, 0, 1), p


# Gauss reduction: docs/slab_generation.md, section 6 example, fcc(110):
# 2.885 and 4.997 A at 125.3 deg -> 2.885 and 4.08 A at 90 deg, in one step
def test_gauss_reduction_example():
    primitive = build_atoms(AU).cell.array
    to_integer = np.linalg.inv(primitive)
    u = np.array([1, -1, 0]) * A_FCC / 2
    v = -np.array([0, 0, 1]) * A_FCC - u
    cu = np.rint(u @ to_integer).astype(int)
    cv = np.rint(v @ to_integer).astype(int)
    assert np.linalg.norm(cv @ primitive) == pytest.approx(4.997, abs=1e-3)
    ru, rv = gauss_reduce(cu, cv, primitive)
    lengths = sorted(np.linalg.norm([ru @ primitive, rv @ primitive], axis=1))
    assert lengths == pytest.approx([A_FCC / sqrt(2), A_FCC])
    assert (ru @ primitive) @ (rv @ primitive) == pytest.approx(0, abs=1e-9)


# A long, skewed basis of the fcc(111) plane is reduced to 2.885 A at 120 deg
def test_gauss_then_canonical():
    primitive = build_atoms(AU).cell.array
    cu, cv = np.array([1, 0, -1]), np.array([-1, 1, 0])
    long_u, long_v = 3 * cu + 4 * cv, 2 * cu + 3 * cv          # det = 1: the same lattice
    ru, rv = gauss_reduce(long_u, long_v, primitive)
    normal = np.array([1.0, 1.0, 1.0])
    ru, rv = canonical_basis(ru, rv, primitive, normal)
    u, v = ru @ primitive, rv @ primitive
    assert np.linalg.norm(u) == pytest.approx(np.linalg.norm(v))
    assert np.degrees(np.arccos(u @ v / (u @ u))) == pytest.approx(120)
    assert np.cross(u, v) @ normal > 0


# Every slab of the table passes its checks (build_slab raises otherwise),
# also for high-index faces and negative indices
@pytest.mark.parametrize("structure, hkl", [(AU, (2, 1, 1)), (AU, (5, 3, 1)), (AU, (-1, 1, 1)),
                                            (FE, (3, 1, 0)), (RU, (1, 0, 1)), (NACL, (1, 1, 0))])
def test_checks_pass(structure, hkl):
    oriented = orient(structure, hkl)
    for termination in range(len(oriented.planes)):
        slab = build_slab(oriented, termination, 3, 10.0)
        assert all(ok for _, ok, _ in check_slab(slab, oriented))


# A slab moved off the lattice fails the check of the bulk sites
def test_check_catches_a_wrong_atom():
    oriented = orient(AU, (1, 1, 1))
    slab = build_slab(oriented, 0, 3, 10.0)
    slab.positions[1] += [0.3, 0, 0]
    failed = [name for name, ok, _ in check_slab(slab, oriented) if not ok]
    assert failed == ["atoms on bulk sites, bulk composition"]


def test_slab_geometry():
    oriented = orient(AU, (1, 1, 1))
    slab = build_slab(oriented, 0, 5, 12.0)
    z = np.sort(slab.positions[:, 2])
    assert len(slab) == 5 and list(slab.get_tags()) == [1, 2, 3, 4, 5]
    assert np.diff(z) == pytest.approx([A_FCC / sqrt(3)] * 4)
    assert slab.cell[2, 2] == pytest.approx(4 * A_FCC / sqrt(3) + 12.0)
    assert (z[0] + z[-1]) / 2 == pytest.approx(slab.cell[2, 2] / 2)       # centred
    assert face_exchange(slab) is not None


# Layers: one plane for an element, two (Na + Cl) for NaCl(111); a slab of
# NaCl(111) is stoichiometric but its two faces differ
def test_layers_and_composition():
    assert layer_planes(orient(AU, (1, 1, 1)), 0) == 1
    nacl = orient(NACL, (1, 1, 1))
    assert layer_planes(nacl, 0) == 2 and layer_planes(nacl, 1) == 2
    slab = build_slab(nacl, 1, 3, 10.0)
    assert slab.get_chemical_symbols().count("Na") == slab.get_chemical_symbols().count("Cl") == 3
    assert face_exchange(slab) is None
    with pytest.raises(ConfigError, match="termination"):
        layer_planes(nacl, 2)


def test_supercell():
    oriented = orient(AU, (1, 0, 0))
    one = build_slab(oriented, 0, 4, 10.0)
    big = build_slab(oriented, 0, 4, 10.0, (2, 3))
    assert len(big) == 6 * len(one)
    assert big.cell[0] == pytest.approx(2 * one.cell[0])
    assert big.cell[1] == pytest.approx(3 * one.cell[1])
    assert big.info["supercell"] == (2, 3)


# The rattle keeps the two faces equivalent, moves only the outer layers,
# and gives the same displacements every time (the replay of the daemon)
@pytest.mark.parametrize("structure, hkl, layers, supercell", [
    (AU, (1, 1, 1), 5, (2, 2)), (AU, (1, 1, 1), 6, (3, 3)), (AU, (1, 0, 0), 6, (2, 2)),
    (AU, (1, 0, 0), 5, (2, 1)), (RU, (0, 0, 1), 4, (2, 2)), (FE, (1, 1, 0), 5, (2, 2)),
    (AU, (1, 1, 1), 3, (2, 2))])
def test_symmetric_rattle(structure, hkl, layers, supercell):
    slab = build_slab(orient(structure, hkl), 0, layers, 10.0, supercell)
    moved, symmetric = rattle(slab, 0.05, 2)
    again, _ = rattle(slab, 0.05, 2)
    assert symmetric and face_exchange(moved) is not None
    assert np.array_equal(moved.positions, again.positions)
    shift = np.linalg.norm(moved.positions - slab.positions, axis=1)
    assert shift.max() <= 0.05 + 1e-12 and shift.max() > 0.01
    outer = min(2, layers // 2)
    rattled = {int(t) for t in moved.get_tags()[shift > 0]}
    expected = set(range(1, outer + 1)) | set(range(layers - outer + 1, layers + 1))
    assert rattled == expected


def test_kpoint_grids():
    oriented = orient(AU, (1, 1, 1))
    slab = build_slab(oriented, 0, 3, 10.0)
    bulk_cell = build_atoms(AU).cell.array
    one, big, bulk, nosym = kpoint_grids(bulk_cell, (16, 16, 16), slab.cell.array,
                                         oriented_bulk(oriented).cell.array)
    # (111): the in-plane reciprocal vectors are as long as the bulk ones
    assert one == (16, 16, 1) and big == one and bulk[:2] == (16, 16)
    one, big, bulk, nosym = kpoint_grids(bulk_cell, (16, 16, 16), slab.cell.array,
                                         oriented_bulk(oriented).cell.array, (3, 3))
    assert one == (18, 18, 1) and big == (6, 6, 1) and bulk[:2] == (18, 18)


def test_stacking_period():
    assert find_stacking((1 / 3, 2 / 3)) == 3
    assert find_stacking((0.5, 0.5)) == 2
    assert find_stacking((0, 0)) == 1
    assert find_stacking((0.123456, 0.3)) is None


def test_report_text():
    oriented = orient(AU, (1, 1, 1))
    text = report(oriented, build_slab(oriented, 0, 3, 10.0))
    assert "stacking: A B C" in text and "FAILED" not in text and "Faces equivalent" in text
