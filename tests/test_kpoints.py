"""Tests of XSurf/kpoints.py (copied from XBulk, without the sweep of grids)."""

import numpy as np
import pytest

from XSurf.config import ConfigError
from XSurf.kpoints import (check_grid, find_conflict, lattice_symmetries, spacings,
                           suggest_grid)
from XSurf.lattice import primitive_vectors

# Lattice -> (parameters, number of symmetries known from crystallography)
LATTICES = {
    "sc": ({"a": 4}, 48), "bcc": ({"a": 4}, 48), "fcc": ({"a": 4}, 48),
    "tet": ({"a": 3, "c": 5}, 16), "bct": ({"a": 3, "c": 5}, 16),
    "ortho": ({"a": 3, "b": 4, "c": 5}, 8), "ortho_c": ({"a": 3, "b": 4, "c": 5}, 8),
    "ortho_bc": ({"a": 3, "b": 4, "c": 5}, 8), "ortho_fc": ({"a": 3, "b": 4, "c": 5}, 8),
    "hex": ({"a": 3, "c": 5}, 24), "rhombo": ({"a": 4, "alpha": 70}, 12),
    "mono": ({"a": 5, "b": 3, "c": 4, "beta": 110}, 4),
    "mono_c": ({"a": 5, "b": 3, "c": 4, "beta": 110}, 4),
    "tric": ({"a": 3, "b": 4, "c": 5, "alpha": 80, "beta": 85, "gamma": 95}, 2),
}


def cell_of(name):
    return primitive_vectors(name, LATTICES[name][0])


@pytest.mark.parametrize("name", LATTICES)
def test_number_of_symmetries(name):
    assert len(lattice_symmetries(cell_of(name))) == LATTICES[name][1]


# The kinds of grid of the table in PLAN.md, section 4
@pytest.mark.parametrize("name", LATTICES)
def test_table_of_the_plan(name):
    cell = cell_of(name)
    assert find_conflict(cell, (8, 8, 8)) is None
    nnm = name in ("tet", "hex", "ortho_c", "mono_c", "ortho", "mono", "tric")
    assert (find_conflict(cell, (8, 8, 6)) is None) == nnm
    free = name in ("ortho", "mono", "tric")
    assert (find_conflict(cell, (8, 6, 5)) is None) == free


# The suggested grid must always be valid
@pytest.mark.parametrize("name", LATTICES)
def test_suggestion_is_valid(name):
    cell = cell_of(name)
    assert find_conflict(cell, suggest_grid(cell, (9, 7, 4))) is None


# Very skewed vectors of the same lattice must give the same symmetries
def test_skewed_vectors():
    skew = np.array([[1, 0, 0], [3, 1, 0], [-2, 5, 1]]) @ cell_of("fcc")
    assert len(lattice_symmetries(skew)) == 48
    check_grid(skew, (8, 8, 8))


# A valid grid and a broken one on the same (hexagonal-like) cell
def test_check_grid_raises():
    cell = np.array([[3, 0, 0], [1.5, 2, 0], [0, 0, 5]])
    check_grid(cell, (4, 8, 8))              # valid: no error
    with pytest.raises(ConfigError):
        check_grid(cell, (5, 9, 9))


# Independent check: move every point of the grid and see if it is still on it
@pytest.mark.parametrize("grid", [(4, 4, 4), (4, 4, 2), (4, 2, 4), (6, 3, 2), (2, 4, 4), (4, 2, 2)])
@pytest.mark.parametrize("cell", [cell_of(n) for n in LATTICES] +
                         [np.array([[3, 0, 0], [1.5, 2, 0], [0, 0, 5]])])
def test_against_direct_check(cell, grid):
    points = np.array([[i, j, k] for i in range(grid[0]) for j in range(grid[1])
                       for k in range(grid[2])]) / grid
    stays = True
    for r in lattice_symmetries(cell):
        moved = points @ r * grid            # in units of the grid step: must be integers
        stays = stays and np.allclose(moved, np.rint(moved))
    assert (find_conflict(cell, grid) is None) == stays


# Simple cubic: |b| = 2 pi / a, divided by the number of points
def test_spacings():
    assert spacings(np.eye(3) * 2, (4, 4, 2)) == pytest.approx([np.pi / 4, np.pi / 4, np.pi / 2])
