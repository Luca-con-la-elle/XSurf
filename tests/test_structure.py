"""Tests of XSurf/structure.py (copied from XBulk): positions in crystal or Cartesian coordinates."""

import numpy as np
import pytest

from XSurf.config import Structure
from XSurf.structure import build_atoms

# A Structure made by hand: lattice name, parameters, atoms as (symbol, x, y, z)
def make(name, parameters, *atoms):
    return Structure(name, parameters, None, tuple((s, tuple(x)) for s, *x in atoms))


# Diamond Si (test_positions_angstrom)
SI = make("fcc", {"a": 5.43}, ("Si", 0, 0, 0), ("Si", .25, .25, .25))


# Positions in Angstrom must give the same crystal as positions in crystal
# coordinates. Diamond Si: the second atom is at (a/4, a/4, a/4) in Angstrom,
# which is (1/4, 1/4, 1/4) in crystal coordinates of the fcc primitive cell.
def test_positions_angstrom():
    a = 5.43
    crystal = SI
    cartesian = Structure("fcc", {"a": a}, None,
                          (("Si", (0, 0, 0)), ("Si", (a / 4, a / 4, a / 4))), "angstrom")
    assert np.allclose(build_atoms(cartesian).get_scaled_positions(),
                       build_atoms(crystal).get_scaled_positions())
