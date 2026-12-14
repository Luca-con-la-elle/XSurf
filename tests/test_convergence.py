"""Tests of XSurf/convergence.py: the rule of XBulk with any list of
quantities, and the old Au(111) layer data (docs/surface_energy.md, section 6)."""

from pathlib import Path

import numpy as np
import pytest

from XSurf.convergence import converged_index, next_step

OLD = Path(__file__).resolve().parents[2] / "Au_Interface" / "slab_layers_vacuum_conv"


def test_first_point_with_three_after():
    values = [10, 5, 1.2, 1.0, 1.1, 0.9]
    assert converged_index([values], [0.5]) == 2
    assert converged_index([values[:5]], [0.5]) is None        # only 2 points after index 2
    assert converged_index([values], [0.5], min_after=2) == 2


def test_all_later_points_not_neighbours():
    """Two neighbours agree, a later point does not: not converged there."""
    values = [0.0, 0.1, 0.2, 3.0, 3.1, 3.0, 3.05]
    assert converged_index([values], [0.5]) == 3


def test_every_quantity_must_agree():
    a = [0, 0, 0, 0, 0]
    b = [5, 1, 1, 1, 1]
    assert converged_index([a, b], [0.5, 0.5]) == 1
    assert converged_index([a], [0.5]) == 0


def test_bad_input():
    with pytest.raises(ValueError):
        converged_index([[1, 2], [1]], [1, 1])
    with pytest.raises(ValueError):
        converged_index([[1, None, 3]], [1])


def test_next_step():
    assert next_step(2, 6, 6, 10) == ("done", 2)
    assert next_step(None, 6, 6, 10) == ("extend", 6)
    action, message = next_step(None, 16, 6, 10)
    assert action == "failed" and "max_extra = 10" in message


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111_layers():
    """The user's Au(111) slabs, 3-18 layers (docs/surface_energy.md, section 6):
    sigma*A per surface atom oscillates; 1 meV/atom never converges, 5 -> 14,
    7.5 (= 1 meV/A^2) -> 9."""
    ry = 13.605693
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    layers, energies = data[:, 0], data[:, 1] * ry
    eps = -256.16828457 / 3 * ry                      # the hexagonal cell / 3 atoms
    per_atom = (energies - layers * eps) / 2 * 1000    # meV per surface atom (1 atom per layer)
    assert converged_index([per_atom], [1.0]) is None
    assert layers[converged_index([per_atom], [5.0])] == 14
    assert layers[converged_index([per_atom], [7.5])] == 9
