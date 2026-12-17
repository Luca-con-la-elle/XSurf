"""Tests of XSurf/convergence.py: XBulk's rule with any list of quantities,
for the layers and the vacuum (every point from N on within the tolerance of
the last; user, 2026-12-17), and the old Au(111) layer data
(docs/surface_energy.md, section 6)."""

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


def test_distance_from_the_last_point():
    """Every point from i on within the tolerance of the LAST one, not a spread
    below it (user, 2026-12-17): 1.4 and 0.6 are both within 0.5 of the last
    (1.0) though 0.8 apart, so the first slab is already converged."""
    assert converged_index([[1.4, 0.6, 1.0, 1.0, 1.0]], [0.5]) == 0
    assert converged_index([[1.6, 0.6, 1.0, 1.0, 1.0]], [0.5]) == 1    # 1.6 is 0.6 away


def test_next_step():
    assert next_step(2, 6, 6, 10) == ("done", 2)
    assert next_step(None, 6, 6, 10) == ("extend", 6)
    action, message = next_step(None, 16, 6, 10)
    assert action == "failed" and "max_extra = 10" in message


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111_layers():
    """The user's Au(111) slabs, 3-18 layers (docs/surface_energy.md, section 6),
    with the old tolerance per surface atom (2026-12-14, replaced by meV/A^2):
    sigma*A per surface atom oscillates; 1 meV/atom never converges, 5 and
    7.5 (= 1 meV/A^2) -> 9 (with the spread rule, until 2026-12-17: 14 and 9)."""
    ry = 13.605693
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    layers, energies = data[:, 0], data[:, 1] * ry
    eps = -256.16828457 / 3 * ry                      # the hexagonal cell / 3 atoms
    per_atom = (energies - layers * eps) / 2 * 1000    # meV per surface atom (1 atom per layer)
    assert converged_index([per_atom], [1.0]) is None
    assert layers[converged_index([per_atom], [5.0])] == 9
    assert layers[converged_index([per_atom], [7.5])] == 9


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111_layers_sigma():
    """The same slabs with the rule of XSurf on sigma in meV/A^2 (user,
    2026-12-17: the formula only, every slab from N on within the tolerance of
    sigma(last)). `last` is the thickest slab computed when the rule is applied
    (the sweep stops at the first converged slab, so the answer depends on it).
    3 and 2 meV/A^2 -> 3 layers whatever the last slab; 1 -> none up to 9, then
    7-9 as thicker oscillating slabs are added."""
    ry, area = 13.605693, 7.508134437606719
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    layers, energies = data[:, 0], data[:, 1] * ry
    eps = -256.16828457 / 3 * ry
    sigma = (energies - layers * eps) / (2 * area) * 1000          # meV/A^2

    def chosen(tol, last):
        keep = layers <= last
        index = converged_index([sigma[keep]], [tol])
        return None if index is None else int(layers[index])

    assert [chosen(3.0, last) for last in (9, 14, 18)] == [3, 3, 3]
    assert [chosen(2.0, last) for last in (9, 14, 18)] == [3, 3, 3]
    assert [chosen(1.0, last) for last in (9, 12, 14, 15, 18)] == [None, 9, 7, 9, 9]
