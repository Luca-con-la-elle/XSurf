"""Tests of XSurf/convergence.py: the rule of the layer sweep (every slab from
N* on within the tolerance of sigma(N_max) AND of sigma_fit, >= 3 after N*), the
fit window (the thickest 2/3, at least 4), the vacuum descent (the first point
outside either reference) and what to do after a sweep (user's design of
2026-12-18), on hand-made series and on the user's old Au(111) slabs."""

from pathlib import Path

import numpy as np
import pytest

from XSurf.convergence import (MIN_AFTER, converged_layers, first_failure, fit_window,
                               next_sweep)
from XSurf.surface import fit

OLD = Path(__file__).resolve().parents[2] / "Au_Interface" / "slab_layers_vacuum_conv"


def test_fit_window():
    """ceil(2n/3), at least 4, at most n."""
    assert [fit_window(n) for n in range(1, 13)] == [1, 2, 3, 4, 4, 4, 5, 6, 6, 7, 8, 8]


def test_layers_needs_three_after_and_all_later():
    values = [5.0, 2.0, 1.2, 1.0, 1.1, 1.0]
    # from index 2 on everything is within 0.5 of the last (1.0) and of the fit (1.0)
    assert converged_layers(values, 1.0, 0.5) == 2
    assert converged_layers(values[:5], 1.0, 0.5) is None      # only 2 slabs after index 2
    assert converged_layers(values[:5], 1.0, 0.5, min_after=2) == 2
    # one later slab out of the band disqualifies every N below it (quantum size effects)
    assert converged_layers([1.0, 1.1, 1.8, 1.0, 1.0, 1.0, 1.0], 1.0, 0.5) == 3
    assert MIN_AFTER == 3


def test_layers_needs_the_fit_too():
    """Close to sigma(N_max) is not enough: a slope of sigma(N) (eps_bulk not
    consistent with the slabs) puts the thin slabs far from the fit."""
    values = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    # the fit agrees with the last: from 1.1 on everything is within 0.45 of both
    assert converged_layers(values, 1.5, 0.45) == 1
    # the fit at 1.7: 1.1 and 1.2 are too far from it, 1.3 is the first within
    # 0.45 of both, but only 2 slabs follow it
    assert converged_layers(values, 1.7, 0.45) is None
    assert converged_layers(values + [1.5], 1.7, 0.45) == 3


def test_layers_refuses_missing_values():
    with pytest.raises(ValueError):
        converged_layers([1.0, None, 1.0, 1.0], 1.0, 0.5)
    with pytest.raises(ValueError):
        converged_layers([1.0, 1.0, 1.0, 1.0], None, 0.5)


def test_first_failure():
    assert first_failure([1.0, 1.1, 1.0], 1.0, 1.0, 0.5) is None
    assert first_failure([1.0, 1.1, 1.7, 1.0], 1.0, 1.0, 0.5) == 2
    assert first_failure([1.0, 1.4], 1.0, 1.8, 0.5) == 0       # 1.0 is 0.8 from the fit
    # None = a relax that failed: returned if met before the loss, else never seen
    assert first_failure([1.0, None, 1.7], 1.0, 1.0, 0.5) == 1
    assert first_failure([1.0, 1.7, None], 1.0, 1.0, 0.5) == 1


def test_next_sweep():
    assert next_sweep(2, 0, 3) == ("done", 2)
    assert next_sweep(None, 0, 3) == ("extend", 1)
    assert next_sweep(None, 2, 3) == ("extend", 3)
    action, message = next_sweep(None, 3, 3)
    assert action == "failed" and "after 3 extra sweeps (max_extra = 3)" in message


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111():
    """The user's Au(111) slabs, 3-18 layers (docs/surface_energy.md, section 6),
    with the sweeps XSurf would make from 3..7 (each extra sweep 3 layers more:
    7, 10, 13, 16; the old slabs are not in one cell, so this tests the rule,
    not the cell). 3 meV/A^2 -> 4 layers in the first sweep (3..7: the fit through
    4..7 gives 43.7 and sigma(3) = 46.7 is 3.05 from it), 3 from the second on; 2 meV/A^2 -> none in the
    first sweep, 3 in the second; 1 meV/A^2 -> none up to 13 layers (sigma
    oscillates by ~1 meV/A^2), 7 with the slabs up to 16 (9 with those up to 15:
    the answer depends on how far the sweep goes, as with any rule on a
    quantity that oscillates)."""
    ry, area = 13.605693, 7.508134437606719
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    layers, energies = data[:, 0], data[:, 1] * ry
    eps = -256.16828457 / 3 * ry                      # the hexagonal cell / 3 atoms
    sigma = (energies - layers * eps) / (2 * area) * 1000          # meV/A^2

    def chosen(tol, last):
        keep = layers <= last
        n = int(keep.sum())
        window = fit_window(n)
        slab_fit = fit(layers[keep][-window:], energies[keep][-window:], area)
        index = converged_layers(sigma[keep], slab_fit.sigma * 1000, tol)
        return None if index is None else int(layers[index])

    assert [chosen(3.0, last) for last in (7, 10, 13, 16)] == [4, 3, 3, 3]
    assert [chosen(2.0, last) for last in (7, 10, 13, 16)] == [None, 3, 3, 3]
    assert [chosen(1.0, last) for last in (7, 10, 13, 16)] == [None, None, None, 7]
    assert chosen(1.0, 15) == 9
