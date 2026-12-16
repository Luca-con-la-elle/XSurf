"""Tests of XSurf/convergence.py: the rule of XBulk with any list of
quantities (the vacuum), the rule of the layer sweep (every slab within the
tolerance of sigma(last) and of the fit N..last, converged_against), and the
old Au(111) layer data (docs/surface_energy.md,
section 6)."""

from pathlib import Path

import numpy as np
import pytest

from XSurf.convergence import converged_against, converged_index, deviation, next_step
from XSurf.surface import tail_fits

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


def test_converged_against_last_and_fit():
    """The layer rule (user, 2026-12-16): every slab from i to the last within
    the tolerance of sigma(last) and of the fit through i..last, with at least
    3 slabs after i."""
    values = [3.0, 1.2, 1.0, 1.1, 1.0, 1.1]
    fits = [2.0, 1.05, 1.05, 1.05, 1.05, None]
    # slab 0 is 1.9 from sigma(last); slab 1 is within 0.5 of both references
    assert converged_against(values, fits, 0.5) == 1
    assert deviation(values, fits[1], 1) == pytest.approx(0.15)
    # the same values with a fit far from them (e.g. the slabs drift with N): never
    assert converged_against(values, [5.0] * 5 + [None], 0.5) is None
    # a band of +-tolerance: two slabs 0.8 apart pass with 0.5 (direct spread 0.8)
    assert converged_against([1.4, 0.6, 1.0, 1.0, 1.0], [1.0] * 4 + [None], 0.5) == 0
    assert converged_index([[1.4, 0.6, 1.0, 1.0, 1.0]], [0.5]) == 1   # spread rule: from slab 1
    # fewer than min_after slabs after any slab: never
    assert converged_against(values[:3], fits[:3], 0.5) is None
    with pytest.raises(ValueError):
        converged_against(values, fits[:-1], 0.5)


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


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111_layers_against_last_and_fit():
    """The same slabs with the layer rule of XSurf (user, 2026-12-16): every
    slab from N on within the tolerance of sigma(last) and of the fit through
    N..last (docs/surface_energy.md, section 6). `last` is the thickest slab
    computed when the rule is applied (the sweep stops at the first converged
    slab, so the answer depends on it). 3 and 2 meV/A^2 -> 3 layers whatever
    the last slab; 1 -> none up to 11, then 9-10 or fewer (7, 5) when thicker
    oscillating slabs move the fit; the direct rule alone at 1 -> 9."""
    ry, area = 13.605693, 7.508134437606719
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    layers, energies = data[:, 0], data[:, 1] * ry
    eps = -256.16828457 / 3 * ry
    sigma = (energies - layers * eps) / (2 * area) * 1000          # meV/A^2

    def chosen(tol, last, with_fit=True):
        keep = layers <= last
        if with_fit:
            fits = [None if s is None else s * 1000
                    for s in tail_fits(layers[keep], energies[keep], area)]
            index = converged_against(sigma[keep], fits, tol)
        else:
            index = converged_index([sigma[keep]], [tol])
        return None if index is None else int(layers[index])

    assert [chosen(3.0, last) for last in (9, 14, 18)] == [3, 3, 3]
    assert [chosen(2.0, last) for last in (9, 14, 18)] == [3, 3, 3]
    assert [chosen(1.0, last) for last in (11, 12, 13, 14, 15, 18)] == [None, 9, None, 10, 9, 9]
    assert chosen(1.0, 18, with_fit=False) == 9
