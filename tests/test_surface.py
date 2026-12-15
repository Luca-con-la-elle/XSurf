"""Tests of XSurf/surface.py: the formulas of docs/surface_energy.md, on a
model and on the user's old Au(111) slabs (section 6 of that file), and the
analysis of the relaxation."""

from pathlib import Path

import numpy as np
import pytest

from XSurf.config import Structure
from XSurf.slab import build_slab, orient
from XSurf.surface import (EV_PER_A2_IN_J_PER_M2, boettger, fit, growing_fits, per_surface_atom,
                           relaxation, surface_energy)

OLD = Path(__file__).resolve().parents[2] / "Au_Interface" / "slab_layers_vacuum_conv"
AU = Structure("fcc", {"a": 4.08}, None, (("Au", (0, 0, 0)),))


def model(layers, eps=-3.2, sigma=0.05, area=7.0, atoms_per_layer=1):
    """E = N eps + 2 A sigma, exactly (equation (1) with delta = 0)."""
    n = np.asarray(layers) * atoms_per_layer
    return n, n * eps + 2 * area * sigma


def test_direct_and_per_atom():
    n, e = model([5])
    assert surface_energy(e[0], n[0], -3.2, 7.0) == pytest.approx(0.05)
    assert per_surface_atom(e[0], n[0], -3.2, 1) == pytest.approx(0.05 * 7.0)
    assert EV_PER_A2_IN_J_PER_M2 * 1e-3 == pytest.approx(0.01602176634)


def test_wrong_bulk_energy_drifts_linearly():
    """docs/surface_energy.md, section 2: an error de in eps_bulk gives
    sigma(N) = sigma + N de / (2A); Boettger and the fit do not see it."""
    n, e = model(range(3, 12))
    wrong = -3.2 + 0.001
    sigmas = [surface_energy(x, k, wrong, 7.0) for x, k in zip(e, n)]
    assert np.diff(sigmas) == pytest.approx([-0.001 / 14] * (len(n) - 1))
    assert boettger(n, e, 7.0)[1:] == pytest.approx([0.05] * (len(n) - 1))
    line = fit(n, e, 7.0)
    assert line.sigma == pytest.approx(0.05) and line.eps == pytest.approx(-3.2)
    assert line.n_points == len(n) and line.sigma_error == pytest.approx(0, abs=1e-9)


def test_fit_two_points_has_no_errors():
    n, e = model([6, 7])
    line = fit(n, e, 7.0)
    assert line.sigma == pytest.approx(0.05) and line.sigma_error is None
    assert fit([6], [1.0], 7.0) is None


def test_growing_fits():
    """For slab i, the fits through i..j, j = i+3 ... last (at least 4 slabs):
    on the exact model every fit gives sigma; the last 3 slabs have none."""
    n, e = model(range(3, 10))                         # 7 slabs
    rows = growing_fits(n, e, 7.0)
    assert [len(row) for row in rows] == [4, 3, 2, 1, 0, 0, 0]
    assert all(s == pytest.approx(0.05) for row in rows for s in row)
    # the first window of slab 0 is slabs 0-3, the last one all 7 slabs
    noisy = e + np.array([0.0, 0.01, 0.0, 0.01, 0.0, 0.01, 0.0])
    rows = growing_fits(n, noisy, 7.0)
    assert rows[0][0] == pytest.approx(fit(n[:4], noisy[:4], 7.0).sigma)
    assert rows[0][-1] == pytest.approx(fit(n, noisy, 7.0).sigma)


@pytest.mark.skipif(not (OLD / "layers_convergence.dat").exists(),
                    reason="the user's old Au calculations are not here")
def test_old_au111_fit():
    """docs/surface_energy.md, section 6: sigma_fit = 45.13 / 45.72 / 46.02 meV/A^2
    from N >= 6 / 9 / 12; slope - eps_bulk = +0.54 / -0.06 / -0.32 meV/atom."""
    ry, area = 13.605693, 7.508134437606719
    data = np.loadtxt(OLD / "layers_convergence.dat")
    data = data[data[:, 0].argsort()]
    eps = -256.16828457 / 3 * ry
    for start, sigma, slope in ((6, 45.128, 0.543), (9, 45.724, -0.064), (12, 46.018, -0.324)):
        keep = data[:, 0] >= start
        line = fit(data[keep, 0], data[keep, 1] * ry, area)
        assert line.sigma * 1000 == pytest.approx(sigma, abs=1e-3)
        assert (line.eps - eps) * 1000 == pytest.approx(slope, abs=1e-3)


def relaxed_copy(slab, top_in=0.05, lateral=0.0):
    """The slab with its outermost planes moved towards the centre by top_in
    (both faces), and the top plane shifted along x by `lateral`."""
    moved = slab.copy()
    tags = moved.get_tags()
    moved.positions[tags == tags.max(), 2] -= top_in
    moved.positions[tags == tags.min(), 2] += top_in
    moved.positions[tags == tags.max(), 0] += lateral
    return moved


def test_relaxation_of_a_symmetric_slab():
    slab = build_slab(orient(AU, (1, 1, 1)), 0, 5, 10.0)
    d0 = 4.08 / np.sqrt(3)
    result = relaxation(slab, relaxed_copy(slab))
    top = result.planes
    assert [p.number for p in top] == [1, 2, 3] and [p.tag for p in top] == [5, 4, 3]
    assert top[0].outward == pytest.approx(-0.05) and top[1].outward == pytest.approx(0.0)
    assert top[0].z_ideal == pytest.approx(2 * d0)
    assert top[0].spacing == pytest.approx(d0 - 0.05)
    assert top[0].spacing_change == pytest.approx(-0.05 / d0 * 100)
    assert top[2].spacing is None                       # the middle plane
    assert result.asymmetry == pytest.approx(0.0, abs=1e-9)
    assert result.bottom[0].outward == pytest.approx(-0.05)
    assert all(p.lateral < 1e-9 and p.rumpling == 0 for p in top)


def test_relaxation_sees_asymmetry_and_lateral_shifts():
    slab = build_slab(orient(AU, (1, 1, 1)), 0, 6, 10.0)
    moved = relaxed_copy(slab, lateral=0.1)
    tags = moved.get_tags()
    moved.positions[tags == tags.max(), 2] -= 0.05     # only the top moves more
    result = relaxation(slab, moved)
    assert result.asymmetry > 1
    # the slab's mean lateral shift is removed: 6 atoms, one moved by 0.1
    assert result.planes[0].lateral == pytest.approx(0.1 * 5 / 6)
