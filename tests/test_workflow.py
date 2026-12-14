"""Tests of XSurf/workflow.py on the fake cluster of conftest.py: whole runs,
the reuse of the same slab between phases, the relaxes that start from relaxed
slabs, the recheck that loses the convergence, the supercell with and without
a reconstruction, failures and restarts."""

from collections import Counter

import numpy as np
import pytest

from XSurf.log import Log
from XSurf.workflow import advance, recentre

from conftest import AREA_111, Model, run_to_end


def basic(layers, vacuum, supercell):
    """meV per surface atom: the layers converge at 6, the vacuum at 10 A."""
    return (20.0 if layers < 6 else 0.0) + (20.0 if vacuum < 9.9 else 0.0)


def phases(config):
    """{phase folder: [calculation names]} of what is on disk."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir()}


def test_whole_run(make_config, cluster):
    config = make_config()
    model = Model(offset=basic)
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done"
    # layers 3..7 at 12 A, extended to 9 (3 points after 6); vacuum 8..16 at N = 6
    assert (result.layers, result.layers_max) == (6, 9)
    assert (result.vacuum, result.vacuum_max) == (10.0, 16.0)
    assert result.layer_vacuum == 12.0 and result.passes == 1
    assert [p.layers for p in result.layer_points] == [3, 4, 5, 6, 7, 8, 9]
    assert result.eps_bulk == pytest.approx(-3.2)
    assert result.bulk_pressure == pytest.approx(0.3)
    assert result.grid == (8, 8, 1) and result.bulk_grid == (8, 8, 8)
    # sigma = e / A: 0.35 eV per surface atom on 7.21 A^2; the fit agrees
    assert result.final.per_atom == pytest.approx(350.0, abs=1e-3)
    assert result.final.sigma == pytest.approx(0.35 / AREA_111, rel=1e-6)
    assert result.fit.sigma == pytest.approx(result.final.sigma, rel=1e-6)
    assert result.fit.eps == pytest.approx(-3.2, abs=1e-6) and result.fit.n_points == 4
    # relaxation energy: 20 meV per surface atom, only for relaxes from the ideal slab
    assert result.layer_points[0].relaxation * AREA_111 == pytest.approx(0.02, abs=1e-6)
    assert all(p.relaxation is None for p in result.vacuum_points if p.phase == "2_vacuum")
    assert result.super_final is None and not result.reconstruction
    assert list(phases(config)) == ["0_bulk", "1_layers", "2_vacuum", "3_check_p1"]
    assert Log().entries[-1][3].startswith("DONE ")


def test_each_slab_computed_once(make_config, cluster):
    """The point V_ref of the vacuum sweep is the point N* of the layer sweep,
    and the recheck's (N*, V*) is the vacuum sweep's: nothing is computed twice."""
    config = make_config()
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    names = [name for _, group in cluster.submitted for name in group]
    assert len(names) == len(set(names))
    assert len(phases(config)["2_vacuum"]) == 4              # 8, 10, 14, 16: 12 is in 1_layers
    reused = [p for p in result.vacuum_points if p.vacuum == 12.0][0]
    assert reused.phase == "1_layers"
    assert phases(config)["3_check_p1"] == [result.check.name]  # only (N_max, V*)


def test_vacuum_relaxes_start_from_the_relaxed_slab(make_config, cluster):
    """The user's request: the vacuum sweep starts from the relaxed (N*, V_ref),
    recentred: its first spacing is already contracted (0.98 of the second)."""
    config = make_config()
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    for point in result.vacuum_points:
        z = np.sort(point.start.positions[:, 2])
        gaps = np.diff(z)
        expected = 0.98 if point.phase == "2_vacuum" else 1.0
        assert gaps[-1] / gaps[-2] == pytest.approx(expected, rel=1e-6)
        assert point.start.cell[2, 2] - (z[-1] - z[0]) == pytest.approx(point.vacuum)


def test_replay_writes_the_same_inputs(make_config, cluster):
    """A beat that finds nothing new writes nothing and submits nothing."""
    config = make_config()
    model = Model(offset=basic)
    for _ in range(3):                                   # bulk, layers, vacuum submitted
        advance(config, Log(), dict(cluster.queue), run=cluster)
        cluster.finish(model)
    before = len(cluster.submitted)
    texts = {p: p.read_text() for p in config.run_folder.rglob("*.pwi")}
    status, _ = advance(config, Log(), dict(cluster.queue), run=cluster)
    assert status == "running" and len(cluster.submitted) == before + 1   # the recheck
    for path, text in texts.items():
        assert path.read_text() == text


def test_recheck_loses_the_convergence(make_config, cluster):
    """A thick slab needs more vacuum: (9, 10 A) is 10 meV above (6, 10 A), so
    the recheck at V* = 10 is lost: the layers are swept again at 10 A
    (9 layers), then the vacuum again at 9 layers (12 A)."""
    def offset(layers, vacuum, supercell):
        return basic(layers, vacuum, supercell) + (10.0 if layers >= 9 and vacuum < 10.9 else 0.0)
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done"
    assert result.passes == 2
    assert (result.layers, result.vacuum) == (9, 12.0)
    assert result.layer_vacuum == 10.0                 # the last layer sweep
    names = list(phases(config))
    assert names == ["0_bulk", "1_layers", "2_vacuum", "3_check_p1", "3_check_p2", "3_vacuum_p1"]


def test_supercell_without_reconstruction(make_config, cluster):
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert result.grid == (8, 8, 1) and result.grid_super == (4, 4, 1)
    assert result.super_delta == pytest.approx(0.0, abs=1e-3)
    assert not result.reconstruction and result.super_passes == 0
    assert len(result.super_final.relaxed) == 4 * result.final.n_atoms
    # rattled outer layers: the start is not the 1x1 repeated
    assert "5_super_check_p1" not in phases(config)


def test_supercell_reconstruction(make_config, cluster):
    """In the 2x2 the surface reconstructs (15 meV per surface atom lower), and
    the reconstruction needs 9 layers: the recheck in the supercell finds
    (9, V*) 10 meV lower than (6, V*), and the layers are swept again there."""
    def offset(layers, vacuum, supercell):
        extra = (-15.0 - (10.0 if layers >= 9 else 0.0)) if supercell > 1 else 0.0
        return basic(layers, vacuum, supercell) + extra
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done"
    assert result.reconstruction and result.super_delta == pytest.approx(-15.0, abs=1e-3)
    assert (result.super_layers, result.super_vacuum) == (9, 10.0)
    assert result.super_passes == 2
    assert result.super_final.per_atom == pytest.approx(350 - 25.0, abs=1e-3)


def test_failure_and_restart(make_config, cluster):
    """A pw.x error stops the run (FAILED in the log); a new RUN START submits
    the failed calculation again and the run goes on to DONE."""
    config = make_config()
    model = Model(offset=basic)
    bad = lambda folder: "error" if "_N_4_" in folder.name else "ok"   # noqa: E731
    status, why, _ = run_to_end(config, cluster, model, kind=bad)
    assert status == "failed" and "N_4" in why and "pw.x error" in why
    Log().run_event(config, "RUN START again")
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done" and result.layers == 6
    events = Counter(event.split()[0] for _, _, _, event in Log().entries)
    assert events["FAILED"] == 2                        # the calculation and the run


def test_sweep_that_never_converges(make_config, cluster):
    config = make_config(convergence={"layers": {"start": 3, "step": 1, "nstep": 4},
                                      "vacuum": {"start": 8.0, "step": 2.0, "nstep": 4},
                                      "max_extra": 2})
    oscillating = lambda layers, vacuum, supercell: 10.0 * (layers % 2)   # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(offset=oscillating))
    assert status == "failed" and "1_layers: layers not converged after 2 added points" in why


def test_recentre():
    from XSurf.config import Structure
    from XSurf.slab import build_slab, orient
    au = Structure("fcc", {"a": 4.08}, None, (("Au", (0, 0, 0)),))
    slab = build_slab(orient(au, (1, 1, 1)), 0, 4, 10.0)
    moved = recentre(slab, 15.0)
    z = moved.positions[:, 2]
    assert moved.cell[2, 2] - (z.max() - z.min()) == pytest.approx(15.0)
    assert (z.max() + z.min()) / 2 == pytest.approx(moved.cell[2, 2] / 2)
    assert np.allclose(moved.positions[:, :2], slab.positions[:, :2])
    assert list(moved.get_tags()) == list(slab.get_tags()) and moved.info["vacuum"] == 15.0
