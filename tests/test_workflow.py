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
            for p in sorted(config.run_folder.iterdir()) if p.is_dir() and p.name != "plots"}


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
    # the run's own log, next to its calculations: the same lines as the global one
    run_log = (config.run_folder / "Au.log").read_text().splitlines()
    assert run_log[-1].endswith(f"DONE {config.run_folder / 'Au_results.txt'}")
    assert len(run_log) == len([e for e in Log().entries if e[0] == "Au"])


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
    assert not result.reconstruction and result.super_layers == result.layers
    assert result.super_reference is result.final
    assert len(result.super_final.relaxed) == 4 * result.final.n_atoms
    assert list(phases(config))[-1] == "4_super"


def test_supercell_reconstruction_is_only_detected(make_config, cluster):
    """In the 2x2 the surface reconstructs (15 meV per surface atom lower):
    detected at (N*, V*) and reported; no convergence in the supercell
    (user, 2026-12-16: a separate study), so even a reconstruction that would
    need more layers ends the run at step 4."""
    def offset(layers, vacuum, supercell):
        extra = (-15.0 - (10.0 if layers >= 9 else 0.0)) if supercell > 1 else 0.0
        return basic(layers, vacuum, supercell) + extra
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done"
    assert result.reconstruction and result.super_delta == pytest.approx(-15.0 / AREA_111, abs=1e-3)
    assert result.super_layers == result.layers
    supercells = [name for name in phases(config)["4_super"] if "_2x2_" in name]
    assert len(supercells) == 1 and not any(name.startswith("5_") for name in phases(config))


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


def test_lost_task_says_what_slurm_said(make_config, cluster):
    """A task that left no .pwo: the FAILED line names SLURM's output and the
    line of it that says why (slurm.task_report; 2026-12-16)."""
    config = make_config()
    model = Model(offset=basic)

    def lost(folder):
        if "_N_4_" not in folder.name:
            return "ok"
        job_task = next(k for k, f in cluster.tasks.items() if f == folder)
        (folder.parent / f"slurm-{job_task}.out").write_text(
            "Loading quantum-espresso\nslurmstepd: error: Detected 1 oom_kill event\n")
        return "lost"
    status, why, _ = run_to_end(config, cluster, model, kind=lost)
    assert status == "failed" and "no output (see 1_layers/slurm-" in why
    assert why.endswith("; slurm: slurmstepd: error: Detected 1 oom_kill event")


def test_sweep_that_never_converges(make_config, cluster):
    config = make_config(convergence={"layers": {"start": 3, "step": 1, "nstep": 4},
                                      "vacuum": {"start": 8.0, "step": 2.0, "nstep": 4},
                                      "max_extra": 2, "sigma_meV_A2": 0.5})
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


def times_out(names, times):
    """kind() for the fake cluster: the relaxes whose name contains one of
    `names` are stopped by max_seconds the first `times` times."""
    def kind(folder):
        stopped = sum(1 for _ in folder.glob(f"{folder.name}.part*.pwo"))
        return "timeout" if any(n in folder.name for n in names) and stopped < times else "ok"
    return kind


def test_restart_of_a_relax_stopped_by_max_seconds(make_config, cluster):
    """The user's true_restart.sh in the daemon: the relax of 6 layers is
    stopped twice by max_seconds; it is restarted with restart_mode = 'restart'
    (same name, same outdir), its parts are kept, the run goes on to the same
    result, and the relaxation energy comes from the first part."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=basic),
                                   kind=times_out(["_N_6_vac_12_"], 2))
    assert status == "done" and (result.layers, result.vacuum) == (6, 10.0)
    point = [p for p in result.layer_points if p.layers == 6][0]
    folder = config.run_folder / "1_layers" / point.name
    assert sorted(f.name for f in folder.glob("*.pwo")) == [
        f"{point.name}.part1.pwo", f"{point.name}.part2.pwo", f"{point.name}.pwo"]
    assert "restart_mode     = 'restart'" in (folder / f"{point.name}.pwi").read_text()
    events = [e for _, _, name, e in Log().entries if name == point.name]
    submits = [e.split()[2:] for e in events if e.startswith("SUBMIT")]
    assert submits == [[], ["restart", "1"], ["restart", "2"]]
    assert Log().submissions("Au", "1_layers", point.name) == 1     # restarts do not count
    assert point.relaxation * AREA_111 == pytest.approx(0.02, abs=1e-6)   # from part 1


def test_too_many_restarts(make_config, cluster):
    config = make_config(max_restarts=2)
    status, why, _ = run_to_end(config, cluster, Model(offset=basic),
                                kind=times_out(["_N_4_"], 10))
    assert status == "failed" and "stopped by max_seconds after 2 restarts (max_restarts)" in why


def test_new_start_goes_on_restarting(make_config, cluster):
    """After a FAILED for too many restarts, a new "XSurf run" (e.g. with more
    time in the job script) goes on restarting the same relax from where it
    is: its parts are kept and the count starts again."""
    config = make_config(max_restarts=1)
    model = Model(offset=basic)
    status, _, _ = run_to_end(config, cluster, model, kind=times_out(["_N_4_"], 2))
    assert status == "failed"
    Log().run_event(config, "RUN START again")
    status, result, _ = run_to_end(config, cluster, model, kind=times_out(["_N_4_"], 2))
    assert status == "done" and result.layers == 6
    folder = next((config.run_folder / "1_layers").glob("*_N_4_*"))
    assert len(list(folder.glob("*.part*.pwo"))) == 2


def test_new_start_after_a_failure_is_from_scratch(make_config, cluster):
    """A relax that FAILED for another reason (a pw.x error) starts again from
    scratch at the new "XSurf run": restart_mode from_scratch, old parts removed."""
    config = make_config()
    model = Model(offset=basic)
    calls = {"n": 0}

    def kind(folder):
        if "_N_4_" not in folder.name:
            return "ok"
        calls["n"] += 1
        return "timeout" if calls["n"] == 1 else "error"
    status, _, _ = run_to_end(config, cluster, model, kind=kind)
    assert status == "failed"
    folder = next((config.run_folder / "1_layers").glob("*_N_4_*"))
    assert len(list(folder.glob("*.part*.pwo"))) == 1
    Log().run_event(config, "RUN START again")
    advance(config, Log(), dict(cluster.queue), run=cluster)
    assert list(folder.glob("*.part*.pwo")) == []
    assert "restart_mode     = 'from_scratch'" in (folder / f"{folder.name}.pwi").read_text()


def test_restart_of_the_oriented_bulk(make_config, cluster):
    """The scf of the oriented bulk stopped by max_seconds is restarted too
    (restart_mode = 'restart', its part kept)."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=basic),
                                   kind=times_out(["_bulk_"], 1))
    assert status == "done" and result.eps_bulk == pytest.approx(-3.2)
    folder = next(p for p in (config.run_folder / "0_bulk").iterdir() if p.is_dir())
    assert len(list(folder.glob("*.part*.pwo"))) == 1
    assert "restart_mode     = 'restart'" in (folder / f"{folder.name}.pwi").read_text()


def test_primitive_bulk_reference(make_config, cluster):
    """surface.bulk_reference primitive: step 0 is the scf of the primitive cell
    of "structure" with the user's grid (config.BULK_REFERENCES), not the
    oriented bulk; the rest of the run is the same (the fake pw.x gives the
    same eps in any cell)."""
    config = make_config(surface={"miller": [1, 1, 1], "bulk_reference": "primitive"})
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert result.bulk_grid == (8, 8, 8) and not result.bulk_nosym
    assert result.eps_bulk == pytest.approx(-3.2) and result.layers == 6
    name = "Au_111_bulk_primitive_k_8_8_8"
    assert phases(config)["0_bulk"] == [name]
    text = (config.run_folder / "0_bulk" / name / f"{name}.pwi").read_text()
    # the fcc primitive cell: one atom, the vectors (a/2)(0, 1, 1) and permutations
    assert "nat              = 1" in text and "2.04000000" in text
    assert "nosym" not in text and "tstress          = .true." in text


def test_supercell_at_the_first_symmetric_slab(make_config, cluster, monkeypatch):
    """N* whose faces are not images through an involution (e.g. hcp(10-10)
    with N odd): step 4 goes to the next N that has one (slab.symmetric_layers),
    and compares with the 1x1 at that same N (2026-12-16)."""
    import XSurf.workflow as workflow
    monkeypatch.setattr(workflow, "symmetric_layers", lambda oriented, t, n, s: n + 1)
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert result.super_layers == result.layers + 1
    assert result.super_reference.layers == result.layers + 1
    assert result.super_final.layers == result.layers + 1
    assert result.super_delta == pytest.approx(0.0, abs=1e-3)
    text = (config.run_folder / f"{config.prefix}_results.txt").read_text()
    assert f"at {result.layers + 1} layers, not {result.layers}: the first number" in text


def test_supercell_without_a_symmetric_slab(make_config, cluster, monkeypatch):
    """No slab from N* on with an involution (a compound whose faces always
    differ): no supercell, a note in the results."""
    import XSurf.workflow as workflow
    monkeypatch.setattr(workflow, "symmetric_layers", lambda oriented, t, n, s: None)
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done" and result.super_final is None and result.super_layers is None
    assert "4_super" not in phases(config)
    text = (config.run_folder / f"{config.prefix}_results.txt").read_text()
    assert "not computed: no slab from N* on has two faces" in text
