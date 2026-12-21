"""Tests of XSurf/workflow.py on the fake cluster of conftest.py: whole runs
with the user's design of 2026-12-18 (every slab of a layer sweep in ONE cell,
extra sweeps in taller cells, the vacuum descent at N*), the reuse of the same
slab between phases, the relaxes that start from relaxed slabs, the supercell
with and without a reconstruction, failures and restarts."""

from collections import Counter

import numpy as np
import pytest

from XSurf.log import Log
from XSurf.workflow import advance, place, recentre, thickness

from conftest import AREA_111, Model, read_input, run_to_end

D111 = 4.08 / np.sqrt(3)                   # Au(111) interlayer distance of the tests, A


def basic(layers, vacuum, supercell):
    """meV per surface atom: the layers converge at 4, the vacuum at 10 A."""
    return (20.0 if layers < 4 else 0.0) + (20.0 if vacuum < 9.9 else 0.0)


def phases(config):
    """{phase folder: [calculation names]} of what is on disk."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir() and p.name != "plots"}


def heights(config, phase):
    """The height c of the cell of every .pwi of a phase folder."""
    return [read_input(f)["cell"][2, 2] for f in (config.run_folder / phase).glob("*/*.pwi")]


def test_whole_run(make_config, cluster):
    """Layers 3..7 in one cell (7 layers + 12 A): N* = 4 (3 is 20 meV per surface
    atom off; the fit through the thickest 4, 4..7, is exact). The vacuum of 4
    layers in that cell, V0 ~ 19.2 A, goes down by 1 A to minimum_vacuum = 8 A: the
    first below 9.9 A (k = 10) is out of the tolerance, V* = V0 - 9 ~ 10.2 A; the
    one after it (k = 11, 8.2 A) is computed and only reported."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert (result.sweeps, result.layers, result.layers_max) == (1, 4, 7)
    assert [p.layers for p in result.layer_points] == [3, 4, 5, 6, 7]
    assert result.layer_height == pytest.approx(6 * D111 + 12.0)
    assert result.fit_points == 4
    assert result.fit.sigma == pytest.approx(0.35 / AREA_111, rel=1e-6)
    assert result.fit.eps == pytest.approx(-3.2, abs=1e-6)
    v0 = result.vacuum_points[0].vacuum
    assert v0 == pytest.approx(12.0 + 3 * D111 + 2 * 0.02 * D111, abs=1e-6)   # relaxed N*
    assert len(result.vacuum_points) == 1 + 11 and result.vacuum_failed == 10
    assert result.vacuum == pytest.approx(v0 - 9) and result.final is result.vacuum_points[9]
    assert result.final.sigma == pytest.approx(0.35 / AREA_111, rel=1e-6)
    assert result.eps_bulk == pytest.approx(-3.2) and result.bulk_pressure == pytest.approx(0.3)
    assert result.grid == (8, 8, 1) and result.bulk_grid == (8, 8, 8)
    # relaxation energy: 20 meV per surface atom, only for relaxes from the ideal slab
    assert result.layer_points[0].relaxation * AREA_111 == pytest.approx(0.02, abs=1e-6)
    assert all(p.relaxation is None for p in result.vacuum_points[1:])
    assert result.rattles == () and result.rattle_errors == ()
    assert list(phases(config)) == ["0_bulk", "1_layers_p1", "2_vacuum"]
    assert Log().entries[-1][3].startswith("DONE ")
    run_log = (config.run_folder / "Au.log").read_text().splitlines()
    assert run_log[-1].endswith(f"DONE {config.run_folder / 'Au_results.txt'}")
    assert len(run_log) == len([e for e in Log().entries if e[0] == "Au"])


def test_one_cell_per_layer_sweep(make_config, cluster):
    """The user's point: every slab of a sweep in the same cell (same FFT grid),
    the thin ones with more vacuum."""
    config = make_config()
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert heights(config, "1_layers_p1") == pytest.approx([6 * D111 + 12.0] * 5)
    starts = [p.start for p in result.layer_points]
    assert [s.cell[2, 2] - thickness(s) for s in starts] == pytest.approx(
        [12.0 + (7 - n) * D111 for n in range(3, 8)])


def test_each_slab_computed_once(make_config, cluster):
    """V0 of the descent is the slab N* of the layer sweep: nothing twice."""
    config = make_config()
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    names = [name for _, group in cluster.submitted for name in group]
    assert len(names) == len(set(names))
    assert result.vacuum_points[0].phase == "1_layers_p1"
    assert len(phases(config)["2_vacuum"]) == 11
    # every vacuum in one job array (user, 2026-12-21)
    assert [len(group) for name, group in cluster.submitted if "2_vacuum" in name] == [11]


def test_vacuum_relaxes_start_from_the_relaxed_slab(make_config, cluster):
    """Each relax of the descent starts from the relaxed (N*, V0), placed in the
    smaller cell: its first spacing is already contracted (0.98 of the second),
    and the vacua differ by exactly vacuum_step."""
    config = make_config()
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    for point in result.vacuum_points[1:]:
        gaps = np.diff(np.sort(point.start.positions[:, 2]))
        assert gaps[-1] / gaps[-2] == pytest.approx(0.98, rel=1e-6)
    vacua = [p.vacuum for p in result.vacuum_points]
    assert np.diff(vacua) == pytest.approx([-1.0] * (len(vacua) - 1))


def test_replay_writes_the_same_inputs(make_config, cluster):
    """A beat that finds nothing new writes nothing new over what exists."""
    config = make_config()
    model = Model(offset=basic)
    for _ in range(2):                                   # bulk, layers
        advance(config, Log(), dict(cluster.queue), run=cluster)
        cluster.finish(model)
    advance(config, Log(), dict(cluster.queue), run=cluster)          # the vacua: submitted
    texts = {p: p.read_text() for p in config.run_folder.rglob("*.pwi")}
    status, _ = advance(config, Log(), dict(cluster.queue), run=cluster)
    assert status == "running"
    for path, text in texts.items():
        assert path.read_text() == text


def test_extra_sweeps_in_taller_cells(make_config, cluster):
    """The layers converge only at 6: 3..7 has no N* (needs 3 slabs after it),
    3..10 neither (the fit through 5..10 includes the 5-layer slab, 20 meV off),
    3..13 finds 6. Each sweep in its own taller cell; a relax of a later sweep
    starts from the relaxed slab with the same N of the previous one."""
    def offset(layers, vacuum, supercell):
        return (20.0 if layers < 6 else 0.0) + (20.0 if vacuum < 9.9 else 0.0)
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done"
    assert (result.sweeps, result.layers, result.layers_max) == (3, 6, 13)
    assert result.fit_points == 8
    assert list(phases(config)) == ["0_bulk", "1_layers_p1", "1_layers_p2", "1_layers_p3",
                                    "2_vacuum"]
    for k, n_max in ((1, 7), (2, 10), (3, 13)):
        assert heights(config, f"1_layers_p{k}") == pytest.approx(
            [(n_max - 1) * D111 + 12.0] * (n_max - 2))
    # in the third sweep, 3..10 start relaxed (no relaxation energy), 11..13 ideal
    assert [p.relaxation is None for p in result.layer_points] == [True] * 8 + [False] * 3
    gaps = np.diff(np.sort(result.layer_points[1].start.positions[:, 2]))   # 4 layers
    assert gaps[-1] / gaps[-2] == pytest.approx(0.98, rel=1e-6)


def test_sweep_that_never_converges(make_config, cluster):
    config = make_config(convergence={"layers": {"start": 3, "step": 1, "nstep": 4},
                                      "starting_vacuum": 12.0, "minimum_vacuum": 8.0, "max_extra": 1,
                                      "sigma_meV_A2": 0.5})
    oscillating = lambda layers, vacuum, supercell: 10.0 * (layers % 2)   # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(offset=oscillating))
    assert status == "failed"
    assert "1_layers_p2: no converged number of layers after 1 extra sweeps (max_extra = 1)" in why


def vacuum_range(minimum, step, starting=12.0):
    """The convergence section with another range of the vacuum."""
    return {"layers": {"start": 3, "step": 1, "nstep": 4}, "starting_vacuum": starting,
            "minimum_vacuum": minimum, "vacuum_step": step, "sigma_meV_A2": 0.5}


def flat(layers, vacuum, supercell):
    """Layers converged at 4, no vacuum ever lost."""
    return 20.0 if layers < 4 else 0.0


def test_vacuum_that_never_fails(make_config, cluster):
    """No vacuum loses the convergence: V* is the smallest one not below
    minimum_vacuum, with a note in the results (user, 2026-12-21)."""
    config = make_config(convergence=vacuum_range(minimum=2.0, step=4.0))
    status, result, _ = run_to_end(config, cluster, Model(offset=flat))
    assert status == "done" and result.vacuum_failed is None
    v0 = result.vacuum_points[0].vacuum                    # ~19.2: 15.2, 11.2, 7.2, 3.2
    assert len(result.vacuum_points) == 5 and result.vacuum == pytest.approx(v0 - 16)
    assert result.final is result.vacuum_points[-1]
    text = (config.run_folder / "Au_results.txt").read_text()
    assert ("NOTE: no vacuum lost convergence: V* is the smallest vacuum of the descent "
            "(minimum_vacuum 2 A)") in text


def test_minimum_equal_to_starting_vacuum(make_config, cluster):
    """minimum = starting is a range as any other: N* = 4 has ~19.2 A in the cell of
    the 7-layer slab, so the descent goes from there to 12 A (user, 2026-12-21)."""
    config = make_config(convergence=vacuum_range(minimum=12.0, step=1.0))
    status, result, _ = run_to_end(config, cluster, Model(offset=flat))
    assert status == "done" and len(phases(config)["2_vacuum"]) == 7
    assert 12.0 <= result.vacuum < 13.0


def test_no_room_for_a_vacuum_step(make_config, cluster):
    """The only case without a descent: V0 - vacuum_step is below minimum_vacuum.
    V* = V0, the slab of the layer sweep, and a NOTE (user, 2026-12-21)."""
    config = make_config(convergence=vacuum_range(minimum=12.0, step=8.0))
    status, result, _ = run_to_end(config, cluster, Model(offset=flat))
    assert status == "done" and "2_vacuum" not in phases(config)
    assert result.final is result.vacuum_points[0] and result.final.phase == "1_layers_p1"
    assert result.layers == 4 and result.vacuum == pytest.approx(19.2, abs=0.1)
    assert "NOTE: no vacuum descent: one step of 8 A below V0" in \
        (config.run_folder / "Au_results.txt").read_text()


def by_vacuum(k, what="error"):
    """kind() for run_to_end: the k-th calculation of the descent, largest vacuum
    first, ends with `what`."""
    def kind(folder):
        if folder.parent.name != "2_vacuum":
            return "ok"
        cells = sorted((float(p.name.split("_c_")[1].split("_")[0])
                        for p in folder.parent.iterdir() if p.is_dir()), reverse=True)
        return what if f"_c_{cells[k - 1]:.4f}_" in folder.name else "ok"
    return kind


@pytest.mark.parametrize("what", ["error", "lost"])
def test_failure_after_the_loss_is_ignored(make_config, cluster, what):
    """A relax that fails at a vacuum smaller than the one where the convergence was
    lost (k = 10) cannot change V*: the run ends DONE, the failure is in the log
    and in the results, and XSurf plot agrees with the daemon (user, 2026-12-21)."""
    from XSurf.workflow import Replay
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=basic), kind=by_vacuum(11, what))
    assert status == "done" and result.vacuum_failed == 10
    assert result.vacuum == pytest.approx(result.vacuum_points[0].vacuum - 9)
    assert len(result.vacuum_points) == 11 and len(result.vacuum_errors) == 1
    assert result.vacuum_errors[0][0] == pytest.approx(result.vacuum_points[0].vacuum - 11)
    text = (config.run_folder / "Au_results.txt").read_text()
    assert "FAILED, not needed (after the loss): " in text
    assert [e for _, ph, _, e in Log().entries if ph == "2_vacuum" and e.startswith("FAILED")]
    dry = Replay(config, None, {}, None, dry=True).walk()
    assert dry.final.name == result.final.name and len(dry.vacuum_errors) == 1


def test_failure_before_the_loss_stops_the_run(make_config, cluster):
    """V* depends on this vacuum (k = 5, every larger one passes): FAILED, but only
    when the whole array has ended, so the other vacua are kept; a new RUN START
    computes the failed one alone."""
    config = make_config()
    model = Model(offset=basic)
    status, why, _ = run_to_end(config, cluster, model, kind=by_vacuum(5))
    assert status == "failed" and "2_vacuum/" in why and "pw.x error" in why and "needed" in why
    oks = [pt for _, ph, pt, e in Log().entries if ph == "2_vacuum" and e == "OK"]
    assert len(oks) == 10
    Log().run_event(config, "RUN START again")
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done" and not result.vacuum_errors
    assert [len(g) for name, g in cluster.submitted if "2_vacuum" in name] == [11, 1]


def test_restart_of_a_vacuum_relax(make_config, cluster):
    """max_seconds in the descent is not a failure: restarted as everywhere."""
    config = make_config()
    slow = by_vacuum(3, "timeout")
    seen = []

    def kind(folder):
        what = slow(folder)
        if what == "timeout" and not seen:
            seen.append(folder)
            return what
        return "ok"
    status, result, _ = run_to_end(config, cluster, Model(offset=basic), kind=kind)
    assert status == "done" and seen and not result.vacuum_errors
    assert any(" restart 1" in e for _, ph, _, e in Log().entries if ph == "2_vacuum")


SUPER = {"miller": [1, 1, 1], "supercell": [2, 2]}


def test_supercell_without_reconstruction(make_config, cluster):
    """Five rattles of the final slab in one job array, seeds 1 ... 5, the k-points of
    the 1x1 folded; the same energy as the 1x1: one minimum, no reconstruction, and
    only one structure in the results."""
    config = make_config(surface=SUPER)
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert result.grid == (8, 8, 1) and result.grid_super == (4, 4, 1)
    assert [(r.number, r.face) for r in result.rattles] == [(k, "both") for k in range(1, 6)]
    assert [len(g) for name, g in cluster.submitted if "3_super" in name] == [5]
    assert all("_2x2_r" in name for name in phases(config)["3_super"])
    assert all(abs(r.delta) < 1e-3 and r.minimum == 1 for r in result.rattles)
    for r in result.rattles:                      # the slab (N*, V*) itself, never another N
        assert (r.point.layers, r.point.height) == (result.layers, result.final.height)
        assert len(r.point.relaxed) == 4 * result.final.n_atoms
    starts = [r.point.start.positions for r in result.rattles]
    assert not any(np.allclose(a, b) for a, b in zip(starts, starts[1:]))
    text = (config.run_folder / "Au_results.txt").read_text()
    section = text.split("== Supercell 2x2")[1].split("== Parameters")[0]
    assert "no reconstruction found" in section and "RECONSTRUCTION" not in section
    assert section.count("CELL_PARAMETERS") == 1 and "found by rattle 1, 2, 3, 4, 5" in section


def by_rattle(values):
    """Model.rattled from {"r1": meV per surface atom, "r2_top": ...}."""
    return lambda name: next((v for key, v in values.items() if f"_{key}_k_" in name), 0.0)


def test_every_distinct_minimum_is_reported(make_config, cluster):
    """Rattles 1 and 4 in one minimum (-15 meV per surface atom), 3 in another (-10), 2 and
    5 back to the 1x1: two reconstructions, each once with its structure."""
    model = Model(offset=basic, rattled=by_rattle({"r1": -15, "r4": -15.1, "r3": -10}))
    config = make_config(surface=SUPER)
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done"
    assert result.rattles[0].delta == pytest.approx(-15 / AREA_111, abs=1e-3)
    assert [r.minimum for r in result.rattles] == [1, 3, 2, 1, 3]
    text = (config.run_folder / "Au_results.txt").read_text()
    section = text.split("== Supercell 2x2")[1].split("== Parameters")[0]
    assert "RECONSTRUCTION: 2 distinct minima lower than the 1x1" in section
    assert section.count("CELL_PARAMETERS") == 2
    assert "found by rattle 1, 4; " in section and "found by rattle 3; " in section


def test_small_gain_is_only_in_the_table(make_config, cluster):
    """Below the tolerance (0.5 meV/A^2 = 3.6 meV per surface atom) nothing is declared,
    but the difference is shown."""
    config = make_config(surface=SUPER)
    run_to_end(config, cluster, Model(offset=basic, rattled=by_rattle({"r2": -2})))
    text = (config.run_folder / "Au_results.txt").read_text()
    assert "no reconstruction found" in text and f"{-2 / AREA_111:+.3f}" in text


def test_different_faces_one_at_a_time(make_config, cluster):
    """Si(111) with N odd: the same seeds on the top and on the bottom face, 2 x 5
    relaxes in one array. Only the bottom one reconstructs; its gain is divided by ONE
    face: 2 faces x 4 cells x 10 meV over 4 cells and 1 face = 20 meV per surface cell."""
    from XSurf import output, workflow
    config = make_config(
        structure={"bravais": "fcc", "a": 5.469, "positions_crystal": [
            ["Au", 0, 0, 0], ["Au", 0.25, 0.25, 0.25]]},
        surface={**SUPER, "rattles": 3},
        convergence={"layers": {"start": 5, "step": 2, "nstep": 4}, "starting_vacuum": 12.0,
                     "minimum_vacuum": 12.0, "vacuum_step": 5.0, "sigma_meV_A2": 0.5})
    area = 5.469 ** 2 * np.sqrt(3) / 4
    model = Model(area=area, rattled=by_rattle({"r1_bottom": -10, "r3_bottom": -10}))
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done", result
    assert result.layers % 2 == 1
    assert [(r.number, r.face) for r in result.rattles] == [
        (k, f) for f in ("top", "bottom") for k in (1, 2, 3)]
    assert [len(g) for name, g in cluster.submitted if "3_super" in name] == [6]
    lower = [(r.number, r.face) for r in result.rattles if r.delta < -config.sigma_tol]
    assert lower == [(1, "bottom"), (3, "bottom")]
    assert result.rattles[3].delta == pytest.approx(-20 / area, abs=1e-3)
    text = output.results_path(config).read_text()
    assert "NOT equivalent: rattled one at a time" in text
    assert "relaxation of the bottom face" in text and "RECONSTRUCTION: 1 distinct minimum" in text
    dry = workflow.Replay(config, None, {}, None, dry=True).walk()
    assert [r.delta for r in dry.rattles] == [r.delta for r in result.rattles]


def test_other_face_that_moves(make_config, cluster):
    """The face left alone moved sideways: a NOTE, the gain may be of two faces."""
    from dataclasses import replace
    from XSurf import output
    from XSurf.slab import orient_config
    config = make_config(surface=SUPER)
    _, result, _ = run_to_end(config, cluster, Model(offset=basic))
    first = replace(result.rattles[0], face="top", other_face=0.3)
    text = "\n".join(output.supercell_lines(config, orient_config(config),
                                            replace(result, rattles=(first,))))
    assert "NOTE: the face that was not rattled moved sideways too" in text and "1 top (0.30 A)" in text


@pytest.mark.parametrize("what", ["error", "lost"])
def test_failed_rattle_is_reported(make_config, cluster, what):
    """One rattle fails: the others are judged, the failure is in the results (user)."""
    from XSurf.workflow import Replay
    config = make_config(surface=SUPER)
    bad = lambda folder: what if "_2x2_r2_" in folder.name else "ok"   # noqa: E731
    status, result, _ = run_to_end(config, cluster, Model(offset=basic), kind=bad)
    assert status == "done" and [r.number for r in result.rattles] == [1, 3, 4, 5]
    assert result.rattle_errors[0][:2] == (2, "both")
    assert "     2   both  FAILED: " in (config.run_folder / "Au_results.txt").read_text()
    dry = Replay(config, None, {}, None, dry=True).walk()
    assert len(dry.rattles) == 4 and len(dry.rattle_errors) == 1


def test_every_rattle_failed(make_config, cluster):
    config = make_config(surface={**SUPER, "rattles": 2})
    bad = lambda folder: "error" if "_2x2_" in folder.name else "ok"   # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(offset=basic), kind=bad)
    assert status == "failed" and "3_super: every rattle failed" in why and "pw.x error" in why
    assert [len(g) for name, g in cluster.submitted if "3_super" in name] == [2]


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
    assert status == "done" and result.layers == 4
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
    assert status == "failed" and "no output (see 1_layers_p1/slurm-" in why
    assert why.endswith("; slurm: slurmstepd: error: Detected 1 oom_kill event")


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
    assert list(moved.get_tags()) == list(slab.get_tags())
    assert moved.info["vacuum"] == pytest.approx(15.0)
    placed = place(slab, 30.0)                        # a given height: the cell of a sweep
    assert placed.cell[2, 2] == 30.0 and placed.info["vacuum"] == pytest.approx(30.0 - thickness(slab))
    z = placed.positions[:, 2]
    assert (z.max() + z.min()) / 2 == pytest.approx(15.0)


def times_out(names, times):
    """kind() for the fake cluster: the relaxes whose name contains one of
    `names` are stopped by max_seconds the first `times` times."""
    def kind(folder):
        stopped = sum(1 for _ in folder.glob(f"{folder.name}.part*.pwo"))
        return "timeout" if any(n in folder.name for n in names) and stopped < times else "ok"
    return kind


def test_restart_of_a_relax_stopped_by_max_seconds(make_config, cluster):
    """The user's true_restart.sh in the daemon: the relax of 5 layers is
    stopped twice by max_seconds; it is restarted with restart_mode = 'restart'
    (same name, same outdir), its parts are kept, the run goes on to the same
    result, and the relaxation energy comes from the first part."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(offset=basic),
                                   kind=times_out(["_N_5_"], 2))
    assert status == "done" and result.layers == 4
    point = [p for p in result.layer_points if p.layers == 5][0]
    folder = config.run_folder / "1_layers_p1" / point.name
    assert sorted(f.name for f in folder.glob("*.pwo")) == [
        f"{point.name}.part1.pwo", f"{point.name}.part2.pwo", f"{point.name}.pwo"]
    assert "restart_mode     = 'restart'" in (folder / f"{point.name}.pwi").read_text()
    events = [e for _, _, name, e in Log().entries if name == point.name]
    submits = [e.split()[2:] for e in events if e.startswith("SUBMIT")]
    assert submits == [[], ["restart", "1"], ["restart", "2"]]
    assert Log().submissions("Au", "1_layers_p1", point.name) == 1  # restarts do not count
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
    status, _, _ = run_to_end(config, cluster, model, kind=times_out(["_N_5_"], 2))
    assert status == "failed"
    Log().run_event(config, "RUN START again")
    status, result, _ = run_to_end(config, cluster, model, kind=times_out(["_N_5_"], 2))
    assert status == "done" and result.layers == 4
    folder = next((config.run_folder / "1_layers_p1").glob("*_N_5_*"))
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
    folder = next((config.run_folder / "1_layers_p1").glob("*_N_4_*"))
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
    assert result.eps_bulk == pytest.approx(-3.2) and result.layers == 4
    name = "Au_111_bulk_primitive_k_8_8_8"
    assert phases(config)["0_bulk"] == [name]
    text = (config.run_folder / "0_bulk" / name / f"{name}.pwi").read_text()
    # the fcc primitive cell: one atom, the vectors (a/2)(0, 1, 1) and permutations
    assert "nat              = 1" in text and "2.04000000" in text
    assert "nosym" not in text and "tstress          = .true." in text
