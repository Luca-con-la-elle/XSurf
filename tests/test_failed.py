"""Tests of <prefix>_failed.txt (output.failed_text), of the diagnosis of a failed
calculation (diagnosis.py) and of the note on spin and pseudopotentials (as XBulk)."""

import numpy as np
import pytest

from XSurf import cli, diagnosis
from XSurf.log import Log
from XSurf.output import failed_path, relativity_lines, results_path, upf_relativity
from XSurf.parser import parse_text
from XSurf.workflow import advance

from conftest import (AREA_111, RUN_YAML, Model, read_input, relax_that_stops, run_to_end,
                      scf_that_swings)

SUPER = {"miller": [1, 1, 1], "supercell": [2, 2], "rattles": 2}


def basic(layers, vacuum, supercell):
    """meV per surface atom: the layers converge at 4, the vacuum at 10 A."""
    return (20.0 if layers < 4 else 0.0) + (20.0 if vacuum < 9.9 else 0.0)


def fails(phase, what, start=""):
    """kind(): the calculations of a phase whose name starts with `start` end with `what`."""
    return lambda folder: (what if folder.parent.name == phase
                           and folder.name.startswith(start) else "ok")


# ------------------------------------------------------------------ statistics

def test_tail_of_noise_and_of_a_trend():
    noise = diagnosis.tail([5.0 + (-1) ** i for i in range(400)])
    assert (noise.points, noise.total) == (100, 400)
    assert noise.mean == pytest.approx(5.0) and noise.sigma == pytest.approx(1.0)
    assert noise.drift == pytest.approx(0.0) and noise.step == pytest.approx(2.0)
    assert not noise.moving
    line = diagnosis.tail(np.arange(400.0))
    assert line.drift == pytest.approx(50.0) and line.moving
    assert diagnosis.tail([1.0, 2.0, 3.0]) is None


def test_scf_lines():
    """+-1 mRy = 13.6 meV on a cell of 2 atoms and 10 A^2: 6.8 meV/atom, 0.68 meV/A^2."""
    text = "number of atoms/cell = 2\n" + "\n".join(scf_that_swings())
    out = parse_text(text, "relax")
    assert len(out.failed_scf_energies) == 40
    lines = "\n".join(diagnosis.lines(out, 10.0, 0.5, 1e-3))
    assert "last 10 of 40 scf iterations" in lines and "std 6.8, drift" in lines
    assert "std 0.68, " in lines and "(tolerance on sigma 0.5: ABOVE)" in lines
    assert "fixed value" in lines
    bulk = "\n".join(diagnosis.lines(parse_text(text, "scf"), None, 0.5, 1e-3))
    assert "meV/atom" in bulk and "surface energy" not in bulk


def test_relax_lines():
    out = parse_text("\n".join(relax_that_stops()), "relax")
    assert len(out.gradients) == 20
    lines = "\n".join(diagnosis.lines(out, 10.0, 0.5, 1e-3))
    assert "largest force, last 5 of 20 bfgs steps" in lines and "mean ABOVE" in lines
    assert "lowest of all 2.0e-03" in lines


# ------------------------------------------------------------------ whole runs

def test_failed_slab(make_config, cluster):
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(offset=basic),
                                kind=fails("1_layers_p1", "unconverged", "N_5_"))
    assert status == "failed" and "1_layers_p1/N_5_c_" in why and "an scf did not converge" in why
    text = failed_path(config).read_text()
    for part in ["std", "drift", "oriented bulk: E_bulk = -3.200000 eV/atom, P = 0.30 kbar",
                 "  N_3_c_", "  N_7_c_", "== Settings =="]:
        assert part in text, part
    assert not results_path(config).exists() and "N* =" not in text
    assert "see Au_failed.txt" in Log().entries[-1][3]


def test_two_failures_in_a_group_and_a_new_start(make_config, cluster, tmp_path):
    config = make_config()
    kind = lambda folder: {"N_4": "error", "N_6": "nstep"}.get(folder.name[:3], "ok")  # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(offset=basic), kind=kind)
    assert status == "failed" and "(failed too: N_6_c_" in why
    text = failed_path(config).read_text()
    assert "2 calculations of the same group failed" in text
    assert "pw.x error" in text and "largest force" in text
    cli.main(["run", str(tmp_path / "Au.yaml")], run=cluster)
    assert not failed_path(config).exists()
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done" and not failed_path(config).exists()


def test_a_failure_waits_for_the_rest_of_its_group(make_config, cluster):
    """The bulk is done; one slab ends without output while the others are running: the
    run stops only when they have left the queue, and submits nothing else."""
    config = make_config()
    advance(config, Log(), {}, run=cluster)
    cluster.finish(Model())
    advance(config, Log(), {}, run=cluster)
    first = next(iter(cluster.queue))
    waiting = {k: "RUNNING" for k in cluster.queue if k != first}
    assert advance(config, Log(), waiting, run=cluster)[0] == "running"
    assert any(e[3].startswith("FAILED") for e in Log().entries)
    assert advance(config, Log(), {}, run=cluster)[0] == "failed"
    assert len(cluster.submitted) == 2


def test_failed_bulk(make_config, cluster):
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(), kind=fails("0_bulk", "unconverged"))
    assert status == "failed" and "0_bulk/oriented" in why
    text = failed_path(config).read_text()
    assert "no good calculation" in text and "surface energy" not in text and "std" in text


def test_nodes_where_mpi_does_not_start(make_config, cluster):
    """The cause names the node, the advice is given once; nothing is submitted again."""
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(offset=basic),
                                kind=fails("1_layers_p1", "node"))
    assert status == "failed" and "never started: MPI failed to start on node lrdn2354" in why
    text = failed_path(config).read_text()
    assert text.count("(PMIX ERROR: OUT-OF-RESOURCE)") == 5
    assert text.count("#SBATCH --exclude=lrdn2354") == 1
    assert len(cluster.submitted) == 2


def test_sweep_without_n_star(make_config, cluster):
    """No calculation failed: the cause is the sweep, and its points are in the file."""
    config = make_config(convergence={**RUN_YAML["convergence"], "max_extra": 0})
    status, _, _ = run_to_end(config, cluster, Model(offset=lambda n, v, s: 10.0 * (n % 2)))
    assert status == "failed"
    text = failed_path(config).read_text()
    assert "1_layers_p1: no converged number of layers;  sigma_fit = " in text
    assert "statistics on" not in text and "E_bulk_fit" not in text


def test_needed_vacuum_failed(make_config, cluster):
    """The largest vacuum of the descent fails: the layer sweep is in the file."""
    config = make_config()

    def kind(folder):
        if folder.parent.name != "2_vacuum":
            return "ok"
        largest = max(folder.parent.glob("N_*"), key=lambda p: float(p.name.split("_c_")[1]))
        return "unconverged" if folder == largest else "ok"
    status, why, _ = run_to_end(config, cluster, Model(offset=basic), kind=kind)
    assert status == "failed" and "needed" in why
    text = failed_path(config).read_text()
    assert "1_layers_p1: N* = 4" in text and "last 10 of 40 scf iterations" in text


def test_every_rattle_failed_keeps_the_1x1(make_config, cluster):
    config = make_config(surface=SUPER)
    status, _, _ = run_to_end(config, cluster, Model(offset=basic),
                              kind=fails("3_super", "unconverged"))
    assert status == "failed"
    text = failed_path(config).read_text()
    for part in ["only the supercell failed", "== Surface energy ==", "== Vacuum descent",
                 "== Final slab", "== Parameters ==", "2 calculations of the same group failed"]:
        assert part in text, part
    assert "== Supercell" not in text


def test_one_failed_rattle_is_still_tolerated(make_config, cluster):
    config = make_config(surface=SUPER)
    kind = lambda folder: "error" if folder.name.endswith("_r1") else "ok"    # noqa: E731
    status, result, _ = run_to_end(config, cluster, Model(offset=basic), kind=kind)
    assert status == "done" and len(result.rattle_errors) == 1
    assert not failed_path(config).exists()


def test_longer_sweep_with_the_same_prefix(make_config, cluster):
    """After a FAILED sweep the user gives more layers: the cell is taller, so no slab of
    the old cell may be taken (the height is in the names)."""
    layers = {"start": 3, "step": 1, "nstep": 4}
    odd = lambda n, v, s: 30.0 if n < 6 else 0.0                              # noqa: E731
    config = make_config(convergence={**RUN_YAML["convergence"], "max_extra": 0})
    assert run_to_end(config, cluster, Model(offset=odd))[0] == "failed"
    config = make_config(convergence={**RUN_YAML["convergence"], "max_extra": 0,
                                      "layers": {**layers, "nstep": 9}})
    Log().run_event(config, "RUN START again")
    status, result, _ = run_to_end(config, cluster, Model(offset=odd))
    assert status == "done" and result.layers == 6
    cells = {p.name: round(read_input(config.run_folder / "1_layers_p1" / p.name
                                      / f"{p.name}.pwi")["cell"][2, 2], 4)
             for p in result.layer_points}
    assert set(cells.values()) == {round(result.layer_height, 4)}
    assert result.fit.sigma == pytest.approx(0.35 / AREA_111, rel=1e-2)


# ------------------------------------------------------- spin and pseudopotentials

@pytest.mark.parametrize("header, kind", [
    ('<PP_HEADER relativistic="full" has_so="T"/>', "full"),
    ('<PP_HEADER relativistic="scalar" has_so="F"/>', "scalar"),
    ('<PP_HEADER relativistic="no" has_so=".false."/>', "no"),
    ("Generated with a Scalar-Relativistic Calculation", "scalar"),
    ("<PP_ADDINFO>", "full"), ("fake", None)])
def test_upf_relativity(tmp_path, header, kind):
    (tmp_path / "X.upf").write_text(header)
    assert upf_relativity(tmp_path / "X.upf") == kind


@pytest.mark.parametrize("spin, kind, compatible", [
    ("none", "scalar", True), ("collinear", "no", True), ("noncollinear", "full", True),
    ("none", "full", False), ("collinear", "full", False), ("noncollinear", "scalar", False)])
def test_relativity_lines(make_config, tmp_path, spin, kind, compatible):
    config = make_config(spin=spin, starting_magnetization={"Au": 0.1})
    (tmp_path / "Au.upf").write_text(f'relativistic="{kind}"')
    text = "\n".join(relativity_lines(config))
    assert text.endswith(": compatible") == compatible
    assert ("NOTE" in text and "NOT compatible" in text) != compatible
