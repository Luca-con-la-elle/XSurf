"""Whole runs of the engine mlip (2026-12-27, as XBulk's tests/test_mlip_run.py),
with the fake cluster of conftest running the real mlip.compute on each group (the
model: ASE's EMT, config.EMT_MODEL). What is tested is the walk of
workflow.Replay with the engine mlip: the same phases as pw.x (bulk reference,
layer sweep, vacuum descent, supercell), one task per group, no k-points, the
results file, the plots, the cost, the dry replay, a lost job, an error of the model.

Au(111) with EMT: a short-ranged potential, so sigma converges in a few layers
and does not change with the vacuum beyond its cutoff (~5 A): the run must find
N* in the first sweep and pass every vacuum down to minimum_vacuum.
"""

import re
import pytest
import yaml

from XSurf.config import load_config
from XSurf.log import Log
from XSurf.output import results_path
from XSurf.slurm import SlurmError, write_job_script
from XSurf.workflow import Replay, advance
from conftest import run_to_end

A0_EMT = 4.056                     # Angstrom, fcc Au of EMT: the bulk of the SAME model

MLIP_RUN = {
    "engine": "mlip", "prefix": "Au",
    "structure": {"bravais": "fcc", "a": A0_EMT, "positions_crystal": [["Au", 0, 0, 0]]},
    "surface": {"miller": [1, 1, 1]},
    "convergence": {"layers": {"start": 3, "step": 1, "nstep": 5},
                    "starting_vacuum": 10.0, "minimum_vacuum": 7.0, "vacuum_step": 1.0},
    "mlip": {"model": "emt", "cluster": "#!/bin/bash\n#SBATCH --time=00:30:00\n"},
    "run_dir": "runs",                     # no outdir: the engine mlip does not need it
}


@pytest.fixture
def make_mlip(tmp_path):
    """make_mlip(**changes) -> Config of MLIP_RUN changed, job.sh written as
    "XSurf run" would (conftest's no_real_daemon puts the global log in tmp_path)."""
    def make(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**MLIP_RUN, **changes}))
        config = load_config(path)
        write_job_script(config)
        return config
    return make


def phases(config):
    """{phase folder: [calculation names]} on disk (not plots/)."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir() and p.name != "plots"}


def test_run_reaches_done(make_mlip, cluster):
    """The same phases as pw.x; the same names; sigma of
    EMT's Au(111) (~0.03-0.04 eV/A^2) converged in the first sweep."""
    config = make_mlip()
    status, result, beats = run_to_end(config, cluster, model=None)
    assert status == "done", result
    folders = phases(config)
    assert list(folders) == ["0_bulk", "1_layers_p1", "2_vacuum"]
    assert folders["0_bulk"] == ["oriented"]
    assert len(folders["1_layers_p1"]) == 6
    assert all(re.fullmatch(r"N_\d+_c_[\d.]+", name) for name in folders["1_layers_p1"])
    assert result.sweeps == 1 and 3 <= result.layers <= 5
    assert (result.grid, result.grid_super, result.bulk_grid) == (None, None, None)
    assert 0.02 < result.final.sigma < 0.06
    assert abs(result.bulk_pressure) < 1.0             # the bulk of the same model: P ~ 0
    # every vacuum passes: V* = the smallest one, V0 - k step >= minimum_vacuum
    assert result.vacuum_failed is None and 7.0 <= result.vacuum < 8.0
    assert result.final.relaxation is None or result.final.relaxation >= 0
    assert result.bulk_magnetization is None
    assert "DONE" in Log().entries[-1][3]


def test_one_task_per_group(make_mlip, cluster):
    """Every group is one job of ONE task with all its names; the log has
    SUBMIT <job>_0 for every calculation of the group; job.sh ends with the
    command XSurf adds; each calculation has only .json and .mlo."""
    config = make_mlip()
    run_to_end(config, cluster, model=None)
    assert [len(names) for _, names in cluster.submitted][:2] == [1, 6]
    submits = [e[3] for e in Log().entries if e[3].startswith("SUBMIT") and e[1] == "1_layers_p1"]
    assert len(submits) == 6 and len(set(submits)) == 1 and submits[0].endswith("_0")
    assert (config.run_folder / "job.sh").read_text().rstrip().endswith("-m XSurf.mlip")
    calc = config.run_folder / "1_layers_p1" / phases(config)["1_layers_p1"][0]
    assert sorted(p.suffix for p in calc.iterdir()) == [".json", ".mlo"]


def test_supercell_finds_no_reconstruction(make_mlip, cluster):
    """Au(111) 2x2 with EMT, 2 rattles: the relaxed supercells come back to the 1x1
    within the tolerance (no RECONSTRUCTION), the k-points of the supercell are
    None too."""
    config = make_mlip(surface={"miller": [1, 1, 1], "supercell": [2, 2], "rattles": 2})
    status, result, _ = run_to_end(config, cluster, model=None)
    assert status == "done", result
    assert len(phases(config)["3_super"]) == 2
    assert all(re.search(r"_2x2_r\d+", name)
               for name in phases(config)["3_super"])
    assert all(abs(r.delta) < config.sigma_tol for r in result.rattles)
    assert "RECONSTRUCTION" not in results_path(config).read_text()


def test_bulk_reference_primitive_is_the_same(make_mlip, cluster):
    """No k-points: the primitive cell and the oriented cell give the same eps_bulk
    (a model has no k-point error to cancel)."""
    oriented = run_to_end(make_mlip(), cluster, model=None)[1]
    primitive = run_to_end(make_mlip(surface={"miller": [1, 1, 1],
                                              "bulk_reference": "primitive"}),
                           cluster, model=None)[1]
    assert primitive.eps_bulk == pytest.approx(oriented.eps_bulk, abs=1e-6)
    assert primitive.final.sigma == pytest.approx(oriented.final.sigma, abs=1e-6)


def test_results_file(make_mlip, cluster):
    """The results file of the engine mlip: the model and its use, the slab, the
    sweeps, the optimizer criteria and the cost of the mlip runs; nothing of pw.x."""
    config = make_mlip()
    run_to_end(config, cluster, model=None)
    text = results_path(config).read_text()
    for wanted in ("engine: mlip", "model: emt", "devices: cpu", "optimizer bfgs",
                   "the model is used as it is", "== The slab ==", "== Surface energy ==",
                   "== Layer sweep 1", "== Vacuum descent", "no cutoff, no k-points",
                   "every force component <=", "== Cost (time of the mlip runs, h:mm:ss) =="):
        assert wanted in text, wanted
    for unwanted in ("pseudopotentials", "ecutwfc", "k-points:", "Bohr mag", "pw.x thresholds",
                     "qe settings"):
        assert unwanted not in text, unwanted
    plots = sorted(p.name for p in (config.run_folder / "plots").iterdir())
    assert "Au_1_layers_p1_sigma_vs_N.pdf" in plots and "Au_2_vacuum_sigma_vs_vacuum.pdf" in plots


def test_dry_replay_reads_the_outputs(make_mlip, cluster):
    """XSurf plot (Replay dry): the same result from the .mlo files alone."""
    config = make_mlip()
    status, result, _ = run_to_end(config, cluster, model=None)
    again = Replay(config, None, {}, dry=True).walk()
    assert again.final.sigma == pytest.approx(result.final.sigma)
    assert again.layers == result.layers


def test_lost_job_fails_with_no_output(make_mlip, cluster):
    """A job that wrote nothing (node died): the run stops at that group."""
    config = make_mlip()
    status, why, _ = run_to_end(config, cluster, model=None,
                                kind=lambda folder: "lost" if "1_layers" in str(folder) else "ok")
    assert status == "failed" and "1_layers_p1" in why and "no output" in why


def test_error_of_the_model_fails_the_run(make_mlip, cluster):
    """Fe has no EMT potential: the bulk reference fails with the error of the
    model, in the terms of the engine (mlip error)."""
    config = make_mlip(structure={"bravais": "bcc", "a": 2.87,
                                  "positions_crystal": [["Fe", 0, 0, 0]]},
                       surface={"miller": [1, 1, 0]})
    status, why, _ = run_to_end(config, cluster, model=None)
    assert status == "failed" and "0_bulk" in why and "mlip error: NotImplementedError" in why


@pytest.mark.parametrize("ended", [False, True])
def test_job_taken_without_an_answer(make_mlip, cluster, ended):
    """sbatch too slow (tests/test_recover.py): the one task found is every name's."""
    config = make_mlip()
    cluster.sbatch = ["ok", "slow"]
    advance(config, Log(), {}, run=cluster)
    cluster.finish(None)
    with pytest.raises(SlurmError):
        advance(config, Log(), {}, run=cluster)
    if ended:
        cluster.finish(None)
    assert run_to_end(config, cluster, model=None)[0] == "done"
    submits = [e for _, ph, _, e in Log().entries if ph == "1_layers_p1" and e.startswith("SUBMIT")]
    assert submits == ["SUBMIT 1001_0"] * 6
    assert [job for job, _ in cluster.submitted].count("XS_Au_1_layers_p1") == 1
