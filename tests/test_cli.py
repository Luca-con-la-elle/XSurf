"""Tests of XSurf/cli.py: show, and run, stop, status, daemon (as XBulk's) on
the fake cluster (conftest.py). No real daemon is ever started (conftest.FakePopen)."""

import yaml
from ase.io import read

from XSurf import daemon
from XSurf.cli import main
from XSurf.log import Log

from conftest import FakePopen, RUN_YAML
from test_config import BASE


def test_show(tmp_path, capsys):
    (tmp_path / "Au.upf").write_text("fake")
    path = tmp_path / "Au.yaml"
    path.write_text(yaml.safe_dump({**BASE, "surface": {"miller": [1, 1, 1], "supercell": [2, 2]}}))
    xyz = tmp_path / "slab.xyz"
    assert main(["show", str(path), "--layers", "4", "--xyz", str(xyz)]) == 0
    out = capsys.readouterr().out
    assert "stacking: A B C" in out and "FAILED" not in out and "supercell 2x2" in out
    # the cell of the first layer sweep: 7 layers (6 spacings of 2.3556 A) + 12 A
    assert "first layer sweep: one cell, c = 26.1335 A (7 layers + 12 A)" in out
    assert "3: 21.42" in out and "7: 12.00" in out
    assert len(read(xyz)) == 16                      # 4 layers x 1 atom x 2x2


def test_show_engine_mlip(tmp_path, capsys):
    """XSurf show with the engine mlip (2026-12-27): the same slab, no k-points (none
    exist), the rattle modes of the supercell still printed."""
    from test_config import MLIP
    path = tmp_path / "Au.yaml"
    path.write_text(yaml.safe_dump({**MLIP, "surface": {"miller": [1, 1, 1], "supercell": [2, 2]}}))
    assert main(["show", str(path), "--layers", "4"]) == 0
    out = capsys.readouterr().out
    assert "stacking: A B C" in out and "engine mlip: no k-points; model emt" in out
    assert "k-points from the bulk grid" not in out and "rattled" in out


def test_show_missing_entry(tmp_path, capsys):
    path = tmp_path / "Au.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in BASE.items() if k != "surface"}))
    assert main(["show", str(path)]) == 1
    assert "surface" in capsys.readouterr().err


def test_run_writes_job_script_and_start(make_config, cluster, capsys):
    config = make_config()
    assert main(["run", str(config.source)], run=cluster) == 0
    assert (config.run_folder / "job.sh").read_text().startswith("#!/bin/bash\n#SBATCH --time")
    assert Log().active_runs() == {"Au": str(config.source)}
    assert len(FakePopen.calls) == 1                          # the daemon was started
    assert cluster.submitted == []                            # only the daemon submits
    assert "started" in capsys.readouterr().out


def test_missing_entry_is_one_line(make_config, capsys):
    config = make_config()
    config.source.write_text(yaml.safe_dump({k: v for k, v in RUN_YAML.items() if k != "ecutwfc"}))
    assert main(["run", str(config.source)]) == 1
    assert capsys.readouterr().err.strip() == "XSurf: Au.yaml: missing ecutwfc"
    assert Log().active_runs() == {}


def test_stop_cancels_the_jobs_in_the_queue(make_config, cluster, capsys):
    config = make_config()
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)                                  # the oriented bulk: job 1000
    cluster.queue["999_0"] = "RUNNING"                        # someone else's job
    assert main(["stop", str(config.source)], run=cluster) == 0
    assert cluster.cancelled == ["1000"]
    assert Log().active_runs() == {}
    assert "1 job(s) cancelled" in capsys.readouterr().out
    # restart: the cancelled calculation is submitted again
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)
    assert len(cluster.submitted) == 2 and cluster.submitted[1] == cluster.submitted[0]


def test_status(make_config, cluster, capsys):
    config = make_config()
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "daemon: not running" in out and "no active run" in out
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)
    capsys.readouterr()
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "== Au: " in out and "NOT advancing: the daemon is not running" in out
    # the table of the run, as "XSurf status <file>" (user, 2026-12-28): its log lines
    assert " | Au | Au | Au.upf | 0_bulk | " in out and "SUBMIT 1000_0" in out
    assert "in the queue: 1; ended, not read yet by the daemon: 0" in out
    cluster.queue.clear()                                     # the job ended, no beat since
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "in the queue: 0; ended, not read yet by the daemon: 1" in out
    assert "0_bulk/Au_111_bulk_k_" in out
    main(["status", str(config.source), "-n", "2"], run=cluster)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(" | Au | " in line for line in lines)
    assert lines[-1].endswith("SUBMIT 1000_0")


def test_status_shows_every_run_and_n(make_config, cluster, capsys):
    """Two active runs: each one with its own table, at most -n lines each."""
    first = make_config()
    second = first.source.with_name("Ag.yaml")              # a second input, its own file
    second.write_text(yaml.safe_dump({**RUN_YAML, "prefix": "Ag"}))
    for path in (first.source, second):
        main(["run", str(path)], run=cluster)
    daemon.beat(run=cluster)
    capsys.readouterr()
    main(["status", "-n", "1"], run=cluster)
    out = capsys.readouterr().out
    for prefix in ("Au", "Ag"):
        block = out.split(f"== {prefix}: ")[1].split("\n== ")[0].splitlines()
        assert sum(f" | {prefix} | " in line for line in block) == 1     # its last line only
        assert block[1].endswith("SUBMIT " + block[1].split("SUBMIT ")[-1])


def test_daemon_beat_prints_the_mlip_mark(tmp_path, capsys):
    """"XSurf daemon beat" prints daemon.MLIP_MARK when an active run has engine mlip
    (the daemon then keeps the fast rhythm), nothing otherwise."""
    assert main(["daemon", "beat"]) == 0
    assert daemon.MLIP_MARK not in capsys.readouterr().out
    yaml = tmp_path / "m.yaml"
    yaml.write_text("engine: mlip\n")
    Log().run_event(type("C", (), {"prefix": "M", "elements": (), "pseudos": {},
                                   "run_folder": tmp_path / "M", "engine": "qe"})(),
                    f"RUN START {yaml}")
    main(["daemon", "beat", "--mlip-only"])
    assert daemon.MLIP_MARK in capsys.readouterr().out


def test_daemon_commands(capsys):
    assert main(["daemon", "status"]) == 0
    assert "not running" in capsys.readouterr().out
    assert main(["daemon", "start", "--interval", "30"]) == 0
    assert FakePopen.calls[-1][-2:] == ["--interval", "30"]
    assert main(["daemon", "stop"]) == 0
    assert "not running" in capsys.readouterr().out


def test_daemon_beat_is_one_beat(make_config, cluster):
    """"XSurf daemon beat": what the daemon runs in its child process."""
    config = make_config()
    main(["run", str(config.source)], run=cluster)
    assert main(["daemon", "beat"], run=cluster) == 0
    assert len(cluster.submitted) == 1                        # the bulk reference
