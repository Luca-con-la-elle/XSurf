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
    assert len(read(xyz)) == 16                      # 4 layers x 1 atom x 2x2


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
    assert "Au: " in capsys.readouterr().out
    main(["status", str(config.source), "-n", "2"], run=cluster)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(" | Au | " in line for line in lines)
    assert lines[-1].endswith("SUBMIT 1000_0")


def test_daemon_commands(capsys):
    assert main(["daemon", "status"]) == 0
    assert "not running" in capsys.readouterr().out
    assert main(["daemon", "start", "--interval", "30"]) == 0
    assert FakePopen.calls[-1][-2:] == ["--interval", "30"]
    assert main(["daemon", "stop"]) == 0
    assert "not running" in capsys.readouterr().out
