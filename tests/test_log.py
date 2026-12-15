"""Tests of XSurf/log.py (copied from XBulk, where it is tested through the
workflow and the daemon): the lines written, what is read back, the list
of active runs."""

from types import SimpleNamespace

import pytest

from XSurf.log import NO_POINT, SEPARATOR, Log, default_path, run_log_path

# What Log.write reads from a config: prefix, elements, pseudos
AU = SimpleNamespace(prefix="Au", elements=("Au",), pseudos={"Au": "Au.upf"})
PT = SimpleNamespace(prefix="Pt", elements=("Pt",), pseudos={"Pt": "Pt.upf"})
NAME = "Au_111_t0_N_3_vac_12_1x1_k_16_16_1_relax"


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path / "xsurf.log")


def test_default_path(monkeypatch, tmp_path):
    monkeypatch.setenv("XSURF_HOME", str(tmp_path))
    assert default_path() == tmp_path / "xsurf.log"
    monkeypatch.delenv("XSURF_HOME")
    assert default_path().parent.name == ".xsurf"


def test_line_format(log):
    log.write(AU, "1_layers", NAME, "SUBMIT 1000_0")
    fields = log.path.read_text().strip().split(SEPARATOR)
    assert fields[1:] == ["Au", "Au", "Au.upf", "1_layers", NAME, "SUBMIT 1000_0"]


def test_event_text_cannot_break_the_line(log):
    log.write(AU, "1_layers", NAME, "FAILED a | b\nc")
    assert Log(log.path).last_event("Au", "1_layers", NAME) == "FAILED a / b c"


def test_read_back(log):
    log.run_event(AU, "RUN START /x/Au.yaml")
    log.write(AU, "1_layers", NAME, "SUBMIT 1000_2")
    log.write(AU, "1_layers", NAME, "RUNNING")
    again = Log(log.path)                          # a new process reads the file
    assert again.last_event("Au", "1_layers", NAME) == "RUNNING"
    index, job, task = again.last_submit("Au", "1_layers", NAME)
    assert (job, task) == ("1000", 2) and index > again.last_start("Au")
    assert again.submissions("Au", "1_layers", NAME) == 1
    assert again.last_submit("Au", "1_layers", "other") is None


def test_active_runs_and_jobs(log):
    log.run_event(AU, "RUN START /x/Au.yaml")
    log.run_event(PT, "RUN START /x/Pt.yaml")
    log.write(AU, "1_layers", NAME, "SUBMIT 1000_0")
    log.write(AU, "2_vacuum", NAME, "SUBMIT 1001_0")
    log.run_event(PT, "DONE /x/Pt/Pt_results.txt")
    assert log.active_runs() == {"Au": "/x/Au.yaml"}
    assert log.submitted_jobs("Au") == ["1000", "1001"]
    log.run_event(AU, "STOP")
    assert log.active_runs() == {}


def test_note(log):
    log.note("squeue failed")
    assert log.entries[-1] == (NO_POINT, "daemon", NO_POINT, "squeue failed")


def test_run_log(log, tmp_path):
    """Each line of a run also goes to <run folder>/<prefix>.log; the daemon's
    notes and objects without a run folder only to the global log."""
    au = SimpleNamespace(prefix="Au", elements=("Au",), pseudos={"Au": "Au.upf"},
                         run_folder=tmp_path / "runs" / "Au")
    log.run_event(au, "RUN START /x/Au.yaml")
    log.write(au, "1_layers", NAME, "SUBMIT 1000_0")
    log.write(AU, "1_layers", NAME, "OK")              # no run folder: global only
    log.note("squeue failed")
    run_log = tmp_path / "runs" / "Au" / "Au.log"
    assert run_log_path(au) == run_log and run_log_path(AU) is None
    lines = run_log.read_text().splitlines()
    assert len(lines) == 2 and lines == log.path.read_text().splitlines()[:2]
    assert lines[1].endswith("SUBMIT 1000_0")
