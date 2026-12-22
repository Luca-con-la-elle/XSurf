"""Tests of the plots (plots.py), of the read-only replay behind "XSurf plot"
(workflow.Replay with dry=True, cli.cmd_plot), of pw.x's time stamps
(parser.run_interval, PwOutput.started / ended) and of the cost
block of the results file (output.cost_lines). As XBulk's tests/test_plots.py.
"""

from datetime import datetime

import pytest

from conftest import Model, run_to_end

from XSurf import cli, plots
from XSurf.log import Log
from XSurf.output import cost_lines, results_path
from XSurf.parser import parse_text, run_interval


from test_workflow import basic          # layers converged at 4 (one sweep), vacuum at 10 A


def names(config):
    """The plot files of a run, by name."""
    return sorted(p.name for p in plots.folder(config).glob("*.pdf"))


EXPECTED = ["Au_1_layers_p1_E_vs_Natoms.pdf", "Au_1_layers_p1_d_vs_N.pdf",
            "Au_1_layers_p1_sigma_vs_N.pdf", "Au_2_vacuum_d_vs_vacuum.pdf",
            "Au_2_vacuum_sigma_vs_vacuum.pdf"]


def test_plots_of_a_run(make_config, cluster):
    """A run that ends writes the plots of both sweeps (sigma and interlayer
    relaxation) and of the Fiorentini-Methfessel fit, named
    <prefix>_<phase>_<kind>.pdf; the results file says where."""
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    assert names(config) == EXPECTED
    assert f"plots: {plots.folder(config)}  (5 files)" in results_path(config).read_text()


def test_plot_command_draws_only_complete_groups(make_config, cluster, capsys):
    """XSurf plot after a run where one slab of the vacuum descent is missing:
    the layer sweep and its fit are drawn, the descent and what comes after it
    are not; nothing is written in the log, nothing submitted."""
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    slab = sorted((config.run_folder / "2_vacuum").glob("*/*.pwo"))[-1]
    slab.unlink()
    for old in plots.folder(config).glob("*.pdf"):
        old.unlink()
    lines, calls = len(Log().entries), len(cluster.submitted)
    assert cli.main(["plot", str(config.source)], run=cluster) == 0
    assert names(config) == ["Au_1_layers_p1_E_vs_Natoms.pdf", "Au_1_layers_p1_d_vs_N.pdf",
                             "Au_1_layers_p1_sigma_vs_N.pdf"]
    assert "stopped at 2_vacuum" in capsys.readouterr().out
    assert len(Log().entries) == lines and len(cluster.submitted) == calls


# ---------------------------------------------------------------- time stamps

HEAD = "     Program PWSCF v.7.4.1 starts on 16Dec2026 at  3:19:53 \n"
TAIL = "   This run was terminated on:   5: 8: 0  16Dec2026            \n\n   JOB DONE.\n"


def test_stamps():
    text = HEAD + ("     Maximum CPU time exceeded\n"
                   "     Calculation stopped in scf loop at iteration #   979\n") + TAIL
    out = parse_text(text, "relax")
    assert out.started == datetime(2026, 12, 16, 3, 19, 53)
    assert out.ended == datetime(2026, 12, 16, 5, 8, 0)


def test_run_interval(tmp_path):
    done = tmp_path / "a.pwo"
    done.write_text(HEAD + "x\n" * 5000 + TAIL)
    assert run_interval(done) == (datetime(2026, 12, 16, 3, 19, 53),
                                  datetime(2026, 12, 16, 5, 8, 0), False)


# ------------------------------------------------------------------------ cost

def stamped(path, start, end):
    """A minimal pw.x output that ran from start to end ("H:M" on 16Dec2026)."""
    h0, m0 = start.split(":")
    h1, m1 = end.split(":")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"     Program PWSCF v.7.4.1 starts on 16Dec2026 at {int(h0):2d}:{int(m0):2d}: 0\n"
                    f"   This run was terminated on:  {int(h1):2d}:{int(m1):2d}: 0  16Dec2026\n")


def test_cost_counts_parallel_runs_once(make_config):
    """Parallel relaxes of a phase count once in `running`, every time in
    `compute` (as XBulk: tests/test_plots.py there)."""
    config = make_config()
    phase = config.run_folder / "1_layers"
    stamped(phase / "a" / "a.pwo", "10:00", "11:00")
    stamped(phase / "b" / "b.pwo", "10:30", "12:00")
    stamped(phase / "b" / "b.part1.pwo", "9:00", "10:00")
    log = Log().path
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as file:
        file.write("2026-12-16 07:00:00 | Au | Au | Au.upf | - | - | RUN START x\n")
        file.write("2026-12-16 08:00:00 | Au | Au | Au.upf | 1_layers | a | SUBMIT 1_0\n")
    lines = cost_lines(config)
    row = next(line for line in lines if line.startswith("1_layers"))
    assert row.split()[1:] == ["2", "1", "4:00:00", "3:00:00", "3:30:00"]
    assert "h:mm:ss" in lines[1]


@pytest.mark.parametrize("seconds, text", [(0, "0:00:00"), (4.6, "0:00:05"), (59.5, "0:01:00"),
                                           (3725.4, "1:02:05"), (93600, "26:00:00")])
def test_duration(seconds, text):
    from XSurf.output import duration
    assert duration(seconds) == text


# ------------------------------------------------- plot from the run folder alone

def test_run_keeps_a_copy_of_the_input(make_config, cluster):
    """'XSurf run' writes <run folder>/<prefix>.yaml, the input as used."""
    config = make_config()
    assert cli.main(["run", str(config.source)], run=cluster) == 0
    assert cli.input_copy(config).read_text() == config.source.read_text()


def test_plot_from_the_run_folder_on_another_machine(make_config, cluster, tmp_path, capsys):
    """The run folder copied elsewhere, without the UPF files and without the
    log: 'XSurf plot <folder>' reads the copy of the input in it and draws the
    same plots (cli.plot_config: check_pseudos=False, run_dir = the folder's)."""
    import shutil
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    cli.input_copy(config).write_text(config.source.read_text())
    elsewhere = tmp_path / "other_machine" / config.prefix
    shutil.copytree(config.run_folder, elsewhere)
    shutil.rmtree(elsewhere / "plots")
    for upf in config.source.parent.glob("*.upf"):
        upf.unlink()                                 # no pseudopotential anywhere
    Log().path.unlink()                              # no log either
    assert cli.main(["plot", str(elsewhere)], run=cluster) == 0
    made = sorted(p.name for p in (elsewhere / "plots").glob("*.pdf"))
    assert made == names(config)                     # the same set as the run's own
    assert "the run is complete" in capsys.readouterr().out


def test_figure_title(make_config):
    """The title of the figures: material, lattice and surface, from the input;
    a negative index as a bar."""
    assert plots.figure_title(make_config()) == "Au fcc (111)"
    config = make_config(surface={"miller": [1, -1, 0], "supercell": [2, 2]})
    assert plots.figure_title(config) == r"Au fcc (1$\bar{1}$0) 2x2"
