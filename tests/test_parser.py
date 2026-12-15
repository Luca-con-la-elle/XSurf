"""Tests of XSurf/parser.py on real pw.x outputs (tests/data, see README.md there):
- Au111_slab_9_relax.pwo    relax of a 9-layer Au(111) slab (the user's
                            Au_Interface/slab_layers_vacuum_conv/prova_tight_thr.pwo, QE 7.1)
- Au_scf_ecut100.pwo        Au fcc scf (from XBulk's tests)
- CH4_relax_scf_failed.pwo  relax whose 4th scf did not converge: JOB DONE is still printed
- input_error.pwo           first lines of a run that stopped on an input error
"""

from pathlib import Path

import numpy as np
import pytest
from ase.units import Bohr, Ry

from XSurf.parser import parse_text, read_output

DATA = Path(__file__).parent / "data"
SLAB = DATA / "Au111_slab_9_relax.pwo"


def test_slab_relax():
    """Every value against the numbers in the file (grep them to check)."""
    out = read_output(SLAB, "relax")
    assert out.ok and out.problems == []
    assert out.relax_converged and out.n_atoms == 9
    assert len(out.energies) == 12                     # 11 bfgs scf + the final scf
    assert out.first_energy == pytest.approx(-768.45561096 * Ry)     # the unrelaxed slab
    assert out.energy == pytest.approx(-768.45561565 * Ry)           # the relaxed one


def test_slab_cell_and_positions():
    """The cell from "crystal axes" x celldm(1): hexagonal, a = 5.564160 bohr,
    c = 11.626343 a; the final positions as in the "Begin final coordinates" block."""
    out = read_output(SLAB, "relax")
    a = 5.564160 * Bohr
    assert np.allclose(out.cell, [[a, 0, 0], [-a / 2, a * 0.866025, 0], [0, 0, 11.626343 * a]],
                       atol=1e-5)
    assert [label for label, _ in out.positions] == ["Au"] * 9
    assert out.positions[0][1] == pytest.approx((0, 0, -0.0002226969))
    assert out.positions[8][1] == pytest.approx((2 / 3, 1 / 3, 0.5620506864), abs=1e-9)


def test_scf_values():
    out = read_output(DATA / "Au_scf_ecut100.pwo")
    assert out.ok and out.relax_converged is None and out.positions is None
    assert out.energy == out.first_energy == pytest.approx(-295.45056554 * Ry)
    assert out.pressure == 19.49
    assert (out.n_atoms, out.n_kpoints, out.n_symmetries, out.ecutwfc) == (1, 349, 16, 100.0)


def test_pressure_needed_only_for_scf():
    """A relax without "P=" is fine (no tstress for slabs); an scf is not."""
    relax = parse_text(SLAB.read_text().replace("P=", "Q="), "relax")
    assert relax.ok
    scf = parse_text((DATA / "Au_scf_ecut100.pwo").read_text().replace("P=", "Q="))
    assert scf.problems == ["no pressure (is tstress on?)"]


def test_scf_failure_with_job_done():
    out = read_output(DATA / "CH4_relax_scf_failed.pwo", "relax")
    assert out.finished and not out.scf_converged and not out.ok
    assert "an scf did not converge" in out.problems


def test_relax_not_converged():
    text = SLAB.read_text().replace("bfgs converged", "bfgs failed")
    out = parse_text(text, "relax")
    assert "the geometry optimization (bfgs) did not converge" in out.problems


def test_input_error():
    out = read_output(DATA / "input_error.pwo")
    assert out.error == "read_cards: end of file reading atomic positions"
    assert not out.finished and out.energy is None and not out.ok


def test_time_limit_and_killed():
    text = SLAB.read_text().split("bfgs converged")[0]
    out = parse_text(text + "\n     Maximum CPU time exceeded\n", "relax")
    assert out.time_limit and not out.finished and not out.ok
    assert out.first_energy is not None                # energies before the stop are kept


def test_unknown_calculation():
    with pytest.raises(ValueError, match="calculation"):
        parse_text("", "vc-relax")


def test_absolute_magnetization():
    """PwOutput.abs_magnetization: the last "absolute magnetization" (0 only
    without any moment); None if pw.x computed none. Lines of the noncollinear
    Au slab of prove_XSurf/debug_noncolin (A_reference)."""
    lines = ["     total magnetization       =     0.00     0.00     0.45 Bohr mag/cell",
             "     absolute magnetization    =     0.54 Bohr mag/cell",
             "     total magnetization       =    -0.00     0.00    -0.00 Bohr mag/cell",
             "     absolute magnetization    =     0.00 Bohr mag/cell"]
    end = ["!    total energy              =     -10.0 Ry", "   JOB DONE."]
    assert parse_text("\n".join(lines + end)).abs_magnetization == 0.0
    assert parse_text("\n".join(lines[:2] + end)).abs_magnetization == 0.54
    assert parse_text("\n".join(end)).abs_magnetization is None
