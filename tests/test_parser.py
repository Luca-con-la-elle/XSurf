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
    # the diagnosis (2026-12-16): the 4th scf, stuck at a floor of 4e-11 while
    # the relax had lowered conv_thr from 1e-9 to 1e-11 (upscale)
    assert out.problems[0] == (
        "an scf did not converge (scf 4, 200 iterations; best accuracy 4.0e-11 Ry, "
        "last 2.6e-10 Ry; conv_thr 1.0e-11 Ry (lowered by the relax from 1.0e-09: upscale); "
        "stagnating: no gain in the last 100 iterations)")
    assert out.problems[1].startswith("the geometry optimization (bfgs) did not converge "
                                      "(stopped by the scf that did not converge; 2 bfgs steps; "
                                      "last energy error")


def test_relax_not_converged():
    text = SLAB.read_text().replace("bfgs converged", "bfgs failed")
    out = parse_text(text, "relax")
    assert out.problems[0].startswith("the geometry optimization (bfgs) did not converge "
                                      "(pw.x gave up: bfgs history reset twice")
    assert out.scf_detail is None


@pytest.mark.parametrize("phrase, why", [
    ("The maximum number of steps has been reached.", "nstep reached"),
    ("history already reset at previous step: stopping", "pw.x gave up"),
    ("Maximum CPU time exceeded", "stopped by max_seconds"),
    ("", "the run ended before")])
def test_relax_diagnosis(phrase, why):
    from XSurf.parser import relax_diagnosis
    text = ("number of bfgs steps    =   7\n     Energy error            =      3.8E-05 Ry\n"
            "     Gradient error          =      8.6E-04 Ry/Bohr\n" + phrase)
    assert relax_diagnosis(text) == (f"{why}" if why != "pw.x gave up" else
                                     "pw.x gave up: bfgs history reset twice in a row "
                                     "(trust radius too small)") + \
        "; 7 bfgs steps; last energy error 3.8e-05 Ry, gradient error 8.6e-04 Ry/Bohr"


def test_scf_diagnosis_still_improving():
    from XSurf.parser import scf_diagnosis
    lines = ["     scf convergence threshold =      1.0E-08", "     Self-consistent Calculation"]
    lines += [f"     estimated scf accuracy    <      {10.0 ** -(i / 4):.1E} Ry" for i in range(20)]
    lines.append("     convergence NOT achieved after  20 iterations: stopping")
    assert scf_diagnosis("\n".join(lines)) == (
        "scf 1, 20 iterations; best accuracy 1.8e-05 Ry, last 1.8e-05 Ry; conv_thr 1.0e-08 Ry; "
        "still improving")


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


# ----------------------------------------------------- moments per atom (2026-12-21)

# Excerpts of real pw.x 7.4.1 outputs: TESI/prove_XSurf Au_111_us_v2 (nspin = 2; the
# numbers changed, Au has no moment) and Ni_111_nc (noncollinear).
COLLINEAR = """
     number of atoms/cell      =            2
     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom   1 (R=0.412)  charge=  9.4064  magn=  0.1000
     atom   2 (R=0.412)  charge=  9.4613  magn=  0.2000

     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom   1 (R=0.412)  charge=  9.4064  magn=  0.7306
     atom   2 (R=0.412)  charge=  9.4613  magn= -0.7187
"""
NONCOLLINEAR = """
     number of atoms/cell      =            2
 ==============================================================================
     atom number    1 relative position :    0.0000  -0.0000   2.8203
     charge :    16.636574  (integrated on a sphere of radius 0.412)
     magnetization :          0.000000   -0.000000    0.729988
     magnetization/charge:    0.000000   -0.000000    0.043878
     polar coord.: r, theta, phi [deg] :     0.729988    0.000000  360.000000

 ==============================================================================

 ==============================================================================
     atom number    2 relative position :   -0.0000   0.5774   3.6249
     charge :    16.709835  (integrated on a sphere of radius 0.412)
     magnetization :          0.000000   -0.000000   -0.718104
     magnetization/charge:    0.000000   -0.000000    0.042975
     polar coord.: r, theta, phi [deg] :     0.718104    0.000000  360.000000
"""


def test_site_moments():
    """The last report counts; numbers with nspin = 2, vectors in noncollinear; None
    without spin or if some atom is missing."""
    assert parse_text(COLLINEAR).site_moments == (0.7306, -0.7187)
    assert parse_text(NONCOLLINEAR).site_moments == ((0.0, 0.0, 0.729988), (0.0, 0.0, -0.718104))
    assert parse_text(COLLINEAR.rsplit("     atom   2", 1)[0]).site_moments is None
    assert parse_text(NONCOLLINEAR.rsplit("     atom number", 1)[0]).site_moments is None
    assert read_output(DATA / "Au_scf_ecut100.pwo").site_moments is None or \
        len(read_output(DATA / "Au_scf_ecut100.pwo").site_moments) == 1
