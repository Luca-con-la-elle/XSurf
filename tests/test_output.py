"""Tests of XSurf/output.py: the results file of whole runs on the fake
cluster (conftest.py), and the note on dual read from UPF files (as XBulk)."""

from pathlib import Path

import pytest

from XSurf.log import Log
from XSurf.output import results_path, upf_note

from conftest import Model, run_to_end
from test_workflow import basic

PSEUDOPOTS = Path(__file__).parents[2] / "pseudopots"


def test_results_file(make_config, cluster):
    config = make_config(qe={"system": {"degauss": 0.01}})
    status, result, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    path = results_path(config)
    assert Log().entries[-1][3] == f"DONE {path}"
    text = path.read_text()
    for expected in (
            "written by: XSurf ",                     # output.code_version
            "surface (1, 1, 1) of the bulk bravais fcc: a = 4.08",
            "angle 120.00 deg, area 7.2081 A^2", "stacking: A(Au) B(Au) C(Au)",
            "a layer = 1 plane(s), 1 atom(s)",
            "converged: 4 layers, vacuum 10.16 A   (cell c = 17.1335 A)",
            "layer sweeps: 1 (the last: 3-7 layers, all in one cell, c = 26.1335 A = 7 layers + 12 A)",
            "sigma = 48.556 meV/A^2 = 0.7780 J/m^2   (350.00 meV per surface atom)",
            "fit (Fiorentini-Methfessel) through the thickest 4 of 5 slabs (4-7 layers): "
            "sigma_fit = 48.556",
            "sigma(N*, V*) - sigma_fit: -0.000 meV/A^2   tolerance 0.5   within",
            "== Layer sweep 1 (one cell, c = 26.1335 A) ==", "== Vacuum descent (4 layers, step 1 A) ==",
            "V* = 10.16 A: the last vacuum within 0.5 meV/A^2 of sigma(V0) and of sigma_fit",
            "CELL_PARAMETERS angstrom", "ATOMIC_POSITIONS angstrom",
            "top/bottom asymmetry of the spacings: 0.000 %",
            "ecutrho = 200 Ry (dual = 4, your choice)", "note: Au.upf: ?; no suggested cutoffs",
            "slab 1x1 8 8 1, oriented bulk 8 8 8", "P = 0.30 kbar   (~0 if a is the equilibrium",
            "tolerance: 0.5 meV/A^2 on sigma (layers: every slab from N* on within it of "
            "sigma(N_max) and sigma_fit; vacuum: within it of sigma(N*, V0) and sigma_fit)",
            "max_extra = 3 extra layer sweeps", "qe settings: system: degauss = 0.01"):
        assert expected in text, expected
    assert "Supercell" not in text and "NOT equivalent" not in text
    # the layer table: one row per slab, the vacuum of each in the one cell, the
    # distances from sigma(N_max) and sigma_fit, the fit window (x), the chosen
    # one marked, the model's relaxation energy (20 meV per surface atom =
    # 2.775 meV/A^2) and Dd12 = -2 %
    rows = [line for line in text.split("== Layer sweep")[1].split("rule:")[0].splitlines()[1:]
            if line.strip()[:1].isdigit()]
    assert len(rows) == 5 and rows[1].endswith(" <")
    assert [row.split()[2] for row in rows] == ["21.52", "19.16", "16.81", "14.45", "12.09"]
    assert rows[0].split()[6:8] == ["+2.775", "+2.775"] and "x" not in rows[0].split()
    assert all(row.split()[8] == "x" for row in rows[1:])
    assert all("2.775   -2.00" in row for row in rows)
    # the descent: V0 first, the loss marked, the ones after it only reported
    descent = text.split("== Vacuum descent")[1].split("V* =")[0]
    assert descent.count("LOST") == 1 and descent.count("(after the loss)") == 1


def test_results_file_with_reconstruction(make_config, cluster):
    def offset(layers, vacuum, supercell):
        return basic(layers, vacuum, supercell) + (-15.0 if supercell > 1 else 0.0)
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done" and all(r.delta < -config.sigma_tol for r in result.rattles)
    text = results_path(config).read_text()
    assert "== Supercell 2x2: is there a reconstruction? ==" in text
    assert "5 rattles with different seeds: the outer 2 layers displaced by up to 0.05 A" in text
    assert "Dsigma = -2.081 meV/A^2, both faces, as images of each other" in text
    assert "RECONSTRUCTION: 1 distinct minimum lower than the 1x1 by more than 0.5 meV/A^2. " \
        "Convergence in layers and vacuum NOT verified" in text
    assert "supercell 4 4 1" in text


def test_results_file_supercell_without_reconstruction(make_config, cluster):
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    run_to_end(config, cluster, Model(offset=basic))
    assert "no reconstruction found" in results_path(config).read_text()


def test_upf_note_from_text(tmp_path):
    paw = tmp_path / "H.UPF"
    paw.write_text("<PP_INFO>\n    Suggested minimum cutoff for wavefunctions:  46. Ry\n"
                   "    Suggested minimum cutoff for charge density: 221. Ry\n</PP_INFO>\n"
                   '<PP_HEADER pseudo_type="PAW" wfc_cutoff="4.5e1" rho_cutoff="2.2e2"/>\n')
    assert upf_note(paw) == ("H.UPF: PAW (usual dual 8-12); suggested ecutwfc 46 Ry, "
                             "ecutrho 221 Ry (dual 4.8)")
    nc = tmp_path / "Au.upf"
    nc.write_text('<PP_HEADER\npseudo_type="NC"\nrho_cutoff="   1.35500000000E+01"\n/>\n')
    assert upf_note(nc) == "Au.upf: NC (usual dual 4); no suggested cutoffs in the file"
    assert "not readable" in upf_note(tmp_path / "missing.upf")


@pytest.mark.skipif(not (PSEUDOPOTS / "Au.upf").is_file(), reason="the user's pseudopotentials")
def test_upf_note_on_a_real_file():
    assert upf_note(PSEUDOPOTS / "Au.upf").startswith("Au.upf: NC (usual dual 4)")


def test_magnetization_note(make_config, cluster):
    """The rule of PLAN.md (user, 2026-12-15) in the results file: spin none
    says nothing; a magnetic start that vanished everywhere gets the NOTE
    (Au); a magnetic surface on a non-magnetic bulk gets the other NOTE; every
    starting_magnetization 0 is non-magnetic by construction. The moments come
    from the oriented bulk and the final slab (fake pw.x: Model.bulk_moment,
    Model.slab_moment)."""
    from XSurf.output import magnetization_lines
    config = make_config()                                   # spin none
    status, _, _ = run_to_end(config, cluster, Model())
    # (not "magnetization" alone: the tmp folder of this test is in the file)
    assert status == "done" and "magnetization (" not in results_path(config).read_text()
    assert "magnetization:" not in results_path(config).read_text()

    # another prefix: the names do not contain the spin (each slab computed once)
    config = make_config(prefix="Au_mag", spin="collinear", starting_magnetization={"Au": 0.1})
    status, result, _ = run_to_end(config, cluster, Model())
    assert status == "done"
    assert (result.bulk_magnetization, result.final.magnetization) == (0.0, 0.0)
    text = results_path(config).read_text()
    assert "magnetization (absolute, Bohr mag per cell): oriented bulk 0.00;  slab " in text
    assert "NOTE: the magnetization vanished everywhere (absolute < 0.05)" in text
    assert "spin: none (about 2x faster)" in text

    surface = magnetization_lines("noncollinear", {"Au": 0.1},
                                  [("oriented bulk", 0.0), ("slab", 0.3)])
    assert "vanished" not in " ".join(surface)
    assert surface[-1].startswith("NOTE: the surface is magnetic while the bulk is not")
    assert magnetization_lines("noncollinear", {}, [("oriented bulk", None)]) == [
        "magnetization: not computed (every starting_magnetization 0: non-magnetic by "
        "construction, a magnetic state cannot appear)"]


def test_results_file_with_primitive_reference(make_config, cluster):
    """bulk_reference primitive: the results name the primitive bulk, its grid,
    the note on the k-point errors, the two energies of the bulk without a judgement."""
    config = make_config(surface={"miller": [1, 1, 1], "bulk_reference": "primitive"})
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    text = results_path(config).read_text()
    for expected in ("slab 1x1 8 8 1, primitive bulk 8 8 8",
                     "primitive bulk: E_bulk = -3.200000 eV/atom",
                     "note: E_bulk from the primitive cell with your grid",
                     "  E_bulk     = -3.200000 eV/atom\n  E_bulk_fit = -3.200000 eV/atom\n"):
        assert expected in text, expected
    assert "oriented bulk" not in text
    assert "eps_" not in text and "eps =" not in text and "drift" not in text
