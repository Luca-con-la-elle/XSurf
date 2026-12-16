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
            "converged: 6 layers, vacuum 10 A   (most converged computed: 9 layers, 16 A)",
            "sigma = 48.556 meV/A^2 = 0.7780 J/m^2   (350.00 meV per surface atom)",
            "fit (Fiorentini-Methfessel) through the 4 converged slabs (6-9 layers, 12 A)",
            "fit - direct: +0.000 meV/A^2   tolerance 0.5   within",
            "== Layer sweep (vacuum 12 A) ==", "== Vacuum sweep (6 layers) ==",
            "recheck: 9 layers at 10 A vs 6 layers", "passes: 1",
            "CELL_PARAMETERS angstrom", "ATOMIC_POSITIONS angstrom",
            "top/bottom asymmetry of the spacings: 0.000 %",
            "ecutrho = 200 Ry (dual = 4, your choice)", "note: Au.upf: ?; no suggested cutoffs",
            "slab 1x1 8 8 1, oriented bulk 8 8 8", "P = 0.30 kbar   (~0 if a is the equilibrium",
            "tolerance: 0.5 meV/A^2 on sigma (layers: vs sigma(last) and fit N..last; vacuum: spread)", "qe settings: system: degauss = 0.01"):
        assert expected in text, expected
    assert "Supercell" not in text and "NOT equivalent" not in text
    # the layer table: one row per slab, the chosen one marked, the fit from
    # N* (exact: the model is linear there), the model's relaxation energy
    # (20 meV per surface atom = 2.775 meV/A^2) and Dd12 = -2 %
    rows = [line for line in text.split("== Layer sweep")[1].split("E_relax:")[0].splitlines()
            if line.strip()[:1].isdigit()]
    assert len(rows) == 7 and rows[3].endswith(" <")
    assert all(row.split()[9] == "2.775" and row.split()[10] == "-2.00" for row in rows)
    assert rows[3].split()[7:9] == ["48.556", "0.000"]


def test_results_file_with_reconstruction(make_config, cluster):
    def offset(layers, vacuum, supercell):
        return basic(layers, vacuum, supercell) + (-15.0 if supercell > 1 else 0.0)
    config = make_config(surface={"miller": [1, 1, 1], "supercell": [2, 2]})
    status, result, _ = run_to_end(config, cluster, Model(offset=offset))
    assert status == "done" and result.reconstruction
    text = results_path(config).read_text()
    assert "== Supercell 2x2: is there a reconstruction? (outer layers rattled by 0.05 A" in text
    assert "supercell - 1x1: -2.081 meV/A^2" in text
    assert "RECONSTRUCTION: the 2x2 surface is lower. Its convergence in layers and vacuum " \
        "is NOT verified" in text
    assert "space group (spglib, 0.01 A): ideal " in text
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
    the note on the k-point errors and the drift of sigma per layer."""
    config = make_config(surface={"miller": [1, 1, 1], "bulk_reference": "primitive"})
    status, _, _ = run_to_end(config, cluster, Model(offset=basic))
    assert status == "done"
    text = results_path(config).read_text()
    for expected in ("slab 1x1 8 8 1, primitive bulk 8 8 8",
                     "primitive bulk: eps = -3.200000 eV/atom",
                     "note: eps_bulk from the primitive cell with your grid",
                     "0.000 meV/A^2 per layer   (large: slabs and primitive bulk"):
        assert expected in text, expected
    assert "oriented bulk" not in text
