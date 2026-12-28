"""Tests of XSurf/qe_input.py: the names and the text of the pw.x inputs of a
slab (relax) and of the oriented bulk (scf)."""

import pytest
import yaml

from XSurf.config import load_config
from XSurf.qe_input import calculation_name, miller_text, pw_input
from XSurf.slab import build_slab, kpoint_grids, orient, oriented_bulk
from XSurf.structure import build_atoms

from test_config import BASE


@pytest.fixture
def config(tmp_path):
    (tmp_path / "Au.upf").write_text("fake")
    path = tmp_path / "Au.yaml"
    path.write_text(yaml.safe_dump({**BASE, "starting_magnetization": {"Au": 0.1},
                                    "spin": "noncollinear",
                                    "qe": {"system": {"degauss": 0.01}}}))
    return load_config(path)


def test_names(config):
    assert miller_text((1, -1, 0)) == "1m10"
    # a slab is named by the height of its cell (4 decimals), not by its vacuum
    assert calculation_name(config, "relax", (16, 16, 1), 7, 26.13352) == \
        "Au_111_t0_N_7_c_26.1335_1x1_k_16_16_1_relax"
    assert calculation_name(config, "relax", (8, 8, 1), 7, 30.0, (2, 2)) == \
        "Au_111_t0_N_7_c_30.0000_2x2_k_8_8_1_relax"
    rattled = [calculation_name(config, "relax", (8, 8, 1), 7, 30.0, (2, 2), rattled=r)
               for r in ((1, "both"), (3, "top"))]
    assert rattled == ["Au_111_t0_N_7_c_30.0000_2x2_r1_k_8_8_1_relax",
                       "Au_111_t0_N_7_c_30.0000_2x2_r3_top_k_8_8_1_relax"]
    assert calculation_name(config, "scf", (16, 16, 16)) == "Au_111_bulk_k_16_16_16"
    with pytest.raises(ValueError):
        calculation_name(config, "vc-relax", (1, 1, 1))


def test_slab_relax_input(config):
    oriented = orient(config.structure, (1, 1, 1))
    slab = build_slab(oriented, 0, 4, 10.0)
    text = pw_input(config, slab, (16, 16, 1), "relax", "Au_slab")
    # ASE writes every namelist, empty ones too (&CELL): check the keys. The empty
    # &FCP and &RISM are removed (qe_input._drop_unused_namelists: unknown before QE 7.1)
    assert "&FCP" not in text and "&RISM" not in text and "&IONS" in text
    assert "calculation      = 'relax'" in text
    assert "ion_dynamics     = 'bfgs'" in text and "cell_dynamics" not in text
    assert "upscale          = 1\n" in text            # the user's conv_thr all along
    assert "tstress          = .false." in text      # no pressure for a slab (qe_input.DEFAULTS)
    assert "lspinorb         = .true." in text and "starting_magnetization(1) = 0.1" in text
    assert "degauss          = 0.01" in text and "ecutrho          = 320.0" in text
    assert "16 16 1  0 0 0" in text and "nosym" not in text


def test_oriented_bulk_input(config):
    oriented = orient(config.structure, (1, 0, 0))
    bulk = oriented_bulk(oriented)
    slab = build_slab(oriented, 0, 4, 10.0)
    _, _, grid, nosym = kpoint_grids(build_atoms(config.structure).cell.array, config.kpoints,
                                     slab.cell.array, bulk.cell.array)
    text = pw_input(config, bulk, grid, "scf", "Au_bulk", nosym=nosym)
    assert "calculation      = 'scf'" in text and "tstress          = .true." in text
    assert "ion_dynamics" not in text and "etot_conv_thr" not in text and "upscale" not in text
    assert nosym and "nosym            = .true." in text      # fcc(100): (u, v, w) is cubic


def test_dipole_correction_only_in_the_slabs(tmp_path):
    """The dipole correction of a polar slab, written by the user in qe (control: tefield,
    dipfield; system: edir, emaxpos, eopreg, eamp), reaches the relaxes of the slabs and
    never the scf of the bulk reference, which has no vacuum (qe_input.DIPOLE_KEYS)."""
    (tmp_path / "Au.upf").write_text("fake")
    path = tmp_path / "Au.yaml"
    path.write_text(yaml.safe_dump({**BASE, "qe": {
        "control": {"tefield": True, "dipfield": True},
        "system": {"edir": 3, "emaxpos": 0.95, "eopreg": 0.05, "eamp": 0.0}}}))
    config = load_config(path)
    oriented = orient(config.structure, (1, 1, 1))
    slab = pw_input(config, build_slab(oriented, 0, 4, 10.0), (8, 8, 1), "relax", "Au_slab")
    bulk = pw_input(config, oriented_bulk(oriented), (8, 8, 8), "scf", "Au_bulk")
    control = slab.split("&SYSTEM")[0]
    assert "tefield          = .true." in control and "dipfield         = .true." in control
    assert "edir             = 3" in slab and "emaxpos          = 0.95" in slab
    for key in ("tefield", "dipfield", "edir", "emaxpos", "eopreg", "eamp"):
        assert key not in bulk, key
