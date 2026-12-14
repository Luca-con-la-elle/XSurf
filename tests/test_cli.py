"""Tests of XSurf/cli.py: XSurf show."""

import yaml
from ase.io import read

from XSurf.cli import main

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
