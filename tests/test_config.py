"""Tests of XSurf/config.py: what load_config reads, the few things it checks
(what is needed, the bulk k-point grid), the defaults, the Miller indices, and
that input_template.yaml, input_short.yaml and the example are read as intended.
Adapted from XBulk's tests/test_config.py."""

from pathlib import Path

import pytest
import yaml

from XSurf.config import (DEFAULT_SIGMA_TOL, MAX_SECONDS_FRACTION, THRESHOLDS, ConfigError,
                          load_config, miller_indices, walltime_seconds)
from XSurf.qe_input import DEFAULTS

ROOT = Path(__file__).parents[1]

# A complete, small input; each test changes what it needs
BASE = {
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"}, "dual": 4, "spin": "none",
    "ecutwfc": 80, "kpoints": [12, 12, 12],
    "surface": {"miller": [1, 1, 1]},
    "convergence": {"layers": {"start": 3, "step": 1, "nstep": 4},
                    "starting_vacuum": 12, "minimum_vacuum": 8},
    "cluster": "#!/bin/bash\n#SBATCH --time=01:00:00\npw.x -in $XSURF_NAME.pwi > $XSURF_NAME.pwo\n",
    "outdir": "scratch",
}


@pytest.fixture
def write(tmp_path):
    """write(data, name) -> path of a YAML in tmp_path, next to a fake Au.upf
    (load_config only checks that the file exists)."""
    (tmp_path / "Au.upf").write_text("fake")

    def _write(data, name="Au.yaml"):
        path = tmp_path / name
        path.write_text(yaml.safe_dump(data))
        return path
    return _write


def test_base_input_and_defaults(write):
    config = load_config(write(BASE))
    assert config.prefix == "Au" and config.elements == ("Au",)
    assert config.ecutwfc == 80 and config.kpoints == (12, 12, 12)
    assert config.surface.miller == (1, 1, 1) and config.surface.termination == 0
    assert config.surface.supercell == (1, 1)
    assert (config.surface.rattle, config.surface.rattle_layers) == (0.05, 2)
    assert config.surface.rattles == 5
    assert config.layers.values == [3, 4, 5, 6, 7]
    assert (config.starting_vacuum, config.minimum_vacuum, config.vacuum_step) == (12.0, 8.0, 1.0)
    assert (config.sigma_tol, config.max_extra) == (DEFAULT_SIGMA_TOL, 3) == (1.0, 3)
    assert config.thresholds == THRESHOLDS and config.qe == {}
    assert config.run_folder == write(BASE).parent / "Au"
    assert config.max_seconds == int(3600 * MAX_SECONDS_FRACTION)


@pytest.mark.parametrize("missing", ["structure", "pseudos", "dual", "spin", "ecutwfc",
                                     "kpoints", "surface", "convergence", "outdir", "cluster"])
def test_required_entries(write, missing):
    data = {k: v for k, v in BASE.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_config(write(data))


def test_sweeps_and_miller_required(write):
    with pytest.raises(ConfigError, match="miller"):
        load_config(write({**BASE, "surface": {"termination": 1}}))
    with pytest.raises(ConfigError, match="starting_vacuum"):
        load_config(write({**BASE, "convergence": {"layers": BASE["convergence"]["layers"]}}))
    with pytest.raises(ConfigError, match="nstep"):
        load_config(write({**BASE, "convergence": {**BASE["convergence"],
                                                   "layers": {"start": 3, "step": 1}}}))


def test_pseudo_file_must_exist(write):
    with pytest.raises(ConfigError, match="file not found"):
        load_config(write({**BASE, "pseudos": {"Au": "missing.upf"}}))


def test_spin_must_be_known(write):
    with pytest.raises(ConfigError, match="spin"):
        load_config(write({**BASE, "spin": "up"}))


def test_bulk_grid_against_symmetry(write):
    """The only check of values: the bulk grid respects the lattice symmetry."""
    with pytest.raises(ConfigError, match="linked by symmetry"):
        load_config(write({**BASE, "kpoints": [12, 12, 8]}))


@pytest.mark.parametrize("given, expected", [
    ([1, 1, 1], (1, 1, 1)), ([0, 0, 0, 1], (0, 0, 1)), ([1, 0, -1, 0], (1, 0, 0)),
    ([1, 1, -2, 0], (1, 1, 0))])
def test_miller_indices(given, expected):
    assert miller_indices(given) == expected


@pytest.mark.parametrize("given", [[1, 0, 0, 1], [0, 0, 0], [1, 1]])
def test_wrong_miller_indices(given):
    with pytest.raises(ConfigError, match="miller"):
        miller_indices(given)


def test_values_are_not_checked(write):
    """A strange value is the user's business: read as it is."""
    config = load_config(write({**BASE, "dual": 0.5, "qe": {"system": {"smearing": "nonsense"}},
                                "surface": {"miller": [1, 1, 1], "termination": 7}}))
    assert config.dual == 0.5 and config.qe == {"system": {"smearing": "nonsense"}}
    assert config.surface.termination == 7           # slab.layer_planes stops on it


def test_numbers_written_as_text(write):
    config = load_config(write({**BASE, "thresholds": {"scf": {"conv_thr": "1e-9"}}}))
    assert config.thresholds["scf"]["conv_thr"] == 1e-9
    assert config.thresholds["relax"] == THRESHOLDS["relax"]


@pytest.mark.parametrize("line, seconds", [
    ("#SBATCH --time=02:00:00", 7200), ("#SBATCH --time=30", 1800),
    ("#SBATCH --time=1-12", 129600), ("#SBATCH -t 2-00:00:10", 172810), ("# no time", None)])
def test_walltime_seconds(line, seconds):
    assert walltime_seconds(f"#!/bin/bash\n{line}\npw.x\n") == seconds


# ----------------------------------------------------------- template, examples

def filled_template():
    """input_template.yaml with its empty physics entries filled."""
    data = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    data["structure"].update(bravais="fcc", a=4.08, positions_crystal=[["Au", 0, 0, 0]])
    data["surface"]["miller"] = [1, 1, 1]
    data.update(pseudo_dir=".", pseudos={"Au": "Au.upf"}, dual=4, spin="none", ecutwfc=80,
                kpoints=[12, 12, 12], outdir="scratch")
    return data


def test_template_as_written(write):
    """Empty, the template says what is missing; filled, it is a valid input."""
    empty = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    with pytest.raises(ConfigError, match="pseudo_dir, pseudos, dual, spin, ecutwfc, kpoints, outdir"):
        load_config(write(empty))
    config = load_config(write(filled_template()))
    assert config.max_seconds == int(2 * 3600 * MAX_SECONDS_FRACTION)
    assert config.max_restarts == 10
    assert "$XSURF_NAME.pwi" in config.cluster and config.starting_vacuum == 12


def test_short_input_is_the_template():
    """input_short.yaml has exactly the entries and values of input_template.yaml
    (only the comments differ): a change to one must be made in the other."""
    short = yaml.safe_load((ROOT / "input_short.yaml").read_text())
    assert short == yaml.safe_load((ROOT / "input_template.yaml").read_text())


def test_template_shows_the_defaults(write):
    """The template's qe and thresholds sections are the defaults of the code
    (qe_input.DEFAULTS, config.THRESHOLDS)."""
    config = load_config(write(filled_template()))
    assert config.thresholds == THRESHOLDS
    without_restart = {k: v for k, v in DEFAULTS["control"].items() if k != "restart_mode"}
    assert config.qe["control"] == without_restart
    for namelist in ("system", "electrons", "ions"):
        assert config.qe[namelist] == DEFAULTS[namelist], namelist


def test_example(write):
    data = yaml.safe_load((ROOT / "examples" / "Au_111.yaml").read_text())
    data["pseudo_dir"] = "."                  # the fake Au.upf of the fixture
    data["outdir"] = "scratch"
    config = load_config(write(data, "Au_111.yaml"))
    assert config.surface.miller == (1, 1, 1) and config.spin == "noncollinear"


def test_example_mlip(write):
    """examples/Au_111_mlip.yaml (engine mlip): a valid input (the model replaced by
    emt: no model file here)."""
    data = yaml.safe_load((ROOT / "examples" / "Au_111_mlip.yaml").read_text())
    data["mlip"]["model"] = "emt"
    config = load_config(write(data, "Au_111_mlip.yaml"))
    assert config.engine == "mlip" and config.kpoints is None and config.surface.miller == (1, 1, 1)


def test_template_with_engine_mlip(write):
    """The template with engine mlip and a model: a valid input whose "mlip" section
    shows the defaults (config.MLIP_DEFAULTS), whose job script is mlip.cluster (no
    command: XSurf adds it), and where the entries of pw.x left empty do not matter."""
    from XSurf.config import MLIP_DEFAULTS, Mlip
    data = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    data["structure"].update(bravais="fcc", a=4.08, positions_crystal=[["Au", 0, 0, 0]])
    data["surface"]["miller"] = [1, 1, 1]
    data.update(engine="mlip")
    data["mlip"]["model"] = "emt"
    config = load_config(write(data))
    assert config.mlip == Mlip("emt", **{k: d for k, (d, _) in MLIP_DEFAULTS.items()})
    assert config.launcher == "" and config.outdir is None
    assert config.cluster == data["mlip"]["cluster"] and "XSurf.mlip" not in config.cluster
    data["mlip"]["model"] = None
    with pytest.raises(ConfigError, match="mlip: missing model"):
        load_config(write(data))


def test_bulk_reference(write):
    """surface.bulk_reference: oriented by default, primitive on request,
    anything else stops (config.BULK_REFERENCES)."""
    assert load_config(write(BASE)).surface.bulk_reference == "oriented"
    given = {**BASE, "surface": {**BASE["surface"], "bulk_reference": "primitive"}}
    assert load_config(write(given)).surface.bulk_reference == "primitive"
    with pytest.raises(ConfigError, match="bulk_reference"):
        load_config(write({**BASE, "surface": {**BASE["surface"], "bulk_reference": "fit"}}))


@pytest.mark.parametrize("minimum, good", [(0, True), (12, True), (12.5, False), (-1, False)])
def test_minimum_vacuum_range(write, minimum, good):
    """0 <= minimum_vacuum <= starting_vacuum (12 here), required (user, 2026-12-21)."""
    data = {**BASE, "convergence": {**BASE["convergence"], "minimum_vacuum": minimum}}
    if good:
        assert load_config(write(data)).minimum_vacuum == minimum
    else:
        with pytest.raises(ConfigError, match="minimum_vacuum"):
            load_config(write(data))


# ------------------------------------------------------------------ engine mlip
# (2026-12-27, as XBulk): the same run computed by a machine-learning potential.
# Only structure, surface, convergence and the "mlip" section are needed; what
# belongs to pw.x is not required and, if written, ignored; the magnetism is ignored.

MLIP_CLUSTER = "#!/bin/bash\n#SBATCH --time=00:30:00\n#SBATCH --gres=gpu:1\nmodule load cuda\n"
MLIP = {
    "engine": "mlip",
    "structure": BASE["structure"], "surface": BASE["surface"],
    "convergence": BASE["convergence"],
    "mlip": {"model": "emt", "cluster": MLIP_CLUSTER},
}


def test_mlip_minimal_input_and_defaults(write):
    """Nothing of pw.x is needed; the defaults of MLIP_DEFAULTS; cluster = mlip.cluster
    (so max_seconds comes from its --time); no cutoff, k-points, outdir or moments."""
    from XSurf.config import MLIP_DEFAULTS, Mlip
    config = load_config(write(MLIP))
    assert config.engine == "mlip"
    assert config.mlip == Mlip("emt", **{k: d for k, (d, _) in MLIP_DEFAULTS.items()})
    assert config.cluster == MLIP_CLUSTER and config.launcher == ""
    assert config.max_seconds == int(1800 * MAX_SECONDS_FRACTION)
    assert config.ecutwfc is None and config.kpoints is None and config.outdir is None
    assert (config.pseudo_dir, config.pseudos, config.dual) == (None, {}, None)
    assert config.spin == "none" and config.starting_magnetization == {}
    assert config.thresholds == THRESHOLDS


def test_qe_is_the_default_engine(write):
    config = load_config(write(BASE))
    assert config.engine == "qe" and config.mlip is None


def test_mlip_ignores_what_belongs_to_pw_x(write):
    """The same file for both engines: with engine mlip the QE entries stay there (a
    pseudopotential that does not exist, a k grid against the symmetry, a magnetic
    start with angles) and are not used; the tags stay in the structure."""
    data = {**BASE, **MLIP, "pseudos": {"Au": "missing.upf"}, "spin": "noncollinear",
            "kpoints": [4, 5, 6], "starting_magnetization": {"Au": 0.5},
            "magnetization_angles": {"Au": [90, 0]}}
    config = load_config(write(data))
    assert config.spin == "none" and config.starting_magnetization == {}
    assert config.magnetization_angles == {} and config.kpoints is None
    assert config.cluster == MLIP_CLUSTER              # not BASE's pw.x script
    assert config.outdir is not None                   # given: read (not needed)
    # switching back to qe is one word
    assert load_config(write({**data, "engine": "qe", "pseudos": {"Au": "Au.upf"},
                              "kpoints": [12, 12, 12]})).engine == "qe"


@pytest.mark.parametrize("missing", ["structure", "surface", "convergence", "mlip"])
def test_mlip_required_entries(write, missing):
    data = {k: v for k, v in MLIP.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_config(write(data))


@pytest.mark.parametrize("missing", ["model", "cluster"])
def test_mlip_required_inside_the_section(write, missing):
    data = {**MLIP, "mlip": {k: v for k, v in MLIP["mlip"].items() if k != missing}}
    with pytest.raises(ConfigError, match=f"mlip: missing {missing}"):
        load_config(write(data))


@pytest.mark.parametrize("key, value", [("engine", "vasp"), ("mlip.backend", "jax"),
                                        ("mlip.dtype", "float16"), ("mlip.device", "gpu"),
                                        ("mlip.optimizer", "lbfgs"), ("mlip.dispersion", "d3")])
def test_mlip_choices_must_be_known(write, key, value):
    """The entries the code branches on must be known values (as spin)."""
    data = {**MLIP, "mlip": dict(MLIP["mlip"])}
    if key == "engine":
        data["engine"] = value
    else:
        data["mlip"][key.split(".")[1]] = value
    with pytest.raises(ConfigError, match=key):
        load_config(write(data))


def test_mlip_model_file_or_name(write, tmp_path, monkeypatch):
    """A path (with "/" or ending in .model) becomes absolute and must exist unless
    check_pseudos=False (XSurf plot); any other text is a name for mace_mp."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "mpa.model").write_text("fake")
    monkeypatch.setenv("MODELS", str(tmp_path / "models"))
    for given in ("models/mpa.model", "$MODELS/mpa.model"):
        data = {**MLIP, "mlip": {**MLIP["mlip"], "model": given}}
        assert load_config(write(data)).mlip.model == str(tmp_path / "models" / "mpa.model")
    missing = {**MLIP, "mlip": {**MLIP["mlip"], "model": "models/none.model"}}
    with pytest.raises(ConfigError, match="mlip.model: file not found"):
        load_config(write(missing))
    assert load_config(write(missing), check_pseudos=False).mlip.model.endswith("none.model")
    named = {**MLIP, "mlip": {**MLIP["mlip"], "model": "medium-mpa-0", "launcher": "srun"}}
    config = load_config(write(named))
    assert config.mlip.model == "medium-mpa-0" and config.launcher == "srun"
