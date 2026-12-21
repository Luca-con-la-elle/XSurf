"""Tests of the species tags in XSurf (user, 2026-12-21; the input side as XBulk):
the magnetic crystal of config and slab (planes, terminations, layers, face
symmetry with time reversal), surface.miller_cell, the pw.x input, a whole
antiferromagnetic run on the fake cluster, the note on a lost order."""

from dataclasses import replace

import numpy as np
import pytest

from XSurf import output
from XSurf.config import ConfigError, Structure, start_moments
from XSurf.qe_input import pw_input
from XSurf.slab import (build_slab, face_exchange, face_involution, layer_planes, orient,
                        oriented_bulk, rattle, report, surface_groups, terminations)
from XSurf.structure import labels

from conftest import Model, run_to_end

A_CR = 2.88
# bcc Cr antiferromagnetic: the magnetic cell is the same cube, with both spins
CR = Structure("sc", {"a": A_CR}, None, (("Cr1", (0, 0, 0)), ("Cr2", (0.5, 0.5, 0.5))))
UP_DOWN = {"Cr1": 0.5, "Cr2": -0.5}
# NiO, antiferromagnetic along [111]: the magnetic cell has twice the atoms and other axes
A_NIO = 4.17
CUBE = tuple(map(tuple, A_NIO * np.eye(3)))
NIO = Structure(None, {}, tuple(map(tuple, A_NIO * np.array(
    [[1, .5, .5], [.5, 1, .5], [.5, .5, 1]]))),
    (("Ni1", (0, 0, 0)), ("Ni2", (.5, .5, .5)), ("O", (.25, .25, .25)), ("O", (.75, .75, .75))))
NIO_MOMENTS = {"Ni1": 0.5, "Ni2": -0.5, "O": 0.0}

CR_YAML = {"structure": {"bravais": "sc", "a": A_CR, "positions_crystal": [
               ["Cr1", 0, 0, 0], ["Cr2", 0.5, 0.5, 0.5]]},
           "pseudos": {"Cr": "Cr.upf"}, "spin": "collinear", "starting_magnetization": UP_DOWN,
           "surface": {"miller": [0, 0, 1]}, "prefix": "Cr"}


@pytest.fixture
def cr_config(make_config, tmp_path):
    (tmp_path / "Cr.upf").write_text("fake")
    return lambda **changes: make_config(**{**CR_YAML, **changes})


# ------------------------------------------------------------------ the slab

def test_planes_and_terminations():
    """Cr(001): planes Cr1, Cr2 in turn; two terminations, the same surface with every
    spin reversed; one plane is a layer (chemical composition, the user's choice)."""
    oriented = orient(CR, (0, 0, 1), moments=UP_DOWN)
    assert [p.composition for p in oriented.planes] == ["Cr1", "Cr2"]
    assert terminations(oriented) == [[0], [1]] and surface_groups(oriented) == [[0, 1]]
    assert layer_planes(oriented, 0) == layer_planes(oriented, 1) == 1
    assert labels(build_slab(oriented, 0, 3, 10.0)) == ["Cr1", "Cr2", "Cr1"]
    assert labels(build_slab(oriented, 1, 3, 10.0)) == ["Cr2", "Cr1", "Cr2"]
    text = report(oriented, build_slab(oriented, 0, 3, 10.0))
    assert "every spin reversed: [0, 1]" in text and "Starting moments: Cr1 0.5, Cr2 -0.5" in text
    assert "FAILED" not in text


def test_ferrimagnet_keeps_its_terminations():
    """Different moments on the two sublattices: two different surfaces."""
    oriented = orient(CR, (0, 0, 1), moments={"Cr1": 0.5, "Cr2": -0.3})
    assert surface_groups(oriented) == [[0], [1]]
    assert face_exchange(build_slab(oriented, 0, 3, 10.0)) is not None      # both faces Cr1
    assert face_exchange(build_slab(oriented, 0, 4, 10.0)) is None          # Cr1 and Cr2


def test_compensated_plane():
    """Cr(110): both spins in every plane."""
    oriented = orient(CR, (1, 1, 0), moments=UP_DOWN)
    assert [p.composition for p in oriented.planes] == ["Cr1Cr2"]
    assert surface_groups(oriented) == [[0]]


@pytest.mark.parametrize("moments", [UP_DOWN, {"Cr1": (0.5, 0, 0), "Cr2": (-0.5, 0, 0)},
                                     {"Cr1": (0, 0, 0.5), "Cr2": (0, 0, -0.5)}])
@pytest.mark.parametrize("layers", [3, 4, 5, 6])
def test_faces_with_time_reversal(moments, layers):
    """N odd: the same spin on both faces; N even: opposite spins, images only with
    time reversal. The same surface in both cases, so one face can be rattled."""
    slab = build_slab(orient(CR, (0, 0, 1), moments=moments), 0, layers, 10.0, (2, 2))
    assert face_exchange(slab) is not None and face_involution(slab) is not None
    moved = rattle(slab, 0.05, 1)
    assert labels(moved) == labels(slab) and not np.allclose(moved.positions, slab.positions)
    assert face_involution(moved) is not None


# -------------------------------------------------------------- the Miller cell

@pytest.mark.parametrize("hkl, p, area", [((0, 0, 1), (1, 1, 2), 1.0),
                                          ((1, 1, 1), (1, 1, 1), np.sqrt(3) / 4),
                                          ((1, 1, 0), (3, 3, 2), np.sqrt(2))])
def test_miller_cell(hkl, p, area):
    """The cubic indices on the magnetic cell of NiO: the normal is the cubic [hkl]."""
    oriented = orient(NIO, hkl, CUBE, NIO_MOMENTS)
    assert oriented.p == p and oriented.area == pytest.approx(area * A_NIO ** 2)
    assert oriented.normal == pytest.approx(np.array(hkl) / np.linalg.norm(hkl))
    build_slab(oriented, 0, 4, 10.0)                        # its checks pass


def test_miller_cell_matters():
    """Without it (0, 0, 1) is a plane of the magnetic cell: another surface."""
    normal = orient(NIO, (0, 0, 1)).normal
    assert abs(normal @ [0, 0, 1]) < 0.99


def test_nio111_layer():
    """A layer of NiO(111) is Ni + O, not the four planes of the magnetic period;
    ends on Ni (up or down) or on O."""
    oriented = orient(NIO, (1, 1, 1), CUBE, NIO_MOMENTS)
    assert [p.composition for p in oriented.planes] == ["Ni1", "O", "Ni2", "O"]
    assert layer_planes(oriented, 0) == 2 and surface_groups(oriented) == [[0, 2], [1, 3]]


def test_miller_cell_of_a_distorted_crystal():
    """The relaxed magnetic cell is a little rhombohedral: (001) stays (1, 1, 2);
    a cell of another crystal is refused."""
    strained = replace(NIO, cell_vectors=tuple(map(tuple, np.array(NIO.cell_vectors) @ (
        np.eye(3) + 0.001 * (np.ones((3, 3)) - np.eye(3))))))
    assert orient(strained, (0, 0, 1), CUBE).p == (1, 1, 2)
    with pytest.raises(ConfigError, match="miller_cell"):
        orient(NIO, (0, 0, 1), tuple(map(tuple, 4.4 * np.eye(3))))


# -------------------------------------------------------------- input and config

def test_config(cr_config):
    config = cr_config()
    assert config.elements == ("Cr",) and config.species == ("Cr1", "Cr2")
    assert start_moments(config) == UP_DOWN
    config = cr_config(spin="noncollinear", starting_magnetization={"Cr": 0.5},
                       magnetization_angles={"Cr1": [90, 0], "Cr2": [90, 180]})
    moments = start_moments(config)
    assert np.allclose(moments["Cr1"], (0.5, 0, 0)) and np.allclose(moments["Cr2"], (-0.5, 0, 0))
    assert start_moments(cr_config(spin="none")) == {}
    with pytest.raises(ConfigError, match="not an element or a tag"):
        cr_config(structure={"bravais": "sc", "a": 3, "positions_crystal": [["Crx", 0, 0, 0]]})


def test_pw_input(cr_config):
    """One pw.x species per tag, the pseudopotential of the element, the tags in the
    positions; a one-layer slab has only the species that is in it."""
    config = cr_config()
    oriented = orient(config.structure, (0, 0, 1), moments=UP_DOWN)
    text = pw_input(config, build_slab(oriented, 0, 3, 10.0), (8, 8, 1), "relax", "x")
    assert "ntyp             = 2" in text and "nat              = 3" in text
    assert "Cr1 51.9961 Cr.upf\nCr2 51.9961 Cr.upf\n" in text
    assert "starting_magnetization(1) = 0.5" in text and "starting_magnetization(2) = -0.5" in text
    rows = text.split("ATOMIC_POSITIONS crystal\n")[1].split("\n")
    assert [row.split()[0] for row in rows[:3]] == ["Cr1", "Cr2", "Cr1"]
    one = pw_input(config, build_slab(oriented, 1, 1, 10.0), (8, 8, 1), "relax", "x")
    assert "ntyp             = 1" in one and "Cr1" not in one
    assert "starting_magnetization(1) = -0.5" in one and "magnetization(2)" not in one
    angled = cr_config(spin="noncollinear", starting_magnetization={"Cr": 0.5},
                       magnetization_angles={"Cr1": [90, 0], "Cr2": [90, 180]})
    text = pw_input(angled, oriented_bulk(oriented), (8, 8, 8), "scf", "x")
    assert "angle1(2) = 90" in text and "angle2(2) = 180" in text


# ------------------------------------------------------------------- whole runs

def test_antiferromagnetic_run(cr_config, cluster):
    """Cr(001) from the bulk to DONE, with a supercell: the tags survive the relaxes,
    the results name them, no note while the order holds (N odd keeps the moment
    of one plane: total / absolute = 1 / N, as at the start)."""
    config = cr_config(surface={"miller": [0, 0, 1], "supercell": [2, 2]})
    model = Model(area=A_CR ** 2, bulk_moment=2.0, slab_moment=6.0, bulk_total=0.0,
                  slab_total=lambda n: 6.0 / n * (n % 2))
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done", result
    assert labels(result.final.relaxed) == (["Cr1", "Cr2"] * 4)[:result.layers]
    text = output.results_path(config).read_text()
    assert "species (tags): Cr1 (Cr, start 0.5), Cr2 (Cr, start -0.5)" in text
    assert "was LOST in" not in text and "inequivalent terminations" not in text
    assert "\n  Cr1 " in text.split("ATOMIC_POSITIONS")[1]
    assert [r.face for r in result.rattles] == ["both"] * 5 and "NOT equivalent" not in text


def test_lost_order(cr_config, cluster):
    """Without the moments per atom: one slab of the sweep (N = 5) ends ferromagnetic by
    its total magnetization; it is named, the others not."""
    config = cr_config()
    model = Model(area=A_CR ** 2, bulk_moment=2.0, slab_moment=6.0, bulk_total=0.0,
                  slab_total=lambda n: 6.0 if n == 5 else 6.0 / n * (n % 2))
    status, _, _ = run_to_end(config, cluster, model)
    assert status == "done"
    note = next(line for line in output.results_path(config).read_text().splitlines()
                if "was LOST in" in line)
    assert "_N_5_" in note and "_N_3_" not in note and "bulk" not in note


def test_no_note_for_a_ferromagnet(cr_config):
    """A ferromagnet has total = absolute and nothing to lose."""
    config = cr_config(starting_magnetization={"Cr": 0.5})
    assert not output.compensated(config)
    # but one sublattice turned against the start is another order
    assert output.lost_order(config, [("bulk", ["Cr1", "Cr2"], 2.0, 2.0, (1.0, 1.0))]) == []
    turned = output.lost_order(config, [("bulk", ["Cr1", "Cr2"], 2.0, 0.0, (1.0, -1.0))])
    assert len(turned) == 1 and "LOST in: bulk" in turned[0]


# ----------------------------------------------------------- moments per atom

@pytest.mark.parametrize("sites, turned, vanished", [
    ((1.0, -1.0, 1.0, -1.0), [], []),                 # kept
    ((-1.0, 1.0, -1.0, 1.0), [], []),                 # every spin reversed: the same order
    ((1.0, -1.0, 1.0, 1.0), [4], []),                 # the last plane turned
    ((2.1, -0.9, 0.9, -2.1), [], []),                 # larger at the surface
    ((1.0, -1.0, 0.01, -1.0), [], [3]),               # a dead plane
    ((1.0, 1.0, 1.0, 1.0), [2, 4], []),               # ferromagnetic
    ((0.0, 0.0, 0.0, 0.0), [], [1, 2, 3, 4]),
])
def test_changed_order(sites, turned, vanished):
    species = ["Cr1", "Cr2", "Cr1", "Cr2"]
    assert output.changed_order(species, sites, UP_DOWN) == (turned, vanished)


def test_changed_order_noncollinear():
    """Vectors: turned all together the order is the same; a non-magnetic species
    (start 0) is not looked at."""
    moments = {"Ni1": (0, 0, .5), "Ni2": (0, 0, -.5), "O": (0, 0, 0)}
    species = ["Ni1", "Ni2", "O", "O"]
    along_x = [(1.6, 0, 0), (-1.6, 0, 0), (0.1, 0, 0), (-0.1, 0, 0)]
    assert output.changed_order(species, along_x, moments) == ([], [])
    parallel = [(1.6, 0, 0), (1.6, 0, 0), (0, 0, 0), (0, 0, 0)]
    assert output.changed_order(species, parallel, moments) == ([2], [])


def test_run_with_moments_per_atom(cr_config, cluster):
    """The moments per atom decide: N = 5 has a turned plane that the total
    magnetization does not betray. The final slab has its table."""
    def sites(species, layers):
        out = [2.0 if s == "Cr1" else -2.0 for s in species]
        if layers == 5:
            out[-1] = -out[-1]                       # + - + - -: total 1 plane, as before
        return out
    config = cr_config()
    model = Model(area=A_CR ** 2, bulk_moment=2.0, slab_moment=6.0, bulk_total=0.0,
                  bulk_sites=(1.0, -1.0), slab_total=lambda n: 6.0 / n * (n % 2),
                  slab_sites=sites)
    status, result, _ = run_to_end(config, cluster, model)
    assert status == "done" and result.bulk_sites == (1.0, -1.0)
    text = output.results_path(config).read_text()
    note = next(line for line in text.splitlines() if "was LOST in" in line)
    assert "_N_5_" in note and "(atoms 5 against the others)" in note and "_N_4_" not in note
    table = text.split("magnetic moments per atom")[1].split("relaxation (")[0].splitlines()
    assert table[1].split()[:5] == ["plane", "1", "atom", str(result.final.n_atoms),
                                    labels(result.final.relaxed)[-1]]
    assert "oriented bulk: Cr1 +1.0000;  Cr2 -1.0000" in table[-1]


def test_one_slab_without_moment(cr_config):
    """A slab that lost every moment while the others kept theirs is named; if all
    did, the note is magnetization_lines' (non-magnetic system)."""
    config = cr_config()
    kept = ("N4", ["Cr1", "Cr2"] * 2, 8.0, 0.0, (2.0, -2.0, 2.0, -2.0))
    empty = ("N5", ["Cr1", "Cr2", "Cr1", "Cr2", "Cr1"], 0.0, 0.0, (0.0,) * 5)
    lines = output.lost_order(config, [kept, empty])
    assert len(lines) == 1 and "N5 (no moment at all)" in lines[0] and "N4" not in lines[0]
    assert output.lost_order(config, [empty]) == []
