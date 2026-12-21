"""The crystal as an ASE Atoms object (cell + atoms).

Copied from XBulk (structure.py), without relaxed_structure and without the
volume factor: XSurf never changes the bulk (the slab is relaxed with a fixed cell).

Who uses this module: config.load_config (the cell for the k-grid check) and
slab.conventional_cell call build_atoms.
"""

import numpy as np
from ase import Atoms

from .config import ConfigError, element_of
from .lattice import primitive_vectors, volume


def labels(atoms):
    """The species of each atom as written in the input: its tag (Cr1) or its
    element. ASE knows only elements, so the tags travel in an array of the
    Atoms, "label", that copy() and repeat() carry along (build_atoms,
    slab.build_slab). Not atoms.get_tags(): in XSurf that is the plane number.
    Used by slab.py, qe_input._set_species, workflow.Replay.points, output.py,
    surface.py."""
    if atoms.has("label"):
        return [str(x) for x in atoms.get_array("label")]
    return atoms.get_chemical_symbols()


def make_atoms(species, **kwargs):
    """ASE Atoms from a list of tags or elements (labels gives them back).
    kwargs: as ase.Atoms. Used by build_atoms, slab.build_slab, slab.oriented_bulk."""
    atoms = Atoms([element_of(s) for s in species], **kwargs)
    atoms.set_array("label", np.array([str(s) for s in species]))
    return atoms


def build_atoms(structure):
    """Turn a config.Structure into an ASE Atoms object.

    The result is the bulk primitive cell with its atoms (pbc=True): slab.py
    builds the slab from it, config.load_config checks the user's bulk k-grid
    on its cell (kpoints.check_grid).
    """
    # 1. Cell: the user's vectors, or those built by lattice.py
    if structure.cell_vectors is not None:
        cell = np.array(structure.cell_vectors)
    else:
        cell = primitive_vectors(structure.bravais, structure.parameters)

    # 2. Refuse flat cells. Impossible angles make the volume nan, and a
    #    comparison with nan is False, so "not >" refuses them too.
    if not volume(cell) > 1e-6:
        raise ConfigError("structure: the cell has no volume; check parameters or vectors")

    # 3. Atoms in crystal coordinates. Cartesian positions (rows) are r = x @ cell,
    #    so x = r @ cell^-1.
    symbols = [symbol for symbol, _ in structure.positions]
    xyz = np.array([position for _, position in structure.positions])
    if structure.units == "angstrom":
        xyz = xyz @ np.linalg.inv(cell)

    # 4. scaled_positions is ASE's name for crystal coordinates, and pbc=True
    #    repeats the cell in all directions
    return make_atoms(symbols, scaled_positions=xyz, cell=cell, pbc=True)
