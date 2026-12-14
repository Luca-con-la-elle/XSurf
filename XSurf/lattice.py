"""Primitive vectors (rows, Angstrom) from the lattice name and its parameters.

Method: ASE builds the conventional cell, then a "centring matrix" turns it into
the smaller primitive cell.

Copied from XBulk (lattice.py), without parameters_from_vectors: XSurf never
changes the bulk cell (no vc-relax), so it never goes back from vectors to
parameters.

Who uses this module: structure.build_atoms calls primitive_vectors and volume;
slab.conventional_cell calls conventional_parameters and uses CENTRING (the
Miller indices are given on the conventional cell).
"""

import numpy as np
from ase.cell import Cell


# Centring matrices. Each row writes one primitive vector as a combination of the
# conventional vectors. Example, first row of FACE: a1 = (b + c) / 2.
PRIMITIVE = np.eye(3)                                          # nothing to change
BODY = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2      # extra point in the centre
FACE = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2         # extra points on all faces
BASE_C = np.array([[1, -1, 0], [1, 1, 0], [0, 0, 2]]) / 2      # extra point on the ab face

# Lattice name -> matrix. Names not listed here (sc, tet, ortho, hex, rhombo, mono,
# tric) are already primitive. The names are those of config.LATTICE_PARAMETERS.
CENTRING = {"bcc": BODY, "bct": BODY, "ortho_bc": BODY,
            "fcc": FACE, "ortho_fc": FACE,
            "ortho_c": BASE_C, "mono_c": BASE_C}


def conventional_parameters(name, p):
    """Return [a, b, c, alpha, beta, gamma] of the conventional cell.

    p holds only the parameters given by the user (Config.structure.parameters);
    the missing ones follow from the lattice. Used by primitive_vectors and
    slab.conventional_cell.
    """
    a = p["a"]
    # p.get(key, default): if the user did not give b or c, it is equal to a
    b = p.get("b", a)
    c = p.get("c", a)
    if name == "hex":
        return [a, a, c, 90, 90, 120]
    if name == "rhombo":
        return [a, a, a] + [p["alpha"]] * 3
    return [a, b, c, p.get("alpha", 90), p.get("beta", 90), p.get("gamma", 90)]


def primitive_vectors(name, parameters):
    """Return the 3x3 array of primitive vectors, one per row.

    Used by structure.build_atoms. The ase.lattice classes are avoided because
    they refuse valid cells (for example ortho_fc unless a < b < c).
    """
    conventional = Cell.fromcellpar(conventional_parameters(name, parameters)).array
    # @ is the matrix product; names without centring use the identity
    return CENTRING.get(name, PRIMITIVE) @ conventional


def volume(vectors):
    """Cell volume: V = |a1 . (a2 x a3)|, i.e. |determinant| of the vectors.

    Used by structure.build_atoms to refuse flat cells, and by slab.py
    (volume of the primitive cell in slab.check_slab).
    """
    return abs(np.linalg.det(vectors))
