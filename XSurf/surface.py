"""Surface energies and the analysis of the relaxation: pure functions, no
files, no SLURM. The formulas are derived in docs/surface_energy.md (section
numbers below refer to it).

Units: energies in eV, lengths in Angstrom, sigma in eV/Angstrom^2 (meV/A^2
and J/m^2 for the output, with the constants here).

Who uses this module: workflow.py (surface_energy, per_surface_atom for the
convergence rule; fit for the Result) and
output.text (boettger, relaxation).
"""

from dataclasses import dataclass

import numpy as np

from .structure import labels

# 1 eV/A^2 = 1.602176634e-19 J / 1e-20 m^2 = 16.02176634 J/m^2 (section 7)
EV_PER_A2_IN_J_PER_M2 = 16.02176634


def surface_energy(energy, n_atoms, eps_bulk, area):
    """sigma = (E_slab - N_at eps_bulk) / (2 A), eV/A^2 (section 1, (2)):
    two equal faces of area A. Used by workflow.py."""
    return (energy - n_atoms * eps_bulk) / (2 * area)


def per_surface_atom(energy, n_atoms, eps_bulk, layer_atoms):
    """sigma * A / (atoms per layer) = (E_slab - N_at eps_bulk) / (2 layer_atoms):
    the surface energy of one face per atom of a layer, eV (the quantity of the
    convergence rule, user 2026-12-14; section 6). It does not change with a
    supercell: A and layer_atoms scale together. Used by workflow.py."""
    return (energy - n_atoms * eps_bulk) / (2 * layer_atoms)


def boettger(n_atoms, energies, area):
    """Boettger's sigma (section 3): eps(N) = [E(N) - E(N-1)] / (N_at(N) - N_at(N-1))
    from two consecutive slabs, then sigma_B(N) = [E(N) - N_at eps(N)] / (2 A).
    Returns one value per slab, None for the first (no previous one).
    Used by output.text."""
    out = [None]
    for i in range(1, len(energies)):
        eps = (energies[i] - energies[i - 1]) / (n_atoms[i] - n_atoms[i - 1])
        out.append((energies[i] - n_atoms[i] * eps) / (2 * area))
    return out


@dataclass(frozen=True)
class SlabFit:
    """The line E_slab = 2 A sigma + N_at eps through the converged slabs
    (Fiorentini-Methfessel, section 4). Errors None with 2 points."""
    sigma: float                   # eV/A^2
    eps: float                     # eV per atom
    sigma_error: float | None
    eps_error: float | None
    n_points: int


def fit(n_atoms, energies, area):
    """Least-squares line through (N_at, E_slab) (section 4):
        eps = sum (x - x_mean)(y - y_mean) / sum (x - x_mean)^2
        2 A sigma = y_mean - eps x_mean
    numpy.polyfit(x, y, 1) solves exactly this; with 3 points or more,
    cov=True gives the covariance matrix of (slope, intercept), whose diagonal
    are the squared errors. None with fewer than 2 points.
    Used by workflow.Replay.walk (the converged layer points)."""
    x, y = np.asarray(n_atoms, float), np.asarray(energies, float)
    if len(x) < 2:
        return None
    if len(x) >= 3:
        (slope, intercept), cov = np.polyfit(x, y, 1, cov=True)
        errors = np.sqrt(np.diag(cov))
        eps_error, sigma_error = float(errors[0]), float(errors[1] / (2 * area))
    else:
        slope, intercept = np.polyfit(x, y, 1)
        eps_error = sigma_error = None
    return SlabFit(float(intercept / (2 * area)), float(slope), sigma_error, eps_error, len(x))


# ------------------------------------------------------------- relaxation (section 8)

@dataclass(frozen=True)
class PlaneRelaxation:
    """One plane of the slab, from the top face (1) down. Made by relaxation."""
    number: int                    # 1 = outermost plane of the top face
    tag: int                       # its tag in the slab (1 = bottom plane)
    z_ideal: float                 # Angstrom from the centre of the slab
    z_relaxed: float               # Angstrom from the centre of the slab
    outward: float                 # displacement away from the centre, Angstrom
    spacing: float | None          # d to the next plane towards the centre, relaxed
    spacing_change: float | None   # (d - d0) / d0, percent (d0: the ideal spacing)
    rumpling: float                # largest difference of the mean z of two species, Angstrom
    lateral: float                 # largest in-plane displacement of an atom, Angstrom


@dataclass(frozen=True)
class Relaxation:
    """The analysis of a relaxed slab against its starting (bulk) positions."""
    planes: tuple                  # PlaneRelaxation of the top half (and the middle plane)
    bottom: tuple                  # the same for the bottom face, numbered from the bottom
    asymmetry: float               # mean |d_top_k - d_bottom_k| / d_top_k, percent


def _planes(atoms):
    """{tag: indices of its atoms}, tags sorted (1 = bottom)."""
    tags = atoms.get_tags()
    return {int(t): np.flatnonzero(tags == t) for t in sorted(set(tags.tolist()))}


def _side(ideal, relaxed, planes, order, centre_ideal, centre_relaxed, sign):
    """The PlaneRelaxation of the planes `order` (outermost first) of one face;
    sign = +1 for the top face (outward = +z), -1 for the bottom one."""
    out = []
    cell = relaxed.cell.array[:2, :2]
    names = labels(relaxed)              # tags are species: the two spins of a plane may split
    for number, tag in enumerate(order, start=1):
        index = planes[tag]
        z0 = float(ideal.positions[index, 2].mean() - centre_ideal)
        z1 = float(relaxed.positions[index, 2].mean() - centre_relaxed)
        species = {s: relaxed.positions[[i for i in index if names[i] == s], 2].mean()
                   for s in {names[i] for i in index}}
        rumpling = float(max(species.values()) - min(species.values()))
        # lateral displacement: minimum image in the plane, a rigid shift of the slab removed
        moved = relaxed.positions[:, :2] - ideal.positions[:, :2]
        moved -= moved.mean(axis=0)
        frac = np.linalg.solve(cell.T, moved[index].T).T
        frac -= np.round(frac)
        lateral = float(np.max(np.linalg.norm(frac @ cell, axis=1)))
        spacing = change = None
        if number < len(order):
            nxt = planes[order[number]]
            d1 = abs(relaxed.positions[index, 2].mean() - relaxed.positions[nxt, 2].mean())
            d0 = abs(ideal.positions[index, 2].mean() - ideal.positions[nxt, 2].mean())
            spacing, change = float(d1), float((d1 - d0) / d0 * 100)
        out.append(PlaneRelaxation(number, tag, sign * z0, sign * z1, sign * (z1 - z0),
                                   spacing, change, rumpling, lateral))
    return tuple(out)


def relaxation(ideal, relaxed):
    """Per-plane analysis of a relaxed slab (section 8). ideal: the starting
    slab (bulk positions, slab.build_slab), relaxed: the same atoms after the
    relax (same order and tags). The two are aligned on their centre (mean z
    of the planes: fixed by the symmetry of a symmetric slab). Each face goes
    from its outermost plane to the middle of the slab; the spacings are
    towards the centre. Used by output.text."""
    planes = _planes(ideal)
    tags = list(planes)
    centre_ideal = np.mean([ideal.positions[i, 2].mean() for i in planes.values()])
    centre_relaxed = np.mean([relaxed.positions[i, 2].mean() for i in planes.values()])
    half = (len(tags) + 1) // 2
    top = _side(ideal, relaxed, planes, tags[::-1][:half], centre_ideal, centre_relaxed, +1)
    bottom = _side(ideal, relaxed, planes, tags[:half], centre_ideal, centre_relaxed, -1)
    pairs = [(t.spacing, b.spacing) for t, b in zip(top, bottom)
             if t.spacing is not None and b.spacing is not None]
    asymmetry = float(np.mean([abs(t - b) / t for t, b in pairs]) * 100) if pairs else 0.0
    return Relaxation(top, bottom, asymmetry)


# Two relaxed supercells are the same minimum if their energies per area differ by
# less than this (meV/A^2) and they have the same space group (group_minima; user,
# 2026-12-21). Of the order of the noise of a relax, ten times below the default
# tolerance: when in doubt two minima are kept apart, never merged.
SAME_MINIMUM = 0.1


def reconstruction_energy(energy, cells, energy_1x1, area, faces):
    """Delta sigma of a supercell against the 1x1 slab with the same layers and
    vacuum, eV/A^2 (docs/slab_generation.md, section 11):
        [E(NxM) - cells E(1x1)] / (faces cells A)
    cells = N M; area: of the 1x1 cell; faces: how many faces were rattled, 2 when they
    are images of each other, 1 otherwise (then the gain belongs to that face). The
    bulk energy cancels: same atoms. Used by workflow.Replay.reconstruction."""
    return (energy - cells * energy_1x1) / (faces * cells * area)


def group_minima(found, tolerance=SAME_MINIMUM):
    """Which rattles ended in the same minimum. found: [(face, delta in meV/A^2,
    space group)]. Returns the number of the minimum of each (1 = the lowest).
    From the lowest delta up, a rattle joins the first minimum with the same face,
    the same space group and a delta within `tolerance` of its lowest one;
    otherwise it opens a new one. Used by workflow.Replay.reconstruction."""
    minima, number = [], [0] * len(found)
    for i in sorted(range(len(found)), key=lambda i: found[i][1]):
        face, delta, group = found[i]
        same = next((k for k, (f, d, g) in enumerate(minima, start=1)
                     if (f, g) == (face, group) and abs(delta - d) < tolerance), None)
        if same is None:
            minima.append((face, delta, group))
            same = len(minima)
        number[i] = same
    return number
