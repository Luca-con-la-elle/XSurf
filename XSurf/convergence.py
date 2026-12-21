"""The convergence rules of the layer sweep and of the vacuum descent (PLAN.md,
section 2; docs/surface_energy.md, section 6). User's design of 2026-12-18.

Layers. Every slab of a sweep is in the SAME cell (the height of the thickest
slab plus the starting vacuum: one FFT grid for all, workflow.Replay.layer_sweep).
Two references, both in meV/A^2:
- sigma(N_max), the direct surface energy of the thickest slab;
- sigma_fit, the Fiorentini-Methfessel fit (surface.fit) through the thickest
  fit_window(n) slabs of the sweep: at least 2/3 of them, from the last one
  down, so that the thin slabs (quantum size effects, not yet asymptotic) stay
  out of it. One fit per sweep, not one per candidate N.
N* = the first N with at least MIN_AFTER (3) thicker slabs after it such that
EVERY slab j from N to N_max is within the tolerance of both references:
|sigma_j - sigma(N_max)| < tol and |sigma_j - sigma_fit| < tol. "Every", not
"at least three": sigma oscillates with N (quantum size effects), and one slab
out of the band disqualifies every N below it (tests/test_convergence.py on the
old Au(111) data). No N*: the whole sweep again in a taller cell (next_sweep).

Vacuum. At N*, the cell is shrunk step by step (workflow.Replay.vacuum_descent);
a point passes if it is within the tolerance of sigma(N*) in the cell of the
sweep (the largest vacuum) AND of sigma_fit. The convergence is lost at the first
point that fails; the chosen vacuum is the last one that passed (first_failure).
All the vacua down to minimum_vacuum are computed together (user, 2026-12-21), so
some come after the loss: whatever they give, even a failed relax, changes nothing.

Only pure functions: workflow.py passes the numbers here and acts on the answers.
"""

import math

MIN_AFTER = 3          # thicker slabs needed after a converged N
MIN_FIT_POINTS = 4     # least slabs in the fit (user, 2026-12-16), when the sweep has them
FIT_FRACTION = 2 / 3   # the fit takes at least this fraction of the slabs, the thickest


def fit_window(n):
    """How many slabs, the thickest, go into the fit of a sweep of n slabs:
    ceil(2n/3), at least MIN_FIT_POINTS, at most n. E.g. 6 -> 4, 7 -> 5, 9 -> 6.
    Used by workflow.Replay.layer_sweep."""
    return min(n, max(math.ceil(FIT_FRACTION * n - 1e-9), MIN_FIT_POINTS))


def within(value, references, tol):
    """value is within tol of every reference (strictly, as XBulk)."""
    return all(abs(value - r) < tol for r in references)


def converged_layers(sigmas, sigma_fit, tol, min_after=MIN_AFTER):
    """Index of N* in a layer sweep (module docstring), or None.
    sigmas: sigma of each slab, thinnest first, meV/A^2; sigma_fit: meV/A^2.
    Used by workflow.Replay.layer_sweep."""
    sigmas = list(sigmas)
    if any(s is None for s in sigmas) or sigma_fit is None:
        raise ValueError("every slab needs its sigma, and the fit is needed")
    references = (sigmas[-1], sigma_fit) if sigmas else ()
    for i in range(len(sigmas) - min_after):
        if all(within(s, references, tol) for s in sigmas[i:]):
            return i
    return None


def first_failure(sigmas, sigma_ref, sigma_fit, tol):
    """Index of the first point of a vacuum descent that is NOT within tol of
    sigma_ref (sigma(N*) at the largest vacuum) and of sigma_fit, or None if
    every point passes. meV/A^2, largest vacuum first. A None (the relax failed)
    met before that point is returned too: without it the rule cannot be judged,
    and the caller stops the run; a None after it is never looked at. Used by
    workflow.Replay.vacuum_descent."""
    for i, s in enumerate(sigmas):
        if s is None or not within(s, (sigma_ref, sigma_fit), tol):
            return i
    return None


def next_sweep(index, extra_done, max_extra):
    """What to do after a layer sweep.
    index:      converged_layers of the sweep (None: no N*)
    extra_done: extra sweeps already made (0 for the first sweep)
    max_extra:  most extra sweeps (config.Config.max_extra)
    Returns ("done", index), ("extend", extra_done + 1) (a new sweep in a
    taller cell) or ("failed", message). Used by workflow.Replay.walk."""
    if index is not None:
        return ("done", index)
    if extra_done < max_extra:
        return ("extend", extra_done + 1)
    return ("failed", f"no converged number of layers after {extra_done} extra sweeps "
                      f"(max_extra = {max_extra}): widen the sweep or relax the tolerance")
