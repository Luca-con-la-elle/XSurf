"""The convergence rule of the layer and vacuum sweeps (PLAN.md, section 2).

XBulk's rule (convergence.py there), generalized to any list of quantities,
each with its tolerance (XBulk: energy and pressure; XSurf: the surface
energy sigma in meV/A^2, docs/surface_energy.md, section 6). A point of a
sweep is converged if:
- at least `min_after` (3) later points have been computed, and
- that point and ALL later ones agree: for every quantity, (largest - smallest)
  over those points is below its tolerance.
The chosen value is the FIRST converged point. If there is none, one more
point is added to the sweep (at most max_extra in total), and the rule is
applied again when it has been computed.

Why "all later points" and not two neighbours: the surface energy of Au(111)
oscillates with the number of layers (quantum size effects): two
neighbouring slabs may agree by chance while the next ones move away
(docs/surface_energy.md, section 6; tests/test_convergence.py on the old Au data).

Only pure functions: workflow.Replay.sweep passes the numbers here, and acts
on the answer of next_step.
"""


def converged_index(series, tolerances, min_after=3):
    """Index of the first converged point of a sweep, or None.

    series:      one sequence per quantity, each with one value per point, in
                 the order of the sweep (any common zero: only differences matter)
    tolerances:  one tolerance per quantity, same units
    min_after:   later points required after a converged one
    Used by workflow.Replay.sweep.
    """
    series = [list(s) for s in series]
    if len(series) != len(tolerances) or len({len(s) for s in series}) > 1:
        raise ValueError("one tolerance per quantity, and the same number of points in each")
    if any(v is None for s in series for v in s):
        raise ValueError("every point needs a value of every quantity")
    n = len(series[0]) if series else 0
    # range(n - min_after): only points with at least min_after points after them
    for i in range(n - min_after):
        # s[i:] is the point and all later ones; the spread is max - min
        if all(max(s[i:]) - min(s[i:]) < tol for s, tol in zip(series, tolerances)):
            return i
    return None


def converged_with_fit(values, growing_fits, tolerance, min_after=3):
    """Index of the first point converged for the direct values AND for the
    fit (user, 2026-12-15: both results must be converged), or None. Used by
    workflow.Replay.sweep for the layers.

    values:        the direct sigma of each slab (meV/A^2), in sweep order
    growing_fits:  for each point i, the sigma of the line fitted through the
                   slabs i..j, for j = i + min_after ... last
                   (surface.growing_fits): windows that START at i and grow
    tolerance:     meV/A^2
    A point i is converged if converged_index's rule holds for values[i:]
    (at least min_after later points, spread below the tolerance) and the
    fits that start at i agree within the tolerance: adding slabs no longer
    moves the fitted sigma. Why windows that grow from i and not windows that
    end at the last slab: a fit through the last few slabs only extrapolates
    their oscillation (Au(111): 47.9 meV/A^2 from N = 15-18, 45.3 from 16-18),
    so the rule would get worse with more slabs; growing windows average
    more and more slabs (docs/surface_energy.md, section 6).
    """
    values = list(values)
    if len(growing_fits) != len(values):
        raise ValueError("one list of growing fits per point")
    for i in range(len(values) - min_after):
        fits = list(growing_fits[i])
        if (max(values[i:]) - min(values[i:]) < tolerance and fits
                and max(fits) - min(fits) < tolerance):
            return i
    return None


def next_step(index, n_points, n_initial, max_extra):
    """What to do with a sweep after converged_index (as XBulk).

    index:     the result of converged_index (None: no converged point)
    n_points:  points computed so far (initial ones + added ones)
    n_initial: points of the initial sweep (nstep + 1)
    max_extra: most points that may be added (config.Config.max_extra)

    Returns ("done", index), ("extend", n_points) (compute point number
    n_points, counting from 0: config.Sweep.value(n_points)), or
    ("failed", message) when max_extra points were added in vain.
    Used by workflow.Replay.sweep.
    """
    if index is not None:
        return ("done", index)
    added = n_points - n_initial
    if added < max_extra:
        return ("extend", n_points)
    return ("failed", f"not converged after {added} added points (max_extra = {max_extra}): "
                      "widen the sweep or relax the tolerance")
