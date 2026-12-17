"""The convergence rule of the layer and vacuum sweeps (PLAN.md, section 2).

One rule for the layers and the vacuum, XBulk's (convergence.py there,
user's decision of 2026-12-17), on the direct sigma (the formula) in meV/A^2
(docs/surface_energy.md, section 6). A point of a sweep is converged if:
- at least `min_after` (3) later points have been computed, and
- that point and ALL later ones are within the tolerance of the most
  converged one, the last: |sigma_j - sigma_last| < tol for every j from it on.
The fit of Fiorentini-Methfessel is not part of the rule any more (it was,
2026-12-15/16): it is only reported, through the converged slabs N*..last,
with its difference from sigma(N*) (output.text); its noise when few slabs
follow N* is the user's to judge.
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
        # s[i:] is the point and all later ones: each within tol of the last
        if all(all(abs(v - s[-1]) < tol for v in s[i:]) for s, tol in zip(series, tolerances)):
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
