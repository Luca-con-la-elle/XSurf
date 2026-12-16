"""The convergence rule of the layer and vacuum sweeps (PLAN.md, section 2).

Two rules (docs/surface_energy.md, section 6):
- the LAYERS, converged_against (user, 2026-12-16): every slab from N to the
  last within the tolerance of sigma(last) and of the fit through N..last,
  with at least 3 slabs after N;
- the VACUUM, converged_index: XBulk's rule (convergence.py there),
  generalized to any list of quantities, each with its tolerance (XBulk:
  energy and pressure; XSurf: sigma in meV/A^2). A point of a sweep is
  converged if:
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


def deviation(values, reference_fit, i):
    """How far the slabs i..last are from the two references of slab i, in the
    units of values: max over j >= i of |v_j - v_last| and |v_j - reference_fit|
    (user, 2026-12-16). None without a fit. Used by converged_against and
    output.text (the column "dev" of the layer table)."""
    if reference_fit is None:
        return None
    last = values[-1]
    return max(max(abs(v - last), abs(v - reference_fit)) for v in values[i:])


def converged_against(values, tail_fits, tolerance, min_after=3):
    """Index of the first converged slab of the layer sweep, or None (user,
    2026-12-16, replacing the growing fits of 2026-12-15). Used by
    workflow.Replay.sweep for the layers.

    values:     the direct sigma of each slab (meV/A^2), in sweep order
    tail_fits:  for each slab i, the sigma of the line fitted through the
                slabs i..last (surface.tail_fits, meV/A^2; None if too few)
    tolerance:  meV/A^2
    Slab i is converged if at least min_after slabs come after it (so its fit
    has at least 4 points, surface.MIN_FIT_POINTS) and every
    slab j from i to the last is within the tolerance of BOTH references:
      - the thickest slab computed, sigma(last);
      - the fit through the slabs i..last (Fiorentini-Methfessel), the best
        estimate of sigma from the slabs that the rule declares converged.
    Why these: the direct sigma of a slab is compared with the best estimates
    (accuracy), not only with its neighbours (stability); the fit does not
    depend on eps_bulk (it is the intercept), so it also checks the bulk
    reference (output.text, the drift per layer). Why the fit through i..last
    and not through every slab: the thin slabs, not converged, would bias it
    for ever (an exponential approach sigma(N) = sigma_inf + c exp(-N/l)
    needed 31 slabs, or never converged); slabs i..last are those claimed to be
    in the asymptotic regime. The band is +-tolerance around each reference,
    so two slabs may differ by up to 2 x tolerance (converged_index, used for
    the vacuum, asks max - min < tolerance).
    """
    values = list(values)
    if len(tail_fits) != len(values):
        raise ValueError("one tail fit per point")
    for i in range(len(values) - min_after):
        dev = deviation(values, tail_fits[i], i)
        if dev is not None and dev < tolerance:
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
