"""The diagnosis of a calculation that failed, for <prefix>_failed.txt
(output.failed_text; user, 2026-12-29; as XBulk's). It only describes what the outputs
say: what to change (thresholds, mixing, ...) is the user's choice.

The numbers come from the LAST QUARTER of a series (tail): the energies of the
iterations of an scf that did not converge, or the energies and the forces of the bfgs
steps of a relax that did not. For this window:
  mean    the value around which the series is moving;
  sigma   the standard deviation: how wide it still swings around the mean;
  drift   the mean of the second half of the window minus the mean of its first
          half: is the mean itself still moving? Swings around a fixed value give a
          drift much smaller than sigma (a noise floor: more iterations give more of
          the same); a series that is still going somewhere gives one larger than sigma;
  |step|  the mean size of the change from one value to the next.
In the files the standard deviation is "std": sigma is the surface energy.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from .parser import stagnating

FRACTION = 0.25          # the part of the series that is looked at, from its end
MIN_POINTS = 4           # at least this many values; a shorter series has no statistics


@dataclass(frozen=True)
class Tail:
    """The statistics of the end of a series (module docstring). Made by tail."""
    points: int          # values in the window
    total: int           # values in the series
    mean: float
    sigma: float
    drift: float
    step: float

    @property
    def moving(self):
        """True if the mean is still moving: |drift| > sigma. For a straight line
        drift / sigma = 1.7; for noise around a fixed value it tends to 0."""
        return abs(self.drift) > self.sigma


def tail(values):
    """The Tail of a series, or None with fewer than MIN_POINTS values. Used by _energy_lines,
    relax_lines."""
    if len(values) < MIN_POINTS:
        return None
    points = max(MIN_POINTS, math.ceil(FRACTION * len(values)))
    window = np.array(values[-points:], float)
    half = points // 2
    return Tail(points, len(values), float(window.mean()), float(window.std()),
                float(window[-half:].mean() - window[:half].mean()),
                float(np.abs(np.diff(window)).mean()))


def _energy_lines(values, n_atoms, area, sigma_tol, what):
    """The statistics of a series of energies (eV per cell): in meV/atom and, for a
    slab, in meV/A^2 (divided by 2 x area, as in the surface energy), compared with
    the tolerance on sigma. what: "scf iterations" or "bfgs steps"."""
    t = tail(values)
    if t is None:
        return [f"  energy: {len(values)} {what} in the output, too few for the statistics"]
    out = [f"  energy, last {t.points} of {t.total} {what}: mean {t.mean:.6f} eV per cell"]

    def row(scale, unit, note=""):
        return (f"    std {t.sigma * scale:.3g}, drift {t.drift * scale:+.3g}, mean |step| "
                f"{t.step * scale:.3g} {unit}{note}")
    if n_atoms:
        out.append(row(1000 / n_atoms, "meV/atom"))
    if area:
        scale = 1000 / (2 * area)
        size = "within" if max(t.sigma, abs(t.drift)) * scale <= sigma_tol else "ABOVE"
        out.append(row(scale, "meV/A^2 of surface energy",
                       f"   (tolerance on sigma {sigma_tol:g}: {size})"))
    out.append("    " + ("the mean is still moving (|drift| > std): it had not settled" if t.moving
                         else "it swings around a fixed value (|drift| <= std)"))
    return out


def no_progress(outputs, maxstep):
    """Is a calculation restarted after every max_seconds still going somewhere? outputs: the
    parser.PwOutput of its jobs, in order. (why, output) if not, None if a restart
    makes sense (user, 2026-12-30; prove_XSurf/limits/surf_Fe_110_soc: 11 jobs, ~40 GPU
    hours, on two scf that could not converge).
    Not going anywhere: no job finished an scf, so all of them worked on the same one; it
    has had at least maxstep (electron_maxstep) iterations in all; and it is stagnating
    (parser.stagnating). An scf that improves goes on for as long as it needs.
    output: the last job as an scf that did not converge, with the energies of the
    iterations of every job, for scf_lines. Used by workflow.Replay.stalled."""
    parts = [o.open_scf for o in outputs]
    if any(o.energies for o in outputs) or None in parts:
        return None
    accuracies = [a for part in parts for a in part.accuracies]
    if len(accuracies) < maxstep or not stagnating(accuracies):
        return None
    threshold = parts[-1].threshold
    why = (f"no progress: {len(parts)} job(s) on the same scf, {len(accuracies)} iterations "
           f"(electron_maxstep {maxstep}), best accuracy {min(accuracies):.1e} Ry"
           + (f", conv_thr {threshold:.1e} Ry" if threshold is not None else "")
           + f"; no gain in the last {len(accuracies) - len(accuracies) // 2} iterations")
    return why, replace(outputs[-1], scf_converged=False,
                        failed_scf_energies=tuple(e for part in parts for e in part.energies))


def scf_lines(output, area, sigma_tol):
    """An scf that did not converge: the statistics of its energies (its iterations and
    accuracy, parser.scf_diagnosis, are already in the cause). [] if every scf
    converged. Used by lines."""
    if output.scf_converged:
        return []
    return _energy_lines(output.failed_scf_energies, output.n_atoms, area, sigma_tol,
                         "scf iterations")


def relax_lines(output, area, sigma_tol, force_tol):
    """A relax that did not converge: the statistics of the energy and of the largest
    force left (pw.x's "Gradient error", Ry/bohr) of its bfgs steps; what stopped it
    (parser.relax_diagnosis) is already in the cause. Engine mlip: the energy only (its
    output has no series of the forces). [] otherwise. Used by lines."""
    if output.calculation == "scf" or output.relax_converged:
        return []
    if not output.energies:             # stopped before the first bfgs step: only the scf
        return []
    out = _energy_lines(output.energies, output.n_atoms, area, sigma_tol, "bfgs steps")
    t = tail(output.gradients)
    if t is not None:
        out += [f"  largest force, last {t.points} of {t.total} bfgs steps: mean {t.mean:.2e} "
                f"Ry/bohr, std {t.sigma:.1e}, drift {t.drift:+.1e}, lowest of all "
                f"{min(output.gradients):.1e}   (forc_conv_thr {force_tol:g}: mean "
                f"{'within' if t.mean <= force_tol else 'ABOVE'})",
                "    " + ("still moving (|drift| > std): "
                          + ("the forces were going down" if t.drift < 0 else
                             "the forces were going UP") if t.moving
                          else "it swings around a fixed value (|drift| <= std)")]
    return out


def lines(output, area, sigma_tol, force_tol):
    """The diagnosis of one calculation that failed: its scf, its relax; [] when the
    output says nothing more than the cause (a crash, no output). output:
    parser.PwOutput or None; area: A^2 of the cell of the slab, None for the bulk.
    Used by output.failed_text."""
    if output is None or output.error:
        return []
    return scf_lines(output, area, sigma_tol) + relax_lines(output, area, sigma_tol, force_tol)
