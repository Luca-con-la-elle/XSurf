"""The plots of a run: one PDF per quantity of each sweep and fit, in <run folder>/plots/.

As XBulk's plots.py (user, 2026-12-17). Made from the records of a replay
(workflow.Record): one per group of slabs that is COMPLETE, so a plot never
mixes relaxed and pending slabs (the user's safeguard). Written at the end of a
run (workflow.advance, before the results file) and at any time by
"XSurf plot" (cli.cmd_plot, a read-only replay: what is complete so far).

Files: <prefix>_<phase>_<what>.pdf, the name says what is plotted (user,
2026-12-17): sigma_vs_N, sigma_vs_vacuum, d_vs_N, d_vs_vacuum, E_vs_Natoms:
  sigma_vs_N         the surface energy (J/m^2) of the relaxed slabs against N
                     (the formula), the two bands of the rule (sigma(N_max) and
                     sigma_fit, +- tolerance) and the chosen N*; every layer
                     sweep: 1_layers_p1, 1_layers_p2, ... (user, 2026-12-18)
  sigma_vs_vacuum    the same against the vacuum of the descent (2_vacuum), with
                     the bands of sigma(N*, V0) and sigma_fit
  d_vs_N             every interlayer distance from the surface to the middle
  d_vs_vacuum        of the slab (d 1-2, d 2-3, ...: surface.relaxation against
                     output.ideal_slab), against N or the vacuum, with the bulk
                     distance(s) dashed (as SLAB_Au_111.ipynb)
  E_vs_Natoms        E_slab against the atoms of the converged slabs and the
                     Fiorentini-Methfessel line (surface.fit), sigma and E_bulk_fit
                     in the legend

Style: the user's notebooks (Au_Interface/SLAB_Au_111.ipynb, Au_111.ipynb;
user, 2026-12-17): matplotlib.pyplot with its default look,
plt.figure(figsize=(8, 6)), plt.plot + plt.scatter of the same data in one
colour, plt.grid(True), axis labels in words with the units, references in
gold, a legend only for what is not the curve itself (several series, a
reference line, the parameters of a fit); no titles, no insets; absolute
quantities.

Title of every figure (user, 2026-12-17): the material, its lattice and the surface, e.g. "Au fcc (111)" (figure_title),
from the input, not from the prefix (which may say anything).

matplotlib with the Agg backend (files only). The old <prefix>_*.pdf of the
folder are removed first. Used by workflow.advance and cli.cmd_plot.
Tests: tests/test_plots.py.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # before pyplot: no display needed
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

from .output import ideal_slab           # noqa: E402
from .structure import build_atoms       # noqa: E402
from .surface import EV_PER_A2_IN_J_PER_M2, relaxation  # noqa: E402

COLOR = "C0"                             # the default first colour (the notebooks' blue)
REFERENCE = "gold"                       # reference lines, as in the notebooks
CHOSEN = "C3"                            # the chosen point: larger, in red (user, 2026-12-17)
BAND_ALPHA = 0.25                        # the tolerance band: semi-transparent, in the background
FIGSIZE = (8, 6)
MIN_DISTANCE_SPAN = 0.1                  # Angstrom: the least y range of d_vs_* (_min_span)
# J/m^2: the least y range of sigma_vs_* (user, 2026-12-17: otherwise a converged
# sweep looks as if it never converges). ~4 times the default tolerance
# (3 meV/A^2 = 0.048 J/m^2), the order of the notebook SLAB_Au_111 (0.5-1.0 J/m^2)
MIN_SIGMA_SPAN = 0.2
STYLE = {"pdf.fonttype": 42}            # the axes numbers are matplotlib's own (user)
# the swept quantity of a record in the file names
SWEPT = {"layers": "N", "vacuum": "vacuum"}


# the title of the figures of the run being drawn (write sets it, _save uses it)
_title = ""


def figure_title(config):
    """The title of every figure of a run: the empirical formula of the bulk,
    the name of its lattice and the surface, "Au fcc (111)" (a minus sign as a
    bar, "(1$\\bar{1}$0)"; a supercell added: "Au fcc (111) 2x2"). Used by write
    (through _save)."""
    formula = build_atoms(config.structure).get_chemical_formula(empirical=True)
    hkl = "".join(str(i) if i >= 0 else rf"$\bar{{{-i}}}$" for i in config.surface.miller)
    title = f"{formula} {config.structure.bravais or 'cell'} ({hkl})"
    s1, s2 = config.surface.supercell
    return title + (f" {s1}x{s2}" if (s1, s2) != (1, 1) else "")


def folder(config):
    """<run folder>/plots: where the plots of a run go."""
    return Path(config.run_folder) / "plots"


def write(config, records, oriented):
    """Draw every record; return the list of files written (Path).
    oriented: the oriented bulk of the run (the replay's, slab.orient), for the
    ideal slabs of the interlayer distances. The old <prefix>_*.pdf go first."""
    out = folder(config)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{config.prefix}_*.pdf"):
        old.unlink()
    files = []
    global _title
    _title = figure_title(config)
    with plt.rc_context(STYLE):
        for record in records:
            base = out / f"{config.prefix}_{record.phase}"
            if record.kind == "layers_fit":
                files.append(_fit(record, f"{base}_E_vs_Natoms.pdf"))
                continue
            parameter = record.kind.split("_")[0]            # layers | vacuum
            files.append(_sigma(record, parameter, f"{base}_sigma_vs_{SWEPT[parameter]}.pdf"))
            drawn = _interlayer(record, parameter, f"{base}_d_vs_{SWEPT[parameter]}.pdf",
                                config, oriented)
            if drawn is not None:             # no file for slabs of a single plane
                files.append(drawn)
    return files


def _save(path, legend=True):
    """Grid, title (figure_title), legend (if anything is labelled), write the current
    figure, close it."""
    plt.grid(True)
    plt.title(_title)
    if legend:
        plt.legend()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return Path(path)


def _min_span(span):
    """At least `span` on the y axis of the current figure, centred on what is
    drawn (references included): a quantity that hardly changes (the spacings
    of graphite, ~1e-5 A; a flat E(V)) is not blown up to fill the plot (user,
    2026-12-17). A larger range is left to matplotlib."""
    low, high = plt.ylim()
    if high - low < span:
        centre = (low + high) / 2
        plt.ylim(centre - span / 2, centre + span / 2)


def _x(record, parameter):
    """The swept values of a record (layers or vacuum of its slabs) and the x label."""
    if parameter == "layers":
        x = np.array([p.layers for p in record.points])
        plt.xticks(x)
        plt.xlabel("Number of layers")
    else:
        x = np.array([p.vacuum for p in record.points], float)
        plt.xlabel("Vacuum (Å)")
    return x


def _chosen(record, parameter, x, ys):
    """The chosen point of every series in ys, larger and in red (user,
    2026-12-17: a point rather than a vertical line), or a legend note while
    the sweep is still extending. ys: [list of y, one per point, None where
    the series has no value]."""
    i = record.chosen
    if i is None:
        plt.plot([], [], " ", label="in progress: no point converged yet")
        return
    unit = " layers" if parameter == "layers" else " Å"
    label = f"chosen: {x[i]:g}{unit}" if parameter == "layers" else f"chosen: {x[i]:.2f}{unit}"
    for y in ys:
        if y[i] is not None:
            plt.scatter(x[i], y[i], s=130, color=CHOSEN, zorder=5, label=label)
            label = None                          # one legend entry


# colours of the bands of the two references of a rule (Record.references)
BANDS = (REFERENCE, "C2")


def _bands(record, x):
    """The bands of the rule, semi-transparent over the whole sweep: each
    reference of the record (sigma(N_max) or sigma(N*, V0), and sigma_fit)
    +- the tolerance, in J/m^2 (user, 2026-12-18: two references)."""
    tolerance = record.tolerance / 1000 * EV_PER_A2_IN_J_PER_M2
    low, high = float(np.min(x)), float(np.max(x))
    pad = (high - low) * 0.02 if high > low else 0.5
    for (label, centre), color in zip(record.references, BANDS):
        centre *= EV_PER_A2_IN_J_PER_M2
        plt.fill_between([low - pad, high + pad], centre - tolerance, centre + tolerance,
                         color=color, alpha=BAND_ALPHA, zorder=0, linewidth=0,
                         label=f"{label} ± {record.tolerance:g} meV/Å²")


def _sigma(record, parameter, path):
    """layers_sigma / vacuum_sigma, in J/m^2."""
    plt.figure(figsize=FIGSIZE)
    x = _x(record, parameter)
    s = np.array([p.sigma for p in record.points]) * EV_PER_A2_IN_J_PER_M2
    plt.plot(x, s, color=COLOR)
    plt.scatter(x, s, color=COLOR)
    _bands(record, x)
    _chosen(record, parameter, x, [list(s)])
    plt.ylabel("Surface energy (J/m²)")
    _min_span(MIN_SIGMA_SPAN)
    return _save(path)


def _interlayer(record, parameter, path, config, oriented):
    """d_vs_N / d_vs_vacuum: every distance d i-(i+1) from the surface to the
    middle of each relaxed slab, and the bulk distance(s). None, and no file,
    when no slab has two planes (e.g. graphite(0001) at 1 layer: one plane)."""
    plt.figure(figsize=FIGSIZE)
    x = _x(record, parameter)
    columns, bulk = {}, set()
    for k, point in enumerate(record.points):
        planes = relaxation(ideal_slab(config, oriented, point), point.relaxed).planes
        for j, plane in enumerate(planes):
            if plane.spacing is None:
                continue
            columns.setdefault(j, [None] * len(record.points))[k] = plane.spacing
            bulk.add(round(plane.spacing / (1 + plane.spacing_change / 100), 4))
    if not columns:
        plt.close()
        return None
    for j in sorted(columns):
        pairs = [(v, d) for v, d in zip(x, columns[j]) if d is not None]
        line, = plt.plot(*zip(*pairs), label=f"d {j + 1}-{j + 2}")
        plt.scatter(*zip(*pairs), color=line.get_color())
    for value in sorted(bulk):
        plt.axhline(value, linestyle="--", color=REFERENCE,
                    label="d bulk" if len(bulk) == 1 else f"d bulk = {value:.4f} Å")
    _chosen(record, parameter, x, [columns[j] for j in sorted(columns)])
    plt.ylabel("Distance between layers (Å)")
    _min_span(MIN_DISTANCE_SPAN)
    return _save(path)


def _fit(record, path):
    """layers_fit: E_slab(N_at) and the Fiorentini-Methfessel line."""
    n = np.array([p.n_atoms for p in record.points], float)
    e = np.array([p.energy for p in record.points])
    fit = record.fit
    plt.figure(figsize=FIGSIZE)
    plt.scatter(n, e, color=COLOR)
    if fit is not None:
        nn = np.linspace(n.min(), n.max(), 50)
        # least squares (surface.fit): intercept 2 A sigma = mean(E) - eps mean(N_at)
        intercept = (e - fit.eps * n).mean()
        error = f" ± {fit.sigma_error * EV_PER_A2_IN_J_PER_M2:.4f}" \
            if fit.sigma_error is not None else ""
        eps_error = f" ± {fit.eps_error * 1000:.3f} meV" if fit.eps_error is not None else ""
        plt.plot(nn, fit.eps * nn + intercept, color=COLOR,
                 label=(f"Fiorentini–Methfessel fit E = 2Aσ + N ε\n"
                        f"σ = {fit.sigma * EV_PER_A2_IN_J_PER_M2:.4f}{error} J/m²\n"
                        f"E_bulk_fit = {fit.eps:.6f} eV/atom{eps_error}"))
    plt.xlabel("Number of atoms in the slab")
    plt.ylabel("Slab energy (eV)")
    return _save(path, legend=fit is not None)
