"""The XSurf command (installed by install.sh in ~/.local/bin; also
"python -m XSurf ..."). Every command ends at once.

    XSurf show file.yaml [--layers N] [--vacuum V] [--xyz FILE]
        the slab of the input, without submitting anything: vectors, the
        checks of slab.check_slab, the planes and the stacking, the
        terminations, the k-point grids; with --xyz, the slab written as
        extended xyz to look at (ase gui, VESTA). Default N and V: the first
        number of layers of the sweep and the vacuum of the layer sweep (the
        middle of the vacuum sweep, config.Sweep.middle).

Planned (steps 2-4 of PLAN.md, as XBulk): run, stop, status, daemon.
"""

import argparse
import sys
from pathlib import Path

from ase.io import write

from .config import ConfigError, load_config
from .slab import build_slab, kpoint_grids, orient, oriented_bulk, report
from .structure import build_atoms


def cmd_show(args):
    """XSurf show: print slab.report and the k-point grids of slab.kpoint_grids;
    write the slab (with the supercell, not rattled) if --xyz is given."""
    config = load_config(args.file)
    surface = config.surface
    layers = args.layers if args.layers is not None else config.layers.start
    vacuum = args.vacuum if args.vacuum is not None else config.vacuum.middle
    oriented = orient(config.structure, surface.miller)
    slab = build_slab(oriented, surface.termination, layers, vacuum)
    print(report(oriented, slab))
    one, big, bulk, nosym = kpoint_grids(build_atoms(config.structure).cell.array, config.kpoints,
                                         slab.cell.array, oriented_bulk(oriented).cell.array,
                                         surface.supercell)
    print(f"\nk-points from the bulk grid {list(config.kpoints)}: slab 1x1 {list(one)}, "
          f"oriented bulk {list(bulk)}" + (" (nosym: the grid breaks the symmetry of its cell)"
                                           if nosym else ""))
    if surface.supercell != (1, 1):
        print(f"supercell {surface.supercell[0]}x{surface.supercell[1]}: {list(big)}")
    if args.xyz is not None:
        big_slab = build_slab(oriented, surface.termination, layers, vacuum, surface.supercell)
        write(args.xyz, big_slab, format="extxyz")
        print(f"slab written to {args.xyz}")
    return 0


def parser():
    """The command line (argparse). Used by main."""
    top = argparse.ArgumentParser(prog="XSurf", description="Surface convergence with Quantum "
                                  "ESPRESSO on SLURM: layers, vacuum, surface energy.")
    sub = top.add_subparsers(dest="command", required=True)
    p = sub.add_parser("show", help="the slab of an input, without submitting anything")
    p.add_argument("file", type=Path)
    p.add_argument("--layers", type=int, help="number of layers (default: first of the sweep)")
    p.add_argument("--vacuum", type=float, help="vacuum, Angstrom (default: middle of the sweep)")
    p.add_argument("--xyz", type=Path, help="write the slab (extended xyz) to this file")
    p.set_defaults(func=cmd_show)
    return top


def main(argv=None):
    """Entry point of the XSurf command. A ConfigError (something needed is
    missing from the YAML) is one line, not a traceback."""
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError) as error:
        print(f"XSurf: {error}", file=sys.stderr)
        return 1
