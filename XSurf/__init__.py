"""XSurf: convergence of a surface slab with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md; docs/ for the physics).

    config.py       load_config: reads the YAML -> Config (only checks that what
                    is needed is there, and the bulk k-point grid: kpoints.check_grid)
    slab.py         the slab from the Miller indices: oriented cell, planes,
                    stacking, terminations, layers, vacuum, supercell, rattle,
                    k-point grids, and the checks on the result (check_slab)
      -> structure.py   build_atoms: the bulk primitive cell (lattice.py) + atoms
      -> kpoints.py     check_grid: a grid respects the lattice symmetry
    qe_input.py     pw_input: the pw.x input text (ASE), calculation_name
    slurm.py        job.sh, sbatch of job arrays, squeue, scancel (from XBulk)
    log.py          the global log ~/.xsurf/xsurf.log (from XBulk)
    cli.py          the XSurf command (today: show)

Planned (PLAN.md, section 7): parser, convergence, surface, workflow,
daemon, output.
"""
