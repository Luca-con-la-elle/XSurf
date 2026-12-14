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
    parser.py       read_output: energies (first and last), positions, health
    convergence.py  the convergence rule of the sweeps (as XBulk, any quantities)
    surface.py      surface energies (direct, Boettger, fit), relaxation analysis
    workflow.py     the sequence of the calculations, replayed from the files and
                    the log at every beat
    daemon.py       the background process: a beat every 120 s on every active run
    output.py       the results file <run folder>/<prefix>_results.txt
    slurm.py        job.sh, sbatch of job arrays, squeue, scancel (from XBulk)
    log.py          the global log ~/.xsurf/xsurf.log (from XBulk)
    cli.py          the XSurf command: show, run, stop, status, daemon
"""
