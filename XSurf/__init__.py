"""XSurf: convergence of a surface slab with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md; docs/ for the physics).

    config.py       load_config: reads the YAML -> Config (only checks that what
                    is needed is there, and the bulk k-point grid: kpoints.check_grid)
    slab.py         the slab from the Miller indices: oriented cell, planes,
                    stacking, terminations, layers, vacuum, supercell, rattle,
                    k-point grids, and the checks on the result (check_slab)
      -> structure.py   build_atoms: the bulk primitive cell (lattice.py) + atoms
      -> kpoints.py     check_grid: a grid respects the lattice symmetry
    qe_input.py     pw_input: the pw.x input text (ASE), slab_name
    parser.py       read_output: energies (first and last), positions, health
    convergence.py  the convergence rule of the sweeps (as XBulk, any quantities)
    surface.py      surface energies (direct, Boettger, fit), relaxation analysis
    workflow.py     the sequence of the calculations, replayed from the files and
                    the log at every beat
    daemon.py       the background process: a beat every 120 s on every active run
    mlip.py         engine mlip (as XBulk): the calculations by a machine-learning
                    potential (MACE through ASE), run by the jobs ("-m XSurf.mlip")
    output.py       the results file <run folder>/<prefix>_results.txt, or <prefix>_failed.txt
    diagnosis.py    why a calculation failed: statistics of its last iterations
    slurm.py        job.sh, sbatch of job arrays, squeue, scancel (from XBulk)
    log.py          the global log ~/.xsurf/xsurf.log (from XBulk)
    cli.py          the XSurf command: show, run, stop, status, daemon
"""

# One thread for the BLAS libraries (OpenBLAS, MKL, OpenMP), set before numpy
# is imported by any module of the package. Why (2026-12-16, a CPU cluster with
# a memory limit on its login nodes): at the first import of numpy, OpenBLAS
# reserves a buffer per thread, one thread per core; there the reservation
# failed and every command stopped at once ("OpenBLAS error: Memory allocation
# still failed after 10 retries"). The package only does tiny linear algebra
# (fits, cells), where threads gain nothing; pw.x runs in jobs, with its own
# environment. setdefault: a value already set by the user is kept.
# The variables set here, and only those, are removed again from the environment
# of sbatch (slurm.job_environment): with --export=ALL they would reach the jobs
# and change pw.x's threads silently. Which ones were set is written in
# XSURF_SET_THREADS, because the processes started by this one (the daemon's beats,
# daemon.child_beat; the daemon after os.execv) inherit the variables and would
# otherwise take them for the user's.
import os as _os

THREAD_MARK = "XSURF_SET_THREADS"
if THREAD_MARK in _os.environ:
    THREAD_VARIABLES_SET = tuple(n for n in _os.environ[THREAD_MARK].split(",") if n)
else:
    THREAD_VARIABLES_SET = tuple(_name for _name in
                                 ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
                                 if _name not in _os.environ)
    _os.environ[THREAD_MARK] = ",".join(THREAD_VARIABLES_SET)
for _name in THREAD_VARIABLES_SET:
    _os.environ[_name] = "1"
