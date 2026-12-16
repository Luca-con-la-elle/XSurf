# XSurf

Surface convergence with Quantum ESPRESSO: a slab (hkl) from the bulk of XBulk, convergence of the
number of layers and of the vacuum (every point a relax), surface energy (direct, Boettger, fit),
relaxation analysis, optional NxM supercell for reconstructions; jobs on a SLURM cluster.
Design and decisions in @PLAN.md (read it before proposing anything and keep consistent with it);
the physics in docs/slab_generation.md and docs/surface_energy.md.
Companion of XBulk (/home/luca/projects/TESI/XBulk, branch `slim`): same spirit and architecture,
its modules copied and adapted (do not import from XBulk, do not change XBulk from here).

## How we work
- Claude writes the code, one module (or one function) at a time, as proposed in PLAN.md.
- For each piece of code, briefly explain the non-obvious syntax and library functions used,
  and the design choices (with alternatives when relevant).
- I review the diffs and may modify the code myself: before editing a file, re-read it
  and keep my changes.
- When I select code and ask for feedback: check correctness, physics/units, edge cases,
  and how the piece fits into the overall plan; suggest the next step.
- Physics derivations: step by step, never skip passages.
- Explanations in Italian; code, comments and docstrings in English.
- Every file (code, tests, example YAML) must have detailed comments: what each part does, how it works
  and why. For each function, also say which other functions or modules use its result
  (write "planned" if that code does not exist yet). Keep these references up to date.
  When a module, file or behaviour changes, update README.md, PLAN.md, docs/ and the template.
- Every new module comes with pytest tests. Tell me when a stage is complete so I can commit.

## Where we are
- 2026-12-15: steps 0-5 and the restarts committed; tolerance on σ in meV/Å² (`sigma_meV_A2`,
  default 3), layers converged on the direct σ AND the growing fits (299 tests; replaced on
  2026-12-16, see below); conv_thr default 1e-8 as XBulk; committed. Never run on a real cluster: next the test cluster (TESI/prove_XSurf/README.md).
- 2026-12-15: the daemon restarts itself when the package's files change (`daemon.code_mtime`,
  os.execv), ported from XBulk; awaiting the user's commit.
- 2026-12-15 (later): magnetization rule "in doubt, start magnetic" (PLAN.md section 4, as
  XBulk); absolute magnetization of the oriented bulk and final slab(s) and notes in the results
  file (`output.magnetization_lines`); 305 tests, awaiting the user's commit.
- 2026-12-16: electron_maxstep 500 by default (qe_input.DEFAULTS, template), as XBulk.
- 2026-12-16: template rewritten entry by entry as XBulk's; `qe.control.tstress: false` shown in
  the input (forced true for the oriented bulk); `surface.bulk_reference: oriented | primitive`
  (config.BULK_REFERENCES; primitive = the primitive cell with the user's grid, cheap; the drift of
  σ per layer from the fit in the results); parser typo fixed; 308 tests, awaiting the user's commit.
- 2026-12-16 (later): NEW layer rule (user): N* when >= 3 slabs follow and every slab from N on is
  within ±tol of σ(last) AND of the fit through N..last, >= 4 slabs (`convergence.converged_against`,
  `surface.tail_fits`, replacing converged_with_fit / growing_fits); the fit through EVERY slab was
  rejected (thin slabs bias it for ever: 31 slabs or never on an exponential model). Layer table:
  columns `fit N..` and `dev`. Vacuum unchanged (spread). 308 tests, awaiting the user's commit.
- 2026-12-16: the user wants the layer rule TESTED on the cluster (production slabs
  ≲ 10 layers); asymmetric faces (odd N of hcp(10-10)), the recentred vacuum and a rattle in Å
  without strict face symmetry are accepted (PLAN.md section 1). Second round of cluster tests
  filled from prove_XBulk (TESI/prove_XSurf/README.md): Au_111_smoke_v2, graphite_0001_d3,
  Au_111_us, Au_211_us (+ stage 2 bulk_reference primitive), Ni_111_nc (bulk Ni_fcc_novdw; Ni_111_us
  not runnable), Si_001. None run yet on leonardo. The user does commit / push / pull himself.
- Jobs: 1 GPU, 8 CPUs, `pw.x -nk 1`, 2 hours (the user's practice): restarts do the rest.
- The global log is ~/.xsurf/xsurf.log ($XSURF_HOME in the tests); job script variable $XSURF_NAME.

## Principles (the user's, as in XBulk; do not add what XBulk removed)
- No checks of the input beyond "everything needed is there" and the k-grid symmetry. The checks of
  the generated slab (slab.check_slab) are not input checks: a failure is a bug of XSurf.
- `cluster:` is the whole job script; XSurf adds 2 lines ($XSURF_NAME) and sbatch options.
- Only outputs: `<run>/<prefix>_results.txt`, the global log `~/.xsurf/xsurf.log` and the run's
  log `<run>/<prefix>.log` (the same lines, written by log.Log.write; user 2026-12-15).
- SLURM states from `squeue` only (never sacct). No state file, no locks, no mails, no retries yet.
- `qe` in the input shows every key of XBulk's `qe` (except `cell`): the user wants to touch them.
- Slab: ASE + spglib, NO pymatgen (user, 2026-12-14); planes counted by XSurf; 2D cell
  Gauss-reduced, γ in 90°-120° (120° for hexagonal nets, the user's convention); symmetric slab,
  every atom free.

## Conventions
- Python >= 3.10; numpy, scipy, pyyaml, ase, spglib, pytest.
- Internal units: Angstrom and eV; ecutwfc, ecutrho, degauss in Ry; σ in meV/Å² (and J/m² in output).
- Miller indices on the conventional cell of `structure` (XBulk's lattice.py); hex also 4 indices.
- Cells: `ibrav = 0` + `CELL_PARAMETERS angstrom`; slab c perpendicular to the surface.
- K-points `[n1, n2, 1]` for slabs, from the k-spacing of the user's bulk grid, no shift.
- pw.x's outdir `<outdir>/<prefix>/<phase>/<name>/`, never removed by XSurf.

## Cluster
- leonardo (CINECA), as XBulk. Never run pw.x or any heavy computation on the login node.

## Commands
- Install: `./install.sh [python]` (venv, command `XSurf` in ~/.local/bin). By hand:
  `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- Tests: `pytest` (from the XSurf folder).
- `XSurf show file.yaml [--layers N] [--vacuum V] [--xyz slab.xyz]`: the slab, without submitting.
- Runs: `XSurf run file.yaml`, `XSurf status [file.yaml] [-n N]`, `XSurf stop file.yaml`,
  `XSurf daemon start|stop|status` (also `python -m XSurf ...`). Tests never start a real daemon
  (`conftest.FakePopen`). The XSurf daemon (~/.xsurf) runs next to XBulk's (~/.xbulk).
- Crontab for restarts: `*/10 * * * * bash -lc "$HOME/.local/bin/XSurf daemon start"`.
