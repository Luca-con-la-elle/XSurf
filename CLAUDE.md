# XSurf

Surface convergence with Quantum ESPRESSO: a slab (hkl) from the bulk of XBulk, convergence of the
number of layers and of the vacuum (every point a relax), surface energy (direct, Boettger, fit),
relaxation analysis, optional NxM supercell for reconstructions; jobs on a SLURM cluster.
Design and decisions in @PLAN.md (read it before proposing anything and keep consistent with it);
the physics in docs/slab_generation.md and docs/surface_energy.md.
Companion of XBulk (/home/luca/projects/TESI/XBulk, branch `master`): same spirit and architecture,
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
  2026-12-16, see below); conv_thr default 1e-8 as XBulk; committed. First cluster runs on leonardo 2026-12-15 / 16 (TESI/prove_XSurf/README.md).
- 2026-12-15: the daemon restarts itself when the package's files change (`daemon.code_mtime`,
  os.execv), ported from XBulk.
- 2026-12-15 (later): magnetization rule "in doubt, start magnetic" (PLAN.md section 4, as
  XBulk); absolute magnetization of the oriented bulk and final slab(s) and notes in the results
  file (`output.magnetization_lines`); 305 tests.
- 2026-12-16: electron_maxstep 500 by default (qe_input.DEFAULTS, template), as XBulk.
- 2026-12-16: template rewritten entry by entry as XBulk's; `qe.control.tstress: false` shown in
  the input (forced true for the oriented bulk); `surface.bulk_reference: oriented | primitive`
  (config.BULK_REFERENCES; primitive = the primitive cell with the user's grid, cheap; the drift of
  σ per layer from the fit in the results); parser typo fixed; 308 tests.
- 2026-12-16 (later): NEW layer rule (user): N* when >= 3 slabs follow and every slab from N on is
  within ±tol of σ(last) AND of the fit through N..last, >= 4 slabs (`convergence.converged_against`,
  `surface.tail_fits`, replacing converged_with_fit / growing_fits); the fit through EVERY slab was
  rejected (thin slabs bias it for ever: 31 slabs or never on an exponential model). Layer table:
  columns `fit N..` and `dev`. Vacuum unchanged (spread). 308 tests.
  REPLACED 2026-12-17 (user): one rule for layers and vacuum, as XBulk, every point from N on within
  tol of the LAST (`convergence.converged_index`, |x − x_last| < tol, not the spread); the fit N*..last
  only reported; `converged_against`, `deviation`, `surface.tail_fits` and the columns `fit N..`/`dev`
  removed. XBulk's rule changed the same way.
- 2026-12-16: the user wants the layer rule TESTED on the cluster (production slabs
  ≲ 10 layers); asymmetric faces (odd N of hcp(10-10)), the recentred vacuum and a rattle in Å
  without strict face symmetry are accepted (PLAN.md section 1). Second round of cluster tests
  filled from prove_XBulk (TESI/prove_XSurf/README.md): Au_111_smoke_v2, graphite_0001_d3,
  Au_111_us, Au_211_us (+ stage 2 bulk_reference primitive), Ni_111_nc (bulk Ni_fcc_novdw; Ni_111_us
  not runnable), Si_001. None run yet on leonardo. The user does commit / push / pull himself.
- 2026-12-16: each beat of the daemon in a child process (`daemon.child_beat`, `XSurf daemon
  beat`: leonardo's 600 s CPU limit per process killed the XSurf daemon); DEAD daemon in
  `status_line` and noted by the next one; `XSurf status` warns NOT advancing and lists the
  calculations ended but not read yet; FAILED lines say why (`parser.scf_diagnosis`,
  `parser.relax_diagnosis`, `slurm.task_report`). Same change in XBulk and XSurf.
- 2026-12-16 (later): step 5 REMOVED (user): the supercell is detection only, at
  `slab.symmetric_layers` (first N ≥ N* whose faces are images through an involution); the
  rattle symmetrized with `slab.face_involution` (S² = 1: one face studied, nothing imposed
  inside a face; the old S² ≠ 1 gave the N mod 4 minima of Si_001); results: σ against the 1x1
  at the same N, space groups, "convergence not verified"; note on inequivalent terminations.
  REPLACED 2026-12-21 (below): several seeds, always at N*, `symmetric_layers` removed.

- 2026-12-16 (late): `qe.ions.upscale: 1` by default (`qe_input.DEFAULTS`, template, short): the user's conv_thr is kept for the whole relax (pw.x's 100 lowered it to conv_thr/100, below the noise floor of Au_111_smoke_v2).
- 2026-12-16 (night): the empty `&FCP` and `&RISM` that ASE writes are removed from every pw.x input (`qe_input._drop_unused_namelists`; unknown to pw.x before 7.1, never used; the same in XBulk and XSurf).
- 2026-12-16 (night): the version of XSurf in the results file (`output.code_version`, as XBulk's).
- 2026-12-16 (night): `XSurf/__init__.py` sets OPENBLAS/MKL/OMP_NUM_THREADS = 1 for the package itself (OpenBLAS could not allocate its per-core buffers on the login node of a CPU cluster: every command stopped); `slurm.job_environment` removes them (and the mark XSURF_SET_THREADS) from sbatch's environment, so the jobs never see them.
- 2026-12-17: plots (`plots.py`, `<run>/plots/<prefix>_<phase>_<what>.pdf (e.g. E_vs_V, sigma_vs_N)`: layers / vacuum sigma and
  interlayer, layers_fit; from `workflow.Record`s of complete groups only; `XSurf plot <yaml | run folder>` (the run folder holds `<prefix>.yaml`, copied by `run`; no UPF check) = read-only
  replay, `Replay(dry=True)`), the cost in the results file (`output.cost_lines`), `max_restarts`
  default 10 (electron_maxstep / nstep keep pw.x's meaning, per job: user), as XBulk.

- 2026-12-18: NEW sweep design (user; PLAN.md section 2): every slab of a layer sweep in ONE cell
  (thickest slab + `starting_vacuum`), N* against σ(N_max) AND σ_fit (fit through the thickest
  2/3, ≥ 4: `convergence.fit_window`, `converged_layers`); no N* → the sweep again 3 steps
  thicker in a taller cell (`max_extra` = extra sweeps, default 3; phases `1_layers_p<k>`);
  vacuum descent at N* by `vacuum_step` (default 1 Å, 4 per job array, `2_vacuum`) against
  σ(N*, V0) and σ_fit, V* = last before the first failure; recheck removed; supercell is now
  `3_super`; slabs named by the cell height `c_<c>`; resubmissions capped by
  `workflow.MAX_SUBMISSIONS` = 11. 344 tests.
- 2026-12-21 (user): `convergence.minimum_vacuum` (required, 0 … starting_vacuum): the vacuum
  descent goes from V0 (the vacuum of N* in the cell of the sweep) down to it in ONE job array
  (`VACUUM_BATCH` removed), skipped only if V0 − vacuum_step < minimum_vacuum; a relax that fails after
  the convergence was lost is ignored (`Replay.group(tolerate=True)`, `Result.vacuum_errors`), before
  it the run stops; `sigma_meV_A2` default 1 (was 3). Test of the constant cell:
  prove_XSurf/Au_111_us_v3.
- 2026-12-21 (user): TAGS as in XBulk (`config.TAG`, `element_of`, `by_tag`, `start_moments`,
  `magnetization_angles` in the frame of the slab): ASE keeps the element, the tag is the array "label"
  (`structure.labels`, `make_atoms`; `get_tags()` stays the plane number); planes and terminations by
  tag, a layer by ELEMENT; `slab.surface_groups` (terminations joined by spin reversal),
  `slab.magnetic_operations` (spglib magnetic symmetry with time reversal), `surface.miller_cell`
  (`slab.miller_reference`), `output.lost_order`. Without tags the inputs are the same as before
  (checked byte by byte). Moments per atom from pw.x (`parser._site_moments`): the order of every
  calculation against the start (`output.changed_order`), a table for the final slab
  (`output.site_lines`). Committed.
- 2026-12-21 (user): RECONSTRUCTION step: the final slab (N*, V*) NxM, `surface.rattles` (5) seeds in one
  array (`Replay.reconstruction`), `slab.rattle_modes`: both faces as images / one at a time when they
  differ; `surface.reconstruction_energy`, `group_minima`; `output.supercell_lines`: every rattle in
  a table, every distinct minimum below −tol with its structure; `symmetric_layers` removed. No
  convergence in the supercell (user). Committed (1f8a703).
- 2026-12-27: ENGINE MLIP ported from XBulk (PLAN.md section 4b: `engine: qe | mlip`, the same `mlip`
  section, `mlip.py`, one task per group, names with "mlip" in place of "k_<grid>", `output.mlip_lines`;
  tests/test_mlip.py, tests/test_mlip_run.py); the dipole correction never reaches the bulk reference
  (`qe_input.DIPOLE_KEYS`; tefield / dipfield belong to qe.control, the template said qe.system);
  extra `mlip` in pyproject, `install.sh --mlip`. Awaiting the user's commit.
- 2026-12-28 (user): fast beats every 15 s while an mlip run is active (`daemon.FAST_INTERVAL`,
  `daemon.mlip_runs`, one daemon), `status` prints the log table of every active run; `install.sh`
  TORCH_INDEX (leonardo: CUDA 12.2 driver, cu126). As XBulk.
- 2026-12-29 (user, as XBulk): SHORT NAMES (`qe_input.slab_name`: `N_7_c_26.1335`, `oriented`; the
  same with mlip); `<prefix>_failed.txt` (`output.failed_text`, `diagnosis.py`, `workflow.Failure`);
  `Replay.group` waits for the rest of the group; note on spin / relativity of the UPF files;
  tests/test_failed.py. Runs with the old names are not recognised. Awaiting the user's commit.
- 2026-12-28: all committed and pushed (ce9c025); the XBulk limits are running on leonardo, the XSurf
  limits wait for them (PLACEHOLDERS to be filled by Claude from the XBulk outputs).
- 2026-12-30 (user, from the analysis of prove_XSurf/limits): no double submission (`SENDING` in the
  log, `Log.unconfirmed`, `slurm.find`, `Replay.recover`), a node where MPI does not start is
  reported (`slurm.start_failure`), restarts without progress stop (`diagnosis.no_progress`,
  `Replay.stalled`), `E_bulk` / `E_bulk_fit` printed instead of "slope - eps_bulk";
  tests/test_recover.py. The relaxation energy when the first scf takes several jobs
  (`Replay.part_paths`) fixed. Awaiting the user's commit.
- **Next session: read TESI/prove_XSurf/NOTES_2026-12-28.md** (state, decisions, cluster runs to do, open points).
  Nothing of 2026-12-18 / 21 / 27 has run with a real pw.x (or MACE) yet; limit tests in TESI/prove_XSurf/limits.
- Jobs: 1 GPU, 8 CPUs, `pw.x -nk 1`, 2 hours (the user's practice): restarts do the rest.
- The global log is ~/.xsurf/xsurf.log ($XSURF_HOME in the tests); job script variable $XSURF_NAME.

## Principles (the user's, as in XBulk; do not add what XBulk removed)
- No checks of the input beyond "everything needed is there" and the k-grid symmetry. The checks of
  the generated slab (slab.check_slab) are not input checks: a failure is a bug of XSurf.
- `cluster:` is the whole job script; XSurf adds 2 lines ($XSURF_NAME) and sbatch options.
  Engine mlip: `mlip.cluster` without the command; XSurf adds `<launcher> <python> -m XSurf.mlip`.
- Only outputs: `<run>/<prefix>_results.txt` (or `<prefix>_failed.txt`, 2026-12-29), the global log `~/.xsurf/xsurf.log`, the run's
  log `<run>/<prefix>.log` (the same lines, written by log.Log.write; user 2026-12-15) and,
  since 2026-12-17 (user), the plots in `<run>/plots/`.
- SLURM states from `squeue` only (never sacct). No state file, no locks, no mails, no retries yet.
- `qe` in the input shows every key of XBulk's `qe` (except `cell`): the user wants to touch them.
- Slab: ASE + spglib, NO pymatgen (user, 2026-12-14); planes counted by XSurf; 2D cell
  Gauss-reduced, γ in 90°-120° (120° for hexagonal nets, the user's convention); symmetric slab,
  every atom free.

## Conventions
- Python >= 3.10; numpy, scipy, pyyaml, ase, spglib, matplotlib, pytest.
- Internal units: Angstrom and eV; ecutwfc, ecutrho, degauss in Ry; σ in meV/Å² (and J/m² in output).
- Miller indices on the conventional cell of `structure` (XBulk's lattice.py); hex also 4 indices.
- Cells: `ibrav = 0` + `CELL_PARAMETERS angstrom`; slab c perpendicular to the surface.
- K-points `[n1, n2, 1]` for slabs, from the k-spacing of the user's bulk grid, no shift.
- pw.x's outdir `<outdir>/<prefix>/<phase>/<name>/`, never removed by XSurf.

## Cluster
- leonardo (CINECA), as XBulk. Never run pw.x or any heavy computation on the login node.

## Commands
- Install: `./install.sh [--mlip] [python]` (venv, command `XSurf` in ~/.local/bin; `--mlip`: mace, torch). By hand:
  `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- Tests: `pytest` (from the XSurf folder).
- `XSurf show file.yaml [--layers N] [--vacuum V] [--xyz slab.xyz]`: the slab, without submitting.
- Runs: `XSurf run file.yaml`, `XSurf status [file.yaml] [-n N]`, `XSurf stop file.yaml`,
  `XSurf plot file.yaml`,
  `XSurf daemon start|stop|status|beat` (also `python -m XSurf ...`). Tests never start a real daemon
  (`conftest.FakePopen`). The XSurf daemon (~/.xsurf) runs next to XBulk's (~/.xbulk).
- No cron on leonardo (`crontab` and `scrontab` disabled, 2026-12-16): after a reboot of the
  login node start the daemon by hand (`XSurf status` says DEAD). Elsewhere:
  `*/10 * * * * bash -lc "$HOME/.local/bin/XSurf daemon start"`.
