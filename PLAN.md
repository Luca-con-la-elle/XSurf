# XSurf — design and decisions

XSurf finds the converged slab of a surface (hkl) of a crystal with Quantum ESPRESSO (`pw.x`) on a
SLURM cluster: number of layers, then vacuum, every point a relax, the surface energy σ from each.
It is the companion of XBulk (/home/luca/projects/TESI/XBulk, branch `master`): the bulk is converged
there, and its lattice, ecutwfc, dual and k-point grid are the input here.
Details: [docs/slab_generation.md](docs/slab_generation.md) (the slab from the Miller indices),
[docs/surface_energy.md](docs/surface_energy.md) (σ, the fit, the relaxation analysis).

Status (2026-12-28): everything committed and pushed (last commit ce9c025): the sweep design of
2026-12-18 (layer sweep in ONE cell, taller cells if no N*, vacuum descent), `minimum_vacuum`, σ
default 1 meV/Å², tags and moments per atom, the search for reconstructions, the engine mlip
(section 4b, backends ase and torchsim, ported from XBulk), the dipole correction kept out of the bulk
reference (`qe_input.DIPOLE_KEYS`), fast daemon beats for mlip runs and `status` with the table of every
run. None of the pw.x design of 2026-12-18 / 21 has run with a real pw.x yet, nor the engine mlip of
XSurf. Next: `prove_XSurf/limits` (20 pw.x surfaces with PLACEHOLDERS to fill from the XBulk limits now
running on leonardo, MoS2 2H / 3R first; `mlip_Au_111_emt` needs nothing) and the runs of
TESI/prove_XSurf/NOTES_2026-12-21.md, first of all `Au_111_us_v3` (does the one cell reduce the
oscillation of σ(N)?).

---

## 1. Principles (the user's decisions of 2026-12-14)

- **The same spirit and architecture as XBulk** (its PLAN.md, section 1): YAML input, no checks of
  the input beyond "everything needed is there" and the k-grid symmetry; `cluster:` is the whole job
  script; job arrays; no state file: the daemon replays the sequence from the files at every beat;
  pw.x's files in the user's `outdir`, never removed; outputs `<prefix>_results.txt`, the
  global log and the run's own log `<run>/<prefix>.log` (the same lines, user 2026-12-15); SLURM states from squeue only; failures stop the run, `XSurf run` resubmits (at most
  MAX_SUBMISSIONS = 11 times per calculation).
- **The daemon follows the code** (2026-12-15, as XBulk: `daemon.serve`, `daemon.code_mtime`): a
  Python process keeps the code it imported, so a daemon alive since before a `git pull` would run
  the old code (it happened to XBulk's v3 runs). Between two beats, if a `.py` of the package is
  newer than at its start, it writes a note and replaces itself with `os.execv` (same pid,
  `daemon.pid` kept; `daemon.is_self` lets the new process start in the foreground).
- **Each beat in a child process** (2026-12-16, `daemon.child_beat`, `XSurf daemon beat`): the
  login nodes of leonardo have `ulimit -t 600` (soft = hard, SIGKILL, CPU time survives
  `os.execv`); XSurf's daemon, beating itself at ~3 s of CPU, was killed after ~7 h and its Si_001
  looked RUNNING for hours. The child starts from 0 CPU; the daemon only sleeps. A failed or
  killed child, or one longer than `BEAT_TIMEOUT`, is a note in the log. A daemon that dies
  leaves `daemon.pid`: `status_line` says DEAD, the next daemon notes it (`previous_death`);
  `XSurf status` warns NOT advancing and lists calculations ended but not read yet (squeue).
- **FAILED says why** (2026-12-16, user: for every failure): `parser.scf_diagnosis` (which scf,
  best / last accuracy, conv_thr in force and whether the relax lowered it, stagnating or
  improving), `parser.relax_diagnosis` (nstep, pw.x gave up, the scf, max_seconds; last energy
  and gradient errors), `slurm.task_report` (the reason in slurm-<job>_<task>.out when there is
  no JOB DONE or no output).
- **Calculation names** (`qe_input.slab_name`; user, 2026-12-29, as XBulk): pw.x prefix, folder, file
  names. `oriented` / `primitive`; `N_<layers>_c_<height>`, plus `_<s1>x<s2>_r<k>[_top|_bottom]` for a
  rattled supercell. Why: pw.x cuts its paths at 256 characters. The height stays in the name: a
  longer sweep with the same prefix has a taller cell and must not take the old slabs. A changed
  input needs a new prefix: the user's care, nothing is checked (user's decision).
- **Failures** (user, 2026-12-29, as XBulk): XSurf never changes a parameter by itself; it writes
  `<prefix>_failed.txt` (`output.failed_text`): cause, diagnosis (`diagnosis.py`: mean, std and drift of
  the last quarter of the scf iterations or bfgs steps, energy and largest force), everything
  completed, the 1x1's results if only the supercell failed (`Replay.unreconstructed`).
  `Replay.group` waits for the rest of the group before stopping. Tolerated failures (vacua after
  the loss, single rattles) stay in the results file. Spin / relativity of the UPF: always noted
  (`output.relativity_lines`), never enforced.
- **A node where MPI does not start** (user, 2026-12-30): only reported, with the node and
  `--exclude` as advice (`slurm.start_failure`, `Failure.advice`); no automatic retry.
- **No double submission** (user, 2026-12-30; surf_Fe_001 was submitted twice when sbatch took more
  than the 60 s timeout): `SENDING <names>` in the log before sbatch, `SUBMIT` after. A SENDING
  without its SUBMIT (`log.Log.unconfirmed`) is resolved before anything else
  (`Replay.recover`, `workflow.confirm`, `slurm.find`): job found by name in squeue or by its
  slurm-*.out, with an id higher than the last one logged; else Wait, and after
  `workflow.LOST_AFTER` = 300 s the same group again. Still no state file and no sacct. A refusal of
  sbatch goes the same way (its error does not prove that the job was not taken), so it is tried
  every 5 minutes.
- **A separate repository**, XBulk's modules **copied** and adapted (XBulk stays untouched while it is
  tested on the cluster); its own daemon and log in `~/.xsurf/`; command `XSurf`.
- **The slab is built with ASE + spglib**, no pymatgen (user, 2026-12-14, after the tests of
  docs/slab_generation.md, section 4: pymatgen gives the primitive cell only with
  `max_normal_search`, with unreduced vectors, and its layers are not planes). In-plane lattice from
  the extended-Euclid algorithm of ASE on the primitive cell; Gauss reduction, γ in 90°-120° (120°
  for hexagonal nets); planes, stacking (over the stacking period), terminations and layers by
  XSurf; face-exchange symmetry from spglib; **the result checked** independently
  (docs/slab_generation.md, sections 5-8).
- **The 1x1 cell is primitive** (fcc(111): one atom per plane); a supercell only when asked for.
- **Symmetric slab, every atom free** in the relaxes.
- **Supercell (e.g. 2x2) to look for reconstructions**: several rattled relaxes of the converged slab
  (user, 2026-12-21; section 2, step 3). Detection only: no convergence in the supercell.
- The relaxes of the vacuum descent start from the relaxed slab N* of the layer sweep.
- **Convergence**: on σ only (the work function maybe later), with XBulk's rule (3 later points).
  Tolerance on σ itself, `sigma_meV_A2` in meV/Å² (user, 2026-12-15, replacing the per-atom one of
  2026-12-14, which made open faces stricter and needed N* = 14 on Au(111)): the same precision
  for every face. Default **1 meV/Å²** (user, 2026-12-21; was 3 since 2026-12-15, for few
  layers): to be validated with the constant cell on the cluster. **The rules of 2026-12-18** (user; replacing the one rule against σ(last)
  of 2026-12-17): layers against σ(N_max) AND σ_fit (the fit through the thickest 2/3 of the
  slabs, ≥ 4), every slab from N* on, ≥ 3 after N* (`convergence.converged_layers`); vacuum
  against σ(N*, V0) AND σ_fit, the first failure ends the descent (`convergence.first_failure`).
  Section 2. On the old Au(111) data, sweeps 3..7, 3..10, ...: 3 → N* = 4 (first sweep),
  2 → 3 (second), 1 → none up to 13 layers.
- No dipole correction by default (symmetric slabs); a note for polar or asymmetric slabs.
- **Decisions of 2026-12-16** (user; the fit left the rule on 2026-12-17, above): the fit stayed in
  the layer rule as a REFERENCE, to be tested on the cluster (production slabs should stay ≲ 10 layers); slabs whose two faces differ (hcp(10-10) with odd N) and their
  oscillation of σ are accepted (hence the larger tolerance than in the bulk); the vacuum of a
  relax started from a relaxed slab (thickness + vacuum, a few 0.01 Å off) is fine; the rattle
  stays in Å, the symmetric copy on the two faces is not essential; the bulk reference may be the
  primitive cell to save time (`surface.bulk_reference`, section 2).

## 2. The sequence (`workflow.py`)

| step | folder | calculations |
|---|---|---|
| 0 | `0_bulk` | scf of the bulk reference: ε_bulk per atom, pressure; `surface.bulk_reference` oriented (default: the oriented cell (u, v, w), k errors cancel) or primitive (the primitive cell with the user's grid, cheap, σ drifts by N_at Δε/2A, measured in the results; user 2026-12-16) |
| 1 | `1_layers_p<k>` | layer sweep k in ONE cell (user, 2026-12-18): c = thickness(N_max) + `starting_vacuum`, every N from `start` to N_max relaxed in it; σ_fit through the thickest `convergence.fit_window(n)` = max(ceil(2n/3), 4) slabs; N* = first N with ≥ 3 thicker slabs, every slab from N on within tol of σ(N_max) and σ_fit. No N*: sweep k+1 up to N_max + 3 steps (`workflow.EXTRA_STEPS`), new cell, every slab again (each relax from the relaxed slab with the same N of the previous sweep), at most `max_extra` extra sweeps |
| 2 | `2_vacuum` | vacuum descent at N*: V0 = the vacuum of N* in the sweep's cell (that slab reused), then V0 − k·`vacuum_step` ≥ `minimum_vacuum`, ALL in one job array (user, 2026-12-21); each from the relaxed (N*, V0); a vacuum passes if within tol of σ(N*, V0) and of σ_fit; V* = the last before the first that does not (all pass: the smallest computed, a NOTE). Skipped (V* = V0, a NOTE) only if V0 − `vacuum_step` < `minimum_vacuum` |
| 3 | `3_super` | only with a supercell, DETECTION (user, 2026-12-21; `workflow.Replay.reconstruction`): the final slab (N*, V*), never another N, repeated NxM; `surface.rattles` (5) rattles with different seeds in one job array (`slab.rattle`); which faces: `slab.rattle_modes`; Δσ against the 1x1 (`surface.reconstruction_energy`), equal minima grouped (`surface.group_minima`), RECONSTRUCTION for each one below −tol |

- **Why one cell for the layer sweep** (user, 2026-12-18): with c = thickness + vacuum, every N
  had its own FFT grid along z, and the error of that discretization entered the differences of
  σ. In one cell it is the same for every slab. The cost: the thin slabs carry more vacuum
  (they are the cheap slabs), and an extra sweep recomputes every slab in the new cell (short
  relaxes: they start relaxed).
- **Why the fit through the thickest 2/3**: the thin slabs are not in the asymptotic regime
  (quantum size effects) and bias the intercept for ever (2026-12-16, exponential model); the
  window starts from the thickest slab, not from the candidate N, so one fit judges every N.
  It is the user's job to give a range that reaches the asymptotic regime.
- **The recheck of 2026-12-14 (old step 3) removed** (user, 2026-12-18): the descent compares
  every vacuum with the largest one and with the fit.
- **The range of the vacuum** (user, 2026-12-21): `minimum_vacuum` is the smallest vacuum of
  interest (room for a molecule), 0 ≤ minimum ≤ starting. Equal is allowed and the descent is still
  made: V0 is larger than `starting_vacuum` whenever N* < N_max. One array for the whole range
  instead of groups of 4: one wait in the queue, some relaxes after the loss.
- **Failures in the descent** (user, 2026-12-21; `workflow.Replay.group(tolerate=True)`,
  `convergence.first_failure`): judged when the whole array has ended, from the largest vacuum down.
  A failed relax met before the loss stops the run (V* depends on it), one after it is only
  reported (`Result.vacuum_errors`, FAILED in the log). Never "failed = out of the tolerance": an
  scf problem would pass for a physical limit. Everywhere else a failure stops the run. A new
  `XSurf run` submits the failed ones again. The dry replay (`XSurf plot`) has no log: there a
  bad output counts as failed if pw.x ended, or if the results file exists.
- **Each slab computed once**: a slab is (layers, height c of the cell, supercell); the first
  phase that asks for it computes it, later phases reuse it (`workflow.Replay.calc`): V0 of the
  descent is the slab N* of the last layer sweep. Names carry c, not the vacuum.
- **Where a relax starts** (`workflow.Replay.start`): a given relaxed slab (the descent: the
  relaxed (N*, V0)); else the relaxed 1x1 slab with the same layers and height, else the LAST
  one computed with the same layers, placed in the new cell (`workflow.place`); otherwise the
  ideal slab. A supercell: that 1x1 slab repeated and rattled. Deterministic (the replay).
- **Why the supercell needs no new sweep without a reconstruction**: the in-plane k-grid of the 1x1
  is rounded up to a multiple of (s1, s2), so the NxM samples exactly the same k-points folded back
  (docs/slab_generation.md, section 11). An unreconstructed surface is then the same system in the
  two cells: same σ, same convergence. On Si(001), N = 9, a 2x2 that did not reconstruct gave the 1x1
  energy within 0.003 meV/Å², although the in-plane FFT grids are not exact multiples (27, 60).
- **The rattles** (user, 2026-12-21; docs/slab_generation.md, section 11). Faces images through an
  involution: both move as images, Δσ per 2 faces. Different faces: one at a time with the same
  seeds, Δσ per 1 face; both at once would give the average and halve the gain of a face that
  reconstructs alone. Equivalent without an involution: the top one only. Until 2026-12-21 the step
  moved to the first N ≥ N* with an involution, or gave up. The symmetry is looked for on the
  RELAXED slab, with growing tolerances (`slab.SYMMETRY_TOLS`): an antiferromagnet with nspin = 2 is not
  symmetrized by pw.x. The face left alone may reconstruct too: NOTE if it moves sideways by more
  than `output.OTHER_FACE` = 0.1 Å.
- **Same tolerance** as σ (user), but the table shows Δσ of every rattle, also below it. Equal minima:
  same face, same space group, Δσ within `surface.SAME_MINIMUM` = 0.1 meV/Å². A failed rattle is
  reported; all failed stop the run.
- **No convergence in the supercell** (user, 2026-12-16 and 2026-12-21). The old step 5 swept N in the
  NxM: on Si_001 every N relaxed into another minimum because the rattle was symmetrized with an S
  with S² ≠ 1, which also imposed a symmetry inside each face.
- **K-points**: Δk = min_i |b_i|/N_i of the bulk grid (the user's, on the primitive cell);
  slab N_1,2 = ceil(|b_1,2^slab|/Δk), rounded up to multiples of (s1, s2), N_3 = 1; oriented bulk with
  the same N_1,2 and N_3 = ceil(|b_3|/Δk). Symmetry checked by `kpoints.check_grid` (from XBulk);
  the oriented bulk keeps the cubic symmetries that mix w with u, v, so when its grid breaks them it
  is computed with `nosym` (docs/surface_energy.md, section 2). With `bulk_reference: primitive`
  the reference is the primitive cell with the user's grid as it is (already checked).
- **Bulk reference** (`surface.bulk_reference`, user 2026-12-16; `config.BULK_REFERENCES`,
  `workflow.Replay.__init__`): `oriented` (default) or `primitive`. The primitive one does not cancel
  the k-point error, σ(N) drifts by N_at Δε/2A (~0.07 meV/Å² per layer on Au(111) for 1 meV/atom);
  the results file gives, for both, the two values `E_bulk` and `E_bulk_fit`, without a
  judgement (user, 2026-12-30; `output.sigma_lines`). Names `oriented` / `primitive`: the slabs do not depend on it,
  so a change with the same prefix recomputes only step 0.
- **Restarts** (user, 2026-12-15, from the user's `scripts/true_restart.sh`): short jobs (2 h,
  1 GPU, `-nk 1`) wait little in the queue; a relax (or the scf of the bulk reference, user
  2026-12-15) stopped by max_seconds is submitted again,
  same input with `restart_mode = 'restart'`, same outdir; stopped parts kept as
  `<name>.part<k>.pwo`; at most `max_restarts` (10, user 2026-12-17; was 20) per "XSurf run"
  (`log.Log.restarts`), then FAILED, and a new "XSurf run" goes on from where the relax is. Restarts do not count in the
  `workflow.MAX_SUBMISSIONS` (11) submissions from scratch. With disk_io = 'low' pw.x leaves in outdir
  what the restart needs (the user's experience, 2026-12-15).
  Restarts without progress stop the run (user, 2026-12-30; `diagnosis.no_progress`,
  `Replay.stalled`): no scf finished in the jobs since the last RUN START, ≥ `electron_maxstep`
  iterations in all, stagnating (`parser.stagnating`). Not a cap on the iterations: one that
  improves goes on. On surf_Fe_110_soc: 2 jobs instead of 11.
- **Relax**: every atom free, fixed cell. The relaxation energy (E_first − E_final)/(2A) comes for
  free from the relaxes that start from the ideal slab (the layer sweep): only a column of the
  layer table (user, 2026-12-15); no unrelaxed σ is reported.

## 3. Input (as XBulk's; template + input_short)

```yaml
prefix:
structure:                     # the SAME section as XBulk: paste XBulk's result
  bravais: fcc
  a: 4.1466
  positions_crystal: [[Au, 0, 0, 0]]
pseudo_dir: / pseudos: / dual: / spin: / starting_magnetization:    # as XBulk
ecutwfc: 100                   # Ry, converged on the bulk
kpoints: [16, 16, 16]          # the bulk grid, on the primitive cell of `structure`
surface:
  miller: [1, 1, 1]            # on the CONVENTIONAL cell; hex also [h, k, i, l]
  termination: 0               # plane index (XSurf show lists them)
  supercell: [1, 1]            # e.g. [2, 2]: rattled relaxes of the final slab (step 3, detection only)
  rattles: 5                   # how many rattles, different fixed seeds (per face if the faces differ)
  rattle: 0.05                 # Angstrom, supercell only
  rattle_layers: 2             # outer layers per face (at most N // 2)
  # miller_cell: 3 vectors     # the cell of the indices, for magnetic cells (NiO)
  bulk_reference: oriented     # | primitive: the cell of eps_bulk (docs/surface_energy.md, section 2)
convergence:
  layers: {start: 3, step: 1, nstep: 6}     # start >= 1 (AAA or ABAB stackings); >= 6 slabs
  starting_vacuum: 12.0        # Angstrom: the vacuum of the THICKEST slab; every slab of a sweep in its cell
  minimum_vacuum: 8.0          # Angstrom, 0 ... starting_vacuum: the end of the vacuum descent
  vacuum_step: 1.0             # Angstrom: the vacuum descent at N*
  sigma_meV_A2: 1.0            # tolerance on sigma, meV/A^2 (vs sigma(N_max)/sigma(N*, V0) and sigma_fit)
  max_extra: 3                 # extra layer sweeps, each 3 steps thicker in a taller cell
thresholds: / qe: / run_dir: / outdir: / cluster:              # as XBulk
```

`qe` shows every key of XBulk's `qe` section except `cell` (user, 2026-12-16: all of them
touchable in the input), with `control.tstress: false` (`qe_input.DEFAULTS`): the stress of a slab
has no meaning (the vacuum is in the volume); the bulk reference always gets `tstress = .true.`.

upscale 1 for every relax (user, 2026-12-16; `qe_input.DEFAULTS`): pw.x keeps the user's
conv_thr for the whole relax. With its default 100 it lowers conv_thr near the minimum down to
conv_thr / 100 (only conv_thr: etot_conv_thr and forc_conv_thr never change); on
prove_XSurf/Au_111_smoke_v2 this gave 1e-10 against an scf noise floor of ~1e-9 (FAILED after
500 iterations). The precision of a calculation is the user's choice, all along.

electron_maxstep 500 for every calculation, as XBulk (user, 2026-12-16: a cap, not a cost;
prove_XBulk/mixing_tests_Ni).

Thresholds as XBulk: conv_thr 1e-8 (user, 2026-12-15; was 1e-10, below the noise floor of the
noncollinear slabs of the first cluster test), etot_conv_thr 1e-4, forc_conv_thr 1e-3.

No bulk modulus (removed by the user, 2026-12-15): σ does not need it; the pressure of the bulk
reference (≈ 0 if the lattice parameter is the equilibrium one of these settings) is in the results.

## 4. Outputs

**Plots** (user, 2026-12-17, as XBulk): `plots.py`, `<run>/plots/<prefix>_<phase>_<what>.pdf`,
`sigma_vs_N` (one per layer sweep, `1_layers_p<k>`), `sigma_vs_vacuum` (the descent; both with the
bands of the two references ± tol), `d_vs_N`, `d_vs_vacuum` (every distance d i-(i+1)
to the middle, in Å, bulk distance in gold, by `surface.relaxation` against `output.ideal_slab`),
`E_vs_Natoms` (Fiorentini–Methfessel, σ and ε in the legend); σ in J/m²; style of the notebook
`Au_Interface/SLAB_Au_111.ipynb` (user 2026-12-17: default matplotlib, plot + scatter in one
colour, grid, gold references, legend only when needed, no insets; title = material, lattice
and surface, `plots.figure_title`), from `workflow.Record`s of complete groups only (never a plot with pending slabs);
made by `workflow.advance` before the results file and by `XSurf plot` (`cli.cmd_plot`, a
read-only replay, from the YAML or the run folder alone (`cli.plot_config`: the copy
  `<prefix>.yaml` that `XSurf run` keeps there, `cli.input_copy`; no UPF check,
  `config.load_config(check_pseudos=False)`; user 2026-12-17: any machine) `workflow.Replay(dry=True)`). **Cost** in the results file
(`output.cost_lines`): elapsed / running (union of the parallel pw.x runs) / compute (sum) per
phase, from pw.x's stamps (`parser.run_interval`) and the first SUBMIT (`log.times`).

`<run>/<prefix>_results.txt` (and the logs: `~/.xsurf/xsurf.log`, `<run>/<prefix>.log`):
- the slab: u, v, the checks, planes and stacking, termination, symmetric / polar notes;
- σ(N): direct (relaxed), Boettger, relaxation energy (layer sweep only); σ(V); the fit
  (σ_fit vs σ(N*), ε_fit vs ε_bulk); N*, V*, k-grids; σ in meV/Å² and J/m²;
- the final 1x1 slab (and the NxM one): `CELL_PARAMETERS angstrom` + `ATOMIC_POSITIONS`, ready for pw.x;
- the relaxation analysis (docs/surface_energy.md, section 8): per plane Δz, d_ij, Δd_ij %, rumpling,
  lateral displacement, top/bottom asymmetry; Δd12 and Δd23 against N;
- notes: UPF / dual (as XBulk), energy and pressure of the bulk reference; `E_bulk` and
  `E_bulk_fit` (both references);
- the magnetization (absolute) of the bulk reference and of the final slab(s), with the notes of
  the rule below (`output.magnetization_lines`).

**Magnetization: the rule** (user, 2026-12-15, the same in XBulk's PLAN.md, section 2): in doubt,
start magnetic. Every `starting_magnetization` 0 is a constraint, not a start: a magnetic state
can never appear (noncollinear: no m(r) at all). A magnetic start can lose its moment
(`prove_XSurf/debug_noncolin`: Au slab 0.1 → 0, the same energy within 0.03 meV/atom; the cost:
~10x in noncollinear, and with vacuum + GGA + a vanished m(r) an scf noise floor of ~2e-9 Ry,
below conv_thr 1e-8). No automatic switch (a surface or an interface may be magnetic where the
bulk is not). The results file: a NOTE when the moment vanished everywhere (absolute <
`output.VANISHED_MOMENT` = 0.05 Bohr mag per cell: a non-magnetic start gives the same result,
faster), a NOTE when the surface is magnetic and the bulk is not, "non-magnetic by
construction" when every value is 0. Magnetic starts always where bonds may break or radicals
form (interfaces, dissociations).

**Species tags** (user, 2026-12-21; the same syntax and rules as XBulk): antiferro- and ferrimagnetic
slabs; docs/slab_generation.md, section 12. Decisions: a layer is counted by element; the
terminations by tag, joined when they differ by the reversal of every spin; faces equivalent also
through time reversal; `surface.miller_cell` for magnetic cells with other axes. The results file
names each calculation whose magnetic order was lost (`output.lost_order`), from the moments per
atom of pw.x (`parser._site_moments`, collinear and noncollinear formats, read on the user's real
outputs): the sign of m_i·m_j against that of the start (`output.changed_order`), so a global
reversal or rotation is the same order; atoms below `output.VANISHED_MOMENT` are listed apart. Without
them: |total| / absolute more than `output.LOST_ORDER` = 0.5 above the same fraction at the start.
For every magnetic system the results give the moments of the final slab, plane by plane
(`output.site_lines`). The same in XBulk.

## 4b. Engine mlip: a machine-learning potential (2026-12-27, ported from XBulk)

The engine of XBulk (its PLAN.md, section 2, "Engine mlip", user 2026-12-22), with the same
rules: the same workflow and criteria, the model used as it is (never corrected), no magnetism,
no new command, one task per group. `engine: qe | mlip` (`config.ENGINES`), the `mlip` section
the same as XBulk's (`config.Mlip`, `MLIP_DEFAULTS`, `_mlip`), `mlip.py` copied and adapted.
- **Required** (`config.REQUIRED_MLIP`): structure, surface, convergence, mlip. pseudo_dir, pseudos,
  dual, spin, ecutwfc, kpoints, outdir, cluster: pw.x's, ignored if written; spin "none" and no
  starting magnetization or angles whatever the YAML says (tags stay as labels).
- **The single point of contact** is `workflow.Replay.group` / `_submit`: `<name>.json`
  (`mlip.write_input`) instead of the .pwi, `<name>.mlo` read by `mlip.read_output` into the same
  `parser.PwOutput` (`engine` "mlip", `PwOutput.mlip_problems`); every grid None
  (`Replay.__init__`), the same names as with pw.x; one task
  per phase group (`slurm.submit(one_task=True)`, `slurm.mlip_command` adds
  `<launcher> <python> -m XSurf.mlip` to job.sh); no outdir, no restarts.
- **Above that point nothing changes**: bulk reference, layer sweeps, fit window, vacuum descent,
  rattles, the results (section 1 names the model, `output.mlip_lines`, `output.model_record`;
  section 9 the optimizer criteria; `output.cost_lines` from the .mlo), the plots, `XSurf plot`.
- **Kinds**: scf (bulk reference: energy, stress → pressure with pw.x's sign) and relax (every slab,
  fixed cell, FixSymmetry as pw.x, BFGS or FIRE, pw.x's criteria from `thresholds.relax`,
  `mlip.criteria`); the first energy of a relax is the ideal slab's (`Point.relaxation`).
- **Backends** (`mlip.backend`): ase and torchsim, the code of XBulk's `mlip.py` (its PLAN.md,
  additions of 2026-12-27): torchsim relaxes the slabs of a group in one batch on the GPU, the same
  criteria and results (checked on Au(111) with MACE-MPA-0: the same σ(N), N*, V*).
- **bulk_reference**: oriented and primitive give the same ε_bulk with a model (no k-points);
  kept as an option, the name tells them apart.
- **The bulk** of `structure` must be the equilibrium of the same model (XBulk with the engine mlip):
  told in the template, the README and the results (pressure of the bulk reference), not checked.
- Tests: `tests/test_mlip.py` (the module on Au(111) with EMT), `tests/test_mlip_run.py` (whole runs
  on the fake cluster, `conftest.FakeCluster` running the real `mlip.compute`).

- **Later** (user, 2026-12-28): an automatic check of the dependencies of the engine mlip for the
  machine (python, CUDA of the driver, TORCH_INDEX of install.sh): XBulk's PLAN.md, section 6,
  "Open: the dependencies of the engine mlip, machine by machine"; the same for both packages.

- **2026-12-28: fast beats for the engine mlip and the tables of `status`** (user, 2026-12-28; XBulk and XSurf):
  `mlip_Au_emt` on leonardo took 10 minutes for 1 s of computing (5 phases x one beat of 120 s).
  ONE daemon with two rhythms (`daemon.FAST_INTERVAL` = 15 s): the child of a beat prints
  `daemon.MLIP_MARK` when some active run has engine mlip (`daemon.mlip_runs`, only the "engine"
  of each YAML), then `daemon.serve` beats again after 15 s with `daemon beat --mlip-only`, a full
  beat still every `interval`. A second daemon (the user's first idea) was not used: two
  processes could advance the same run at once and submit a group twice (the log is the only
  lock). `status` without a file prints, for every active run, the last `-n` (20) lines of its
  log, the table that `status <file>` gave for one run (`cli.run_lines`), then the warnings.

## 5. Modules

| module | origin | does |
|---|---|---|
| `slurm.py`, `log.py`, `daemon.py` | XBulk, renamed (`$XSURF_NAME`, jobs `XS_`, `~/.xsurf/`) | job arrays, squeue, the global log and the run logs, the daemon |
| `cli.py` | XBulk + `show` | `XSurf show / run / stop / status / plot / daemon` |
| `lattice.py`, `kpoints.py` | XBulk | conventional and primitive cells, k-grid symmetry |
| `parser.py` | XBulk, scf + relax, + first scf energy | pw.x output (pressure required only for the bulk scf) |
| `qe_input.py` | XBulk, scf + relax only | pw.x input, `slab_name` |
| `convergence.py` | new (2026-12-18) | the layer rule, the fit window, the vacuum descent, extra sweeps |
| `config.py` | new (XBulk's helpers) | YAML → Config |
| `slab.py` | new | Miller → primitive indices → extended Euclid → Gauss → planes, stacking, terminations → N layers + vacuum; oriented bulk; supercell; symmetric rattle (orbits of the face exchange); k-grids; `check_slab`; `report` |
| `surface.py` | new, pure functions | σ direct, Boettger, fit; relaxation analysis |
| `workflow.py` | new on XBulk's `Replay` | the steps of section 2: `Replay.bulk / calc / start / points / layer_sweep / vacuum_descent / walk`, `advance`, `place`, `recentre` |
| `diagnosis.py` | XBulk (2026-12-29), forces in place of the pressure | why a calculation failed: statistics of its last iterations |
| `output.py` | new on XBulk's | the results file, `<prefix>_failed.txt` (with the cost), the note on the UPF files |
| `plots.py` | new, as XBulk's | the plots of every complete sweep and fit (`<run>/plots/`) |
| `mlip.py` | XBulk (2026-12-27) | engine mlip: inputs (.json), the calculations with ASE (`compute`, the job's `main`), outputs (.mlo) → `PwOutput` |

`pyproject.toml`: numpy, scipy, pyyaml, ase (3.29-3.30), spglib (2.x), matplotlib, pytest; extra
`mlip` (engine mlip, `install.sh --mlip`): mace-torch, torch < 2.16, torch-dftd.

## 6. Known limits

- A relax finds only displacive reconstructions commensurate with the NxM cell. Those that add or
  remove atoms (Au(110) missing-row, the Au(111) herringbone) are out of reach.
- Non-stoichiometric slabs and chemical potentials (compounds with different terminations): out of
  scope. An asymmetric stoichiometric slab gives the average σ of its two faces (a note).
- Polar slabs: only a note; the dipole correction is the user's, in `qe` (`control`: tefield,
  dipfield; `system`: edir, emaxpos, eopreg). Written in the slabs only: the bulk reference
  is periodic in 3D, its "dipole" would be arbitrary (`qe_input.DIPOLE_KEYS`, 2026-12-27).
- ecutwfc and k-density are taken from the bulk, not converged again for the slab (a later option).
- `bulk_reference: primitive`: σ(N) drifts linearly with N (measured in the results, not removed).
- ASE 3.29 writes empty `&FCP` and `&RISM` namelists (known only since QE 7.1): removed by
  `qe_input._drop_unused_namelists` (2026-12-16, user; the same in XBulk).

## 7. Steps (the user commits each one)

0. These documents (PLAN.md, docs/slab_generation.md, docs/surface_energy.md, CLAUDE.md): discussion.
1. Input: config, slab (+ checks, planes, `XSurf show`), qe_input, template, input_short,
   `examples/Au_111.yaml`; tests of the geometry (docs/slab_generation.md, section 8 table).
2. slurm + log (copied).
3. convergence + surface + workflow + fake cluster (fake pw.x: E(N) = N ε + 2Aσ + c e^(−N/λ), and a
   fake reconstruction in the 2x2, detected by the supercell step); tests of σ on the real Au data
   (`Au_Interface/slab_layers_vacuum_conv/layers_convergence.dat`).
4. daemon + cli (copied, + show).
5. output + README.md (user guide).
Then the cluster (leonardo): procedure and inputs in `TESI/prove_XSurf/` (README.md there):
test 0 `Au_111_smoke.yaml` (optional, NC Au, cheap: the machinery, then 2x2 with the same prefix);
test 1 `Au_111_us.yaml` (ultrasoft Au with the settings of the old slabs of
`Au_Interface/SLAB_Au_111.ipynb`: σ(N), Δd compared with `slab_layers_vacuum_conv/`); test 2
`Au_211_us.yaml` (the stepped Au(211), same bulk: a demanding surface).
Second round (2026-12-16, prove_XSurf/README.md, inputs filled from the newest prove_XBulk runs,
`XSurf show` ok on all): `Au_111_smoke_v2` (Au_fcc_smoke), `graphite_0001_d3` (graphite_d3_v3),
`Au_111_us` and `Au_211_us` (Au_fcc_us: a 4.16376, 60 Ry, k 18; 211 stage 2 with
`bulk_reference: primitive`), `Ni_111_nc` (Ni_fcc_novdw: a 3.52480 from the BM fit of its E(V),
120 Ry, k 15, noncollinear; `Ni_111_us` not runnable: Ni_fcc_us failed in the cutoff sweep),
`Si_001` (Si_diamond: a 5.46885, 35 Ry, k 10; the only test of the supercell). Main goal: the
layer rule against σ(last) and the fit (columns `fit N..` and `dev` of the layer table).
Current list of runs (2026-12-21): `TESI/prove_XSurf/NOTES_2026-12-21.md`.
Then the error-handling phase, as XBulk.

## 8. Open points for the discussion of step 0

Decided 2026-12-14: V_ref = middle of the vacuum range; layers from 1 (AAA, ABAB stackings);
rattle on the 2 outer layers per face, symmetric on the two faces; convergence on σ only (work function maybe later); tolerance per surface atom, default 5 meV/atom (replaced 2026-12-15: σ in meV/Å², default 3, direct
and fit).
Nothing open: step 0 closed. (Kept as history: the current rules are in sections 1 and 2.)
