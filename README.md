# XSurf — user guide

XSurf converges a surface slab with Quantum ESPRESSO (`pw.x`) on a SLURM cluster. From the
bulk converged with XBulk and the Miller indices of a surface it

1. builds the slab: the primitive 1x1 surface cell, its atomic planes and their stacking,
   and checks the result against the bulk;
2. computes the bulk reference energy of the surface energy: by default the bulk in the slab's
   own cell, or, to save time, in the primitive cell (`surface.bulk_reference`);
3. converges the **number of layers**, then the **vacuum**, every point a relax with all atoms
   free, on the surface energy σ;
4. checks again the layers at the chosen vacuum;
5. optionally relaxes the converged slab in an N×M **supercell**, with the outer layers
   rattled, to see whether the surface reconstructs (detection only: the convergence of a
   reconstructed surface is a separate study);
6. writes σ (direct, Boettger, fit), the relaxed structure ready for pw.x and its
   relaxation plane by plane, in one file.

**What XSurf does not do**: it does not check your input (as XBulk). It only checks that
everything it needs is there and that your bulk k-point grid respects the symmetry of the
lattice. It does not converge ecutwfc or the k-point density again: they are the bulk's.

The design is in [PLAN.md](PLAN.md); the physics in
[docs/slab_generation.md](docs/slab_generation.md) (the slab from the Miller indices) and
[docs/surface_energy.md](docs/surface_energy.md) (σ, the fit, the relaxation analysis).

---

## 1. Install (once per cluster)

```bash
git clone <the XSurf repository> && cd XSurf
module load python/3.11          # any python >= 3.10 ("module avail python")
./install.sh                     # or ./install.sh /path/to/python3.11
XSurf --help                     # in a new shell, without loading anything
```

`install.sh` creates a virtual environment in `XSurf/.venv` (~400 MB: numpy, scipy, ASE,
spglib), installs XSurf in it and links the command `XSurf` into `~/.local/bin`. After a
`git pull` nothing needs to be reinstalled, and the daemon restarts by itself with the new
code: between two beats it sees that its files are newer than at its start, writes `code
changed: daemon restarting` in the log and starts again (same pid). Only a daemon started
before this feature (2026-12-15) must be stopped and started by hand once (`XSurf daemon
stop`, `XSurf daemon start`).

XSurf and XBulk are independent: two commands, two daemons, two logs (`~/.xsurf`, `~/.xbulk`).

## 2. Write the input

```bash
cp input_template.yaml Au_111.yaml     # every entry explained in full
cp input_short.yaml Au_111.yaml        # the same entries, one-line comments
```

| entry | what |
|---|---|
| `structure` | the **bulk**, exactly as in XBulk: paste XBulk's lattice parameters (they must be the equilibrium ones of these settings) |
| `pseudo_dir`, `pseudos`, `dual`, `spin`, `starting_magnetization` | as in XBulk; magnetization: **in doubt, start magnetic** (every value 0 means that a magnetic state can never appear; the results file tells you when the moment vanished) |
| `ecutwfc`, `kpoints` | the values converged on the bulk (the grid of the primitive cell) |
| `surface` | `miller` on the conventional cell (`[1,1,1]`, hexagonal also `[0,0,0,1]`); `termination`; `supercell` (`[2,2]` to look for reconstructions); `rattle`, `rattle_layers`; `bulk_reference` (`oriented`, or `primitive` to save time on difficult faces) |
| `convergence` | the layer and vacuum sweeps (start, step, nstep), `sigma_meV_A2` (default 3), `max_extra` |
| `thresholds`, `qe` | pw.x settings, already at XSurf's defaults |
| `outdir`, `cluster` | as in XBulk (`$XSURF_NAME` in the job script) |

Filled example: [examples/Au_111.yaml](examples/Au_111.yaml).

### Look at the slab first

```bash
XSurf show Au_111.yaml                       # nothing is submitted
XSurf show Au_111.yaml --layers 7 --xyz Au.xyz
```

It prints the surface cell (u, v, angle, area), the checks of the slab, the atomic planes of
the stacking period (height, spacing, kind, letter, composition) with the stacking (fcc(111):
`A B C`), the terminations (equivalent starting planes grouped), whether the two faces are
equivalent, and the k-point grids. `--xyz` writes the slab to look at (`ase gui Au.xyz`, VESTA).
Choose `termination` here when there is more than one (compounds, hcp(10-10), ...).

### The slab, in short

- **Miller indices on the conventional cell** of your lattice (cubic for fcc / bcc, hexagonal
  for hex). The top face of the slab is (hkl).
- **The 1x1 cell is primitive** (fcc(111): one atom per plane), with the two shortest in-plane
  vectors at 90°–120° (120° for hexagonal nets). A supercell only if you ask for it.
- **A layer** is the smallest block of atomic planes with the bulk composition: one atomic plane
  for an element.
- **c is perpendicular** to the surface; the **vacuum** is the gap between the outermost atoms
  of two images; the slab is centred in the cell.
- **Every slab is checked**: normal along G_hkl, in-plane vectors of the bulk lattice, primitive
  cell, c perpendicular, atoms on bulk sites. A failure is a bug of XSurf: tell its author.

### The convergence, in short

- σ itself is converged, in meV/Å², with the tolerance `sigma_meV_A2` (default 3 meV/Å², ≈ 7 %
  of σ of Au: few layers on purpose; σ oscillates with the number of layers, so a tolerance
  below ~1 meV/Å² may never converge: docs/surface_energy.md, section 6).
- **Layers and vacuum**, one rule (as XBulk): a point is converged when at least 3 later points
  have been computed and the point and every later one are within the tolerance of the last,
  most converged one (|σ − σ(last)|, on the direct σ of each slab). The fit
  (Fiorentini–Methfessel) through the converged slabs N*..last is reported next to σ(N*), with
  their difference: few slabs after N* make it noisy, and that is for you to judge.
- Layers first, at the vacuum in the middle of the vacuum sweep; then the vacuum at the chosen
  number of layers, each relax starting from the relaxed slab; then the most converged number
  of layers is computed at the chosen vacuum: if it disagrees, the layers are swept again
  there (and the vacuum after them).
- The bulk reference: see below.
- With a supercell, the 1x1 grid is rounded so that the supercell samples exactly the same
  k-points: without a reconstruction it gives the same σ. A lower σ (by more than the
  tolerance) is a reconstruction: reported, with the space groups of the ideal and relaxed
  supercell and its structure; its convergence in layers and vacuum is NOT checked (a
  separate study, user 2026-12-16).
- The supercell studies **one face**: the two faces are displaced as images of each other
  through an involution (inversion, mirror, 2-fold axis in the plane) and stay so in the
  relax, so σ is that of one face, not the average of two reconstructions. If the N* slab
  has no such symmetry (hcp(10-10) with N* odd), the first N > N* that has it is used.
  One rattle: a lower (metastable-free) minimum may exist.
- **Terminations**: when (hkl) has more than one inequivalent termination (`XSurf show`
  lists them: hcp(10-10), compounds), each is a different surface with its own σ and
  reconstruction: one run per termination (`surface.termination`, a new prefix). The
  results file reminds it.

### The bulk reference (`surface.bulk_reference`)

σ = (E_slab − N_atoms ε_bulk) / 2A needs the energy per atom of the bulk, ε_bulk (step 0,
folder `0_bulk`). Two choices:

| `bulk_reference` | the scf | pro | con |
|---|---|---|---|
| `oriented` (default) | the bulk in the slab's own cell (u, v, w), with the slab's in-plane k-points | the k-point errors of slab and bulk **cancel** in σ | expensive on high-index faces: a long w needs many k-points along it, and without symmetry (`nosym`) when that grid breaks the symmetry of the cell (Au(211) with the fcc grid 18: 6×15×51 k-points) |
| `primitive` | the primitive cell of `structure` with your `kpoints`: XBulk's own calculation | cheap (minutes) | the errors no longer cancel: σ(N) drifts linearly with N by N_atoms Δε / 2A |

With a grid converged by XBulk within 1 meV/atom (Δε ≲ 1 meV/atom) the drift is ~0.07 meV/Å²
per layer on Au(111) and ~0.02 on Au(211), well below the default tolerance. It is not left to
the estimate: the slope of the fit is the ε that the slabs contain, so the results file writes,
for both references,

```
slope - eps_bulk: +0.400 meV/atom -> sigma drifts by +0.027 meV/A^2 per layer
```

`XSurf show` prints the grid of the chosen reference. The two calculations have different names
(`..._bulk_k_<grid>` / `..._bulk_primitive_k_<grid>`) and the slabs do not depend on the
reference: changing it and running `XSurf run` again with the **same prefix** computes only
the new reference and writes the results again with it. To compare the two, keep a copy of
the first results file. Details: [docs/surface_energy.md](docs/surface_energy.md), section 2.

## 3. The job script (`cluster`)

As in XBulk: the whole job script after `cluster: |`; the pw.x line reads `$XSURF_NAME.pwi` and
writes `$XSURF_NAME.pwo`; no `--job-name`, `--chdir`, `--array`, `--output`, `--error`.
`#SBATCH --time` sets pw.x's `max_seconds` (90 %). Keep the jobs short (e.g. 2 hours, 1 GPU,
`pw.x -nk 1`): they wait little in the queue. A relax that does not finish in time is stopped
by pw.x at `max_seconds` and **restarted automatically** (relaxes and the scf of the oriented
bulk) with `restart_mode = 'restart'` from
the files in its outdir, up to `max_restarts` times (default 10: ~20 hours with 2-hour jobs);
each stopped part is kept as `<name>.part<k>.pwo`, and the log says
`SUBMIT <job>_<task> restart <k>`.

## 4. Run

```bash
XSurf run Au_111.yaml            # start the run (and the daemon, if not running)
XSurf status                     # the daemon and every active run, with its last event
XSurf status Au_111.yaml -n 40   # the last 40 lines of the log of this run
XSurf stop Au_111.yaml           # scancel its jobs; XSurf run restarts it
XSurf plot Au_111.yaml           # the plots of what is complete so far (see section 5)
XSurf plot Au_111/               # the same from the run folder alone (any machine)
XSurf daemon status | start | stop
```

As in XBulk, every command ends at once and the **daemon** (one per user, on the login node, a
beat every 2 minutes) does the work. It keeps no memory of its own: if it stops, start it again
and it goes on.

Each beat runs in a **child process** (`XSurf daemon beat`): the login nodes of leonardo kill
any process after 600 s of CPU time (`ulimit -t`), and a daemon that did the beats itself
(~3 s each) was killed after ~7 hours without a word (2026-12-16). The daemon now only sleeps;
a beat that fails or is killed is a note in the log (`beat failed (killed by SIGKILL)`, ...).
A daemon that dies anyway (reboot) shows as `daemon: DEAD (..., last beat ...)` in
`XSurf status`, and the next one writes in the log that the previous one ended without
stopping. `XSurf status` also warns `NOT advancing` for every run when the daemon is not
running, and lists the calculations that ended but the daemon has not read yet (the last
event of the log, `RUNNING`, is only what the daemon has seen).

Automatic restart: **not possible on leonardo**, where `crontab` and `scrontab` are disabled
(2026-12-16). After a reboot of the login node `XSurf status` says DEAD: start it again with
`XSurf daemon start` (or `XSurf run`, which starts it too). On a cluster that allows cron:

```
*/10 * * * * bash -lc "$HOME/.local/bin/XSurf daemon start"
```

A calculation that fails stops the run (`FAILED ...` in the log): look at its `.pwo` and
`slurm-<job>_<task>.out`, fix what is needed, then `XSurf run` again (good calculations kept,
each calculation submitted from scratch at most 1 + `max_extra` times). A relax stopped more
than `max_restarts` times also stops the run; `XSurf run` again goes on restarting it from
where it is (give more `--time`, or a larger `max_restarts`).

The FAILED line says why (2026-12-16): for an scf, which one, its best and last
accuracy against the `conv_thr` in force (and whether the relax had lowered it: `upscale`),
stagnating or still improving; for a relax, what stopped the bfgs (nstep, pw.x gave up, the
scf, max_seconds) and its last energy and gradient errors; without JOB DONE or without
output, the line of `slurm-<job>_<task>.out` that says why (time limit, memory, crash).

## 5. What you get

- **the results**: `<run_dir>/<prefix>/<prefix>_results.txt`:
  - the version of XSurf that wrote it ("written by: XSurf 0.1.0, git master <commit> (<date>)");
  - the magnetization of the bulk reference and of the final slab, with a NOTE when it
    vanished everywhere (a non-magnetic start gives the same result, faster) or when the
    surface is magnetic and the bulk is not;
  - the slab: cell, stacking, termination, layer, symmetry of the faces;
  - σ at the converged slab in meV/Å², J/m² and meV per surface atom; the fit
    (Fiorentini–Methfessel) through the converged slabs compared with it, and its slope
    against ε_bulk with the drift of σ per layer that it means (the bulk reference above);
  - the layer sweep: σ, Boettger's σ, the fit from N to the last slab and `dev`, the largest
    distance of the slabs from N on to σ(last) or to that fit (the rule), the relaxation energy (relaxes from the ideal slab), Δd12
    and Δd23 per number of layers; the vacuum sweep; the recheck;
  - the final relaxed slab as `CELL_PARAMETERS angstrom` and `ATOMIC_POSITIONS angstrom`, and
    its relaxation plane by plane (displacement from the bulk position, Δd_ij %, rumpling,
    lateral displacement, top/bottom asymmetry);
  - the supercell (if asked): its σ against the 1x1 one, RECONSTRUCTION or not, its structure;
  - k-point grids, ecutwfc / ecutrho / dual with what the UPF files suggest, the bulk
    reference (oriented or primitive: energy, pressure), tolerance, thresholds;
  - where the plots are, and the **cost**: per phase and for the run, *elapsed* (first
    submission → last end, queue included), *running* (at least one pw.x run active: parallel
    runs counted once) and *compute* (sum of the pw.x runs, × the resources of your job script).
- **the plots**: `<run_dir>/<prefix>/plots/<prefix>_<phase>_<what>.pdf`: `sigma_vs_N` and
  `sigma_vs_vacuum` (σ of every relaxed slab, the chosen point, the band σ(last) ± tolerance;
  also the sweeps done again after a lost recheck), `d_vs_N` and
  `d_vs_vacuum` (every distance d 1-2, d 2-3, ... from the surface to the middle, in Å,
  with the bulk distance dashed in gold; not made when the slabs have a single plane), `E_vs_Natoms` (E_slab against the atoms and the
  Fiorentini–Methfessel line, σ and ε in the legend). σ in J/m². The style of the notebook
  `Au_Interface/SLAB_Au_111.ipynb`: matplotlib's default look, a grid, references in gold, a
  legend only for what is not the curve itself; the title says the material, its lattice and
  the surface ("Au fcc (111)"), from the input. Made at the end of the run and at any time
  by `XSurf plot file.yaml`, which reads only the files (nothing submitted or logged) and draws
  only the sweeps whose slabs are ALL relaxed. `plot` works on any machine: it rebuilds the state of the run from its files alone, as the
  daemon does but without squeue, the log or the UPF files, and it takes the YAML **or the run
  folder**: `XSurf run` keeps a copy of the input in it (`<prefix>.yaml`), so a run folder copied
  to your PC is enough (`XSurf plot Au_111/`).
- **the logs**: `~/.xsurf/xsurf.log`, one line per event of every run, as XBulk's; and the
  same lines of this run only in `<run_dir>/<prefix>/<prefix>.log`, next to its calculations.

The run folder `<run_dir>/<prefix>/`:

```
job.sh
<prefix>.yaml                    the input as used (copied by XSurf run; read by XSurf plot)
0_bulk/                          the bulk reference (scf): oriented or primitive cell
1_layers/  2_vacuum/             the two sweeps
3_check_p1/  3_vacuum_p1/ ...    the recheck (and the sweeps done again, if needed)
4_super/                         the supercell (and the 1x1 at its N, if not N*)
<phase>/<name>/<name>.pwi, .pwo  one folder per calculation
plots/                           the plots (XSurf plot)
<prefix>_results.txt
<prefix>.log                     the log of this run
```

A slab is computed once: a later phase that needs it (e.g. the vacuum sweep at the layer sweep's
vacuum) uses the one already there. Names: `Au_111_t0_N_7_vac_12_1x1_k_16_16_1_relax` (prefix,
surface, termination, layers, vacuum, supercell, grid). Use a new `prefix` for a new run.
pw.x's own files are in `<outdir>/<prefix>/<phase>/<name>/`, never removed by XSurf.

## 6. Limits

- A relax finds only displacive reconstructions, commensurate with the supercell: those that
  add or remove atoms (Au(110) missing row, the Au(111) herringbone) cannot appear.
- Non-stoichiometric slabs and chemical potentials are out of scope; a slab whose two faces
  differ gives their average σ (a note in the results); polar slabs need your dipole correction.
- ecutwfc and the k-point density are the bulk's: not converged again for the slab.
