# XSurf — user guide

XSurf converges a surface slab with Quantum ESPRESSO (`pw.x`) on a SLURM cluster. From the
bulk converged with XBulk and the Miller indices of a surface it

1. builds the slab: the primitive 1x1 surface cell, its atomic planes and their stacking,
   and checks the result against the bulk;
2. computes the bulk reference energy of the surface energy: by default the bulk in the slab's
   own cell, or, to save time, in the primitive cell (`surface.bulk_reference`);
3. converges the **number of layers** with every slab in ONE cell (the thickest slab plus
   your vacuum: the same FFT grid for all), then shrinks the **vacuum** of the chosen slab
   until σ moves; every point a relax with all atoms free, on the surface energy σ;
4. optionally relaxes the converged slab in an N×M **supercell**, with the outer layers
   rattled, to see whether the surface reconstructs (detection only: the convergence of a
   reconstructed surface is a separate study);
5. writes σ (direct, Boettger, fit), the relaxed structure ready for pw.x and its
   relaxation plane by plane, in one file.

The same sequence can be computed by a machine-learning potential instead of pw.x
(`engine: mlip`, section 6).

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
./install.sh                     # or ./install.sh /path/to/python3.11; --mlip: section 6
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
| `surface` | `miller` on the conventional cell (`[1,1,1]`, hexagonal also `[0,0,0,1]`); `termination`; `supercell` (`[2,2]` to look for reconstructions); `rattles` (how many, default 5), `rattle`, `rattle_layers`; `bulk_reference` (`oriented`, or `primitive` to save time on difficult faces) |
| `convergence` | the layer sweep (start, step, nstep), `starting_vacuum` (Å, the vacuum of the thickest slab), `minimum_vacuum` (Å, from 0 to `starting_vacuum`: where the vacuum descent stops), `vacuum_step` (default 1 Å), `sigma_meV_A2` (default 1), `max_extra` (default 3 extra layer sweeps) |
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

### Is there a reconstruction? (`surface.supercell`)

With `supercell: [2, 2]` (or any N×M) XSurf takes the converged slab (N*, V*), repeats it, displaces
the atoms of the outer layers at random and relaxes; `surface.rattles` times (default 5), each with
its own seed, all in one job array.

- **Equivalent faces** (most elements): the two faces are displaced as images of each other and stay so
  in the relax: the same reconstruction on both, Δσ = [E − n E(1x1)] / (2 n A), n = N·M.
- **Different faces** (Si(111) or hcp(10-10) with N odd, GaAs(001)): one face at a time, the same seeds:
  twice the relaxes, and Δσ = [E − n E(1x1)] / (n A) is the gain of THAT face.
- Equivalent faces that cannot be moved as images (GaAs(110) with N even): only the top one.

`XSurf show --layers N` says which case a slab is and how many relaxes it takes. The results file has
a table with Δσ of **every** rattle; rattles that end in the same minimum (same face and space group, Δσ
within 0.1 meV/Å²) are counted once. Every distinct minimum lower than the 1x1 by more than
`sigma_meV_A2` is a RECONSTRUCTION, with its structure; if there is none you get the lowest
supercell only. A rattle that fails is reported and the others are judged; the run stops only if
all fail. Limits: the supercell's own convergence in layers and vacuum is not checked, and a few rattles
do not prove that no lower minimum exists.

### Antiferromagnets: tags

As in XBulk, paste its `structure` with the tags and give each its start:

```yaml
structure:
  bravais: sc
  a: 2.88
  positions_crystal: [[Cr1, 0, 0, 0], [Cr2, 0.5, 0.5, 0.5]]
pseudos: {Cr: Cr.upf}                             # per element
starting_magnetization: {Cr1: 0.5, Cr2: -0.5}
```

- The planes and terminations are those of the magnetic crystal: Cr(001) ends on Cr1 or Cr2, the
  same surface with every spin reversed (`XSurf show` says so). A **layer** is counted by element:
  one plane of Cr. N odd has the same spin on both faces, N even opposite spins.
- `surface.miller_cell`: if the magnetic cell has other axes than the crystal (NiO), the cell the
  indices refer to; otherwise `[0, 0, 1]` would be another surface.
- `magnetization_angles` (noncollinear): z is the **surface normal**, not the z of the bulk.
- XSurf reads the **moment of every atom** from pw.x's output and compares the bulk and every slab
  with the order of the start: a NOTE names the calculations where some atom is turned against
  the others, or lost its moment, and which atoms. Every spin reversed is the same order. (Without
  the moments per atom in the output it falls back on the total magnetization.)

### The convergence, in short

- σ itself is converged, in meV/Å², with the tolerance `sigma_meV_A2` (default 1 meV/Å², ≈ 2 %
  of σ of Au; it was 3 until 2026-12-21). σ oscillates with the number of layers, so the sweep
  may find no N* at 1: widen it, or raise the tolerance (docs/surface_energy.md, section 6).
- **Layers** (design of 2026-12-18): every slab of the sweep is in the same cell, of height
  thickness(N_max) + `starting_vacuum` (the thin slabs have more vacuum): one FFT grid for all,
  so its discretization error cancels in the differences of σ. Two references: σ(N_max) and
  σ_fit, the Fiorentini–Methfessel fit through the **thickest 2/3** of the slabs (at least 4:
  the thin slabs, not yet asymptotic because of quantum size effects, stay out of it). N* = the
  first N with at least 3 thicker slabs such that **every** slab from N on is within the
  tolerance of both. No N*: the sweep again from `start` to N_max + 3 steps, in the taller cell
  of the new N_max, every slab recomputed (each relax from the relaxed slab with the same N:
  short), at most `max_extra` times; then FAILED. Give a range wide enough for the asymptotic
  regime.
- **Vacuum**: N*, thinner than N_max, has a vacuum V0 larger than `starting_vacuum` in the cell of
  the sweep. From V0 the cell is shrunk by `vacuum_step` at a time down to `minimum_vacuum`, every
  vacuum in **one job array**, each relax from the relaxed N*; a vacuum passes if σ is within
  the tolerance of σ(N*, V0) and of σ_fit. V* is the last one before the first that does not pass;
  if all pass, the smallest computed, with a NOTE. `minimum_vacuum` may be equal to
  `starting_vacuum`. The descent is skipped (V* = V0, a NOTE) only when one step from V0 is
  already below `minimum_vacuum`. If you will put a molecule between the faces, choose
  `minimum_vacuum` with room for it. `XSurf show` prints how many relaxes each N would take.
- The bulk reference: see below.
- With a supercell, the 1x1 grid is rounded so that the supercell samples exactly the same
  k-points: without a reconstruction it gives the same σ (see "Is there a reconstruction?").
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
the estimate: the slope of the fit is the energy per atom of the bulk that the slabs contain, so
the results file writes, for both references, the two values, and the comparison is yours:

```
  E_bulk     = -1034.730485 eV/atom
  E_bulk_fit = -1034.730536 eV/atom
```

(`E_bulk`: the scf of the bulk reference, the one used in σ; `E_bulk_fit`: the slope of the fit.)

`XSurf show` prints the grid of the chosen reference. The two calculations have different names
(`oriented` / `primitive`) and the slabs do not depend on the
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
`SUBMIT <job>_<task> restart <k>`. Restarts that lead nowhere stop earlier (2026-12-30): if no job
since the last `XSurf run` finished an scf, that scf has had at least `electron_maxstep` iterations
in all, and the second half of them is no 10 times better than the first, the run ends as
`FAILED no progress: ...` instead of using up `max_restarts`. An scf that improves always goes on.

## 4. Run

```bash
XSurf run Au_111.yaml            # start the run (and the daemon, if not running)
XSurf status                     # the daemon and, for every active run, the last 20 lines of its log
XSurf status -n 5                # ... the last 5 lines of each
XSurf status Au_111.yaml -n 40   # the last 40 lines of the log of this run only
XSurf stop Au_111.yaml           # scancel its jobs; XSurf run restarts it
XSurf plot Au_111.yaml           # the plots of what is complete so far (see section 5)
XSurf plot Au_111/               # the same from the run folder alone (any machine)
XSurf daemon status | start | stop
```

As in XBulk, every command ends at once and the **daemon** (one per user, on the login node, a
beat every 2 minutes; every 15 seconds for the runs of the engine mlip while one is active)
does the work. It keeps no memory of its own: if it stops, start it again and it goes on.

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

**Jobs sent twice, never** (2026-12-30): before `sbatch` the log gets a line `SENDING <names>`, and
the `SUBMIT` lines when `sbatch` has answered. If it does not answer within 120 s, or the daemon is
killed in between, SLURM may have taken the job anyway: the next beats look for it (in `squeue` by
name, or in the new `slurm-<job>_<task>.out`) and write its `SUBMIT` lines. Only a job that nobody
has seen for 5 minutes is sent again. `XSurf stop` cancels such a job too, or says that it could not
find it.

A calculation that fails stops the run (`FAILED ...` in the log) when the calculations of the same
group still in the queue have ended; nothing else is submitted meanwhile. XSurf then writes
**`<prefix>_failed.txt`** (section 5) and changes nothing by itself: read it, look at the `.pwo` and
`slurm-<job>_<task>.out`, fix what is needed, then `XSurf run` again (good calculations kept,
each calculation submitted from scratch at most 11 times). A relax stopped more
than `max_restarts` times also stops the run; `XSurf run` again goes on restarting it from
where it is (give more `--time`, or a larger `max_restarts`).

One exception (2026-12-21): a relax of the vacuum descent that fails at a vacuum **smaller** than
the one where the convergence was lost cannot change V*. It is written in the log and in the
results ("FAILED, not needed"), and the run goes on. If a larger vacuum fails, V* depends on it and
the run stops, but only when the whole array has ended, so the other vacua are kept.

The FAILED line says why (2026-12-16): for an scf, which one, its best and last
accuracy against the `conv_thr` in force (and whether the relax had lowered it: `upscale`),
stagnating or still improving; for a relax, what stopped the bfgs (nstep, pw.x gave up, the
scf, max_seconds) and its last energy and gradient errors; without JOB DONE or without
output, the line of `slurm-<job>_<task>.out` that says why (time limit, memory, crash).
When pw.x never started because MPI could not start on its node (2026-12-30: an empty `.pwo`),
it says so and names the node, and `<prefix>_failed.txt` adds what you can do
(`#SBATCH --exclude=<node>`): it is not a result of the calculation. Nothing is tried again by itself.

## 5. What you get

- **the results**: `<run_dir>/<prefix>/<prefix>_results.txt`:
  - the version of XSurf that wrote it ("written by: XSurf 0.1.0, git master <commit> (<date>)");
  - the magnetization of the bulk reference and of the final slab, with a NOTE when it
    vanished everywhere (a non-magnetic start gives the same result, faster) or when the
    surface is magnetic and the bulk is not;
  - the slab: cell, stacking, termination, layer, symmetry of the faces;
  - σ at the converged slab in meV/Å², J/m² and meV per surface atom; the fit
    (Fiorentini–Methfessel) through the thickest slabs of the last sweep compared with it, and
    the energy per atom of the bulk, `E_bulk` (the bulk reference) and `E_bulk_fit` (the slope of
    the fit);
  - the last layer sweep (one cell): per slab its vacuum, σ, σ − σ(N_max), σ − σ_fit, whether
    it is in the fit (`x`), Boettger's σ, the relaxation energy (relaxes from the ideal slab),
    Δd12 and Δd23; the vacuum descent: per vacuum σ, σ − σ(V0), σ − σ_fit, where it was LOST, the
    relaxes that failed after the loss;
  - the final relaxed slab as `CELL_PARAMETERS angstrom` and `ATOMIC_POSITIONS angstrom`, the
    magnetic moment of each atom (if any) with the bulk's, and
    its relaxation plane by plane (displacement from the bulk position, Δd_ij %, rumpling,
    lateral displacement, top/bottom asymmetry);
  - the supercell (if asked): Δσ of every rattle against the 1x1, and the structure of every
    reconstruction found (or of the lowest supercell);
  - k-point grids, ecutwfc / ecutrho / dual with what the UPF files suggest, the bulk
    reference (oriented or primitive: energy, pressure), tolerance, thresholds;
  - where the plots are, and the **cost**: per phase and for the run, *elapsed* (first
    submission → last end, queue included), *running* (at least one pw.x run active: parallel
    runs counted once) and *compute* (sum of the pw.x runs, × the resources of your job script).
- **the failure**, if the run stops: `<run_dir>/<prefix>/<prefix>_failed.txt` instead of the results
  (removed by the next `XSurf run`): the cause; the diagnosis of each calculation that failed; the
  settings; everything completed (bulk reference, σ(N) and fit of every sweep, vacuum descent,
  energy of every good calculation); the cost. If only the supercell failed (every rattle), all the
  results of the 1x1 slab are there. The diagnosis takes the **last quarter** (at least 4 values)
  of the iterations of the scf, or of the bfgs steps of a relax: the *mean*; *std*, the standard
  deviation; the *drift*, mean of the second half of that window minus mean of the first half. A
  drift smaller than std: the value swings around a fixed mean (a noise floor, more iterations do
  not help); larger: the mean itself is still moving. Energies in meV/atom and in meV/Å² of surface
  energy (divided by 2A), compared with the tolerance on σ; for a relax also the largest force left,
  against `forc_conv_thr` (engine mlip: the energy only). Failures that do not stop the run (a
  vacuum after the loss, a single rattle) are in the results file, as before.
- **spin and pseudopotentials**, always, in both files: nr or sr go with spin `none` / `collinear`,
  fr with `noncollinear`; a NOTE if yours do not (XSurf only says it).
- **the plots**: `<run_dir>/<prefix>/plots/<prefix>_<phase>_<what>.pdf`: `sigma_vs_N` and
  `sigma_vs_vacuum` (σ of every relaxed slab, the chosen point, the bands of the two references
  of the rule ± tolerance; one set per layer sweep), `d_vs_N` and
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
1_layers_p1/ 1_layers_p2/ ...    the layer sweeps (p2, p3, ...: the extra ones, taller cells)
2_vacuum/                        the vacuum descent
3_super/                         the rattled supercells (..._2x2_r<k>[_top|_bottom])
<phase>/<name>/<name>.pwi, .pwo  one folder per calculation
plots/                           the plots (XSurf plot)
<prefix>_results.txt             or <prefix>_failed.txt
<prefix>.log                     the log of this run
```

A slab is computed once: a later phase that needs it (e.g. the largest vacuum of the descent,
the slab N* of the layer sweep) uses the one already there. The name of a calculation (its folder,
its files, pw.x's `prefix`) says only what changes inside a run: `oriented` / `primitive` (the bulk
reference), `N_7_c_26.1335` (layers, height c of the cell in Å: **not** the vacuum),
`N_7_c_26.1335_2x2_r1` (a rattled supercell; `_top` / `_bottom` when one face at a time is rattled).
Short because pw.x cuts its paths at 256 characters: keep `outdir` and `prefix` short too.
**Use a new `prefix` for a new or changed input** (Miller indices, termination, grids, cutoffs,
spin, ...): a good calculation with the same name is kept as it is, and XSurf does not check that
its input was the same. Runs made before 2026-12-29 have longer names: this version does not
recognise them (`XSurf plot` on them needs commit `1bba78b`).
pw.x's own files are in `<outdir>/<prefix>/<phase>/<name>/`, never removed by XSurf.

## 6. Engine mlip: a machine-learning potential

With `engine: mlip` XSurf runs the same sequence (bulk reference, layer sweeps, vacuum descent,
supercell rattles, the same rules and tolerance), but every energy and force comes from a
**machine-learning interatomic potential** (a MACE foundation model, through ASE) instead of
pw.x. It is the engine of XBulk (its README, section 6), ported on 2026-12-27: the `mlip`
section is the same in the two inputs. You still type only `XSurf run file.yaml`.

**The physics is the model's**: the surface energies are those of its training (MACE-MPA-0:
PBE / PBE+U of VASP), used **as they are**, never corrected. Compare with a pw.x run before
trusting it for a surface.

**The bulk must be the model's.** The lattice of `structure` must be the equilibrium of the
SAME model: run XBulk with `engine: mlip` first and paste its structure at V₀ (the results file
gives the pressure of the bulk reference, ~0 when it is).

### Install and model

```bash
./install.sh --mlip              # also mace-torch (torch with CUDA: several GB; torch < 2.16)
                                 # and torch-dftd (the D3 of mlip.dispersion)
# a GPU driver older than the CUDA of PyPI's torch ("driver ... too old", cuda False):
# take torch from the index of its CUDA, e.g. leonardo (driver CUDA 12.2):
TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./install.sh --mlip python3.11
mkdir -p ~/models && cd ~/models # then the model file, ON A LOGIN NODE (compute nodes: no internet)
wget https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

### The input

```yaml
engine: mlip
prefix: Au_mlip                  # a new prefix (a new engine or model: new names)
structure: {...}                 # the bulk of the SAME model (XBulk, engine mlip)
surface: {...}                   # as for pw.x
convergence: {...}               # as for pw.x
mlip:
  model: $HOME/models/mace-mpa-0-medium.model
  dispersion: false              # true: D3(BJ), as vdw_corr with pw.x (MoS2, graphite)
  cluster: |                     # the job script WITHOUT the command: XSurf adds it
    #!/bin/bash
    #SBATCH --time=00:30:00
    #SBATCH --gres=gpu:1
    ...
```

Example: [examples/Au_111_mlip.yaml](examples/Au_111_mlip.yaml).

- **Needed**: `structure`, `surface`, `convergence`, `mlip` (with `model` and `cluster`). Also
  read: `prefix`, `run_dir`, `thresholds.relax` (the criteria of the relaxes, as pw.x's: every
  force component ≤ `forc_conv_thr` × 25.711 eV/Å, energy change of the last step ≤
  `etot_conv_thr`), `qe.control.nstep` (their most steps).
- **Ignored**: the entries of pw.x (`pseudo_dir`, `pseudos`, `dual`, `spin`, magnetization,
  `ecutwfc`, `kpoints`, `outdir`, `max_restarts`, `cluster`, the rest of `qe`): the same file works
  with both engines, changing `engine`. Tags stay in the names of the atoms (no spin).
- **The job script** (`mlip.cluster`): only the `#SBATCH` lines and the setup; XSurf adds
  `<launcher> <python of XSurf> -m XSurf.mlip`. Every group (a layer sweep, the vacuum descent,
  the rattles) is **one job of one task**; its output is `<phase>/slurm-<job>_0.out`.

### What changes in the run

| | pw.x | engine mlip |
|---|---|---|
| names | `oriented`, `N_7_c_26.1335` | the same |
| files of a calculation | `<name>.pwi`, `<name>.pwo` | `<name>.json`, `<name>.mlo` |
| k-points | from the bulk grid | none: `bulk_reference` oriented and primitive give the same ε_bulk |
| a job | one task per calculation | one task per group (the model loaded once) |
| restarts after max_seconds | yes | none (no calculation is long) |
| results file | pseudopotentials, cutoff, k-points, magnetization, pw.x thresholds | the model (sha256, devices, versions), the optimizer criteria |

`XSurf show` works the same (the slab does not depend on the engine) and says "engine mlip: no
k-points".

## 7. Limits

- A relax finds only displacive reconstructions, commensurate with the supercell: those that
  add or remove atoms (Au(110) missing row, the Au(111) herringbone) cannot appear.
- Non-stoichiometric slabs and chemical potentials are out of scope; a slab whose two faces
  differ gives their average σ (a note in the results); polar slabs need your dipole correction.
- ecutwfc and the k-point density are the bulk's: not converged again for the slab.
- Engine mlip: the model as it is (its training limits are the result); no magnetism; backend
  `torchsim` (a group in one GPU batch, D3 included) not with the model `emt`.
