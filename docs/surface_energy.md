# Surface energy from slab calculations

This note derives the formulas XSurf uses (`surface.py`) to get the surface energy σ from
the relaxed slabs, and defines the quantities of the relaxation analysis. Units: σ in meV/Å² and J/m².

---

## 1. The slab energy

A symmetric slab with N layers (docs/slab_generation.md, section 9) holds N_at atoms and has two
equal faces of area A each (A = |u × v|). Its total energy is the bulk energy of its atoms plus the
cost of the two surfaces:

    E_slab(N) = N_at ε_bulk + 2 A σ + δ(N)                                   (1)

- ε_bulk: bulk energy per atom (per formula unit for a compound, with N_at counted in formula units);
- σ: the energy per unit area to create one surface;
- δ(N): the interaction between the two faces through the slab (quantum size effects, overlap of
  the surface relaxations). It goes to zero as N grows, so the convergence in N is the convergence
  of δ.

Solving (1) for σ, with δ neglected, gives the **direct formula**:

    σ(N) = [E_slab(N) − N_at ε_bulk] / (2A).                                 (2)

σ(N) differs from σ by δ(N)/(2A), and the convergence in N is that difference.

## 2. Why ε_bulk must come from an oriented bulk cell

Formula (2) subtracts two large numbers (Au: E_slab ~ −4000 eV × N) to get a small one
(2Aσ ~ 1 eV). Every error of ε_bulk is multiplied by N_at. Suppose ε_bulk is off by Δε from the
value ε' that the slab calculation itself "contains" (another k-point sampling, another cell shape,
another FFT grid). Then

    σ(N) = σ + δ(N)/(2A) + N_at (ε' − ε_bulk)/(2A) = σ + δ/(2A) + N_at Δε/(2A),

so σ(N) **grows linearly with N** and never converges (Boettger, 1994). Numbers for Au(111), 1 atom
per layer, A = 7.21 Å²: Δε = 1 meV/atom gives 1/(2 × 7.21) = 0.069 meV/Å² per layer, i.e.
1 meV/Å² (the tolerance) after 14-15 layers.

XSurf removes the cause: ε_bulk comes from an scf of the **oriented bulk cell** (u, v, w)
(docs/slab_generation.md, section 5). It has the same in-plane vectors as the slab, the same in-plane
k-grid, the same ecutwfc and dual, and along w the k-point density of the bulk. The k-point error
in the plane is then the same in the two calculations and cancels in (2).
The cell (u, v, w) is a primitive cell of the bulk lattice, so it keeps all its symmetries, and
for a cubic crystal they mix w with u and v: the grid (n1, n2, n3) with n3 ≠ n1 breaks them
(fcc(100): (14, 14, 19)). XSurf does not change the in-plane numbers, which would spoil the
cancellation; it computes the oriented bulk with `nosym = .true.` instead (`slab.kpoint_grids`):
pw.x then uses the whole grid without symmetrizing it, which is right for any grid. It costs more
k-points, on a cell of one primitive cell. This is what the user's
SLAB_Au_111 notebook did, with E_bulk_hex / 3 from the hexagonal cell.

**The cheap alternative, `surface.bulk_reference: primitive`** (user, 2026-12-16): on high-index
faces the oriented bulk is expensive (a long w, a large n3, and `nosym`: Au(211) 9 × 22 × 74
k-points without symmetry). With `primitive`, ε_bulk comes from the scf of the primitive cell of
`structure` with the user's bulk grid (XBulk's own calculation, a few minutes). The k-point
errors no longer cancel: Δε above is the difference between the energy per atom with the bulk
grid and with the slab's in-plane grid, and σ(N) drifts by N_at Δε/(2A). With a grid converged
by XBulk within 1 meV/atom, Δε ≲ 1 meV/atom: 0.069 meV/Å² per layer on Au(111), ~0.02 on
Au(211) (A ≈ 21 Å², one atom per layer), far below the default tolerance of 1 meV/Å² over the
few points of the convergence rule. The drift is measured, not assumed: the slope of the fit is
the ε that the slabs contain, so the results file gives both values, `E_bulk` (ε_bulk) and
`E_bulk_fit` (ε_fit), for both references (`output.sigma_lines`). Their difference means a drift of
layer_atoms (ε_fit − ε_bulk)/(2A) per layer; the comparison is the user's (2026-12-30).

## 3. Boettger's formula (no extra calculation)

From (1), two slabs that differ by one layer (ΔN_at atoms) give

    ε(N) = [E_slab(N) − E_slab(N−1)] / ΔN_at                                 (3)

an estimate of ε_bulk from the slabs themselves. Put into (2):

    σ_B(N) = [E_slab(N) − N_at ε(N)] / (2A).                                 (4)

It has no linear drift, because ε is the one "contained" in the slabs. But it is noisy: an error η
in E_slab enters (4) multiplied by about N, since ε is a difference of two energies. XSurf reports
it as a comparison; it costs nothing.

## 4. The fit (Fiorentini–Methfessel)

For N large enough δ(N) ≈ 0, and (1) is a straight line in N_at with slope ε and intercept 2Aσ.
A least-squares fit on the points from N* (the converged one) to N_max gives both
(Fiorentini & Methfessel, 1996). With x_i = N_at,i, y_i = E_slab,i, n points:

    ε_fit  = Σ (x_i − x̄)(y_i − ȳ) / Σ (x_i − x̄)²
    2A σ_fit = ȳ − ε_fit x̄,     σ_fit = (ȳ − ε_fit x̄) / (2A)

(x̄, ȳ are the means). Like (3), it does not depend on ε_bulk; unlike (3), it averages over all the
converged points. The covariance gives the errors of ε_fit and σ_fit.

XSurf compares σ_fit with σ(N*), the direct value, with the tolerance: the difference is the
residual drift plus the noise. It only prints ε_fit (`E_bulk_fit`) and ε_bulk of the bulk reference
(`E_bulk`; oriented or primitive, section 2): a large difference would come from settings that do
not match between slab and bulk (k-points along z, ecut, smearing), and predicts the drift of (2).

## 5. Relaxed surface energy and relaxation energy

Every point of the sweeps is a relax with all the atoms free (a symmetric slab: both faces relax
the same way). σ(N) = (2) with the final energy of the relax: the only σ XSurf converges and reports.

The **relaxation energy** per face and per area, (E_first − E_final) / (2A) ≥ 0, comes for free
from the first scf of the relax, but only when the relax starts from the ideal slab (bulk
positions): the layer sweep. The relaxes of the vacuum sweep and of the supercell start from
relaxed (or rattled) slabs, so their first energy means nothing (workflow.Point.relaxation = None).
It is reported only as a column of the layer table (user, 2026-12-15): how much the relaxation
weighs on σ (small for Au(111), larger for open faces). An unrelaxed σ is not reported.

## 6. Convergence in N and in vacuum

- **The rules of 2026-12-18** (user; `convergence.py`, `workflow.Replay.layer_sweep` and
  `vacuum_descent`). **One cell for the layer sweep**: c = thickness(N_max) + `starting_vacuum`,
  every N in it. The plane waves of the density form a grid in real space (the FFT grid) whose
  number of points along z is fixed by c and ecutrho; with c = thickness + vacuum each N had its
  own grid, and the error of the discretization (small, but not the same for every N) entered
  the differences σ(N) − σ(N'). In one cell it is the same for every slab, so it cancels.
  **Layers**: two references, σ(N_max) and σ_fit, the fit of section 4 through the thickest
  `fit_window(n)` = max(ceil(2n/3), 4) slabs (at most n). N* = the first N with at least 3
  thicker slabs such that, for every j ≥ N,

      |σ(j) − σ(N_max)| < tol   and   |σ(j) − σ_fit| < tol.

  The window starts from the thickest slab, not from the candidate N: one fit for the whole
  sweep, the thin slabs (quantum size effects, not asymptotic) left out of it (the bullet below
  shows how they bias the intercept). σ_fit also checks the bulk reference: a drift of σ(N)
  (slope ≠ ε_bulk) moves the thin slabs away from it. No N*: the sweep again from N_min to
  N_max + 3 steps, in the taller cell of the new N_max (every slab again, each relax from the
  relaxed slab with the same N), at most `max_extra` times.
  **Vacuum**: at N*, V0 = its vacuum in the sweep's cell; the cell is shrunk by `vacuum_step`
  down to `minimum_vacuum` (user, 2026-12-21); a vacuum passes if |σ(V) − σ(N*, V0)| < tol and
  |σ(V) − σ_fit| < tol; the first that fails ends the descent and V* is the one before it (none
  fails: the smallest computed, a note in the results). The descent changes c, so the FFT grid
  changes again there: that error is part of what the comparison with σ(N*, V0) measures.
  On the old Au(111) data (below; not in one cell, so a test of the rule only), sweeps 3..7,
  3..10, 3..13, 3..16: 3 meV/Å² → N* = 4 in the first sweep (σ(3) = 46.7 is 3.05 from the fit
  through 4..7, 43.7), 2 → 3 in the second, 1 → none up to 13 layers, 7 with the slabs up to 16.
- **(2026-12-17 to 2026-12-18) one rule for layers and vacuum** (`convergence.converged_index`,
  removed): every point from N on within tol of σ(last), ≥ 3 after it; the fit only reported.
- Tolerance on σ itself, `sigma_meV_A2` in meV/Å² (user, 2026-12-15). It replaced the tolerance
  per surface atom of 2026-12-14 (σ·A/n_layer in meV/atom): that one means tol_σ = tol × n_layer/A,
  i.e. a stricter tolerance on σ for open faces (for Au, 1 meV/atom is 0.139 meV/Å² on (111),
  0.047 on (211)), and "surface atom" is ambiguous for stepped faces and compounds. In meV/Å² the
  precision is the same for every face (what the comparison of faces, Wulff shapes, needs), and
  it does not change with a supercell either. Default **1 meV/Å²** (user, 2026-12-21; 3
  from 2026-12-15, for few layers). It is a bet on the constant cell, to be tested: every run so
  far had a different cell for each N. What those runs (2026-12-16) say about the size of the two
  effects, max − min of σ in meV/Å²: at FIXED N, changing the vacuum (10-22 Å) and with it the FFT grid,
  Au(111) 0.003 (N = 3) and 0.0006 (N = 9), Ni(111) 0.07 and 0.0005, Au(211) 0.001, graphite 0.03
  (N = 1) and 0.08 (N = 8); over N = 3-9 at constant vacuum, Au(111) 2.0, Ni(111) 0.7. If the
  oscillation of Au(111) stays ~2 in one cell too (`prove_XSurf/Au_111_us_v3`), it is not the grid but
  the slab (quantum size effects), and only thicker slabs or a larger tolerance help.
- **(Until 2026-12-17) Layers: against σ(last) and the fit** (user, 2026-12-16; `convergence.converged_against`,
  replacing the growing fits of 2026-12-15). N is converged when at least 3 slabs come after it
  and every slab j from N to the last is within the tolerance of BOTH references:

      |σ(j) − σ(last)| < tol   and   |σ(j) − σ_fit(N..last)| < tol      for every j ≥ N,

  σ_fit(N..last) the fit of section 4 through the slabs N..last (`surface.tail_fits`), always at
  least 4 slabs (`surface.MIN_FIT_POINTS`: N and the 3 after it; never a fit through 2-3). The
  largest of these distances is the column `dev` of the layer table (`convergence.deviation`).
  Why: σ(N) is compared with the best estimates (accuracy), not only with its neighbours
  (stability, the spread of the vacuum rule); σ_fit is the intercept, so it does not depend on
  ε_bulk and also checks the bulk reference (with `bulk_reference: primitive` a drift of σ(N)
  moves σ(N) away from σ_fit). Why the fit through N..last and not through every slab computed:
  the thin slabs, not converged, would bias the fit for ever. On a model
  σ(N) = σ∞ + c e^(−(N−3)/λ), tol 3 meV/Å², sweep 3-9 + added slabs: c = 10, λ = 1.5 → 31 slabs
  with the fit through every slab, N* = 6 (last 10) with N..last; c = 15, λ = 2 and c = 20,
  λ = 3 → never (up to 40) against N* = 9 and 12. The slabs N..last are those that the rule
  declares asymptotic. A fit through only the last 4-5 slabs extrapolates their oscillation
  (47.9 meV/Å² from N = 15-18, 41.2 from 17-18 in the data below): such a candidate is simply
  rejected, the rule stays on the safe side. The band is ±tol around each reference, so two
  slabs may differ by up to 2·tol (the spread rule asks < tol): looser, on purpose (few layers).
  The vacuum: the spread of the direct σ only (the fit is in N).
- **The old Au(111) data** (`Au_Interface/slab_layers_vacuum_conv/layers_convergence.dat`, 3-18
  layers, ε from the hex cell, A = 7.508 Å²): σ·A oscillates with N (quantum size effects, even/odd)
  between 334 and 351 meV/atom at N = 3-8 and still between 339 and 346 at N = 11-18. With XBulk's
  rule: 1 meV/atom never converges; 5 meV/atom → N* = 14; 7.5 meV/atom (= 1 meV/Å²) → N* = 9.
  In meV/Å² with the layer rule of XSurf (`last` = the thickest slab computed; the sweep 3-9
  stops at the first converged slab): 3 → N* = 3; 2 → 3; 1.5 → 5 (last 9); 1 → 9 (last 12);
  0.5 → 12 (last 16). The growing fits of 2026-12-15 gave 3, 4, 8, 9 and never; the spread rule
  alone 3, 4, 8, 9, never.
  The fit is steadier: σ_fit = 45.13 / 45.72 / 46.02 meV/Å² from N ≥ 6 / 9 / 12, slope − ε_bulk =
  +0.54 / −0.06 / −0.32 meV/atom. Boettger's ε(N) − ε_bulk oscillates by ±30 meV/atom at small N
  and ±3-6 at N = 13-18 (the noise of section 3).
- Layers from N = 1 if the user asks (AAA or ABAB stackings); the vacuum of the old design
  (V_ref = middle of a vacuum sweep, then a recheck (N_max, V*) against (N*, V*)) was replaced on
  2026-12-18 by the one cell and the descent above.

## 7. Units

    1 eV/Å² = 1.602176634e-19 J / 1e-20 m² = 16.02176634 J/m²
    1 meV/Å² = 0.01602176634 J/m²
    1 Ry = 13.605693123 eV (ASE's value)

## 8. The relaxation analysis

On the final relaxed slab (and on each point of the layer sweep, for Δd12 and Δd23 against N).
Planes as in docs/slab_generation.md, section 8, numbered from the top face (1) towards the centre.

- **Height** of plane i: z_i = mean of the heights of its atoms (along n).
- **Ideal positions**: the bulk positions of the same atoms, the unrelaxed slab. The two slabs are
  aligned so that their centres coincide: the mid-point of the slab is fixed by its symmetry and does
  not move in a relax.
- **Displacement** of plane i: Δz_i = z_i,relaxed − z_i,ideal (Å; positive = outwards for the top face,
  with the sign reversed for the bottom one, so that the two faces can be compared).
- **Interlayer spacing**: d_ij = z_i − z_j (j = i + 1) and its relative change
  Δd_ij = (d_ij − d_0)/d_0 × 100 %, with d_0 the bulk spacing between the same two planes. This is the
  number LEED experiments and papers give (e.g. Δd12 for Au(111)).
- **Rumpling** of a plane with more species: z̄(species 1) − z̄(species 2) in that plane.
- **Lateral displacement**: the largest |Δr_∥| of the atoms of each plane, after removing a rigid
  in-plane translation of the whole slab. In the NxM supercell it shows a reconstruction.
- **Top/bottom asymmetry** (as in the SLAB_Au_111 notebook): mean over k of
  |d_k,top − d_k,bottom| / d_k,top, with d_k the k-th spacing from each face; it should be ~0 for a
  symmetric slab relaxed well, and a large value means the relax is not converged.

## 9. References

- J. C. Boettger, *Nonconvergence of surface energies obtained from thin-film calculations*,
  Phys. Rev. B 49, 16798 (1994).
- V. Fiorentini, M. Methfessel, *Extracting convergent surface energies from slab calculations*,
  J. Phys.: Condens. Matter 8, 6525 (1996).
- R. Tran et al., *Surface energies of elemental crystals*, Sci. Data 3, 160080 (2016).
