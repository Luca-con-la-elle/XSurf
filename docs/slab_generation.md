# How XSurf builds a slab from the Miller indices

This note explains how XSurf turns (bulk crystal, Miller indices, number of layers, vacuum,
supercell) into a slab, what it guarantees about the result, and how it finds the atomic planes
and their stacking. It is the reference for `slab.py` and for the discussion of step 0
(PLAN.md, section 7).

---

## 1. The problem

A surface (hkl) is the set of lattice planes perpendicular to the reciprocal lattice vector

    G_hkl = h b1 + k b2 + l b3

where b1, b2, b3 are the reciprocal vectors of the cell on which the indices are given. A slab
for it is a cell with

- two vectors **u, v in the plane** that generate the 2D lattice of the plane (the *surface
  cell*), the smallest one (1x1) unless a supercell is asked for;
- a third vector **c perpendicular** to the plane, as long as the slab plus the vacuum;
- N **layers** of atoms, taken from the bulk without changing them, symmetric if possible.

The difficult part is that "the indices", "the smallest cell" and "a layer" depend on conventions,
and the libraries use different ones (sections 3-4).

## 2. Conventions of XSurf

- **Indices on the conventional cell** of the user's lattice, as `lattice.py` of XBulk defines it
  (`bravais` + parameters; e.g. the cubic cell of fcc and bcc, the hexagonal cell of hex). This
  is the convention of every textbook and paper: Au(111), Fe(110), Ru(0001).
- **Hexagonal lattices**: three indices (h k l) or four (h k i l) with i = −(h + k); the four-index
  form is converted by dropping i (and XSurf stops if i ≠ −(h + k)).
- **Structure given by `cell_vectors`**: the indices refer to the given vectors.
- **The 2D cell in canonical form**: Gauss-reduced (section 6), then γ = angle(u, v) between 90° and
  120°; hexagonal nets get |u| = |v| and γ = 120° (as `ibrav = 4` of pw.x). u × v points along
  +G_hkl: the top face of the slab is (hkl).
- **A layer** = the smallest block of consecutive atomic planes with the bulk composition, starting
  from the chosen termination. For an element it is one atomic plane; for a compound, one
  stoichiometric repeat unit (section 9).

## 3. What ASE does (tested on ASE 3.30, 2026-12-14)

`ase.build.surface(lattice, indices, layers, vacuum)` builds the surface cell from the lattice of the
cell it is given, with the indices on that cell's vectors:

| input cell | (hkl) | atoms per repeat | planes per repeat | area (Å², a = 4.08) | correct 1x1 area |
|---|---|---|---|---|---|
| fcc conventional | (111) | 4 | 1 | 28.83 | 7.21 |
| fcc conventional | (100) | 4 | 2 | 16.65 | 8.32 |
| fcc conventional | (110) | 4 | 2 | 23.54 | 11.77 |
| fcc conventional | (211) | 4 | 2 | 40.78 | 20.39 |
| fcc primitive, indices converted to the primitive basis | all of the above | 1 | 1 | correct | – |

- With the conventional cell the surface cell is **not primitive** for a centred lattice: the cubic
  cell of fcc has 4 lattice points, the algorithm only sees the simple-cubic ones, and fcc(111)
  comes out as a 2x2 cell.
- `layers` counts **repeats of the cell**, not atomic planes: fcc(100) with layers = 3 has 6 planes.
- With the primitive cell and the indices converted to its basis, the areas are right and each repeat
  is one plane, but the in-plane vectors are not reduced: fcc(110) gives 2.885 and 4.997 Å at 125.3°,
  instead of 2.885 and 4.08 Å at 90°. The c vector is made perpendicular.
- The builders `fcc111`, `bcc110`, `hcp0001`, ... are correct, but they exist only for a few faces.

## 4. What pymatgen does, and why XSurf does not use it

Tested on pymatgen 2026.10.24 (2026-12-14), `SlabGenerator(conventional cell, hkl, ...,
primitive=True, lll_reduce=True)`:

| (hkl), a = 4.08 Å | area without `max_normal_search` | with `max_normal_search = max|hkl|` | 1x1 area |
|---|---|---|---|
| fcc(111) | 28.83 (2x2) | 7.21 | 7.21 |
| fcc(110) | 23.54 (x2) | 11.77 | 11.77 |
| fcc(211) | 81.55 (x4) | 20.39 | 20.39 |
| bcc(110) | 23.54 (x2) | 11.77 | 11.77 |

- `primitive=True` reduces the surface cell only if the c vector of its oriented cell is made
  perpendicular to the plane (`max_normal_search`): without it the reduction is refused by a
  constraint on the angles of c, and fcc(111) stays 2x2.
- Even then the vectors are not reduced (fcc(100) 135°, fcc(211) 129°, fcc(531) 158°, bcc(110) 145°),
  and `min_slab_size` with `in_unit_planes` counts repeats of the oriented cell, not atomic planes
  (fcc(111): 6 planes, fcc(100): 12 planes for the same value 6).
- `Slab.is_polar()` needs the oxidation states.

So pymatgen would only give u and v, and not reliably: the user chose (2026-12-14) **ASE + spglib**.
The in-plane vectors come from the extended-Euclid algorithm of ASE (section 5), the reduction, the
planes, the stacking and the terminations are XSurf's, the symmetry between the two faces comes from
spglib (a few MB, the library pymatgen itself uses). The venv went from 719 MB to 396 MB.

## 5. What XSurf does (`slab.py`)

Example: Au fcc, a = 4.08 Å, (111).

1. **Plane**: G_hkl from the conventional reciprocal vectors; n = G/|G| = (1,1,1)/√3.
2. **Indices on the primitive cell** (`slab.primitive_miller`): with T = primitive · conventional⁻¹,
   aᵢ^prim · G = 2π (T·hkl)ᵢ, so p ∝ T·hkl, made coprime integers. fcc: (111) → (111),
   (100) → (011), (110) → (112).
3. **A basis of the lattice adapted to the plane** (`slab.lattice_basis`): the extended-Euclid
   algorithm of `ase.build.general_surface` gives integer vectors c1, c2 with c·p = 0 (in the plane)
   and c3 with c3·p = 1 (one lattice plane above), |det(c1, c2, c3)| = 1. Two fixes to ASE: one
   non-zero index apart, and c3 → −c3 when ASE gives c3·p = −1 (h < 0). Tested on all the 2882
   coprime p with indices in −7..7. (`ase.build.surface` itself is not used: it rotates the cell and
   the frame of the user is lost, so the checks could not compare with the bulk.)
4. **Surface cell**: c1, c2 Gauss-reduced (section 6) and put in canonical form: u = a/2 (1,−1,0),
   v = a/2 (0,1,−1), 2.885 Å, γ = 120°, area √3a²/4 = 7.21 Å².
5. **Oriented bulk cell (u, v, w)**: w = c3 minus the nearest in-plane lattice vector, a/2 (1,0,1).
   Its component along n, w·n = a/√3 = 2.356 Å, is the spacing between planes; its component in the
   plane, (1/3, −1/3) ≡ (1/3, 2/3) in fractions of (u, v), is the lateral shift from one plane to the
   next. Same crystal and same volume as the primitive cell, in a cell with two vectors in the plane.
6. **Planes and stacking** (section 8): one plane per w; after 3 periods the planes are back
   above the first one (3 × (1/3, 2/3) is a lattice vector): ABC.
7. **Termination**: the plane where the slab starts (one for Au(111), section 9).
8. **Slab**: N layers stacked with w from the termination; then c is replaced by a vector along n,
   of length (thickness + vacuum), and the slab is centred in z. The original w no longer matters,
   since there is no periodicity along z.
9. **Frame**: the slab is rotated so that u is along x and the normal along z (pw.x input,
   heights = z); the rotation is kept to compare with the bulk in the checks.
10. **Supercell**: u → s1·u, v → s2·v (section 11).
11. **Checks** on the result (section 7), always.

## 6. The Gauss reduction of a 2D lattice basis

### What it does
A 2D lattice has infinitely many bases: (u, v) and (u', v') = (a u + b v, c u + d v), with integers
a, b, c, d and ad − bc = ±1, generate the same points and have the same area. Each one is a
legitimate surface cell, but a long, flat cell (fcc(110): 2.885 and 4.997 Å at 125.3°) hides the
symmetry of the surface. The Monkhorst–Pack grid N1 × N2 then has different spacings along u and v,
and the symmetry of the grid is broken. The Gauss (Lagrange–Gauss) reduction finds the basis with
the **two shortest vectors**: u the shortest lattice vector, v the shortest one not parallel to u.
It is Euclid's algorithm for the gcd, applied to vectors.

### The algorithm
1. Order the two vectors so that |u| ≤ |v|.
2. Subtract from v the multiple of u that makes it shortest:
   m = round(u·v / u·u), v ← v − m u.
3. If now |v| < |u|, swap u and v and go back to 2; otherwise stop.

### Why step 2 takes the best multiple
For a real t, |v − t u|² = |v|² − 2t (u·v) + t² |u|² is a parabola in t. Its derivative,
−2 (u·v) + 2t |u|², vanishes at t* = u·v / |u|², and that is the minimum (the t² coefficient |u|² is
positive). Among the integers, the closest to t* is best, because the parabola is symmetric around
t*. After the step, the component of v along u is at most half of u:
|u·v| ≤ |u|²/2.

### Why it ends
The basis changes are integer with determinant ±1 (v − m u, and the swap), so the lattice is always
the same. At each swap |u| becomes strictly smaller. A lattice has only finitely many vectors shorter
than a given length, so |u| cannot decrease for ever.

### Why the result is the two shortest vectors
At the end, |u| ≤ |v| and |u·v| ≤ |u|²/2. Take any lattice vector w = α u + β v with integers α, β:

    |w|² = α²|u|² + 2αβ (u·v) + β²|v|²
         ≥ α²|u|² − |α||β| |u|² + β²|v|²                   (|u·v| ≤ |u|²/2)

- If β ≠ 0, write β²|v|² = |v|² + (β² − 1)|v|² ≥ |v|² + (β² − 1)|u|² (since |v| ≥ |u|):

      |w|² ≥ |v|² + (α² − |α||β| + β² − 1) |u|².

  For integers with β ≠ 0, α² − |α||β| + β² ≥ 1: if α = 0 it is β² ≥ 1; if α ≠ 0 it is
  (|α| − |β|)² + |α||β| ≥ 1. So |w| ≥ |v|: no vector out of the line of u is shorter than v.
- If β = 0, w = α u with α ≠ 0, and |w| ≥ |u|.

So u is a shortest vector and v is a shortest vector independent of u. From |u·v| ≤ |u|²/2 and
|u| ≤ |v|: |cos γ| = |u·v|/(|u||v|) ≤ |u|/(2|v|) ≤ 1/2, i.e. **60° ≤ γ ≤ 120°**.

### Example: fcc(110), a = 4.08 Å
Start: u = a/2 (1,−1,0) (2.885 Å), v of 4.997 Å at 125.3° from u.
- u·v = 2.885 × 4.997 × cos 125.3° = −8.32 Å²; u·u = 8.32 Å² → t* = −1.0, m = −1.
- v ← v + u: |v|² = 24.97 − 2 × 8.32 + 8.32 = 16.65 Å² → |v| = 4.08 Å; u·v = −8.32 + 8.32 = 0.
- |v| ≥ |u|: stop. Result 2.885 × 4.08 Å at 90°, the rectangular cell of fcc(110) (same area,
  11.77 Å²).

### Canonical form (XSurf's convention, the user's choice of 2026-12-14)
After the reduction γ is between 60° and 120°. If γ < 90° (u·v > 0), v → −v gives 180° − γ, between
90° and 120°. Hexagonal nets get 120° (fcc(111), bcc(111), hcp(0001)), as in `ibrav = 4` and in the
user's Au_111 notebook. Rectangular and square nets get 90°, oblique ones the obtuse angle.
60° or 120° is only a convention (v and v − u generate the same lattice), but XSurf uses the same
one everywhere. Last, if u × v points along −G_hkl, u and v are swapped: the normal flips and γ stays.

## 7. What XSurf checks on every slab (`slab.check_slab`)

The algorithm is only the way to get there. The result is checked independently, against the user's bulk.
A failed check is a bug of XSurf, not an error of the input:

1. **Normal**: u × v / |u × v| = +G_hkl / |G_hkl| (the top face is (hkl)).
2. **In-plane vectors**: u and v are bulk lattice vectors (integer coefficients on the primitive
   vectors, within 1e-6) with G·u = G·v = 0.
3. **1x1 is primitive**: |u × v| = V_prim / d, with d the spacing of the (hkl) lattice planes of
   the *primitive* lattice, d = 2π/|G_min| (G_min the shortest reciprocal vector of the primitive
   lattice along G_hkl). A larger area would be a hidden supercell. With a supercell the area is
   s1·s2 times this.
4. **c ⊥ u, v**, and vacuum = |c| − thickness, as asked.
5. **Atoms are bulk sites**: every atom of the unrelaxed slab, brought back into the primitive cell,
   sits on a basis atom of the same species; the slab has the bulk composition.
6. **Oriented bulk**: u, v, w are lattice vectors and the cell volume is n × V_prim, with n the number
   of primitive cells it contains.

## 8. Planes and stacking (`slab.find_planes`, `slab.find_stacking`)

- **Planes**: in the oriented cell (one bulk period along w), the heights z = r·n of the atoms,
  grouped with a tolerance of 0.01 Å. One period is what a layer and a termination count.
- **Stacking period**: the oriented cell of an element with one atom per primitive cell has ONE
  plane; the stacking appears over several periods. After m periods the planes are back above the
  first one when m times the lateral shift of w is a lattice vector of the plane (fcc(111): m = 3,
  fcc(100): m = 2). The letters are computed on the planes of m periods (at most 24; high-index
  faces like fcc(531) do not repeat within 24 and are labelled A ... Z, A1, B1, ...).
- **Registry** of a plane: its atoms in fractional coordinates of (u, v), modulo 1, with their species.
- **Kind** (inequivalent planes): same composition and same motif up to an in-plane translation =
  same kind (0, 1, ...). Computed from the motif translated so that one atom of the first species
  (alphabetical) is at (0, 0), the smallest such choice.
- **Letter**: the lateral position of that anchor atom; the same position modulo the 2D lattice =
  the same letter, also across kinds (NaCl(111): Na at A, Cl at B, Na at C, Cl at A, ...).
- How many atoms a plane holds depends on the cell (1x1 or NxM): it is only reported.
- `XSurf show file.yaml` prints u, v, the checks, the table of planes (height, spacing,
  composition, letter) and the terminations, without submitting anything; with `--xyz` it also writes
  the slab as extxyz, to look at (ase gui, VESTA).

Expected results (they become tests; a = conventional cubic parameter, c the hexagonal one):

| surface | 1x1 cell | γ | plane spacing | stacking |
|---|---|---|---|---|
| fcc(111) | a/√2 × a/√2 | 120° | a/√3 | ABC; B = (1/3, 2/3), C = (2/3, 1/3) |
| fcc(100) | a/√2 × a/√2 | 90° | a/2 | AB |
| fcc(110) | a/√2 × a | 90° | a/(2√2) | AB |
| bcc(110) | a√3/2 × a√3/2 | obtuse (109.5°) | a/√2 | AB |
| bcc(100) | a × a | 90° | a/2 | AB |
| bcc(111) | a√2 × a√2 | 120° | a/(2√3) | ABC |
| fcc(211) | a√3 × a/√2 | 90° | a/(2√6) | ABCDEF |
| hcp(0001) | a × a | 120° | c/2 | AB |
| hcp(10-10) | a × c | 90° | alternating a/(2√3), a/√3 | ABCD, two terminations |
| NaCl(100) | a/√2 × a/√2 | 90° | a/2 | AB, each plane Na + Cl |
| NaCl(111) | a/√2 × a/√2 | 120° | a/(2√3) | ABCABC: Na, Cl alternating (2 kinds, polar) |

All checked by tests/test_slab.py (lengths, angles, spacings, letters, kinds).

## 9. Terminations and layers

- A **termination** is the plane where the slab starts: XSurf numbers the planes of the oriented
  cell 0, 1, 2, ... and `surface.termination` is one of those numbers. Equivalent terminations
  (the same plane up to a translation and to the symmetry of the bulk) are collapsed; the list is
  printed by `XSurf show` and in the results.
- An element has one termination per inequivalent plane: Au(111), Au(100) and Fe(110) have one.
- **Layer**: the smallest block of consecutive planes, from the termination, with the bulk
  composition. For an element it is one plane, so N layers = N atomic planes. For NaCl(100) it is one
  plane (Na + Cl); for NaCl(111) two planes (Na, Cl). The slab is then always stoichiometric, which
  the surface-energy formula needs (docs/surface_energy.md).

## 10. Symmetric, asymmetric and polar slabs

- XSurf relaxes every atom (user's choice): the formula σ = (E_slab − N ε)/(2A) needs two equivalent
  faces. `slab.face_exchange` looks (spglib) for a symmetry of the slab that sends z → −z (inversion,
  mirror parallel to the surface, 2-fold axis in the plane, or a glide / screw version of them). If it is false (e.g. a stoichiometric slab of a compound
  whose two faces have different terminations), σ is the **average of the two faces**: written as a
  note in the results.
- A slab whose faces are equivalent has no dipole along n. Without the face exchange, the slab may
  be **polar** (Tasker type 3: NaCl(111), a dipole along n), with σ diverging with N: a note
  suggests a dipole correction (`qe.control: tefield, dipfield`; `qe.system: edir, emaxpos, eopreg`;
  never written in the bulk reference, `qe_input.DIPOLE_KEYS`) or a
  non-stoichiometric symmetric slab with chemical potentials (out of scope). XSurf adds no dipole
  correction by default.

## 11. Supercell and rattle

- `surface.supercell: [s1, s2]`: u → s1 u, v → s2 v. The in-plane k-grid of the 1x1 is rounded up to
  a multiple of (s1, s2), so that the NxM grid (N1/s1, N2/s2) samples **exactly** the same k-points
  folded back. A Γ-centred N×N grid on the 1x1 cell folds into a Γ-centred N/s × N/s grid on the s×s
  cell. An unreconstructed surface then gives the same σ in both cells, up to numerical noise.
- A relax that starts from the perfect 1x1 positions in the NxM cell keeps the 1x1 symmetry (forces
  are symmetric, and pw.x symmetrizes them), so it cannot find a reconstruction. XSurf displaces
  the atoms of the **outer layers** of the relaxed 1x1 slab repeated NxM (user, 2026-12-14):
  - `surface.rattle_layers` layers per face, default 2, at most N // 2, so that a 3-layer slab gets
    1 per face and the central layer stays; with N = 1 the only layer is rattled (symmetrized as below);
  - each atom of the top layers gets a random vector of length ≤ `surface.rattle` (0.05 Å by
    default), from a fixed seed: the replay must give the same input every time;
  - **one face, symmetric rattle** (2026-12-16): S: r → R r + τ is a face-exchange operation with
    **S² = identity** (`slab.face_involution`: inversion, then the mirror parallel to the surface,
    then a 2-fold axis in the plane). Each top atom i has its image S i on the bottom face:
    d(i) random, d(S i) = R d(i), so S(r_i + d_i) = r_(Si) + R d_i = r_(Si) + d_(Si) and the
    displaced slab keeps S. pw.x keeps S in the relax: the two faces end in the same
    reconstruction, and σ = (E − Nε)/(2A) is the σ of ONE face, never the average of two.
    An atom that is its own image (N = 1) gets (d + R d)/2 (zero under inversion: a one-layer slab
    is not rattled by it).
  - **Why S² = 1** (prove_XSurf/Si_001): the first face exchange spglib gives may have S² ≠ 1,
    e.g. the 90° rotoinversion of Si(001) slabs with N odd (S² = C2 about z), or a glide in a
    supercell (S² = a translation of the 1x1 that the supercell does not have). S² is then an
    operation that maps each face onto ITSELF, and a rattle symmetrized with S imposes it on each
    face. Si(001) 2x2: N even (inversion) → buckled dimers, σ ≈ 81.4 meV/Å²; N ≡ 1 mod 4 (orbits of
    2, R² = C2) → in-plane displacements projected away, no dimers, 131 = the 1x1; N ≡ 3 mod 4
    (orbits of 4) → atoms of the same face tied, flat dimers, 85. With an involution every N has
    the same freedom (the odd ones use a diagonal 2-fold axis in the plane).
  - **Several rattles** (user, 2026-12-21): `surface.rattles` (5) seeds, all relaxed. A relax goes
    to the nearest minimum: other starts, other minima.
  - **Slabs without an involution** (`slab.rattle_modes`): nothing can tie the two faces, so one face
    at a time is rattled, the other relaxes from the 1x1. With n = N·M cells, A the 1x1 area and
    ΔE = E(NxM) − n E(1x1) (same atoms: ε cancels):

    | faces | rattled | Δσ |
    |---|---|---|
    | images through S, S² = 1 | both, d(S i) = R d(i) | ΔE / (2 n A) |
    | different (Si(111), hcp(10-10) with N odd; GaAs(001)) | top, then bottom, same seeds | ΔE / (n A), of that face |
    | equivalent only through S² ≠ 1 (GaAs(110), N even: a glide) | top (the bottom is the same) | ΔE / (n A) |

    Why not both different faces at once: ΔE = n A (Δσ_top + Δσ_bottom), so ΔE / (2 n A) is their
    average: if one reconstructs by 1.5 meV/Å² and the other does not, it shows 0.75, below a
    tolerance of 1. For one face at a time the vectors go from the outermost plane inwards, z out of
    the slab: a seed is the same displacement on the two faces. The face left alone may
    reconstruct by itself (no symmetry holds it): its lateral displacement is checked.
  Why only the outer layers is enough: pw.x finds the symmetry of the whole cell, so breaking it in
  one layer removes it everywhere; the forces on the inner atoms are then free, and they follow a
  reconstruction that involves the subsurface. The inner layers, already relaxed and bulk-like,
  are not moved away from equilibrium, which saves BFGS steps.
- **Limits**: a relax finds only displacive reconstructions, commensurate with the NxM cell. Those
  that add or remove atoms are out of reach, e.g. Au(110) missing-row (1x2) and the Au(111)
  herringbone (22x√3, 23 atoms on 22 sites). So is any reconstruction behind an energy barrier
  that BFGS does not cross.

## 12. Magnetic species: tags (user, 2026-12-21)

As in XBulk, an atom may be written with a tag (`Cr1`, `Cr2`): one pw.x species each, the two
sublattices of an antiferromagnet. `structure` is then the MAGNETIC cell.

- **The magnetic lattice** has the translations that bring every spin onto an equal spin: the same as
  those of the "up" sublattice alone; its cell contains both orientations. bcc Cr: the cube with 2
  atoms (the crystal has 1 per primitive cell). NiO, order along [111]: vectors a(1, ½, ½), a(½, 1, ½),
  a(½, ½, 1), twice the atoms, other axes.
- **Miller indices** on other axes: `surface.miller_cell` (`slab.miller_reference`). With T the
  primitive vectors written on the crystallographic cell, p ∝ T·(h, k, l) (section 5): cubic (001)
  of NiO → (½, ½, 1) → (1, 1, 2); (111) → (2, 2, 2) → (1, 1, 1).
- **Planes, 1x1 cell, stacking, terminations** treat the tags as different species: the magnetic
  crystal. Cr(001): planes Cr1, Cr2 in turn (each uncompensated); Cr(110): both spins in each plane
  (compensated). The 1x1 cell is the primitive one of the magnetic surface.
- **Terminations joined by spin reversal** (`slab.surface_groups`): reversing EVERY spin leaves the
  energy as it is, so ends on Cr1 and on Cr2 are the same surface. Not for a ferrimagnet.
- **A layer is chemical** (user's choice): the tags count as their element (`slab.layer_planes`). One
  plane of Cr(001) is a layer: N odd has the same spin on both faces (a net moment, 1/N of the
  absolute one), N even opposite ones. σ = (E − N ε)/(2A) needs only the chemical composition: Cr1
  and Cr2 have the same energy in the bulk.
- **Equivalent faces** (`slab.magnetic_operations`): the magnetic space group (spglib), operations
  with time reversal included. Collinear: the moments are numbers that rotations leave alone (no
  spin-orbit); noncollinear: axial vectors. For N even S must turn the spins too: S² = 1 still holds, and
  the rattle of section 11 uses its space part. In collinear pw.x knows only operations that
  keep each species, so it does not impose this S: the relax starts symmetric and the forces are.
- **Directions** (noncollinear): `magnetization_angles` are in the frame of the slab, z = normal, x = u.

## 13. References

- W. Sun, G. Ceder, *Efficient creation and convergence of surface slabs*, Surf. Sci. 617, 53 (2013)
  (the algorithm of pymatgen's SlabGenerator, section 4).
- R. Tran et al., *Surface energies of elemental crystals*, Sci. Data 3, 160080 (2016).
- P. W. Tasker, *The stability of ionic crystal surfaces*, J. Phys. C 12, 4977 (1979).
- ASE: `ase.build.surface` (ase/build/general_surface.py), `ase.build.fcc111` and the other builders.
- spglib: `spglib.get_symmetry` (A. Togo et al., Sci. Technol. Adv. Mater. Meth. 4, 2384822 (2024)).
- pymatgen: `pymatgen.core.surface` (SlabGenerator, Slab): tested, not used (section 4).
