"""Read the text output of pw.x (.pwo): results, and whether the run went well.

Copied from XSurf (parser.py, 2026-12-15) for XSurf's two kinds of calculation
(scf of the oriented bulk, relax of a slab): without the vc-relax cell and
guess_calculation, with the FIRST energy (for the relaxation energy), and the
pressure required only for the scf (a slab with vacuum has no pressure: XSurf
writes tstress only for the oriented bulk, qe_input._settings).

What is read (all units converted to eV, Angstrom, kbar):
- every total energy (lines starting with "!"): the first one of a relax is the
  slab at its starting positions (from the ideal slab: the relaxation energy,
  docs/surface_energy.md, section 5), the last one the relaxed slab;
- the final pressure (last "P="), volume, number of atoms, k-points, symmetries;
- for a relax: whether BFGS converged, and the final positions (the block
  between "Begin final coordinates" and "End final coordinates"; pw.x may print
  it twice, before and after a final scf: the positions are the same);
- the health of the run: JOB DONE, scf convergence, time limit, pw.x errors.

Why not only "JOB DONE": pw.x also prints it after "convergence NOT achieved"
(tests/data/CH4_relax_scf_failed.pwo). PwOutput.problems collects every reason
to reject a run.

Plain regular expressions on the text, no ASE reader: we control exactly which
line each value comes from, and the failure flags are not reported by ASE.

Who uses this module: workflow.Replay.group, through read_output, for every
calculation: it knows what it submitted. Tests: tests/test_parser.py (with a
real relax of a 9-layer Au(111) slab, tests/data/Au111_slab_9_relax.pwo).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase.units import Bohr, Ry          # 1 bohr in Angstrom, 1 Ry in eV (ASE's values)

from .qe_input import CALCULATIONS

# ------------------------------------------------------------------- patterns
# A number as pw.x writes it: sign, digits, optional decimals and exponent.
# (?:...) is a group that is not captured; Fortran may write the exponent with D.
NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?"

# re.M (MULTILINE): ^ matches at the start of every line, not only of the text.
# "!+" also accepts "!!", which pw.x prints for the last energy of some runs.
ENERGY = re.compile(rf"^!+\s*total energy\s*=\s*({NUMBER})\s*Ry", re.M)
# "total   stress  (Ry/bohr**3)   (kbar)     P=       19.49"
PRESSURE = re.compile(rf"P=\s*({NUMBER})")
# "unit-cell volume = 115.3364 (a.u.)^3" (XBulk also read the volumes of a vc-relax)
# "new unit-cell volume = 115.33640 a.u.^3 ( 17.09107 Ang^3 )" at each step
VOLUME = re.compile(rf"unit-cell volume\s*=\s*({NUMBER})\s*\(?a\.u\.\)?\^3")
ATOMS = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
KPOINTS = re.compile(r"number of k points\s*=\s*(\d+)")
CUTOFF = re.compile(rf"kinetic-energy cutoff\s*=\s*({NUMBER})\s*Ry")
SYMMETRIES = re.compile(r"(\d+)\s+Sym\. Ops\.")
# "absolute magnetization = 0.54 Bohr mag/cell" (as XBulk): the integral of |m(r)|,
# at every scf iteration (nspin = 2 and noncollinear with magnetization); 0 only
# if there is no moment anywhere (the total is 0 also for an antiferromagnet)
ABS_MAGNETIZATION = re.compile(rf"absolute magnetization\s*=\s*({NUMBER})\s*Bohr mag/cell")
# celldm(1) is alat in bohr with 6 decimals ("lattice parameter (alat)" has only 4)
ALAT = re.compile(rf"celldm\(1\)\s*=\s*({NUMBER})")
# "a(1) = (  -0.500000   0.000000   0.500000 )", in units of alat
AXIS = re.compile(rf"a\([123]\)\s*=\s*\(\s*({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*\)")
# re.S (DOTALL): "." also matches newlines, so the block can span many lines.
# .*? is "as little as possible": it stops at the first "End final coordinates".
FINAL_BLOCK = re.compile(r"Begin final coordinates(.*?)End final coordinates", re.S)
POSITIONS_HEADER = re.compile(r"ATOMIC_POSITIONS\s*\(\s*(\w+)\s*\)", re.I)
# One atom: label, three numbers, then possibly the "0 0 0" of fixed atoms
ATOM_LINE = re.compile(rf"^\s*([A-Za-z]\w*)\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})")
# Error block of pw.x: "Error in routine read_cards (31):" + one line of message
ERROR = re.compile(r"Error in routine\s+(\S+)\s*\(\s*-?\d+\s*\):\s*\n\s*(.+)")

SCF_FAILED = "convergence NOT achieved"
BFGS_CONVERGED = "bfgs converged"
TIME_LIMIT = "Maximum CPU time exceeded"           # printed when max_seconds is reached
JOB_DONE = "JOB DONE."


# ------------------------------------------------------------- data container

@dataclass(frozen=True)
class PwOutput:
    """Everything read from one pw.x output. Made by parse_text.

    A value that is not in the output is None (e.g. pressure without tstress,
    energy of a run that crashed). Units: eV, Angstrom, kbar, Ry for the cutoff.
    """
    calculation: str               # "scf" or "relax": what was asked
    finished: bool                 # "JOB DONE." found
    scf_converged: bool            # no "convergence NOT achieved" anywhere
    relax_converged: bool | None   # "bfgs converged" found; None for scf
    time_limit: bool               # stopped by max_seconds
    error: str | None              # pw.x error message, e.g. "read_cards: end of file ..."
    energies: tuple                # every "!" energy, in order (eV)
    pressure: float | None         # last pressure (kbar)
    volume: float | None           # last volume (Angstrom^3)
    n_atoms: int | None
    n_kpoints: int | None          # irreducible k-points used by pw.x
    n_symmetries: int | None       # symmetry operations found by pw.x
    ecutwfc: float | None          # Ry
    cell: np.ndarray | None        # the cell, rows (Angstrom); fixed in XSurf's calculations
    positions: tuple | None        # final ((label, (x, y, z)), ...) in crystal coordinates;
                                   # only for relax
    abs_magnetization: float | None = None  # last absolute magnetization, Bohr magnetons
                                   # per cell; None if pw.x computed no magnetization
                                   # (nspin = 1, or noncollinear with every
                                   # starting_magnetization 0). For workflow.Point,
                                   # workflow.Result and output.magnetization_lines

    @property
    def energy(self):
        """Final total energy (eV): the last "!" line, the relaxed slab (or the
        oriented bulk). Used by workflow.py (surface energies)."""
        return self.energies[-1] if self.energies else None

    @property
    def first_energy(self):
        """Energy of the first scf (eV): in a relax, the slab at its starting
        positions. Used by workflow.py (the relaxation energy, workflow.Point.relaxation)."""
        return self.energies[0] if self.energies else None

    @property
    def problems(self):
        """List of reasons not to trust this run; [] if it went well.

        Used by ok, and by the workflow to write in the log why a
        calculation failed. The order goes from the most specific reason.
        """
        found = []
        if self.error:
            found.append(f"pw.x error: {self.error}")
        if self.time_limit:
            found.append("stopped by max_seconds before the end")
        if not self.finished:
            found.append("no JOB DONE: the run crashed, was killed, or is still running")
        if not self.scf_converged:
            found.append("an scf did not converge")
        if self.calculation != "scf" and not self.relax_converged:
            found.append("the geometry optimization (bfgs) did not converge")
        if self.energy is None:
            found.append("no final total energy")
        # XSurf writes tstress = .true. only for the oriented bulk (scf), whose
        # pressure goes into a note of the results; a slab has no pressure
        if self.calculation == "scf" and self.pressure is None:
            found.append("no pressure (is tstress on?)")
        return found

    @property
    def ok(self):
        """True if the run can be used. Used by workflow.Replay.group."""
        return not self.problems


# ------------------------------------------------------------------ helpers

def _floats(match):
    """All the groups of a regex match as floats. Fortran's D exponent becomes E."""
    return [float(g.replace("D", "E").replace("d", "e")) for g in match.groups()]


def _last(pattern, text, kind=float):
    """Value of the last match of pattern (first group), or None. Used by parse_text."""
    matches = pattern.findall(text)
    return kind(matches[-1]) if matches else None


def _initial_cell(text):
    """The cell (Angstrom) from "crystal axes", which pw.x prints in units of
    alat. XSurf never moves the cell, so it is also the final one. Used by parse_text."""
    alat = _last(ALAT, text)
    axes = [_floats(m) for m in AXIS.finditer(text)][:3]      # a(1), a(2), a(3)
    if alat is None or len(axes) < 3:
        return None
    return np.array(axes) * alat * Bohr


def _final_positions(block, cell, alat):
    """Atoms of the final block, converted to crystal coordinates of cell.

    pw.x writes them in the units of the input: XSurf's inputs use crystal, the
    other units are converted for outputs written by hand. Cartesian r (row) = x @ cell, so x = r @ cell^-1.
    alat (bohr) is used only for positions in alat units. Used by parse_text.
    """
    header = POSITIONS_HEADER.search(block)
    if header is None:
        return None
    labels, coords = [], []
    for line in block[header.end():].strip().splitlines():
        match = ATOM_LINE.match(line)
        if match is None:                          # end of the card
            break
        labels.append(match[1])
        coords.append([float(match[i]) for i in (2, 3, 4)])
    coords = np.array(coords)
    unit = header[1].lower()
    if unit != "crystal":
        scale = {"angstrom": 1.0, "bohr": Bohr, "alat": (alat or 0) * Bohr}[unit]
        coords = coords * scale @ np.linalg.inv(cell)
    return tuple((label, tuple(x)) for label, x in zip(labels, coords.tolist()))


# ------------------------------------------------------------- main functions

def parse_text(text, calculation="scf"):
    """Read the text of a pw.x output and return a PwOutput.

    calculation is what XSurf asked for (one of qe_input.CALCULATIONS): the
    output alone cannot say it, e.g. a relax that crashed before its first bfgs
    step looks like an scf. Used by read_output and by tests/test_parser.py.
    """
    if calculation not in CALCULATIONS:
        raise ValueError(f"calculation must be one of {CALCULATIONS}, got {calculation!r}")

    # Final geometry: only a relax prints the final block; the cell is fixed
    cell = _initial_cell(text)
    positions = None
    block = FINAL_BLOCK.search(text)
    if block is not None and cell is not None:
        positions = _final_positions(block[1], cell, _last(ALAT, text))

    error = ERROR.search(text)
    volume = _last(VOLUME, text)
    return PwOutput(
        calculation=calculation,
        finished=JOB_DONE in text,
        scf_converged=SCF_FAILED not in text,
        relax_converged=None if calculation == "scf" else BFGS_CONVERGED in text,
        time_limit=TIME_LIMIT in text,
        error=f"{error[1]}: {error[2].strip()}" if error else None,
        energies=tuple(float(e) * Ry for e in ENERGY.findall(text)),
        pressure=_last(PRESSURE, text),
        volume=None if volume is None else volume * Bohr ** 3,
        n_atoms=_last(ATOMS, text, int),
        n_kpoints=_last(KPOINTS, text, int),
        # "No symmetry found" means only the identity
        n_symmetries=_last(SYMMETRIES, text, int) or (1 if "No symmetry found" in text else None),
        ecutwfc=_last(CUTOFF, text),
        cell=cell,
        positions=positions,
        abs_magnetization=_last(ABS_MAGNETIZATION, text),
    )


def read_output(path, calculation="scf"):
    """Read a .pwo file. The entry point of this module: workflow.Replay.group
    calls it for every calculation.

    errors="replace": a broken byte (e.g. a job killed while writing) does not
    stop the reading.
    """
    return parse_text(Path(path).read_text(errors="replace"), calculation)
