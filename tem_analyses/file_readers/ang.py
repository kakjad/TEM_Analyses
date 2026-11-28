"""
Reader for NanoMegas ASTAR orientation maps (precession electron diffraction, PED,
in the TEM) exported as .ang files ("File created from ACOM RES results").

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.ang import read_ang

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    scan = read_ang(DATA_DIR / "Z30 UNP-06-02-2023.ang")    # one row per map point
    print(scan.head())                                       # the first 5 points
    print(scan.attrs["phases"])                              # the material(s) in the header
    print(scan.attrs["n_rows"], scan.attrs["n_cols"], scan.attrs["x_step_nm"])
    print(scan["indexed"].mean())                            # fraction of reliably indexed points
    good = scan[scan["indexed"]]                             # only the reliably indexed points

WHAT YOU GET
  A pandas DataFrame in the orientation-table format of the sister repo
  EBSD_Analyses (see tem_analyses/file_readers/__init__.py there), so its ipf, kam, ...
  packages work on it unchanged. One row per map point, row by row from the
  top-left corner of the map.

  Core columns (the same in every orientation reader):
    phi1, PHI, phi2    Bunge Euler angles in radians. phi1 and phi2 are brought into
                       0 ... 2 pi (ASTAR writes some values up to 3 pi; adding or
                       removing 2 pi does not change the orientation).
    x, y               position in µm. The file stores nm; converted here.
    phase              1 = first phase in scan.attrs["phases"], 2 = second, ...;
                       0 = no solution. (The file stores 0 = first phase. Points where
                       ASTAR wrote reliability -1 get phase 0.)
    indexed            True where reliability >= min_reliability (default 0.15) and
                       phase > 0. Only a label: no points are removed.
  ASTAR extras (as ASTAR stores them):
    index              template-matching correlation index of the best template
                       (the .ang "IQ" column). Higher = better match. The export
                       rescales it so that the map's highest value is 100, so compare
                       index values only within one map.
    reliability        ASTAR's reliability divided by 100, 0 ... 1 (the .ang "CI"
                       column). -1 = no valid solution (ASTAR writes it where the
                       index is below 0).
    phase_reliability  the 9th column: 100 at every point except 0 at blank patterns
                       (Euler angles 89, 0, 0 deg and index 0, or the map's lowest index).
                       Most likely ASTAR's phase reliability, which is 100 by definition
                       when only one phase was tested; not documented in the file. orix
                       calls this column "relx100", but it is not reliability x 100.

  scan.attrs: format, source_file, n_rows, n_cols, x_step and y_step (µm),
  x_step_nm and y_step_nm, grid, phases (name, formula, symmetry = OIM's
  symmetry code (43 = cubic m-3m), lattice_constants = a, b, c in Å and the
  angles in degrees as in the header (the EBSD_Analyses convention),
  lattice_constants_nm = the same in nm), min_reliability.

WHAT IT CALCULATES
  Nothing is recalculated; the reader decides only which points are reliable.
  ASTAR's reliability R = 100 (1 - Q2 / Q1) compares the correlation index Q1
  of the best-matching template with Q2, the index of the best template of a
  clearly different orientation: R near 0 = two orientations fit equally well
  (e.g. two overlapping patterns at a boundary). Rauch & Dupuy, Arch. Metall.
  Mater. 50 (2005) 87; Rauch et al., Z. Kristallogr. 225 (2010) 103.
  R < 5 % is too low and R > 15 % is reliable (Folastre, ..., Véron, Rauch &
  Demortière, Sci. Rep. 14 (2024) 12385, citing Rauch & Dupuy 2005; they
  recommend a lower limit between 10 % and 20 %). Hence min_reliability = 0.15
  (the file stores R / 100).

NOTES
  - Units of x and y: ASTAR's .ang header does not say. ASTAR writes nm (orix
    reads ASTAR files in nm too). If your file was written in µm, pass
    position_units="µm"; the reader stops if the step looks wrong for the unit.
  - The header has no step size and no grid size; both come from the x and y
    columns. The reader checks that the points fill a square grid exactly once,
    in row order.
  - The Euler angles are in the frame of the diffraction pattern, which in the
    TEM is rotated, and can be mirrored, relative to the scan directions. The
    beam direction (IPF-Z) is safe; in-plane directions (IPF-X, IPF-Y) need that
    rotation calibrated first.
  - index and reliability are NOT the same scales as EDAX's IQ and CI, even
    though they sit in those columns. Which is which was checked on 7 maps: the
    "CI" column is -1 exactly where the "IQ" column is below 0 (no valid match),
    and at grain boundaries (overlapping patterns) it falls to 29-55 % of its
    grain-interior value while the "IQ" column keeps 36-84 %, as the reliability
    should; orix names the columns the same way.
  - Only 9-column ASTAR exports are read. EDAX EBSD .ang files are refused: use
    EBSD_Analyses' read_ang for those. Files with several phases are untested;
    file phase 0, 1, ... is assumed to be header phase 1, 2, ...
"""

from pathlib import Path

import numpy as np
import pandas as pd

ASTAR_COLUMNS = ["phi1", "PHI", "phi2", "x", "y", "index", "reliability", "file_phase", "phase_reliability"]
NANOMETRES_PER_UNIT = {"nm": 1.0, "µm": 1000.0, "um": 1000.0}
PLAUSIBLE_STEP_NM = (0.2, 1000.0)      # PED steps are about 1-100 nm


def read_ang(path, min_reliability=0.15, position_units="nm"):
    """Read an ASTAR .ang export into the orientation table (see the top of this file).

    min_reliability:  points with reliability (0-1) below this are not 'indexed'.
    position_units:   unit of the file's x, y columns: "nm" (ASTAR's) or "µm".
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if position_units not in NANOMETRES_PER_UNIT:
        raise ValueError(f'position_units must be "nm" or "µm", not {position_units!r}')
    if not 0 <= min_reliability <= 1:
        raise ValueError(f"min_reliability is on the file's 0-1 scale (15 % = 0.15), not {min_reliability!r}")

    header = _read_header(path)
    if not any("ACOM" in line or "TEM data" in line for line in header):
        raise ValueError(f"{path.name} is not an ASTAR export (no 'ACOM' / 'TEM data' in its header). "
                         "For EDAX EBSD .ang files use EBSD_Analyses' read_ang.")

    table = pd.read_csv(path, sep=r"\s+", comment="#", header=None, encoding="latin-1")
    if table.shape[1] != len(ASTAR_COLUMNS):
        raise ValueError(f"{path.name}: {table.shape[1]} data columns; an ASTAR export has {len(ASTAR_COLUMNS)}.")
    table.columns = ASTAR_COLUMNS

    # positions: file unit -> nm -> µm (the table's unit)
    x_nm = table["x"].to_numpy(dtype=float) * NANOMETRES_PER_UNIT[position_units]
    y_nm = table["y"].to_numpy(dtype=float) * NANOMETRES_PER_UNIT[position_units]
    n_rows, n_cols, x_step_nm, y_step_nm = _grid_from_positions(x_nm, y_nm, path.name)
    _check_step_is_plausible(x_step_nm, position_units, path.name)

    reliability = table["reliability"].to_numpy(dtype=float)
    phase = table["file_phase"].to_numpy(dtype=int) + 1      # file: 0 = first phase -> 1 = first phase
    phase[reliability == -1] = 0                             # ASTAR's "no valid solution" marker

    scan = pd.DataFrame({
        # core columns: the same in every orientation reader
        "phi1": np.mod(table["phi1"].to_numpy(dtype=float), 2 * np.pi),
        "PHI": table["PHI"].to_numpy(dtype=float),
        "phi2": np.mod(table["phi2"].to_numpy(dtype=float), 2 * np.pi),
        "x": x_nm / 1000.0,
        "y": y_nm / 1000.0,
        "phase": phase,
        "indexed": (reliability >= min_reliability) & (phase > 0),
        # ASTAR extras: as ASTAR stores them
        "index": table["index"].to_numpy(dtype=float),
        "reliability": reliability,
        "phase_reliability": table["phase_reliability"].to_numpy(dtype=float),
    })
    scan.attrs.update({
        "format": "NanoMegas ASTAR .ang", "source_file": str(path),
        "n_rows": n_rows, "n_cols": n_cols,
        "x_step": x_step_nm / 1000.0, "y_step": y_step_nm / 1000.0,      # µm, as EBSD_Analyses expects
        "x_step_nm": x_step_nm, "y_step_nm": y_step_nm,
        "grid": "SqrGrid",
        "phases": _phases_from_header(header),
        "min_reliability": min_reliability,
    })
    return scan


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _read_header(path):
    """The header lines (they start with '#'), without the '#'."""
    header = []
    with open(path, encoding="latin-1") as file:
        for line in file:
            if not line.startswith("#"):
                break
            header.append(line[1:].strip())
    return header


def _grid_from_positions(x, y, file_name):
    """(n_rows, n_cols, x_step, y_step) from the point positions, after checking
    that the points fill a rectangular grid exactly once, row by row."""
    x_values, y_values = np.unique(x), np.unique(y)          # sorted distinct positions
    n_cols, n_rows = len(x_values), len(y_values)
    if n_rows * n_cols != len(x):
        raise ValueError(f"{file_name}: {len(x)} points do not fill a {n_rows} x {n_cols} grid.")
    # where each point sits in the grid; row order means slot = row * n_cols + column
    column = np.searchsorted(x_values, x)
    row = np.searchsorted(y_values, y)
    if not np.array_equal(row * n_cols + column, np.arange(len(x))):
        raise ValueError(f"{file_name}: the points are not stored row by row (x changing fastest).")
    x_step = _uniform_step(x_values, "x", file_name)
    y_step = _uniform_step(y_values, "y", file_name)
    return n_rows, n_cols, x_step, y_step


def _uniform_step(values, axis_name, file_name):
    """The spacing of equally spaced sorted values (stops if they are not equally spaced)."""
    if len(values) < 2:
        raise ValueError(f"{file_name}: only one {axis_name} position; cannot tell the step size.")
    steps = np.diff(values)
    step = float(np.median(steps))
    if np.max(np.abs(steps - step)) > 0.01 * step:
        raise ValueError(f"{file_name}: the {axis_name} positions are not equally spaced.")
    return step


def _check_step_is_plausible(step_nm, position_units, file_name):
    low, high = PLAUSIBLE_STEP_NM
    if not low <= step_nm <= high:
        other = "µm" if position_units == "nm" else "nm"
        raise ValueError(f"{file_name}: with position_units='{position_units}' the step is {step_nm:g} nm, "
                         f"outside the usual {low:g}-{high:g} nm of PED maps. Is the file in {other}? "
                         f"Then pass position_units='{other}'.")


def _phases_from_header(header):
    """{1: {name, formula, symmetry, lattice_constants, lattice_constants_nm}, 2: ...} from the header.

    ASTAR writes one block per phase that starts with 'MaterialName' (EDAX files
    start each block with 'Phase N'; both are understood).
    """
    phases = {}
    current = None
    for line in header:
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "Phase" and len(parts) == 2:
            current = len(phases) + 1
            phases[current] = {}
        elif key == "MaterialName":
            if current is None or "name" in phases[current]:      # a new block without a 'Phase N' line
                current = len(phases) + 1
                phases[current] = {}
            phases[current]["name"] = " ".join(parts[1:])
        elif current is None:
            continue
        elif key == "Formula":
            phases[current]["formula"] = " ".join(parts[1:])
        elif key == "Symmetry":
            phases[current]["symmetry"] = int(parts[1])
        elif key == "LatticeConstants":
            values = [float(v) for v in parts[1:7]]           # a, b, c (Å), alpha, beta, gamma (deg)
            phases[current]["lattice_constants"] = values
            phases[current]["lattice_constants_nm"] = [round(v / 10, 6) for v in values[:3]] + values[3:]
    return phases
