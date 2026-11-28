"""
Reader for NanoMegas ASTAR result files (.res): the orientation map that ASTAR's
template matching writes after indexing a precession electron diffraction (PED) scan.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.res import read_res

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    scan = read_res(DATA_DIR / "Z60 UNP_Edited.res")     # one row per map point
    print(scan.head())                                   # the first 5 points
    print(scan.attrs["phases"])                          # the material(s) that were tested
    print(scan.attrs["n_rows"], scan.attrs["n_cols"], scan.attrs["x_step_nm"])
    print(scan["indexed"].mean())                        # fraction of reliably indexed points
    print(scan["phase"].value_counts())                  # points per phase (two-phase files)
    good = scan[scan["indexed"]]                         # only the reliably indexed points

WHAT YOU GET
  The same pandas table as tem_analyses/file_readers/ang.py read_ang (the orientation-table
  format of the sister repo EBSD_Analyses), so every PED and EBSD_Analyses
  analysis works on it unchanged. One row per map point, row by row from the
  top-left corner of the map.

  Core columns (the same in every orientation reader):
    phi1, PHI, phi2    Bunge Euler angles in radians (the file stores 0.01 degree
                       steps). phi1 and phi2 are brought into 0 ... 2 pi, as in read_ang.
    x, y               position in µm (column and row number times the step, which the
                       file stores in nm).
    phase              1 = first phase in scan.attrs["phases"], 2 = second, ...: the phase
                       whose best template has the highest correlation index.
    indexed            True where reliability >= min_reliability (default 0.15) and
                       phase > 0. Only a label: no points are removed.
  ASTAR extras (same meaning as in read_ang):
    index              correlation index of the best template, rescaled exactly as
                       ASTAR's .ang export does: lowest value of the map = 0, highest =
                       100, rounded to 0.1. Compare index values only within one map.
    reliability        ASTAR's orientation reliability divided by 100, 0 ... 1.
    phase_reliability  ASTAR's phase reliability 100 (1 - I2 / I1), 0 ... 100 (see below).
                       With one phase it is 100 wherever the index is above 0, and 0 where
                       it is 0 (a blank pattern), exactly the 9th column of the .ang export.
  New in this reader:
    bright_field       the scan's bright-field image, 0 ... 255. ASTAR copies it from the
                       .blo it indexed (scan.attrs["blo_file"]): identical to
                       tem_analyses.file_readers.blo.read_blo_stored_bright_field for 22 of the 24 files
                       checked; the other 2 name a .blo that is no longer in their folder.

  scan.attrs: the same keys as read_ang (format, source_file, n_rows, n_cols,
  x_step and y_step in µm, x_step_nm and y_step_nm, grid, phases, min_reliability)
  plus blo_file (the .blo scan the results came from). Each phase in
  scan.attrs["phases"] has name, formula (not stored in a .res: always ""),
  symmetry (OIM's code, 43 = cubic m-3m, worked out from the space group),
  lattice_constants (a, b, c in Å and the angles in degrees, as in read_ang),
  lattice_constants_nm, and space_group (the space-group number, e.g. 225 = Fm-3m).

WHAT IT CALCULATES
  Nothing is recalculated except two choices ASTAR makes the same way:
  - Which points are reliable: ASTAR's reliability R = 100 (1 - Q2 / Q1) compares the
    correlation index Q1 of the best-matching template with Q2, the index of the best
    template of a clearly different orientation (Rauch & Dupuy, Arch. Metall. Mater. 50
    (2005) 87; Rauch et al., Z. Kristallogr. 225 (2010) 103). R > 15 % is reliable
    (Folastre, ..., Véron, Rauch & Demortière, Sci. Rep. 14 (2024) 12385), hence
    min_reliability = 0.15 (the reader stores R / 100), as in read_ang.
  - Which phase, when several phases were tested: the file holds the best solution of
    EVERY phase at every point. The phase whose best template has the highest
    correlation index I1 wins, and its phase reliability is 100 (1 - I2 / I1), with I2
    the highest index of the other phases (phase mapping: Rauch et al., Z. Kristallogr.
    225 (2010) 103; the phase-reliability formula is from ASTAR's presentation slides,
    e.g. ferrite I1 = 553 against austenite I2 = 389 gives 30; the full texts could not
    be opened, so check the formula against Rauch's papers before publishing it).

NOTES
  - "_Edited.res" files are what ASTAR saves after the results were edited in its
    software. In this dataset every .ang was exported from the _Edited.res, not from the
    plain .res (even though the .ang header names the plain one). The edit turned phi1
    by 90 degrees (Z60 UNP: by -3 degrees), at some points by a further 180 degrees, and
    changed PHI and phi2 at 2-19 % of the points, so plain and edited files of the same
    scan give different maps (also in IPF-Z). Scans that exist only as a plain .res
    were never edited.
  - read_res(the _Edited.res) gives the same table as read_ang(the .ang). One exception
    found: Z30 UNP-06-02-2023.ang was exported with a minimum index of 25, so there the
    7483 weakest points are "no solution" (reliability -1) and the index scale is
    shifted. That export setting is not saved in the .res.
  - Two phases with equal best index (e.g. two template banks of the same material, as in
    Z30-LP-04-04-2023.res, which tests Ni twice) go to the lower phase number, with phase
    reliability 0.
  - The Euler angles are in the frame of the diffraction pattern, which in the TEM is
    rotated, and can be mirrored, relative to the scan directions. The beam direction
    (IPF-Z) is safe; in-plane directions (IPF-X, IPF-Y) need that rotation calibrated.
  - The .res layout is not published. It was decoded from this dataset's 25 files
    (1, 2 and 3 phases) and checked against their .ang exports, the .blo bright-field
    images and the file sizes. The reader stops with a clear message if a file does not
    add up. Not read (meaning unknown): each phase solution's template number and its
    last byte (0-100 in plain files, set to 100 by ASTAR's edit), and the "Amb1" block
    at the end of the file (two angles per point and phase).
  - symmetry comes from the space group (International Tables Laue classes). Only cubic
    Fm-3m (225) occurs in this dataset; other space groups are untested.
"""

import struct
from pathlib import Path

import numpy as np
import pandas as pd

from tem_analyses.file_readers.ang import PLAUSIBLE_STEP_NM

RES_FILE_SIGNATURE = b"ACOM_RES"

# One solution (one phase at one map point): 20 bytes, little-endian
POINT_RECORD_LAYOUT = np.dtype([
    ("template_number", "<u4"),               # which template of the bank matched best
    ("correlation_index", "<i4"),             # ASTAR's correlation index Q1 (raw, not rescaled)
    ("column", "<u2"),                        # map column, 0 = left
    ("row", "<u2"),                           # map row, 0 = top
    ("phi1_hundredths_of_degree", "<u2"),     # Bunge Euler angles in 0.01 degree steps
    ("PHI_hundredths_of_degree", "<u2"),
    ("phi2_hundredths_of_degree", "<u2"),
    ("reliability_percent", "u1"),            # ASTAR's reliability R, 0-100
    ("unknown_byte", "u1"),                   # not read (see NOTES)
])

# Fixed positions in the file header (bytes from the start of the file)
_N_PHASES_BYTE = 10
_PHASE_SECTION_OFFSET_AT = 0x0C
_IMAGE_OFFSET_AT = 0x10
_RECORDS_OFFSET_AT = 0x14
_BLO_FILE_NAME_AT = 0x18
_GRID_SIZE_AT = 0x4C                          # n_cols, n_rows (two u16)
_STEP_SIZE_AT = 0x5A                          # x step, y step in nm (two float32)
_STRING_FIELD_BYTES = 52                      # Delphi string[51]: 1 length byte + 51 characters
_ATOM_BYTES = 34                              # string[13] name + Z, occupancy, x, y, z (float32)
_TRAILING_BLOCK_TAG = b"Amb1"

# Space-group numbers -> OIM symmetry code of their Laue class (International Tables)
_LAUE_CLASS_BY_SPACE_GROUP = [
    (2, 1),        # 1-2      triclinic        -1
    (15, 2),       # 3-15     monoclinic       2/m
    (74, 22),      # 16-74    orthorhombic     mmm
    (88, 4),       # 75-88    tetragonal low   4/m
    (142, 42),     # 89-142   tetragonal high  4/mmm
    (148, 3),      # 143-148  trigonal low     -3
    (167, 32),     # 149-167  trigonal high    -3m
    (176, 6),      # 168-176  hexagonal low    6/m
    (194, 62),     # 177-194  hexagonal high   6/mmm
    (206, 23),     # 195-206  cubic low        m-3
    (230, 43),     # 207-230  cubic high       m-3m
]


def read_res(path, min_reliability=0.15):
    """Read an ASTAR .res result file into the orientation table (see the top of this file).

    min_reliability:  points with reliability (0-1) below this are not 'indexed'.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if not 0 <= min_reliability <= 1:
        raise ValueError(f"min_reliability is on the 0-1 scale (15 % = 0.15), not {min_reliability!r}")

    data = path.read_bytes()
    header = _read_header(data, path.name)
    n_points = header["n_rows"] * header["n_cols"]
    n_phases = header["n_phases"]
    _check_file_size(data, header, n_points, path.name)

    bright_field = np.frombuffer(data, dtype=np.uint8, count=n_points, offset=header["image_offset"])
    # the solutions are stored point by point: point 0 phase 1, point 0 phase 2, ..., point 1 phase 1, ...
    solutions = np.frombuffer(data, dtype=POINT_RECORD_LAYOUT, count=n_points * n_phases,
                              offset=header["records_offset"]).reshape(n_points, n_phases)
    _check_point_order(solutions, header["n_cols"], path.name)

    # the phase whose best template has the highest correlation index wins (ties: lower phase number)
    correlation = solutions["correlation_index"].astype(float)
    winner = np.argmax(correlation, axis=1)
    best = solutions[np.arange(n_points), winner]
    best_index = correlation[np.arange(n_points), winner]

    reliability = best["reliability_percent"] / 100.0
    phase = winner + 1                                       # 1 = first phase in the header

    scan = pd.DataFrame({
        # core columns: the same in every orientation reader
        "phi1": np.mod(np.radians(best["phi1_hundredths_of_degree"] / 100.0), 2 * np.pi),
        "PHI": np.radians(best["PHI_hundredths_of_degree"] / 100.0),
        "phi2": np.mod(np.radians(best["phi2_hundredths_of_degree"] / 100.0), 2 * np.pi),
        "x": best["column"] * header["x_step_nm"] / 1000.0,
        "y": best["row"] * header["y_step_nm"] / 1000.0,
        "phase": phase,
        "indexed": (reliability >= min_reliability) & (phase > 0),
        # ASTAR extras: the same meaning as in read_ang
        "index": _rescale_like_ang_export(best_index),
        "reliability": reliability,
        "phase_reliability": _phase_reliability(correlation, best_index),
        # new in this reader
        "bright_field": bright_field,
    })
    scan.attrs.update({
        "format": "NanoMegas ASTAR .res", "source_file": str(path),
        "n_rows": header["n_rows"], "n_cols": header["n_cols"],
        "x_step": header["x_step_nm"] / 1000.0, "y_step": header["y_step_nm"] / 1000.0,   # µm
        "x_step_nm": header["x_step_nm"], "y_step_nm": header["y_step_nm"],
        "grid": "SqrGrid",
        "phases": header["phases"],
        "min_reliability": min_reliability,
        "blo_file": header["blo_file"],
    })
    return scan


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _read_header(data, file_name):
    """Grid, step, phases and the positions of the data blocks, from the file header."""
    if not data.startswith(RES_FILE_SIGNATURE):
        raise ValueError(f"{file_name} is not an ASTAR .res file (it does not start with 'ACOM_RES').")
    (phase_section,) = struct.unpack_from("<I", data, _PHASE_SECTION_OFFSET_AT)
    (image_offset,) = struct.unpack_from("<I", data, _IMAGE_OFFSET_AT)
    (records_offset,) = struct.unpack_from("<I", data, _RECORDS_OFFSET_AT)
    n_cols, n_rows = struct.unpack_from("<2H", data, _GRID_SIZE_AT)
    x_step_nm, y_step_nm = struct.unpack_from("<2f", data, _STEP_SIZE_AT)
    n_phases = data[_N_PHASES_BYTE]

    if n_phases < 1 or n_rows < 1 or n_cols < 1:
        raise ValueError(f"{file_name}: the header gives {n_phases} phases and a {n_rows} x {n_cols} grid.")
    if records_offset != image_offset + n_rows * n_cols:
        raise ValueError(f"{file_name}: the data blocks are not where the header says; not a known .res layout.")
    low, high = PLAUSIBLE_STEP_NM
    for step in (x_step_nm, y_step_nm):
        if not low <= step <= high:
            raise ValueError(f"{file_name}: step {step:g} nm is outside the usual {low:g}-{high:g} nm "
                             "of PED maps; not a known .res layout.")

    return {
        "n_phases": n_phases, "n_rows": n_rows, "n_cols": n_cols,
        # float32 in the file: round away the float noise (20.0 stays 20.0, 2.5 stays 2.5)
        "x_step_nm": round(float(x_step_nm), 4), "y_step_nm": round(float(y_step_nm), 4),
        "image_offset": image_offset, "records_offset": records_offset,
        "blo_file": _read_string(data, _BLO_FILE_NAME_AT),
        "phases": _read_phases(data, phase_section, n_phases, image_offset, file_name),
    }


def _read_phases(data, offset, n_phases, end_offset, file_name):
    """{1: {name, formula, symmetry, lattice_constants, lattice_constants_nm, space_group}, 2: ...}.

    Each phase block: 'BNQ<k>', the template-bank file name, 28 bytes of settings,
    the phase name, a b c (Å) alpha beta gamma (deg) as float32, the space-group
    number, one byte, the number of atoms, one byte, then 34 bytes per atom.
    """
    phases = {}
    for number in range(1, n_phases + 1):
        if data[offset:offset + 3] != b"BNQ":
            raise ValueError(f"{file_name}: phase block {number} not found where expected; not a known .res layout.")
        bank_file = _read_string(data, offset + 4)
        offset += 4 + _STRING_FIELD_BYTES + 28
        name = _read_string(data, offset)
        offset += _STRING_FIELD_BYTES
        # float32 holds about 7 digits: rounding to 5 decimals gives back the typed values (3.542, 90.0)
        lattice = [round(value, 5) for value in struct.unpack_from("<6f", data, offset)]
        offset += 24
        space_group, _, n_atoms, _ = struct.unpack_from("<4B", data, offset)
        offset += 4 + n_atoms * _ATOM_BYTES
        phases[number] = {
            "name": name or bank_file.removesuffix(".bnq"),      # some files store no name: use the bank's
            "formula": "",
            "symmetry": _symmetry_code(space_group, file_name),
            "lattice_constants": lattice,
            "lattice_constants_nm": [round(v / 10, 6) for v in lattice[:3]] + lattice[3:],
            "space_group": space_group,
        }
    if offset != end_offset:
        raise ValueError(f"{file_name}: the phase blocks do not end where the data starts; not a known .res layout.")
    return phases


def _read_string(data, offset):
    """A Delphi short string: one length byte, then the characters."""
    length = data[offset]
    return data[offset + 1:offset + 1 + length].decode("latin-1")


def _symmetry_code(space_group, file_name):
    """OIM's symmetry code (43 = cubic m-3m, ...) of a space-group number 1-230."""
    for last_space_group, code in _LAUE_CLASS_BY_SPACE_GROUP:
        if 1 <= space_group <= last_space_group:
            return code
    raise ValueError(f"{file_name}: space group {space_group} is not between 1 and 230; not a known .res layout.")


def _check_file_size(data, header, n_points, file_name):
    """The file must end exactly after the solutions and the trailing 'Amb1' block."""
    n_solutions = n_points * header["n_phases"]
    trailing_block_at = header["records_offset"] + n_solutions * POINT_RECORD_LAYOUT.itemsize
    expected_size = trailing_block_at + 8 + 4 * n_solutions
    if len(data) != expected_size or data[trailing_block_at:trailing_block_at + 4] != _TRAILING_BLOCK_TAG:
        raise ValueError(f"{file_name}: {len(data)} bytes, but {header['n_phases']} phase(s) on a "
                         f"{header['n_rows']} x {header['n_cols']} grid need {expected_size}; "
                         "the file is incomplete or not a known .res layout.")


def _check_point_order(solutions, n_cols, file_name):
    """Every phase's solutions must run row by row (column changing fastest), one per point."""
    point = np.arange(solutions.shape[0])
    for k in range(solutions.shape[1]):
        if not (np.array_equal(solutions["column"][:, k], point % n_cols)
                and np.array_equal(solutions["row"][:, k], point // n_cols)):
            raise ValueError(f"{file_name}: the points of phase {k + 1} are not stored row by row.")


def _rescale_like_ang_export(correlation_index):
    """Correlation index -> 0 (lowest of the map) ... 100 (highest), rounded to 0.1, as ASTAR's .ang export."""
    lowest, highest = correlation_index.min(), correlation_index.max()
    if highest == lowest:
        return np.zeros_like(correlation_index)
    return np.round(100.0 * (correlation_index - lowest) / (highest - lowest), 1)


def _phase_reliability(correlation, best_index):
    """100 (1 - I2 / I1): I1 = index of the winning phase, I2 = highest index of the other phases.

    With one phase there is no I2 (taken as 0), so the value is 100; it is 0 where I1 is 0
    (no match at all).
    """
    if correlation.shape[1] > 1:
        second_best = np.sort(correlation, axis=1)[:, -2]
    else:
        second_best = np.zeros_like(best_index)
    phase_reliability = np.zeros_like(best_index)
    has_match = best_index > 0
    phase_reliability[has_match] = 100.0 * (1.0 - second_best[has_match] / best_index[has_match])
    return phase_reliability
