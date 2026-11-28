"""
Reader for EDAX OIM Analysis project files (.oim) holding NanoMegas ASTAR PED
orientation maps (ASTAR .ang exports imported into OIM Analysis, and maps
merged, cleaned or cropped there).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.oim import list_oim_datasets, read_oim

    PROJECT = Path(r"C:\\path\\to\\your\\project.oim")

    print(list_oim_datasets(PROJECT))         # e.g. ['Composite', 'Composite cleaned-Dil', 'Evolved', ...]
    scan = read_oim(PROJECT, dataset="Composite")
    print(scan.attrs["phases"])               # read from the file (older, OLE2 projects only)
    print(scan["indexed"].mean())             # fraction of reliably indexed points

    # Newer (HDF5) projects keep the phase in an encrypted block, so name it yourself;
    # phase_symmetry is OIM's symmetry code: 43 = cubic m-3m (fcc and bcc metals)
    scan = read_oim(PROJECT, dataset="Composite", phase_name="Cu FCC", phase_symmetry=43)

WHAT YOU GET
  The same orientation table as tem_analyses/file_readers/ang.py read_ang (the EBSD_Analyses
  format), one row per map point, row by row from the top-left corner:
    phi1, PHI, phi2    Bunge Euler angles in radians; NaN where OIM stores no orientation
    x, y               position in µm. HDF5 projects store no positions: x = column x step,
                       y = row x step, starting at 0. OLE2 projects: as stored.
    phase              1 = the phase in scan.attrs["phases"]; 0 = none (OIM: phase -1 or CI < 0)
    indexed            True where reliability >= min_reliability (default 0.15) and phase > 0
    index              OIM's "IQ"; for ASTAR data this is ASTAR's correlation index
                       (the .ang IQ column, rescaled by ASTAR to a highest value of 100 per scan)
    reliability        OIM's "CI"; for ASTAR data ASTAR's reliability / 100 (0 ... 1).
                       -1 = not indexed; -2 = outside the selected region of a cropped
                       dataset (OLE2 projects; HDF5 projects write -1 there too), or the
                       extra bottom row of an HDF5 composite (see NOTES)
    phase_reliability  OIM's "SEM" field, which holds the .ang's 9th column (see ang.py)
  scan.attrs: format, source_file, dataset, n_rows, n_cols, x_step and y_step (µm),
  x_step_nm and y_step_nm, phases, min_reliability, history (HDF5: OIM's processing
  notes, e.g. a cleanup; OLE2: None, not read).

WHAT IT CALCULATES
  Nothing is recalculated; the reader decides only which points are reliable, with
  the same literature rule as read_ang: reliability R = 100 (1 - Q2 / Q1) of at least
  15 % (Rauch & Dupuy, Arch. Metall. Mater. 50 (2005) 87; Folastre et al., Sci. Rep.
  14 (2024) 12385).

HOW THE FILE IS DECODED (EDAX publishes neither layout; worked out from these files
and checked against OIM's own exports and an earlier, independent parser)
  HDF5 (file starts with \\x89HDF):
    OIM Project/datasets/dataset N/name
      header/grid/n rows, n columns, step x, step y (µm), grid ("SqrGrid")
      header/notes/history/history K      text notes of what OIM did
      data/quaternions                    4 numbers per point: scalar first, the
                                          sample -> crystal rotation (orix's convention)
      data/phase indices                  0 = the phase, -1 = not indexed (or outside a
                                          crop), -2 = the padding row of a composite
      data/ci, iq, sem                    one number per point
    The phase itself (header/phases/.../CrystalData) is encrypted: not readable.
  OLE2 (Microsoft compound file, starts with D0 CF 11 E0; older OIM versions):
    Streams "Document N"; a stream that starts with the integer 21 is a dataset:
    its name (an MFC string: ff fe ff, a length byte, UTF-16 text), the number of
    points (int32), a header, then one 55-byte record per point:
        int32 tag (always 2), float32 x, y (µm), float32 phi1, PHI, phi2 (rad),
        float32 IQ, float32 CI, int8 phase, int16 SEM, float32 fit, 16 unused bytes.
    The first record is the first place where the tag repeats every 55 bytes.
    The header holds the phase after the axis labels A1, A2, A3 (and the source
    file's path): name, formula, symmetry code (int32), number of hkl families
    (int32), a string, the hkl families (3 int32 each), then a, b, c (Å) and the
    three angles (deg) as float32.

NOTES
  - Datasets cleaned in OIM (e.g. "Composite cleaned-Dil", grain dilation) have
    changed orientations AND changed CI: their reliability is OIM's, not ASTAR's.
    Cropped datasets may have been cut from a cleaned map. Check attrs["history"].
  - An HDF5 save of a merged composite has one more row at the bottom than the
    OLE2 save of the same project (phase -2, CI -2): those points get phase 0.
  - The Euler angles are in the frame of the diffraction pattern, which is rotated,
    and can be mirrored, relative to the scan: IPF-Z is safe, in-plane directions
    are not (see ped_maps).
  - HDF5 projects: the lattice constants are unknown (None); if you need them
    (e.g. for GND densities), set scan.attrs["phases"][1]["lattice_constants"].
  - Only single-phase projects have been seen; the OLE2 phase block is decoded for
    one phase only.
  - Reading OLE2 projects needs the package olefile (pip install olefile).
  - OIM's "fit" is 0 everywhere for ASTAR data (ASTAR has no fit value) and is not kept.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from orix.quaternion import Rotation

try:
    import olefile                  # only needed for OLE2 projects
except ImportError:
    olefile = None

HDF5_DATASETS_GROUP = "OIM Project/datasets"
OLE2_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1")     # the first 8 bytes of every OLE2 file
OLE2_DATASET_STREAM_TAG = 21
OLE2_RECORD_TAG = (2).to_bytes(4, "little")
OLE2_RECORD = np.dtype([                  # numpy packs these fields without gaps: 55 bytes
    ("tag", "<i4"), ("x", "<f4"), ("y", "<f4"), ("euler", "<f4", (3,)),
    ("iq", "<f4"), ("ci", "<f4"), ("phase", "i1"), ("sem", "<i2"), ("fit", "<f4"), ("unused", "V16"),
])
OIM_SYMMETRY_CODES = {1, 2, 22, 4, 42, 3, 32, 6, 62, 23, 43}


def list_oim_datasets(path):
    """Names of all datasets (maps) in an .oim project, in file order."""
    path = Path(path)
    if _container(path) == "HDF5":
        with h5py.File(path, "r") as file:
            return [_text(file[HDF5_DATASETS_GROUP][key]["name"][()]) for key in _hdf5_dataset_keys(file)]
    with _open_ole2(path) as ole:
        return [name for _, name in _ole2_datasets(ole)]


def read_oim(path, dataset=None, min_reliability=0.15, phase_name=None, phase_symmetry=None):
    """One dataset of an .oim project as the orientation table (see the top of this file).

    dataset:         None (the project must hold exactly one), its number (0, 1, ...) or its name.
    min_reliability: points with reliability (0-1) below this are not 'indexed'.
    phase_name, phase_symmetry:  the phase, if the file cannot tell (HDF5) or you want to
                     replace what it says; phase_symmetry is OIM's code (43 = cubic m-3m).
    """
    path = Path(path)
    if not 0 <= min_reliability <= 1:
        raise ValueError(f"min_reliability is on the file's 0-1 scale (15 % = 0.15), not {min_reliability!r}")
    container = _container(path)
    if container == "HDF5":
        number = _dataset_number(list_oim_datasets(path), dataset, path.name)
        raw = _read_hdf5_dataset(path, number)
    else:
        with _open_ole2(path) as ole:
            streams_and_names = _ole2_datasets(ole)
            number = _dataset_number([name for _, name in streams_and_names], dataset, path.name)
            raw = _read_ole2_dataset(ole.openstream(streams_and_names[number][0]).read())

    phases = raw["phases"]
    if phase_name is not None:
        phases[1]["name"] = phase_name
    if phase_symmetry is not None:
        phases[1]["symmetry"] = int(phase_symmetry)

    # OIM's "no orientation" markers: phase below 0, or CI below 0 (some points keep
    # phase 0 but have CI -1 and a dummy orientation)
    no_orientation = (raw["oim_phase"] < 0) | (raw["ci"] < 0)
    phase = np.where(no_orientation, 0, raw["oim_phase"] + 1)     # OIM 0 = first phase -> 1
    euler = raw["euler"].astype(float)
    euler[no_orientation] = np.nan
    reliability = raw["ci"].astype(float)

    scan = pd.DataFrame({
        # core columns: the same in every orientation reader
        "phi1": euler[:, 0], "PHI": euler[:, 1], "phi2": euler[:, 2],
        "x": raw["x"], "y": raw["y"],
        "phase": phase,
        "indexed": (reliability >= min_reliability) & (phase > 0),
        # ASTAR values, as OIM stores them
        "index": raw["iq"].astype(float),
        "reliability": reliability,
        "phase_reliability": raw["sem"].astype(float),
    })
    scan.attrs.update({
        "format": f"EDAX OIM Analysis .oim ({container})", "source_file": str(path), "dataset": raw["name"],
        "n_rows": raw["n_rows"], "n_cols": raw["n_cols"],
        "x_step": raw["x_step_nm"] / 1000.0, "y_step": raw["y_step_nm"] / 1000.0,   # µm, as EBSD_Analyses expects
        "x_step_nm": raw["x_step_nm"], "y_step_nm": raw["y_step_nm"],
        "phases": phases, "min_reliability": min_reliability, "history": raw["history"],
    })
    return scan


# ------------------------------------------------------------------------------
# choosing the container and the dataset
# ------------------------------------------------------------------------------
def _container(path):
    """'HDF5' or 'OLE2', from the first bytes of the file."""
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "rb") as file:
        start = file.read(8)
    if start[:4] == b"\x89HDF":
        return "HDF5"
    if start == OLE2_SIGNATURE:
        return "OLE2"
    raise ValueError(f"{path.name} is neither an HDF5 nor an OLE2 OIM project.")


def _dataset_number(names, dataset, file_name):
    """Position of the chosen dataset in `names` (dataset = None, a number or a name)."""
    if dataset is None:
        if len(names) == 1:
            return 0
        raise ValueError(f"{file_name} holds {len(names)} datasets: {names}. Choose one with dataset=...")
    if isinstance(dataset, int):
        if not 0 <= dataset < len(names):
            raise ValueError(f"{file_name} has datasets 0 to {len(names) - 1}: {names}")
        return dataset
    matches = [number for number, name in enumerate(names) if name == dataset]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} datasets named {dataset!r} in {file_name}. Datasets: {names}. "
                         "Choose one by its number instead.")
    return matches[0]


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def _step_nm(step_um):
    """A step stored as float32 µm (0.005 is stored as 0.0049999999) -> nm, rounded to 0.001 nm."""
    return round(1000.0 * float(step_um), 3)


def _unknown_phase():
    return {1: {"name": None, "formula": None, "symmetry": None,
                "lattice_constants": None, "lattice_constants_nm": None}}


# ------------------------------------------------------------------------------
# HDF5 projects
# ------------------------------------------------------------------------------
def _hdf5_dataset_keys(file):
    """The 'dataset N' groups in N order (the group also holds a plain array, skipped)."""
    group = file[HDF5_DATASETS_GROUP]
    keys = [key for key, item in group.items() if isinstance(item, h5py.Group)]
    return sorted(keys, key=lambda key: int(key.split()[-1]))


def _read_hdf5_dataset(path, number):
    with h5py.File(path, "r") as file:
        group = file[HDF5_DATASETS_GROUP][_hdf5_dataset_keys(file)[number]]
        grid, data = group["header/grid"], group["data"]
        name = _text(group["name"][()])
        if _text(grid["grid"][()]) != "SqrGrid":
            raise ValueError(f"{path.name}, {name}: grid type {_text(grid['grid'][()])}; only square grids are read.")
        n_rows, n_cols = int(grid["n rows"][()]), int(grid["n columns"][()])
        quaternions = data["quaternions"][()].reshape(-1, 4)
        raw = {
            "name": name, "n_rows": n_rows, "n_cols": n_cols,
            "x_step_nm": _step_nm(grid["step x"][()]), "y_step_nm": _step_nm(grid["step y"][()]),
            "oim_phase": data["phase indices"][()].astype(int),
            "ci": data["ci"][()], "iq": data["iq"][()], "sem": data["sem"][()],
            "phases": _unknown_phase(),
            "history": _hdf5_history(group),
        }
    if len(quaternions) != n_rows * n_cols:
        raise ValueError(f"{path.name}, {name}: {len(quaternions)} points, but the grid is {n_rows} x {n_cols}.")
    raw["euler"] = _quaternions_to_euler(quaternions)
    row, column = np.divmod(np.arange(n_rows * n_cols), n_cols)     # points are stored row by row
    raw["x"] = column * raw["x_step_nm"] / 1000.0
    raw["y"] = row * raw["y_step_nm"] / 1000.0
    return raw


def _hdf5_history(group):
    """OIM's processing notes ('Merged: ...', 'Cleanup - Dilation: ...'), oldest first."""
    if "header/notes/history" not in group:
        return []
    notes = group["header/notes/history"]
    keys = sorted(notes.keys(), key=lambda key: int(key.split()[-1]))
    return [_text(notes[key][()]) for key in keys]


def _quaternions_to_euler(quaternions):
    """(N, 4) quaternions (scalar first, sample -> crystal) -> (N, 3) Bunge Euler angles (rad); NaN stays NaN."""
    euler = np.full((len(quaternions), 3), np.nan)
    finite = np.isfinite(quaternions).all(axis=1)
    euler[finite] = Rotation(quaternions[finite]).to_euler()       # orix: same convention as Bunge angles
    return euler


# ------------------------------------------------------------------------------
# OLE2 projects
# ------------------------------------------------------------------------------
def _open_ole2(path):
    if olefile is None:
        raise ImportError(f"{path.name} is an OLE2 project (saved by an older OIM Analysis). Reading it needs "
                          "the package 'olefile', which is not installed in this Python environment. "
                          "Install it with:  pip install olefile   (or open the project in OIM Analysis "
                          "and save it again, which writes the newer HDF5 format).")
    return olefile.OleFileIO(str(path))


def _ole2_datasets(ole):
    """(stream name, dataset name) of every 'Document N' stream that holds a dataset
    (its first integer is 21), in N order. olefile reads each stream whole, so this
    takes a few seconds for a large project."""
    documents = [entry[0] for entry in ole.listdir() if len(entry) == 1 and entry[0].startswith("Document ")]
    documents.sort(key=lambda name: int(name.split()[-1]))
    datasets = []
    for stream in documents:
        start = ole.openstream(stream).read(4096)
        if int.from_bytes(start[:4], "little") == OLE2_DATASET_STREAM_TAG:
            datasets.append((stream, _ole2_name_and_count(start)[0]))
    return datasets


def _ole2_string_at(raw, position):
    """(text, position after it) of the MFC string starting at `position` (ff fe ff, length, UTF-16)."""
    if raw[position:position + 3] != b"\xff\xfe\xff":
        raise ValueError(f"No text stored at byte {position}.")
    length = raw[position + 3]
    start = position + 4
    if length == 0xFF:                          # long strings: the length follows as 2 bytes
        length = int.from_bytes(raw[start:start + 2], "little")
        start += 2
    end = start + 2 * length
    return raw[start:end].decode("utf-16-le", errors="replace"), end


def _ole2_strings(raw, start, stop):
    """Every MFC string between byte `start` and `stop`: list of (position, text, end)."""
    strings = []
    position = raw.find(b"\xff\xfe\xff", start, stop)
    while position != -1:
        text, end = _ole2_string_at(raw, position)
        strings.append((position, text, end))
        position = raw.find(b"\xff\xfe\xff", end, stop)
    return strings


def _ole2_name_and_count(raw):
    """Dataset name, number of points, and the byte just after them."""
    position = raw.find(b"\xff\xfe\xff")
    name, end = _ole2_string_at(raw, position)
    return name, int.from_bytes(raw[end:end + 4], "little"), end + 4


def _ole2_first_record(raw, search_from, n_points):
    """Byte where the point records start: the first place where the record tag
    (int32 2) repeats every 55 bytes for the next 200 records (or all of them)."""
    stride = OLE2_RECORD.itemsize
    n_check = min(200, n_points)
    position = raw.find(OLE2_RECORD_TAG, search_from)
    while position != -1:
        if position + stride * n_points > len(raw):
            break
        if all(raw[position + k * stride: position + k * stride + 4] == OLE2_RECORD_TAG for k in range(n_check)):
            return position
        position = raw.find(OLE2_RECORD_TAG, position + 1)
    raise ValueError("No point records found in this dataset stream.")


def _ole2_phase(header, header_start):
    """The phase from the dataset header (see the top of this file); unknown if it cannot be decoded."""
    strings = _ole2_strings(header, header_start, len(header))
    labels = [text for _, text, _ in strings]
    if "A3" not in labels:
        return _unknown_phase()
    after_axis_labels = strings[labels.index("A3") + 1:]
    candidates = [(position, text, end) for position, text, end in after_axis_labels if text and ":\\" not in text]
    if not candidates:
        return _unknown_phase()
    _, name, end = candidates[0]
    try:
        formula, end = _ole2_string_at(header, end)
        symmetry = int.from_bytes(header[end:end + 4], "little")
        n_families = int.from_bytes(header[end + 4:end + 8], "little")
        _, end = _ole2_string_at(header, end + 8)
        end += 3 * 4 * n_families                                   # skip the hkl families
        lattice = [float(v) for v in np.frombuffer(header[end:end + 24], "<f4")]
    except (IndexError, ValueError):
        return _unknown_phase()
    lengths_ok = all(0.5 < v < 100 for v in lattice[:3])
    angles_ok = all(10 < v < 170 for v in lattice[3:])
    if symmetry not in OIM_SYMMETRY_CODES or not (lengths_ok and angles_ok):
        return _unknown_phase()
    lattice = [round(v, 5) for v in lattice]                        # float32 -> the typed-in value
    return {1: {"name": name, "formula": formula, "symmetry": symmetry, "lattice_constants": lattice,
                "lattice_constants_nm": [round(v / 10, 6) for v in lattice[:3]] + lattice[3:]}}


def _read_ole2_dataset(raw_bytes):
    """The dataset in one OLE2 dataset stream (its bytes)."""
    name, n_points, after_count = _ole2_name_and_count(raw_bytes)
    first_record = _ole2_first_record(raw_bytes, after_count, n_points)
    records = np.frombuffer(raw_bytes, dtype=OLE2_RECORD, count=n_points, offset=first_record)
    n_rows, n_cols, x_step_nm, y_step_nm = _ole2_grid(records, name)
    return {
        "name": name, "n_rows": n_rows, "n_cols": n_cols, "x_step_nm": x_step_nm, "y_step_nm": y_step_nm,
        "euler": records["euler"].astype(float),
        "x": records["x"].astype(float), "y": records["y"].astype(float),
        "oim_phase": records["phase"].astype(int),
        "ci": records["ci"].copy(), "iq": records["iq"].copy(), "sem": records["sem"].copy(),
        "phases": _ole2_phase(raw_bytes[:first_record], after_count),
        "history": None,
    }


def _ole2_grid(records, name):
    """(n_rows, n_cols, x_step_nm, y_step_nm) from the stored positions, after checking
    that they lie on a square grid, row by row."""
    x, y = records["x"].astype(float), records["y"].astype(float)
    n_cols = int(np.argmax(y != y[0])) if np.any(y != y[0]) else len(y)     # the first row: points sharing y[0]
    n_rows = len(y) // n_cols
    if n_rows * n_cols != len(y) or n_cols < 2 or n_rows < 2:
        raise ValueError(f"{name}: {len(y)} points do not fill rows of {n_cols}.")
    x_step_nm, y_step_nm = _step_nm(x[1] - x[0]), _step_nm(y[n_cols] - y[0])
    row, column = np.divmod(np.arange(len(x)), n_cols)
    off_grid_nm = 1000 * np.maximum(np.abs(x - x[0] - column * x_step_nm / 1000),
                                    np.abs(y - y[0] - row * y_step_nm / 1000))
    if off_grid_nm.max() > 0.25 * min(x_step_nm, y_step_nm):
        raise ValueError(f"{name}: the points are not on a square grid stored row by row.")
    return n_rows, n_cols, x_step_nm, y_step_nm
