"""
Reader for NanoMegas ASTAR blockfiles (.blo): a precession electron diffraction
(PED) scan, i.e. one diffraction pattern for every position of the beam on the
specimen, plus the bright-field image that the ASTAR software stores in the
same file.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.blo import read_blo, read_blo_stored_bright_field

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    scan = read_blo(DATA_DIR / "Z30 UNP_2023-06-02_21-12-12.blo")
    print(scan)                                        # kind 4d_stem, shape (scan_y, scan_x, ky, kx)
    print(scan.get_axis("scan_x").scale)               # scan step (nm)
    print(scan.get_axis("kx").scale)                   # one detector pixel (1/nm), NOMINAL (see NOTES)
    print(scan.metadata["precession_angle_mrad"])
    pattern = scan.data[10, 20].compute()              # the pattern at scan row 10, column 20 (numpy array)

    stored_bright_field = read_blo_stored_bright_field(DATA_DIR / "Z30 UNP_2023-06-02_21-12-12.blo")

WHAT YOU GET
  read_blo: a TEMData of kind "4d_stem" with axes (scan_y, scan_x, ky, kx):
    scan_y, scan_x   the scan step from the header (SY, SX), in nm
    ky, kx           one detector pixel in 1/nm (px if the file has no calibration)
  The numbers are read with rosettasciio's blockfile reader. With keep_on_disk=True
  (the default) nothing is loaded: .data is a dask array, read a few scan rows at a
  time when used (the virtual_imaging package does this for you).

  read_blo_stored_bright_field: a TEMData "image" (y, x in nm): the virtual
  bright-field image that the ASTAR software made during acquisition and stored
  at the start of the file (8-bit, 0-255).

  Core metadata, from the file header:
    voltage_kV              beam energy (stored in V)
    signal_type             "diffraction"
    detector                "NanoMegas ASTAR external camera" (it photographs the viewing screen)
    camera_length_mm        nominal camera length (stored as 10 x mm)
    acquisition_date_time   the header's date and time, as the ASTAR computer's clock wrote it
  Two extra keys (not in CORE_METADATA_KEYS):
    precession_angle_mrad   from the header note "Precession Angle = 0.375 degrees" (None if absent)
    scan_rotation_deg       scan rotation (stored as 100 x degrees)
  The full header is in .original_metadata["blockfile_header"].

  How the detector is calibrated. The ASTAR camera photographs the microscope's
  viewing screen. The header stores SDP = 100 x (camera pixels per cm on the
  screen); rosettasciio turns this into a pixel size in cm ON THE SCREEN
  (100 / SDP; 0.0696 cm for SDP = 1437). That is not a reciprocal-space unit, so
  this reader converts it with the nominal camera length L:
        scattering angle of one pixel = (pixel size on the screen) / L
        k of one pixel (1/nm)         = angle / electron wavelength
  (the camera equation R d = wavelength x L, e.g. Williams & Carter,
  Transmission Electron Microscopy, 2nd ed. 2009).

NOTES
  - The 1/nm calibration is only as good as the NOMINAL camera length and the
    ASTAR screen calibration (SDP, the same 1437 in every file we have).
    Checked on our IN625 PED maps (fcc, a = 0.360 nm): the {200}, {220} and
    {311} spots of Z30 UNP sit where a pixel of 0.330-0.340 1/nm puts them,
    2-4 % more than the nominal 0.326 1/nm. Worse, the header camera length
    can be changed after acquisition: two copies of the same map (identical
    patterns and date) carry 821.8 and 851.5 mm, another pair 831.7 and
    950.5 mm. Treat the 1/nm axes as approximate; for lattice spacings or
    strain, calibrate against a known crystal (diffraction_calibration package).
  - The date in ASTAR file NAMES is unreliable (in "_2022-32-16_21-32-22" the
    "month" 32 is really the minute); the header date used here is correct.
    rosettasciio additionally shifts the header time to your computer's time
    zone; this reader does not.
  - The stored bright-field image is ASTAR's own (8-bit, made during the scan;
    the file does not say how). The patterns themselves are 8-bit with a
    SATURATED direct beam (255 in 98 % of the patterns of our Z30 UNP map), so a
    virtual bright field made from them does not reproduce it (see NOTES in
    tem_analyses/virtual_imaging/virtual_images.py); for ASTAR data the stored image is the
    better bright-field image.
  - keep_on_disk=False loads the whole file into memory (roughly twice the
    file size is needed while loading); keep the default for large files.
"""

import math
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from rsciio.blockfile import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import rosettasciio_signal_to_tem_data
from tem_analyses.file_readers.tem_data import Axis, TEMData, angle_mrad_to_reciprocal_nm, blank_core_metadata

BLOCKFILE_SIGNATURE = b"IMGBLO"            # the first 6 bytes of every .blo file
FRAME_PREFIX_BYTES = 6                     # each pattern starts with 0xAA 0x55 + a 4-byte frame number
CHUNK_MEGABYTES = 64                       # keep_on_disk=True reads about this much at a time


def read_blo(path, keep_on_disk=True):
    """An ASTAR .blo scan as TEMData of kind '4d_stem' (axes scan_y, scan_x, ky, kx).

    keep_on_disk:  True (default) reads the patterns only when they are used;
                   False loads the whole file into memory.
    """
    path = _check_blockfile(path)
    header = _read_header_with_rosettasciio(path)
    bytes_per_scan_row = int(header["NX"]) * _frame_bytes(header)     # int(): header numbers are 16-bit
    rows_per_chunk = max(1, int(CHUNK_MEGABYTES * 1e6 // bytes_per_scan_row))
    if keep_on_disk:
        signal = file_reader(str(path), lazy=True, chunks=(rows_per_chunk, -1, -1, -1))[0]
    else:
        signal = file_reader(str(path), lazy=False)[0]

    metadata = _core_metadata_from_header(header)
    _calibrate_detector_axes(signal, header)
    scan = rosettasciio_signal_to_tem_data(signal, metadata, path, title=path.stem)
    if scan.kind != "4d_stem":
        raise ValueError(f"{path.name}: expected a 2-D scan of 2-D patterns, got axes "
                         f"{[(a.name, a.size, a.units) for a in scan.axes]}. "
                         "read_blo handles 2-D scans only.")
    return scan


def read_blo_stored_bright_field(path):
    """The virtual bright-field image stored by the ASTAR software in a .blo file, as TEMData (kind 'image')."""
    path = _check_blockfile(path)
    header = _read_header_with_rosettasciio(path)
    n_columns, n_rows = int(header["NX"]), int(header["NY"])
    # stored right after the header: one byte per scan position, scan row after scan row
    image = np.fromfile(path, dtype=np.uint8, count=n_rows * n_columns, offset=int(header["Data_offset_1"]))
    image = image.reshape(n_rows, n_columns)
    axes = [Axis("y", n_rows, float(header["SY"]), 0.0, "nm"),
            Axis("x", n_columns, float(header["SX"]), 0.0, "nm")]
    metadata = _core_metadata_from_header(header)
    metadata["signal_type"] = "image"
    metadata["detector"] = "ASTAR stored virtual bright field"
    return TEMData(data=image, axes=axes, kind="image", metadata=metadata,
                   original_metadata={"blockfile_header": header},
                   title=f"{path.stem} stored bright field", source_file=str(path))


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _check_blockfile(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "rb") as file:
        if file.read(6) != BLOCKFILE_SIGNATURE:
            raise ValueError(f"{path.name} is not an ASTAR blockfile: it does not start with 'IMGBLO'.")
    return path


def _frame_bytes(header):
    """Bytes of one stored pattern, including its 6-byte prefix."""
    return FRAME_PREFIX_BYTES + int(header["DP_SZ"]) ** 2


def _read_header_with_rosettasciio(path):
    """The header as rosettasciio reads it (a dict of numbers; the note text is under 'Note').

    Also checks that the file is complete (header size x frame size = file size).
    """
    header = file_reader(str(path), lazy=True)[0]["original_metadata"]["blockfile_header"]
    expected_bytes = int(header["Data_offset_2"]) + int(header["NX"]) * int(header["NY"]) * _frame_bytes(header)
    actual_bytes = path.stat().st_size
    if actual_bytes < expected_bytes:
        raise ValueError(f"{path.name} is incomplete: the header promises {expected_bytes} bytes "
                         f"({header['NY']} x {header['NX']} patterns) but the file has {actual_bytes}. "
                         "Copy it again from the original.")
    return header


def _calibrate_detector_axes(signal, header):
    """Replace rosettasciio's detector calibration (cm on the viewing screen) by 1/nm, in place.

    Leaves the axes in pixels when the header lacks the screen calibration, the
    camera length or the voltage.
    """
    screen_pixels_per_cm = float(header["SDP"]) / 100
    camera_length_cm = float(header["Camera_length"]) / 10 / 10      # stored as 10 x mm
    voltage_kv = float(header["Beam_energy"]) / 1000
    for axis in signal["axes"]:
        if axis["navigate"]:
            continue
        if screen_pixels_per_cm > 0 and camera_length_cm > 0 and voltage_kv > 0:
            pixel_on_screen_cm = 1 / screen_pixels_per_cm
            angle_mrad = pixel_on_screen_cm / camera_length_cm * 1000
            axis["scale"] = angle_mrad_to_reciprocal_nm(angle_mrad, voltage_kv)
            axis["units"] = "1/nm"
        else:
            axis["scale"], axis["units"] = 1.0, "px"
        axis["offset"] = 0.0


def _core_metadata_from_header(header):
    """The core metadata keys (+ precession_angle_mrad, scan_rotation_deg) from a blockfile header."""
    metadata = blank_core_metadata()
    volts = float(header["Beam_energy"])
    metadata["voltage_kV"] = volts / 1000 if volts else None
    metadata["signal_type"] = "diffraction"
    metadata["detector"] = "NanoMegas ASTAR external camera"
    camera_length_mm = float(header["Camera_length"]) / 10
    metadata["camera_length_mm"] = camera_length_mm if camera_length_mm else None
    metadata["acquisition_date_time"] = _serial_date_to_text(float(header["Acquisition_time"]))
    metadata["precession_angle_mrad"] = _precession_angle_mrad(header.get("Note", ""))
    metadata["scan_rotation_deg"] = float(header["Scan_rotation"]) / 100
    return metadata


def _serial_date_to_text(serial_days):
    """'2023-06-02 21:12:12' from a spreadsheet-style serial date (days since 1899-12-30), no time-zone shift."""
    if not serial_days:
        return None
    moment = datetime(1899, 12, 30) + timedelta(days=serial_days)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _precession_angle_mrad(note):
    """Precession angle (mrad) from the header note, e.g. 'Precession Angle = 0.375 degrees'; None if absent."""
    match = re.search(r"Precession\s+Angle\s*=\s*([-+0-9.eE]+)\s*(deg|degree|degrees|mrad)?", str(note), re.I)
    if not match:
        return None
    value = float(match.group(1))
    unit = (match.group(2) or "degrees").lower()
    return value if unit == "mrad" else math.radians(value) * 1000
