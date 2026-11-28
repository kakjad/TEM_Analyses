"""
Reader for EMPAD 4D-STEM scans (Electron Microscope Pixel Array Detector, as
sold by Thermo Fisher; acquisition software v1.2.2 on our Spectra 300): one
128 x 128 diffraction pattern for every position of the probe.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.empad import read_empad

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    scan = read_empad(DATA_DIR / "a-brass-FC-C-110.xml")     # the .xml; the .raw must sit next to it
    print(scan)                                               # kind 4d_stem, shape (100, 100, 128, 128)
    print(scan.get_axis("scan_x").scale)                      # scan step (nm)
    pattern = scan.data[10, 20].compute()                     # the pattern at scan row 10, column 20

WHAT YOU GET
  A TEMData of kind "4d_stem" with axes (scan_y, scan_x, ky, kx):
    scan_y, scan_x   scan step in nm (see NOTES for how it is worked out)
    ky, kx           detector pixels (px): EMPAD software v1.2.2 stores NO
                     diffraction calibration. Older files that store one
                     ("calibrated_pixelsize") come out in 1/nm.
  The numbers are read with rosettasciio's EMPAD reader. With keep_on_disk=True
  (the default) nothing is loaded: .data is a dask array, read a few scan rows at
  a time when used.

  File layout (checked against our own reader in the tests): the .raw holds one
  frame per probe position, scan row after scan row; each frame is 130 rows x
  128 columns of little-endian float32. Rows 0-127 are the detector; rows 128-129
  are bookkeeping (row 129, column 1 is the frame number, counting 0-4095 and then
  starting again) and are dropped. The
  values are the EMPAD software's processed counts (dark-subtracted and
  gain-corrected), so they are floats and can be slightly negative.

  Core metadata, from the .xml:
    voltage_kV              iom_measurements/high_voltage (V)
    tem_or_stem             "STEM" when iom_measurements/is_column_in_stem_mode is True
    signal_type             "diffraction"
    detector                "EMPAD"
    exposure_time_s         exposure_time, per pattern (the file gives no unit; read as ms,
                            since the EMPAD records about 1000 patterns per second)
    dwell_time_s            the same: one pattern per probe position
    camera_length_mm        iom_measurements/nominal_camera_length (m) - a LABEL, see NOTES
    acquisition_date_time   timestamp, as the EMPAD computer wrote it
  Everything else is in .original_metadata["root"].

NOTES
  - Scan step. The .xml stores full_scan_field_of_view = (microscope field of
    view) x scale_factor (0.72). rosettasciio takes the step as
        field of view / scale_factor / (number of scan points along the longer side)
    i.e. 1.0 nm for our 100 x 100 scans, NOT 0.72 nm. Checked on our data by
    matching the EMPAD virtual images to Velox HAADF images of the same area
    taken at the same magnification (100 nm field): best match when the EMPAD
    scan covers 96-98 % of the Velox field, no match at 72 %. Older notes that
    give a 0.72 nm step are 28 % too small. Files with scan_size other than 1.0
    have not been checked (none of ours).
  - nominal_camera_length is the projector setting, not the camera length at the
    EMPAD: the Bragg spots of our brass scans imply about 0.42 m for the
    "0.864 m" setting. That is why the detector stays in pixels here; calibrate
    against a known crystal (diffraction_calibration package).
  - The .xml may say "acquire 100 x 100" while the file holds the 50 x 50
    "search" scan; the scan size is taken from the .raw file name
    (scan_x50_y50.raw), which is what the file really holds.
"""

from pathlib import Path

from rsciio.empad import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import get_nested_value, rosettasciio_signal_to_tem_data, to_float_or_none
from tem_analyses.file_readers.tem_data import blank_core_metadata

FRAME_ROWS_IN_FILE = 130                   # 128 detector rows + 2 bookkeeping rows
DETECTOR_PIXELS = 128
BYTES_PER_VALUE = 4                        # float32


def read_empad(xml_path, keep_on_disk=True):
    """An EMPAD scan (.xml + .raw) as TEMData of kind '4d_stem' (axes scan_y, scan_x, ky, kx).

    xml_path:      the .xml file the EMPAD software wrote; the .raw file must be in the same folder.
    keep_on_disk:  True (default) reads the patterns only when they are used;
                   False loads the whole file into memory.
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(xml_path)
    if xml_path.suffix.lower() != ".xml":
        raise ValueError(f"{xml_path.name}: give the .xml file of the EMPAD scan, not the .raw file.")
    signal = file_reader(str(xml_path), lazy=True)[0]       # reads nothing yet: lets us check the file size first
    _check_raw_file_size(xml_path, signal)
    if not keep_on_disk:
        signal = file_reader(str(xml_path), lazy=False)[0]

    record = signal["original_metadata"].get("root", {})
    scan = rosettasciio_signal_to_tem_data(signal, _core_metadata_from_xml(record), xml_path,
                                           title=record.get("name") or xml_path.stem)
    if scan.kind != "4d_stem":
        raise ValueError(f"{xml_path.name}: expected a 2-D scan of 2-D patterns, got axes "
                         f"{[(a.name, a.size, a.units) for a in scan.axes]}. "
                         "read_empad handles 2-D scans only (not EMPAD image series).")
    return scan


def _check_raw_file_size(xml_path, signal):
    """The .raw must hold exactly (scan points) x 130 x 128 float32 values."""
    raw_name = get_nested_value(signal["original_metadata"], "root.raw_file.filename")
    raw_path = xml_path.parent / str(raw_name)
    n_scan_points = 1
    for axis in signal["axes"]:
        if axis["navigate"]:
            n_scan_points *= axis["size"]
    expected_bytes = n_scan_points * FRAME_ROWS_IN_FILE * DETECTOR_PIXELS * BYTES_PER_VALUE
    actual_bytes = raw_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{raw_path.name}: {actual_bytes} bytes, but {n_scan_points} frames of "
                         f"130 x 128 float32 need {expected_bytes}. The file is incomplete or not an EMPAD scan.")


def _core_metadata_from_xml(record):
    """The core metadata keys from the EMPAD .xml (as rosettasciio turns it into a dict)."""
    def get(key):
        return get_nested_value(record, key)

    metadata = blank_core_metadata()
    volts = to_float_or_none(get("iom_measurements.high_voltage"))
    metadata["voltage_kV"] = volts / 1000 if volts else None
    stem_mode = get("iom_measurements.is_column_in_stem_mode")
    if stem_mode is not None:
        metadata["tem_or_stem"] = "STEM" if str(stem_mode).strip().lower() == "true" else "TEM"
    metadata["signal_type"] = "diffraction"
    metadata["detector"] = "EMPAD"
    exposure_ms = to_float_or_none(get("exposure_time"))
    if exposure_ms is not None:
        metadata["exposure_time_s"] = exposure_ms / 1000
        metadata["dwell_time_s"] = exposure_ms / 1000
    camera_length_m = to_float_or_none(get("iom_measurements.nominal_camera_length"))
    metadata["camera_length_mm"] = camera_length_m * 1000 if camera_length_m else None
    date_time = get("timestamp.isoformat")
    metadata["acquisition_date_time"] = str(date_time).replace("T", " ") if date_time else None
    return metadata
