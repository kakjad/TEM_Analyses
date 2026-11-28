"""
Reader for FEI / Thermo TIA .ser files (images, diffraction patterns, spectra and
series of them), with the microscope settings from the matching .emi file.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.ser import read_ser

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    image = read_ser(DATA_DIR / "image_1.ser")     # its settings are read from image.emi if present
    print(image)

WHAT YOU GET
  A TEMData in the package units (nm, 1/nm, eV, s). TIA writes one .emi file (settings)
  and one or more .ser files (data) per acquisition: "name.emi" belongs to
  "name_1.ser", "name_2.ser", ... Keep them in the same folder.
  Core metadata, from the .emi file's ExperimentalDescription when present:
    voltage_kV              High tension (kV)
    tem_or_stem             Mode (contains "STEM" or "TEM")
    camera_length_mm        Camera length (m)
    magnification           Magnification (x)
    stage_alpha_tilt_deg    Stage A (deg)
    stage_beta_tilt_deg     Stage B (deg)
    microscope              Microscope
  Without the .emi file these are None; the calibration is still read from the .ser.

NOTES
  - TIA stores image rows from the bottom up; the image is turned the right way up here
    (as TIA displays it; checked against NCEM's ncempy reader).
  - A .ser file can hold a series (several images or spectra, e.g. a spectrum image or a
    time series); its kind is then "image_stack", "spectrum_image", ... or "unknown".
"""

import logging
from pathlib import Path

from rsciio.tia import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import get_nested_value, rosettasciio_signal_to_tem_data, to_float_or_none
from tem_analyses.file_readers.tem_data import blank_core_metadata


def read_ser(path, keep_on_disk=False):
    """A TIA .ser file as TEMData (settings from the matching .emi file when it is there)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    rsciio_logger = logging.getLogger("rsciio")
    previous_level = rsciio_logger.level
    rsciio_logger.setLevel(logging.ERROR)
    try:
        signal = _signal_with_emi_settings(path, keep_on_disk) or file_reader(str(path), lazy=keep_on_disk)[0]
    finally:
        rsciio_logger.setLevel(previous_level)

    description = get_nested_value(signal["original_metadata"], "ObjectInfo.ExperimentalDescription", {}) or {}
    # TIA labels look like "High tension_kV"; some tools write "High_tension_kV". Compare without spaces.
    simplified = {str(key).replace(" ", "_").lower(): value for key, value in dict(description).items()}
    look_up = lambda label: simplified.get(label.replace(" ", "_").lower())
    metadata = blank_core_metadata()
    metadata["voltage_kV"] = to_float_or_none(look_up("High tension_kV"))
    mode = look_up("Mode")
    if isinstance(mode, str) and mode:
        metadata["tem_or_stem"] = "STEM" if "STEM" in mode.upper() else "TEM"
    camera_length_m = to_float_or_none(look_up("Camera length_m"))
    metadata["camera_length_mm"] = camera_length_m * 1000 if camera_length_m else None
    metadata["magnification"] = to_float_or_none(look_up("Magnification_x"))
    metadata["stage_alpha_tilt_deg"] = to_float_or_none(look_up("Stage A_deg"))
    metadata["stage_beta_tilt_deg"] = to_float_or_none(look_up("Stage B_deg"))
    microscope = look_up("Microscope")
    metadata["microscope"] = microscope if isinstance(microscope, str) and microscope else None

    data = rosettasciio_signal_to_tem_data(signal, metadata, path, title=path.stem)
    if data.metadata["signal_type"] is None:
        data.metadata["signal_type"] = "diffraction" if "diffraction" in data.kind else data.kind
    return data


def _signal_with_emi_settings(ser_path, keep_on_disk):
    """Read `name_N.ser` through its `name.emi` (which holds the settings); None if there is no .emi."""
    stem, _, number = ser_path.stem.rpartition("_")
    emi_path = ser_path.with_name(stem + ".emi")
    if not (number.isdigit() and emi_path.exists()):
        return None
    signals = file_reader(str(emi_path), lazy=keep_on_disk)        # one per name_N.ser, in sorted order
    ser_files = sorted(ser_path.parent.glob(stem + "_[0-9].ser"))
    if ser_path in ser_files and len(signals) == len(ser_files):
        return signals[ser_files.index(ser_path)]
    return None
