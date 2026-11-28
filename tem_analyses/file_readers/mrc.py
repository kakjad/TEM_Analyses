"""
Reader for .mrc files (images and image stacks, e.g. from FEI/Thermo EPU,
SerialEM, tomography and movie-mode cameras).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.mrc import read_mrc

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    stack = read_mrc(DATA_DIR / "movie.mrc")
    print(stack)                              # kind "image_stack" (frame, y, x) or "image" (y, x)

WHAT YOU GET
  A TEMData in the package units (nm). The pixel size comes from the MRC header
  (stored in Å there) or, in FEI files, from the FEI extended header (stored in m).
  Core metadata (FEI extended header only; plain MRC files do not store it):
    voltage_kV               ht (V)
    stage_alpha_tilt_deg     a_tilt
    stage_beta_tilt_deg      b_tilt
    exposure_time_s          exp_time
    magnification            magnification
  Everything else is in .original_metadata.

NOTES
  - A file with frames is read as a stack (kind "image_stack"); sum or average the frames
    yourself if needed, e.g. stack.data.sum(axis=0).
  - keep_on_disk=True reads the numbers only when they are used (large movies).
"""

import logging
from pathlib import Path

from rsciio.mrc import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import get_nested_value, rosettasciio_signal_to_tem_data, to_float_or_none
from tem_analyses.file_readers.tem_data import blank_core_metadata


def read_mrc(path, keep_on_disk=False):
    """An .mrc image or image stack as TEMData."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    rsciio_logger = logging.getLogger("rsciio")
    previous_level = rsciio_logger.level
    rsciio_logger.setLevel(logging.ERROR)
    try:
        signal = file_reader(str(path), lazy=keep_on_disk)[0]
    finally:
        rsciio_logger.setLevel(previous_level)

    metadata = blank_core_metadata()
    first = lambda key: _first_value(get_nested_value(signal["original_metadata"], f"fei_header.{key}"))
    volts = to_float_or_none(first("ht"))
    metadata["voltage_kV"] = volts / 1000 if volts else None
    metadata["stage_alpha_tilt_deg"] = to_float_or_none(first("a_tilt"))
    metadata["stage_beta_tilt_deg"] = to_float_or_none(first("b_tilt"))
    metadata["exposure_time_s"] = to_float_or_none(first("exp_time"))
    metadata["magnification"] = to_float_or_none(first("magnification"))

    image = rosettasciio_signal_to_tem_data(signal, metadata, path, title=path.stem)
    image.metadata["signal_type"] = "diffraction" if "diffraction" in image.kind else "image"
    if image.kind.endswith("_stack"):
        image.metadata["number_of_frames"] = image.shape[0]
    return image


def _first_value(value):
    """FEI headers store one value per frame; use the first frame's value."""
    try:
        return value[0] if hasattr(value, "__len__") and not isinstance(value, str) and len(value) else value
    except TypeError:
        return value
