"""
Reader for .tif / .tiff images, with the pixel size when the file stores one
(ImageJ / Fiji TIFFs, TIFFs exported from Velox, and TIFFs saved by this
toolkit's image_export package).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.tif import read_tif

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    image = read_tif(DATA_DIR / "HAADF.tif")
    print(image.pixel_size)                                   # e.g. (1.6465, 'nm'), or (1.0, 'px')
    image = read_tif(DATA_DIR / "exported_from_DM.tif", pixel_size_nm=0.708)   # type it in if missing

WHAT YOU GET
  A TEMData of kind "image" with axes (y, x) in nm, or in px when the file has no
  calibration and you give none. pixel_size_nm, when given, replaces whatever the file says.
  Colour (RGB) files whose three channels are equal (grey images saved as colour, as
  Velox exports them) are turned into one grey channel; true colour images are kept as
  (y, x, 3) with kind "unknown".
  The microscope settings are mostly not stored in TIFFs; core metadata keys are then None.
  Everything the file holds is in .original_metadata.

NOTES
  - TIFFs exported from Velox or DigitalMicrograph with "Export as TIFF" are usually 8-bit
    DISPLAY images: contrast-stretched, possibly with a data bar burned in. Use the original
    .emd / .dm4 for anything quantitative.
  - TIFFs exported from DigitalMicrograph carry no standard pixel size: give pixel_size_nm.
  - Reading LZW-compressed TIFFs (DigitalMicrograph's export) needs the package `imagecodecs`.
"""

import logging
from pathlib import Path

import numpy as np
import tifffile
from rsciio.tiff import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import rosettasciio_signal_to_tem_data
from tem_analyses.file_readers.tem_data import Axis, blank_core_metadata


def read_tif(path, pixel_size_nm=None):
    """One .tif image as TEMData. pixel_size_nm: give it when the file has none (or to override it)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    rsciio_logger = logging.getLogger("rsciio")
    previous_level = rsciio_logger.level
    rsciio_logger.setLevel(logging.ERROR)
    try:
        signal = file_reader(str(path))[0]
    except ValueError as error:
        if "imagecodecs" in str(error):
            raise ImportError(f"{path.name} is LZW-compressed; reading it needs the package 'imagecodecs' "
                              "(install it under PyCharm -> Settings -> Python Interpreter).") from error
        raise
    finally:
        rsciio_logger.setLevel(previous_level)

    data = signal["data"]
    if data.dtype.names and set(data.dtype.names) >= {"R", "G", "B"}:     # colour stored per pixel
        red, green, blue = (np.asarray(data[c]) for c in ("R", "G", "B"))
        data = red if np.array_equal(red, green) and np.array_equal(red, blue) else np.stack([red, green, blue], -1)
        signal = dict(signal, data=data)
        if data.ndim == 3:
            signal["axes"] = list(signal["axes"]) + [{"name": "colour", "size": 3, "scale": 1, "offset": 0, "units": ""}]

    for axis in signal["axes"][:2]:               # ImageJ files: rosettasciio keeps the scale but may drop the unit
        if axis.get("units") in (None, "") and _imagej_unit(path):
            axis["units"] = _imagej_unit(path)
    image = rosettasciio_signal_to_tem_data(signal, blank_core_metadata(), path, title=path.stem)
    image.metadata["signal_type"] = "image"
    if pixel_size_nm is not None:                  # the user's value replaces the file's
        image.axes[0] = Axis("y", image.axes[0].size, float(pixel_size_nm), 0.0, "nm")
        image.axes[1] = Axis("x", image.axes[1].size, float(pixel_size_nm), 0.0, "nm")
        if image.data.ndim == 2:
            image.kind = "image"
    return image


def _imagej_unit(path):
    """The length unit written by ImageJ / Fiji (e.g. 'nm', 'micron'), or None."""
    with tifffile.TiffFile(path) as tif:
        unit = (tif.imagej_metadata or {}).get("unit")
    return {"micron": "µm", "\\u00B5m": "µm"}.get(unit, unit) if unit else None
