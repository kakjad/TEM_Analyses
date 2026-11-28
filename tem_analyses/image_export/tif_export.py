"""
Save TEM images and diffraction patterns as calibrated TIFF files that Fiji /
ImageJ open with the correct scale, one by one or a whole folder at once.
Built on the user's own converter (emd_to_tiff.py), extended to every format
the toolkit reads.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.image_export.tif_export import save_tif_with_pixel_size, convert_folder_to_tif

    haadf = read_emd(r"C:\\path\\to\\stem.emd", detector="HAADF")
    save_tif_with_pixel_size(haadf, "results/HAADF.tif")                    # 8-bit, for any viewer
    save_tif_with_pixel_size(haadf, "results/HAADF_raw.tif", mode="lossless")   # the original numbers

    convert_folder_to_tif(r"C:\\path\\to\\data_folder", r"C:\\path\\to\\tiff_folder")   # every .emd / .dm3 / .dm4

TWO MODES
  mode="view" (default): 8-bit, contrast-stretched (the 0.5 % darkest and brightest pixels
      are clipped, like ImageJ's "Auto"), frames averaged into one image. Opens correctly in
      any program (Windows Photos, PowerPoint, a browser). NOT for quantitative work.
  mode="lossless": the original numbers, every frame kept. Velox's signed 16-bit counts
      are stored as unsigned 16-bit when none is negative (same values) and as 32-bit float
      otherwise (ImageJ has no signed 16-bit type). A display range is stored so Fiji opens
      the image looking right. Only scientific viewers show these well.

WHAT IS STORED
  - The pixel size as TIFF resolution tags plus ImageJ's unit, so Fiji shows the right scale
    with no "Set Scale": nm for pixels below 1 µm, µm above; 1/nm for diffraction patterns.
  - Next to every TIFF, a .json file with all settings (core metadata and the vendor's full
    record) and a "_conversion" entry saying exactly what was done to the pixels.

NOTES
  - The ImageJ calibration is read by Fiji/ImageJ and by tem_analyses.file_readers.tif.read_tif; other
    programs (Photoshop, Windows) ignore it.
  - On a slow USB hard drive, reading many large files can crawl; copy the folder to the
    computer's own disk first.
"""

import json
from pathlib import Path

import numpy as np
import tifffile

_FORBIDDEN_IN_FILE_NAMES = '<>:"/\\|?*'


def save_tif_with_pixel_size(data, path, mode="view"):
    """Save a TEMData image, diffraction pattern or stack as a calibrated TIFF (+ .json). Returns the TIFF path."""
    if mode not in ("view", "lossless"):
        raise ValueError("mode must be 'view' or 'lossless'")
    values = np.asarray(data.data)
    if values.ndim == 2:
        values = values[np.newaxis]                       # one frame
    elif values.ndim != 3 or data.kind not in ("image_stack", "diffraction_stack"):
        raise ValueError(f"Only images, diffraction patterns and their stacks can be saved as TIFF (got {data.kind}).")
    n_frames = values.shape[0]

    pixel_size, units = data.axes[-1].scale, data.axes[-1].units
    imagej_unit, pixel_in_unit = _imagej_unit_and_size(pixel_size, units)
    options = {"imagej": True, "metadata": {}}
    if imagej_unit:
        options["resolution"] = (1.0 / pixel_in_unit, 1.0 / pixel_in_unit)     # pixels per unit
        options["metadata"]["unit"] = imagej_unit
    conversion = {"mode": mode, "source_dtype": str(values.dtype), "source_frames": n_frames,
                  "pixel_size": pixel_in_unit if imagej_unit else None, "unit": imagej_unit}

    if mode == "view":
        image, low, high = _stretched_8bit(values)
        conversion.update(stretch_low=low, stretch_high=high, frames_averaged=n_frames > 1)
    else:
        image, conversion["stored_as"] = _lossless_dtype(values)
        low, high = np.percentile(image, [0.5, 99.5])
        options["metadata"].update(min=float(low), max=float(high))     # display only
        if n_frames > 1:
            options["metadata"]["axes"] = "TYX"
        else:
            image = image[0]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, image, **options)
    record = {"core_metadata": data.metadata, "source_file": data.source_file, "title": data.title,
              "vendor_metadata": data.original_metadata, "_conversion": conversion}
    path.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path


def convert_folder_to_tif(folder, output_folder=None, mode="view", overwrite=False, dry_run=False):
    """Convert every .emd / .dm3 / .dm4 in `folder` (and its subfolders) to calibrated TIFFs.

    output_folder: default <folder>_tiff next to it; the subfolder tree is copied.
    Each image dataset becomes <file>__<dataset>.tif (e.g. "scan__HAADF.tif"), or <file>.tif when
    the file holds one dataset named after the file (DigitalMicrograph).
    Returns a table of what was written, skipped or could not be read.
    """
    from tem_analyses.file_readers.dm import read_dm_all_datasets
    from tem_analyses.file_readers.emd import read_emd_all_datasets
    import pandas as pd

    folder = Path(folder)
    output_folder = Path(output_folder) if output_folder else folder.parent / f"{folder.name}_tiff"
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".emd", ".dm3", ".dm4"))
    rows = []
    for file in files:
        target_dir = output_folder / file.parent.relative_to(folder)
        try:
            if file.suffix.lower() == ".emd":       # view mode: frames are combined; lossless: all kept
                datasets = read_emd_all_datasets(file, sum_frames=(mode == "view"), keep_on_disk=True)
            else:
                datasets = read_dm_all_datasets(file, keep_on_disk=True)
        except Exception as error:
            rows.append({"file": str(file), "dataset": "", "result": f"could not be read: {error}"})
            continue
        for dataset in datasets:
            if dataset.kind not in ("image", "diffraction", "image_stack", "diffraction_stack"):
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"skipped ({dataset.kind})"})
                continue
            target = target_dir / output_file_name(file, dataset, ".tif")
            if target.exists() and not overwrite:
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"exists, skipped: {target}"})
            elif dry_run:
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"would write {target}"})
            else:
                save_tif_with_pixel_size(dataset, target, mode=mode)
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"written {target}"})
    return pd.DataFrame(rows, columns=["file", "dataset", "result"])


# ------------------------------------------------------------------------------
# internal helpers (from the user's emd_to_tiff.py)
# ------------------------------------------------------------------------------
def _imagej_unit_and_size(pixel_size, units):
    """(ImageJ unit, pixel size in that unit): nm below 1 µm, µm above; 1/nm for patterns."""
    if units == "nm":
        return ("nm", pixel_size) if pixel_size < 1000 else ("micron", pixel_size / 1000)
    if units == "1/nm":
        return "1/nm", pixel_size
    return None, None


def _stretched_8bit(frames, low_percent=0.5, high_percent=99.5):
    """Average the frames and map the 0.5th..99.5th percentile onto 0..255."""
    image = frames.astype(np.float32).mean(axis=0) if frames.shape[0] > 1 else frames[0].astype(np.float32)
    low, high = np.percentile(image, [low_percent, high_percent])
    if high <= low:                          # a flat image: avoid dividing by zero
        high = low + 1.0
    scaled = np.clip((image - low) / (high - low), 0.0, 1.0)
    return (scaled * 255.0 + 0.5).astype(np.uint8), float(low), float(high)


def _lossless_dtype(values):
    """The original numbers in a type ImageJ reads correctly (it has no signed 16-bit type)."""
    if values.dtype == np.int16:
        if values.min() >= 0:
            return values.astype(np.uint16), "int16 -> uint16 (no negative values; identical numbers)"
        return values.astype(np.float32), "int16 -> float32 (negative values present; identical numbers)"
    if values.dtype in (np.uint8, np.uint16, np.float32):
        return values, str(values.dtype)
    return values.astype(np.float32), f"{values.dtype} -> float32"


def _safe_name(text):
    """A text that Windows accepts as part of a file name."""
    cleaned = "".join("_" if character in _FORBIDDEN_IN_FILE_NAMES else character for character in str(text))
    return cleaned.strip().strip(".") or "unnamed"


def output_file_name(source_file, dataset, suffix):
    """'<file>__<dataset>.tif', or just '<file>.tif' when the dataset is named after the file (DigitalMicrograph)."""
    source_file = Path(source_file)
    if dataset.title in ("", source_file.stem):
        return source_file.stem + suffix
    return f"{source_file.stem}__{_safe_name(dataset.title)}{suffix}"
