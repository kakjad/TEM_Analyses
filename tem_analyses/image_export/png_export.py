"""
Save quick PNG copies of TEM images and diffraction patterns with a scale bar
burned in, at the image's own resolution (one image pixel = one PNG pixel), for
slides, notebooks and e-mails. For journal figures use shared_figures instead.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.image_export.png_export import save_png_with_scale_bar, convert_folder_to_png

    haadf = read_emd(r"C:\\path\\to\\stem.emd", detector="HAADF")
    save_png_with_scale_bar(haadf, "results/HAADF.png")

    convert_folder_to_png(r"C:\\path\\to\\data_folder", r"C:\\path\\to\\png_folder")   # every .emd / .dm3 / .dm4

WHAT IT DOES
  The image is contrast-stretched to 8 bit exactly as in tif_export's "view" mode (frames
  averaged, the 0.5 % darkest and brightest pixels clipped). Diffraction patterns are
  shown on a logarithmic scale so weak spots are visible. A scale bar with a 1-2-5 length
  (about a quarter of the image width) is drawn in the lower right: a white bar and label
  on a see-through dark box, in Times New Roman Bold, as in the journal figures.

NOTES
  - The PNG is for looking at, not for measuring: use the original file or a lossless TIFF.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tem_analyses.image_export.tif_export import _stretched_8bit, output_file_name
from tem_analyses.shared_figures.figures import nice_scale_bar_length

SCALE_BAR_FONT_FILE = "timesbd.ttf"         # Times New Roman Bold (Windows); falls back to PIL's own font


def save_png_with_scale_bar(data, path):
    """Save a TEMData image or diffraction pattern as an 8-bit PNG with a burned-in scale bar. Returns the path."""
    values = np.asarray(data.data, dtype=float)
    frames = values[np.newaxis] if values.ndim == 2 else values
    if "diffraction" in data.kind:
        frames = np.log1p(np.clip(frames - np.median(frames), 0, None))       # show weak spots
    image, _, _ = _stretched_8bit(frames)
    picture = Image.fromarray(image).convert("RGB")

    pixel_size, units = data.axes[-1].scale, data.axes[-1].units
    if units in ("nm", "1/nm"):
        _draw_scale_bar(picture, pixel_size, units)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path)
    return path


def convert_folder_to_png(folder, output_folder=None, overwrite=False):
    """PNG copies (with scale bars) of every image and pattern in the .emd / .dm3 / .dm4 files of `folder`.

    output_folder: default <folder>_png next to it; the subfolder tree is copied.
    Returns a table of what was written, skipped or could not be read.
    """
    from tem_analyses.file_readers.dm import read_dm_all_datasets
    from tem_analyses.file_readers.emd import read_emd_all_datasets
    import pandas as pd

    folder = Path(folder)
    output_folder = Path(output_folder) if output_folder else folder.parent / f"{folder.name}_png"
    rows = []
    for file in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".emd", ".dm3", ".dm4")):
        try:
            datasets = (read_emd_all_datasets(file, keep_on_disk=True) if file.suffix.lower() == ".emd"
                        else read_dm_all_datasets(file, keep_on_disk=True))
        except Exception as error:
            rows.append({"file": str(file), "dataset": "", "result": f"could not be read: {error}"})
            continue
        for dataset in datasets:
            if dataset.kind not in ("image", "diffraction"):
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"skipped ({dataset.kind})"})
                continue
            target = output_folder / file.parent.relative_to(folder) / output_file_name(file, dataset, ".png")
            if target.exists() and not overwrite:
                rows.append({"file": str(file), "dataset": dataset.title, "result": f"exists, skipped: {target}"})
                continue
            save_png_with_scale_bar(dataset, target)
            rows.append({"file": str(file), "dataset": dataset.title, "result": f"written {target}"})
    return pd.DataFrame(rows, columns=["file", "dataset", "result"])


def _draw_scale_bar(picture, pixel_size, units):
    """White bar + label on a see-through dark box, lower right, sized to the image."""
    width, height = picture.size
    length = nice_scale_bar_length(width * pixel_size)
    bar_px = int(round(length / pixel_size))
    if units == "nm" and length >= 1000:
        label = f"{length / 1000:g} µm"
    else:
        label = f"{length:g} nm⁻¹" if units == "1/nm" else f"{length:g} nm"
    font_px = max(12, width // 28)
    try:
        font = ImageFont.truetype(SCALE_BAR_FONT_FILE, font_px)
    except OSError:
        font = ImageFont.load_default()
    margin, bar_height = width // 40, max(3, height // 120)
    text_width, text_height = ImageDraw.Draw(picture).textbbox((0, 0), label, font=font)[2:]
    box_width = max(bar_px, text_width) + 2 * margin
    box_height = text_height + bar_height + 3 * margin // 2
    left, top = width - box_width - margin, height - box_height - margin

    overlay = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([left, top, left + box_width, top + box_height], fill=(0, 0, 0, 140))
    centre = left + box_width // 2
    draw.text((centre - text_width // 2, top + margin // 2), label, font=font, fill=(255, 255, 255, 255))
    bar_top = top + box_height - margin // 2 - bar_height
    draw.rectangle([centre - bar_px // 2, bar_top, centre + bar_px // 2, bar_top + bar_height], fill=(255, 255, 255, 255))
    picture.paste(Image.alpha_composite(picture.convert("RGBA"), overlay).convert("RGB"))
