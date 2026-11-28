"""
Virtual images from a 4D-STEM / PED scan: bright field, annular dark field and
dark field from one diffraction spot, made by adding up, for every scan
position, the pattern pixels inside a virtual detector.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.blo import read_blo
    from tem_analyses.virtual_imaging.average_patterns import mean_diffraction_pattern
    from tem_analyses.virtual_imaging.virtual_images import (save_virtual_image_figure, virtual_annular_dark_field,
                                                virtual_bright_field, virtual_dark_field)

    scan = read_blo(r"C:\\path\\to\\scan.blo")
    mean_pattern = mean_diffraction_pattern(scan)                  # to see where to put the detectors

    bright_field = virtual_bright_field(scan, radius=1.0)          # 1/nm; warns on ASTAR data (saturated beam, see NOTES)
    dark_field = virtual_annular_dark_field(scan, inner_radius=3.0, outer_radius=20.0)
    spot_image = virtual_dark_field(scan, spot_position=(63.0, 86.0), radius=0.8)   # spot at row 63, column 86

    save_virtual_image_figure(bright_field, r"C:\\path\\to\\results\\virtual_bright_field", pattern=mean_pattern)
    print(bright_field.metadata["virtual_detector"])               # which detector was used

WHAT IT CALCULATES
  For every scan position (row, column):
      virtual image(row, column) = sum of pattern(row, column, ky, kx) over the detector pixels
  (Ophus, Microsc. Microanal. 25 (2019) 563, "virtual detectors"; for PED / ASTAR
  data Rauch & Veron, Mater. Charact. 98 (2014) 1). The detectors are those of
  virtual_detectors.py:
    virtual_bright_field         a disk around the direct beam: thick or strongly
                                 diffracting areas are dark, holes bright
    virtual_annular_dark_field   a ring around the direct beam, outside it:
                                 diffracting areas are bright (diffraction contrast,
                                 not the atomic-number contrast of a HAADF detector)
    virtual_dark_field           a disk around one diffraction spot: bright where the
                                 crystal sends intensity into that spot (one grain or
                                 one twin variant)
    virtual_image_from_detector  any True/False mask you made yourself
  Radii are in the units of the detector axes (1/nm when calibrated, px when not);
  centres and spot positions are (row, column) on the detector in pixels. With
  center_pixel=None the direct beam is found automatically (see virtual_detectors.py).

  The result is a TEMData "image" (axes y, x in nm, the scan step), so
  save_image_figure and save_map_figure work on it. Two extra metadata keys
  record the detector: "virtual_detector" (text) and "virtual_detector_mask"
  (the True/False mask).

NOTES
  - Each call reads the whole file once, a few scan rows at a time (about 64 MB),
    so even an 11 GB file never has to fit in memory (extra memory used: about
    0.15 GB). Measured per call: 25-70 s for a 3.3-4.1 GB .blo on the G: backup
    disk (faster when the file was read recently), 16-30 s for the 11.5 GB
    Accalia .blo on the internal disk, 1 s for an EMPAD scan. The HOW TO USE
    example above (4 passes over a 3.3 GB file) took 6 minutes from G:.
  - Check against the EMPAD software: with the same detectors, these functions
    reproduce the software's own virtual images (scan_roi*.tif) to float32
    rounding (largest difference 5e-8 of the value), in all four brass scans.
  - ASTAR (.blo) patterns are 8-bit, and the direct beam is SATURATED (255) in
    almost every pattern (98 % of the positions of our Z30 UNP map; the
    saturated core is only about 2 px across). A saturated pixel cannot get
    brighter, so a virtual bright field from these patterns cannot follow the
    transmitted intensity: what still varies inside the disk is the halo
    around the core (diffuse and inelastic scattering, stronger in thicker
    areas). Our virtual bright field is therefore ANTI-correlated with the
    bright-field image ASTAR stores in the file (Pearson r = -0.42 to -0.70 on
    Z30 UNP for radii 1-3 1/nm; -0.29 on Z30 SP and -0.11 on the 11 GB Accalia
    map at 1 1/nm) and looks like a low-angle dark field. For a
    bright-field image of ASTAR data use read_blo_stored_bright_field (made by
    the ASTAR software during the scan); virtual dark fields and annular dark
    fields are hardly affected (on Z30 UNP a Bragg-spot pixel inside a 3-20 1/nm
    ring is saturated at 3 % of the positions). The functions here warn when
    more than 1 % of the scan positions have a saturated detector pixel, and
    "virtual_detector" says how many.
    EMPAD patterns (32-bit, huge dynamic range) do not have this problem.
  - PED patterns are precessed: the "direct beam" is the time-average of the
    precessing beam, and virtual images show less diffraction contrast than
    conventional (non-precessed) ones.
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from tem_analyses.file_readers.tem_data import Axis
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif, save_image_figure
from tem_analyses.shared_figures.journal_style import IMAGE_COLORMAP, NO_DATA_GREY, PANEL_SIZE_IN, apply_journal_style
from tem_analyses.virtual_imaging.average_patterns import _blocks_of_scan_rows, _check_is_scan
from tem_analyses.virtual_imaging.virtual_detectors import _direct_beam_centre, disk_detector, ring_detector

DETECTOR_OUTLINE_COLOR = "#67A9CF"         # light blue: visible on a dark diffraction pattern (never orange)
SATURATION_WARNING_PERCENT = 1.0           # warn when more scan positions than this have a saturated detector pixel


def virtual_bright_field(scan, radius, center_pixel=None):
    """Virtual bright-field image: each pattern summed over a disk of `radius` (1/nm) around the direct beam."""
    _check_is_scan(scan)
    center_pixel = _direct_beam_centre(scan) if center_pixel is None else center_pixel
    detector = disk_detector(scan, radius, center_pixel)
    description = f"disk, radius {radius:g} {_detector_units(scan)}, centre {_pixel_text(center_pixel)}"
    return _virtual_image(scan, detector, "virtual bright field", description)


def virtual_annular_dark_field(scan, inner_radius, outer_radius, center_pixel=None):
    """Virtual annular dark-field image: each pattern summed over a ring (radii in 1/nm) around the direct beam."""
    _check_is_scan(scan)
    center_pixel = _direct_beam_centre(scan) if center_pixel is None else center_pixel
    detector = ring_detector(scan, inner_radius, outer_radius, center_pixel)
    units = _detector_units(scan)
    description = (f"ring, radii {inner_radius:g} to {outer_radius:g} {units}, "
                   f"centre {_pixel_text(center_pixel)}")
    return _virtual_image(scan, detector, "virtual annular dark field", description)


def virtual_dark_field(scan, spot_position, radius):
    """Virtual dark-field image: each pattern summed over a disk of `radius` (1/nm) around one diffraction spot.

    spot_position:  (row, column) of the spot on the detector, in pixels.
    """
    _check_is_scan(scan)
    detector = disk_detector(scan, radius, spot_position)
    description = f"disk, radius {radius:g} {_detector_units(scan)}, centre {_pixel_text(spot_position)}"
    return _virtual_image(scan, detector, "virtual dark field", description)


def virtual_image_from_detector(scan, detector, description="own detector"):
    """Virtual image for any detector: a True/False mask of the detector's shape (ky, kx)."""
    _check_is_scan(scan)
    detector = np.asarray(detector, dtype=bool)
    if detector.shape != scan.shape[2:]:
        raise ValueError(f"The detector mask has shape {detector.shape}; the patterns have shape {scan.shape[2:]}.")
    return _virtual_image(scan, detector, "virtual image", description)


def save_virtual_image_figure(virtual_image, path, pattern=None, title=None):
    """Save a virtual image as a journal-ready figure (PNG + TIFF), with scale bar.

    pattern:  a diffraction pattern (e.g. the mean pattern); when given, a second
              figure <path>_detector shows it with the virtual detector outlined.
    Returns the list of files written.
    """
    written = save_image_figure(virtual_image, path, title=title)
    if pattern is not None:
        detector = virtual_image.metadata.get("virtual_detector_mask")
        if detector is None:
            raise ValueError("This image has no 'virtual_detector_mask' in its metadata; "
                             "was it made with tem_analyses.virtual_imaging.virtual_images?")
        written += _save_detector_on_pattern_figure(pattern, detector, _path_with_suffix(path, "_detector"))
    return written


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _virtual_image(scan, detector, name, description):
    """Sum every pattern over the detector pixels, reading the scan a few rows at a time.

    For integer data (8-bit ASTAR patterns) it also counts the scan positions where a
    detector pixel sits at the largest possible value (saturated), and warns.
    """
    image = np.zeros(scan.shape[:2], dtype=np.float64)
    is_integer = np.issubdtype(scan.data.dtype, np.integer)
    largest_value = np.iinfo(scan.data.dtype).max if is_integer else None
    saturated_positions = 0
    for first_row, block in _blocks_of_scan_rows(scan):
        # block[..., detector] keeps only the detector pixels: shape (rows, columns, pixels in detector)
        detector_pixels = block[..., detector]
        image[first_row:first_row + len(block)] = detector_pixels.sum(axis=-1, dtype=np.float64)
        if is_integer:
            saturated_positions += np.count_nonzero((detector_pixels == largest_value).any(axis=-1))

    saturated_percent = 100 * saturated_positions / image.size
    if saturated_positions:
        description += (f"; at {saturated_percent:.1f} % of scan positions a detector pixel is saturated "
                        f"(= {largest_value})")
    if saturated_percent > SATURATION_WARNING_PERCENT:
        message = (f"{scan.title} {name}: at {saturated_percent:.0f} % of the scan positions some detector "
                   f"pixels are saturated (value {largest_value}, the largest the file can hold), so the image "
                   "under-reports the intensity there.")
        if name == "virtual bright field":
            message += (" With a saturated direct beam (ASTAR data) a bright-field disk mostly measures the halo "
                        "around the beam, not the transmitted beam (see NOTES in tem_analyses/virtual_imaging/virtual_images.py).")
        warnings.warn(message, stacklevel=3)

    scan_y, scan_x = scan.axes[0], scan.axes[1]
    axes = [Axis("y", scan_y.size, scan_y.scale, scan_y.offset, scan_y.units),
            Axis("x", scan_x.size, scan_x.scale, scan_x.offset, scan_x.units)]
    result = scan.copy_with_new_data(image, axes=axes, kind="image", title=f"{scan.title} {name}")
    result.metadata["signal_type"] = "image"
    result.metadata["virtual_detector"] = f"{name}: {description}"
    result.metadata["virtual_detector_mask"] = detector
    return result


def _detector_units(scan):
    return scan.axes[-1].units


def _pixel_text(position):
    return f"(row {float(position[0]):.2f}, column {float(position[1]):.2f}) px"


def _path_with_suffix(path, suffix):
    """C:/results/vbf.png -> C:/results/vbf_detector (the saving function adds .png and .tif)."""
    path = Path(path)
    stem = path.with_suffix("") if path.suffix.lower() in (".png", ".tif", ".tiff") else path
    return stem.parent / (stem.name + suffix)


def _save_detector_on_pattern_figure(pattern, detector, path):
    """The pattern (log scale, grey) with the detector's outline drawn on it."""
    values = np.asarray(pattern.data, dtype=float)
    if values.shape != detector.shape:
        raise ValueError(f"The pattern has shape {values.shape} but the detector {detector.shape}.")
    apply_journal_style()
    pixel_size, units = pattern.pixel_size
    n_rows, n_columns = values.shape
    width, height = n_columns * pixel_size, n_rows * pixel_size

    positive = values[values > 0]
    low, high = np.percentile(positive, [0.5, 99.5]) if positive.size else (1e-12, 1.0)
    colormap = plt.get_cmap(IMAGE_COLORMAP).copy()
    colormap.set_bad(NO_DATA_GREY)
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * n_rows / n_columns + 0.15))
    ax.imshow(np.where(values > 0, values, np.nan), cmap=colormap, norm=LogNorm(vmin=max(low, 1e-12), vmax=high),
              extent=[0, width, height, 0], interpolation="nearest")
    # the outline runs half-way between detector pixels inside and outside the detector
    column_centres = (np.arange(n_columns) + 0.5) * pixel_size
    row_centres = (np.arange(n_rows) + 0.5) * pixel_size
    ax.contour(column_centres, row_centres, detector.astype(float), levels=[0.5],
               colors=[DETECTOR_OUTLINE_COLOR], linewidths=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()
    add_scale_bar(ax, width, units)
    return save_figure_png_and_tif(fig, path)
