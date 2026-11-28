"""
Small helpers shared by the haadf_layers modules (not meant to be called from main.py):
the numbers and the pixel size of a TEMData image, the vertical intensity-gradient map,
smoothing of a traced line, and the empty "interface" record that every function returns.

AN INTERFACE (what trace_interface, cap_interface and interfaces_from_element_map return)
  A dict with one entry per image column where the interface was looked for:
    "column_px"     the image column (whole pixels)
    "row_px"        the depth of the interface in that column (image rows, may be fractional)
    "x_nm", "y_nm"  the same in nm: column x pixel size, row x pixel size, measured from the
                    centre of the top-left pixel of the image (row 0 = 0 nm)
    "defined"       True where the method found the interface itself; False where it was only
                    continued from its neighbours (drawn dashed, left out of thicknesses)
    "pixel_size_nm" pixel size of the image the interface belongs to
    "found_by"      a few words on how it was found (for figure legends and reports)
"""

import numpy as np
from scipy import ndimage

# the vertical-gradient map of the paper (fig6_haadf.py, mstk/haadf.py gradient_map), in pixels
IMAGE_SMOOTHING_PX = 12          # Gaussian smoothing of the whole image before the gradient
DEPTH_SMOOTHING_PX = 10          # extra Gaussian smoothing along the depth (y) before the gradient
GRADIENT_SMOOTHING_PX = 6        # Gaussian smoothing of |dI/dy| along the depth


def image_values(image):
    """The numbers of a TEMData image (or a plain 2-D array) as a float array."""
    values = image.data if hasattr(image, "axes") else image
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"Need one 2-D image; got shape {values.shape}. For a colour TIFF, "
                         "convert it to grey first (see layer_thickness.py NOTES).")
    return values


def pixel_size_nm(image):
    """Pixel size (nm) of a TEMData image, with a clear message when the image has no calibration."""
    if not hasattr(image, "axes"):
        raise TypeError("Need a TEMData image (from a reader in file_readers), which knows its pixel size.")
    size, units = image.pixel_size
    if units != "nm":
        raise ValueError(f"The image '{image.title}' is calibrated in '{units}', not nm. For a TIFF without a "
                         "calibration use read_tif(path, pixel_size_nm=...).")
    return float(size)


def vertical_gradient_map(values, image_smoothing_px=IMAGE_SMOOTHING_PX, depth_smoothing_px=DEPTH_SMOOTHING_PX,
                          gradient_smoothing_px=GRADIENT_SMOOTHING_PX):
    """|dI/dy| of the smoothed image, smoothed again along y: large where the brightness changes with depth."""
    smoothed = ndimage.gaussian_filter(values, image_smoothing_px)
    smoothed = ndimage.gaussian_filter1d(smoothed, depth_smoothing_px, axis=0)
    gradient = np.abs(np.gradient(smoothed, axis=0))             # change of brightness from one row to the next
    return ndimage.gaussian_filter1d(gradient, gradient_smoothing_px, axis=0)


def smooth_line(rows, median_window, smoothing_sigma):
    """Median filter, then Gaussian filter, along a traced line (both in columns of the trace).

    The median removes single columns that jumped to a grain or particle edge; the Gaussian
    then smooths the steps. At the ends the nearest value is repeated.
    """
    rows = np.asarray(rows, dtype=float)
    if median_window and median_window > 1:
        rows = ndimage.median_filter(rows, size=median_window, mode="nearest")
    if smoothing_sigma and smoothing_sigma > 0:
        rows = ndimage.gaussian_filter1d(rows, smoothing_sigma, mode="nearest")
    return rows


def search_columns(values, column_step_px, edge_margin_px):
    """The image columns at which interfaces are looked for: every column_step_px, edge_margin_px from the sides."""
    return np.arange(edge_margin_px, values.shape[1] - edge_margin_px, column_step_px)


def make_interface(columns, rows, pixel_size, found_by, defined=None):
    """The interface record described at the top of this file."""
    columns = np.asarray(columns, dtype=int)
    rows = np.asarray(rows, dtype=float)
    defined = np.ones(len(columns), dtype=bool) if defined is None else np.asarray(defined, dtype=bool)
    return {"column_px": columns, "row_px": rows, "x_nm": columns * pixel_size, "y_nm": rows * pixel_size,
            "defined": defined, "pixel_size_nm": float(pixel_size), "found_by": found_by}
