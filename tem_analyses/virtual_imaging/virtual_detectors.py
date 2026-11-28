"""
Virtual detectors for 4D-STEM / PED scans: a disk or a ring drawn on the
detector, given as a True/False mask with one value per detector pixel.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.blo import read_blo
    from tem_analyses.virtual_imaging.average_patterns import mean_diffraction_pattern
    from tem_analyses.virtual_imaging.virtual_detectors import disk_detector, ring_detector

    scan = read_blo(r"C:\\path\\to\\scan.blo")
    mean_pattern = mean_diffraction_pattern(scan)

    bright_field_disk = disk_detector(mean_pattern, radius=1.0)               # 1/nm, centred on the direct beam
    dark_field_ring = ring_detector(mean_pattern, inner_radius=3.0, outer_radius=20.0)
    print(bright_field_disk.sum(), "detector pixels inside the disk")

    spot_disk = disk_detector(mean_pattern, radius=0.8, center_pixel=(63.0, 86.0))   # around one spot

WHAT IT CALCULATES
  For every detector pixel, the distance from the centre: d = pixel size x
  sqrt((row - centre row)^2 + (column - centre column)^2), in the units of the
  detector axes (1/nm when the scan is calibrated, px when it is not). Then
    disk_detector    True where d <= radius
    ring_detector    True where inner_radius < d <= outer_radius
  so a disk of radius r and a ring from r outwards never share a pixel. These
  are the virtual bright-field, annular dark-field and dark-field detectors of
  Ophus, Microsc. Microanal. 25 (2019) 563, and of ASTAR virtual
  imaging (Rauch & Veron, Mater. Charact. 98 (2014) 1).

  The first argument is either the 4D scan or a single pattern (e.g. the mean
  pattern); only its detector grid and calibration are used, plus its pattern
  when the centre has to be found.

  The centre (center_pixel) is (row, column) on the detector, in PIXELS
  (fractions allowed), counted from 0 at the top-left pixel. When it is not
  given, the direct (undiffracted) beam is found in the mean pattern:
    1. smooth the pattern a little (Gaussian, 1 px) and find its bright disks:
       local maxima at least 25 % as bright as the brightest one (above the
       median background);
    2. take the bright disk NEAREST THE DETECTOR CENTRE (the microscope's
       descan alignment puts the undiffracted beam there; Ophus 2019);
    3. refine it to a fraction of a pixel: centre of mass of that disk above
       half of its height (the centre-of-mass estimate used for the direct
       beam in py4DSTEM, Savitzky et al., Microsc. Microanal. 27 (2021) 712).
  For a 4D scan the mean of 8 evenly spaced scan rows is used (a few seconds,
  even for an 11 GB file); pass the full mean pattern instead if you like.

NOTES
  - Why not simply "the brightest disk"? In a thick, bent crystal the MEAN
    pattern can have a Bragg disk brighter than the direct beam: in two of our
    four EMPAD brass scans the brightest disk is a Bragg disk (twice as bright as
    the direct beam in FC-111). Step 2 handles this; when the descan was not
    aligned, give center_pixel yourself.
  - A ring larger than the detector is cut off at the detector edge.
  - The pixel size comes from the scan's detector axes; for ASTAR files it is
    nominal (see tem_analyses/file_readers/blo.py), so radii in 1/nm are nominal too.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

from tem_analyses.virtual_imaging.average_patterns import _quick_mean_pattern

BRIGHT_DISK_FRACTION = 0.25          # a candidate direct beam is at least this bright, relative to the brightest disk
SMOOTHING_PX = 1.0                   # Gaussian smoothing before looking for disks


def disk_detector(data, radius, center_pixel=None):
    """True for every detector pixel within `radius` (units of the detector axes, 1/nm) of the centre.

    data:          the 4D scan or one diffraction pattern (TEMData).
    center_pixel:  (row, column) of the centre, in detector pixels; None = the direct beam, found automatically.
    """
    distance = _distance_from_centre(data, center_pixel)
    detector = distance <= radius
    _check_covers_some_pixels(detector, data, f"disk of radius {radius}")
    return detector


def ring_detector(data, inner_radius, outer_radius, center_pixel=None):
    """True for every detector pixel farther than inner_radius and at most outer_radius from the centre.

    Radii in the units of the detector axes (1/nm); center_pixel as for disk_detector.
    """
    if not 0 <= inner_radius < outer_radius:
        raise ValueError(f"Need 0 <= inner_radius < outer_radius; got {inner_radius} and {outer_radius}.")
    distance = _distance_from_centre(data, center_pixel)
    detector = (distance > inner_radius) & (distance <= outer_radius)
    _check_covers_some_pixels(detector, data, f"ring from {inner_radius} to {outer_radius}")
    return detector


# ------------------------------------------------------------------------------
# internal helpers, also used by virtual_images.py
# ------------------------------------------------------------------------------
def _distance_from_centre(data, center_pixel):
    """Distance of every detector pixel from the centre, in the units of the detector axes."""
    if center_pixel is None:
        center_pixel = _direct_beam_centre(data)
    centre_row, centre_column = float(center_pixel[0]), float(center_pixel[1])
    pixel_size, _ = data.pixel_size                    # the last two axes: ky, kx (must be square)
    rows, columns = np.indices(data.shape[-2:])
    return pixel_size * np.hypot(rows - centre_row, columns - centre_column)


def _check_covers_some_pixels(detector, data, what):
    if not detector.any():
        pixel_size, units = data.pixel_size
        raise ValueError(f"The {what} covers no detector pixel (one pixel = {pixel_size:.4g} {units}). "
                         "Use a larger radius, or check the centre.")


def _direct_beam_centre(data):
    """(row, column) of the direct beam in detector pixels, from the (quick) mean pattern."""
    if data.kind == "4d_stem":
        pattern = _quick_mean_pattern(data)
    else:
        pattern = np.asarray(data.data, dtype=np.float64)
    return _find_direct_beam(pattern)


def _find_direct_beam(pattern):
    """(row, column) of the bright disk nearest the detector centre, refined by its centre of mass."""
    smoothed = ndi.gaussian_filter(pattern, SMOOTHING_PX)
    background = np.median(smoothed)
    brightest = smoothed.max()
    if brightest <= background:
        raise ValueError("The pattern has no bright disk; give center_pixel yourself.")

    # 1. bright disks = local maxima at least BRIGHT_DISK_FRACTION as bright as the brightest one
    threshold = background + BRIGHT_DISK_FRACTION * (brightest - background)
    candidates = peak_local_max(smoothed, min_distance=2, threshold_abs=threshold, exclude_border=False)
    if len(candidates) == 0:
        candidates = np.array([np.unravel_index(np.argmax(smoothed), smoothed.shape)])

    # 2. the one nearest the detector centre
    detector_centre = (np.array(pattern.shape) - 1) / 2
    distances = np.hypot(candidates[:, 0] - detector_centre[0], candidates[:, 1] - detector_centre[1])
    peak_row, peak_column = candidates[np.argmin(distances)]

    # 3. centre of mass of that disk, using only the part above half its height
    half_height = background + 0.5 * (smoothed[peak_row, peak_column] - background)
    regions, _ = ndi.label(smoothed > half_height)
    disk = regions == regions[peak_row, peak_column]
    weights = np.where(disk, pattern - half_height, 0.0).clip(min=0.0)
    if weights.sum() <= 0:
        return float(peak_row), float(peak_column)
    centre_row, centre_column = ndi.center_of_mass(weights)
    return float(centre_row), float(centre_column)
