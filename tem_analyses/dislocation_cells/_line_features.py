"""
Internal image steps shared by the dislocation_cells modules (not meant to be
called directly; use cell_walls.py, cell_size.py and wall_profiles.py).

Ported from the AM IN625 surface-integrity analysis (tem/cells.py and
tem/walls.py), with the project-specific values turned into arguments.
All lengths are in nm; `pixel_size_nm` is the size of one pixel of the array
being processed (after block averaging).
"""

import numpy as np
from scipy import ndimage
from skimage import filters, measure, morphology

from tem_analyses.file_readers.tem_data import Axis

ROBUST_SIGMA_PER_MAD = 1.4826     # standard deviation = 1.4826 x median absolute deviation (normal noise)
BACKGROUND_NM = 300.0             # Gaussian width of the background / local-contrast normalisation
DARK_BAND_DEPTH = 1.0             # "dark" = smoothed flattened image below -1 local standard deviation
TANGLE_WINDOW_NM = 100.0          # Gaussian window for the local wall-line length per area
TEST_LINE_ANGLES_DEG = (0, 45, 90, 135)


# ------------------------------------------------------------------------------
# block averaging (working resolution)
# ------------------------------------------------------------------------------
def binning_factor(pixel_size_nm, working_pixel_size_nm):
    """Whole number of pixels to average along each axis to come close to the working pixel size."""
    return max(1, int(round(working_pixel_size_nm / pixel_size_nm)))


def block_average_array(values, factor):
    """Average non-overlapping factor x factor blocks (the last rows / columns that do not fill a block are dropped)."""
    values = np.asarray(values, dtype=float)
    if factor == 1:
        return values.copy()
    n_rows = (values.shape[0] // factor) * factor
    n_cols = (values.shape[1] // factor) * factor
    blocks = values[:n_rows, :n_cols].reshape(n_rows // factor, factor, n_cols // factor, factor)
    return blocks.mean(axis=(1, 3))


def block_average_image(image, factor):
    """A TEMData image block-averaged by `factor`; the axes get the larger pixel size."""
    binned = block_average_array(image.data, factor)
    axes = []
    for axis, size in zip(image.axes, binned.shape):
        # the centre of the first block sits (factor - 1) / 2 old pixels further in
        axes.append(Axis(axis.name, size, axis.scale * factor, axis.offset + 0.5 * (factor - 1) * axis.scale, axis.units))
    title = image.title if factor == 1 else f"{image.title} (block-averaged {factor} x {factor})"
    return image.copy_with_new_data(binned, axes=axes, title=title)


def check_bright_field_image(image):
    """Stop with a clear message unless `image` is one 2-D TEMData image calibrated in nm."""
    if not hasattr(image, "axes") or not hasattr(image, "kind"):
        raise TypeError("Pass the TEMData from a reader (e.g. read_dm), not a bare array.")
    if image.kind != "image" or np.ndim(image.data) != 2:
        raise ValueError(f"Needs one 2-D bright-field image; got kind '{image.kind}' with shape {image.shape}.")
    size, units = image.pixel_size
    if units != "nm":
        raise ValueError(f"The image is calibrated in '{units}', not nm: cell sizes need a calibrated image.")
    return float(size)


def image_matching_mask(image, mask):
    """The image block-averaged to the size of `mask` (masks from find_cell_walls are at the working resolution)."""
    check_bright_field_image(image)
    mask = np.asarray(mask)
    factor = image.shape[1] // mask.shape[1]
    working = block_average_image(image, max(1, factor))
    if working.shape != mask.shape:
        raise ValueError(f"The mask ({mask.shape}) does not match the image ({image.shape}) or a block-averaged copy "
                         f"of it ({working.shape}). Use the same image that went into find_cell_walls.")
    return working


# ------------------------------------------------------------------------------
# filters
# ------------------------------------------------------------------------------
def flatten_contrast(values, pixel_size_nm, background_nm=BACKGROUND_NM):
    """(I - smooth I) / local standard deviation: removes thickness and bending ramps, so one
    threshold means the same in thick / thin and bright / dark areas. Dark walls become negative."""
    width_px = background_nm / pixel_size_nm
    detail = values - ndimage.gaussian_filter(values, width_px)
    local_sd = np.sqrt(ndimage.gaussian_filter(detail ** 2, width_px))
    return detail / (local_sd + 1e-6)


def robust_z(values, area):
    """(values - median) / (1.4826 x median absolute deviation), the median and deviation taken inside `area`."""
    inside = values[area]
    median = np.median(inside)
    spread = ROBUST_SIGMA_PER_MAD * np.median(np.abs(inside - median))
    return (values - median) / (spread + 1e-12)


def dark_ridge_strength(flattened, pixel_size_nm, half_widths_nm, area):
    """Sato ridge filter for dark lines (Sato et al., Med. Image Anal. 2 (1998) 143) at Gaussian
    widths equal to the line half-widths, in robust-z units of `area`."""
    sigmas_px = np.asarray(half_widths_nm, dtype=float) / pixel_size_nm
    ridges = filters.sato(flattened, sigmas=sigmas_px, black_ridges=True)
    return robust_z(ridges, area)


def broad_dark_bands(flattened, pixel_size_nm, half_width_nm):
    """Dark areas wider than 2 x half_width_nm: bend contours, thickness bands, dense tangles.

    Dark after smoothing AND still there after an opening with a disk of radius half_width_nm
    (the opening erases anything narrower). Done on a 2x coarser grid for speed.
    """
    radius_px = int(round(half_width_nm / pixel_size_nm))
    dark = ndimage.gaussian_filter(flattened, 0.5 * radius_px) < -DARK_BAND_DEPTH
    coarse = block_average_array(dark.astype(float), 2) > 0.5
    disk = morphology.disk(max(1, radius_px // 2))
    # opening = erosion then dilation; outside the image counts as dark during the erosion,
    # so bands touching the edge are not eaten away (as skimage's binary_opening does it)
    eroded = ndimage.binary_erosion(coarse, structure=disk, border_value=1)
    opened = ndimage.binary_dilation(eroded, structure=disk, border_value=0)
    bands = np.zeros_like(dark)
    bands[:2 * opened.shape[0], :2 * opened.shape[1]] = np.kron(opened, np.ones((2, 2), dtype=bool))
    return bands


def keep_line_like_components(candidates, pixel_size_nm, min_length_nm, max_width_nm, dark_bands=None):
    """Keep connected candidate pieces that look like lines; returns (kept, counts of rejected pieces).

    For each piece: length = its skeleton length, mean width = area / length. Rejected if it lies
    mostly on a broad dark band (when dark_bands is given), is shorter than min_length_nm, or is
    wider than max_width_nm.
    """
    labels = measure.label(candidates, connectivity=2)
    skeleton = morphology.skeletonize(candidates)
    kept = np.zeros_like(candidates, dtype=bool)
    rejected = {"on_dark_band": 0, "too_short": 0, "too_wide": 0}
    for piece in measure.regionprops(labels):
        box = piece.slice
        inside = labels[box] == piece.label
        length_nm = (skeleton[box] & inside).sum() * pixel_size_nm
        mean_width_nm = piece.area * pixel_size_nm ** 2 / max(length_nm, pixel_size_nm)
        if dark_bands is not None and dark_bands[box][inside].mean() > 0.5:
            rejected["on_dark_band"] += 1
        elif length_nm < min_length_nm:
            rejected["too_short"] += 1
        elif mean_width_nm > max_width_nm:
            rejected["too_wide"] += 1
        else:
            kept[box] |= inside
    return kept, rejected


def dense_tangles(walls, pixel_size_nm, tangle_spacing_nm):
    """Areas where wall lines are packed so closely that their intercept spacing pi / (2 L_A)
    (L_A = line length per area, the stereological relation) is below tangle_spacing_nm:
    single walls cannot be told apart there."""
    window_px = TANGLE_WINDOW_NM / pixel_size_nm
    skeleton = morphology.skeletonize(walls).astype(float)
    line_length_per_area = ndimage.gaussian_filter(skeleton, window_px) / pixel_size_nm     # nm of line per nm^2
    tangles = line_length_per_area > np.pi / (2 * tangle_spacing_nm)
    # drop specks smaller than one window (max_size = largest size removed)
    return morphology.remove_small_objects(tangles, max_size=int(window_px ** 2) - 1)


def grow_mask(mask, margin_px):
    """Grow a True/False mask by margin_px pixels along rows and columns (repeated 4-neighbour dilation)."""
    if margin_px < 1 or not mask.any():
        return mask.copy()
    return ndimage.binary_dilation(mask, iterations=int(margin_px))


# ------------------------------------------------------------------------------
# the wall detector (used on the image and on its random-phase copy)
# ------------------------------------------------------------------------------
def detect_walls(flattened, usable, pixel_size_nm, settings):
    """Dark cell walls in a flattened image. Returns a dict of masks and counts (see find_cell_walls)."""
    low_nm, high_nm = settings["wall_width_range_nm"]
    half_widths_nm = (low_nm / 2, (low_nm + high_nm) / 4, high_nm / 2)    # Sato widths = wall half-widths
    strength = dark_ridge_strength(flattened, pixel_size_nm, half_widths_nm, usable)
    dark_bands = broad_dark_bands(flattened, pixel_size_nm, settings["dark_band_half_width_nm"])

    candidates = filters.apply_hysteresis_threshold(strength, settings["threshold_low"],
                                                    settings["threshold_high"]) & usable
    walls, rejected = keep_line_like_components(candidates, pixel_size_nm, settings["min_length_nm"],
                                                settings["max_width_nm"], dark_bands)
    measured = usable & ~dark_bands
    walls &= measured
    tangles = dense_tangles(walls, pixel_size_nm, settings["tangle_spacing_nm"])
    measured &= ~tangles
    walls &= measured
    return {
        "wall_lines": morphology.skeletonize(walls),
        "wall_mask": walls,
        "rejected_candidates": candidates & ~walls,
        "measured_area": measured,
        "dark_bands": dark_bands,
        "tangles": tangles,
        "rejected_pieces": rejected,
        "usable_fraction": float(usable.mean()),
        "measured_fraction": float(measured.mean()),
        "wall_area_fraction": float(walls[measured].mean()) if measured.any() else np.nan,
        "dark_band_fraction": float(dark_bands[usable].mean()) if usable.any() else np.nan,
        "tangle_fraction": float(tangles[usable].mean()) if usable.any() else np.nan,
    }


# ------------------------------------------------------------------------------
# line intercepts
# ------------------------------------------------------------------------------
def test_lines(shape, angle_deg, spacing_px):
    """Parallel test lines at angle_deg from the image x axis (rows point down), spacing_px apart,
    clipped to the image. Returns a list of (rows, cols) integer arrays, one sample per pixel."""
    n_rows, n_cols = shape
    angle = np.radians(angle_deg)
    direction = np.array([np.sin(angle), np.cos(angle)])           # (row, col) along the line
    normal = np.array([direction[1], -direction[0]])
    centre = np.array([n_rows / 2, n_cols / 2])
    half_diagonal = np.hypot(n_rows, n_cols) / 2
    along = np.arange(-half_diagonal, half_diagonal, 1.0)
    lines = []
    for offset in np.arange(-half_diagonal + spacing_px / 2, half_diagonal, spacing_px):
        points = centre + offset * normal + along[:, None] * direction
        inside = ((points[:, 0] >= 0) & (points[:, 0] < n_rows - 0.5)
                  & (points[:, 1] >= 0) & (points[:, 1] < n_cols - 0.5))
        if inside.sum() > 10:
            points = np.round(points[inside]).astype(int)
            lines.append((points[:, 0], points[:, 1]))
    return lines


def line_intercept(lines, area, pixel_size_nm, line_spacing_nm, angles_deg=TEST_LINE_ANGLES_DEG):
    """Count where test lines cross `lines` (a 1-px wide skeleton) inside `area`.

    The skeleton is widened to 3 px first, so a diagonal test line cannot slip between two
    diagonal skeleton pixels. A crossing is each entry of a test line into a wall.
    """
    thick = ndimage.binary_dilation(lines, np.ones((3, 3), dtype=bool))
    by_angle = {}
    total_crossings, total_length_px = 0, 0
    for angle in angles_deg:
        crossings, length_px = 0, 0
        for rows, cols in test_lines(lines.shape, angle, line_spacing_nm / pixel_size_nm):
            inside = area[rows, cols]
            hit = thick[rows, cols] & inside
            crossings += int(np.sum(hit[1:] & ~hit[:-1]) + hit[0])
            length_px += int(inside.sum())
        by_angle[angle] = length_px * pixel_size_nm / crossings if crossings else np.nan
        total_crossings += crossings
        total_length_px += length_px
    finite = np.array([value for value in by_angle.values() if np.isfinite(value)])
    return {
        "mean_intercept_length_nm": total_length_px * pixel_size_nm / total_crossings if total_crossings else np.nan,
        "number_of_crossings": total_crossings,
        "test_line_length_nm": total_length_px * pixel_size_nm,
        "intercept_length_by_angle_nm": by_angle,
        "anisotropy": float(finite.max() / finite.min()) if len(finite) > 1 else np.nan,
    }


def phase_randomised_copy(flattened, area, seed=0):
    """A copy with the same Fourier amplitudes (same texture and contrast scale) but random
    phases, which destroys connected line networks (Theiler et al., Physica D 58 (1992) 77)."""
    rng = np.random.default_rng(seed)
    inside_only = np.where(area, flattened, 0.0)
    spectrum = np.fft.rfft2(inside_only)
    random_phases = np.exp(1j * rng.uniform(0, 2 * np.pi, spectrum.shape))
    copy = np.fft.irfft2(np.abs(spectrum) * random_phases, s=inside_only.shape)
    return copy / (copy[area].std() + 1e-9) * flattened[area].std()
