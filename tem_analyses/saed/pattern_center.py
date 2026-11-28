"""
Find the centre of a diffraction pattern (where the transmitted beam hits the
camera): the point about which the diffraction spots come in +g / -g pairs.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.saed.pattern_center import find_pattern_center

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    row, col = find_pattern_center(pattern)                 # pixels, with decimals
    ky = pattern.get_axis("ky").offset + row * pattern.get_axis("ky").scale    # the same point in 1/nm

WHAT IT CALCULATES
  The reflections g and -g of a thin crystal are equally strong (Friedel's law; Friedel,
  C. R. Acad. Sci. 157 (1913) 1533), so the spots come in pairs placed symmetrically
  about the centre. The centre is found in two steps:
  1. Starting guesses, each found differently because each can fail on some patterns:
     a. the centre of 180-degree symmetry of the whole pattern: the pattern is compared
        with its own 180-degree rotation, and the best match is the maximum of the
        pattern convolved with itself (FFTs), halved. Intensities are first compressed
        (log) and the smooth glow around the direct beam is removed, so spots decide;
     b. the same after also removing the background noise (helps on noisy images);
     c. the brightest point of the smoothed pattern (usually the direct beam).
  2. Each guess is refined with the spots themselves (tem_analyses.saed.diffraction_spots): every spot
     whose partner is found within pair_tolerance_px of the point opposite it, and is at most
     twice as bright or dim (Friedel pairs are equally strong), gives a midpoint; the centre
     is moved to the brightness-weighted mean of those midpoints and the pairing is repeated. Spot pairs also line up about points halfway between lattice
     spots, so a refined centre with a spot ON it (the direct beam) is preferred; among
     those, the one that pairs up the most spot brightness wins. This is the "Friedel-pair
     centre" also used in the user's IN625 paper code (mstk.saed).
  If fewer than 3 spot pairs are found (ring patterns, or no clear spots), the symmetry
  centre (1a) is returned.

NOTES
  - Checked on: synthetic patterns with noise and an off-centre, saturated beam; the user's
    brass EF-CCD and Ceta patterns; and the 10 SAED panels of the IN625 paper (8-bit
    display images), against the paper's own Friedel-pair centres. See the README of the
    tests for the numbers.
  - For SPOT patterns, tem_analyses.saed.spot_lattice.fit_spot_lattice refines the centre further with
    the whole lattice; identify_zone_axis does this automatically.
  - For RING patterns, tem_analyses.saed.ring_d_spacings refines the centre by making the rings sharpest.
  - Returns (row, column) in pixels of pattern.data; row 0 is the top.
"""

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve


def find_pattern_center(pattern, search_radius_px=None, glow_smoothing_px=8, pair_tolerance_px=3.0):
    """(row, column) of the centre of a diffraction pattern, in pixels.

    pattern:            TEMData diffraction pattern (or a 2-D numpy array).
    search_radius_px:   only accept centres within this distance of the image middle (None = anywhere).
    glow_smoothing_px:  features broader than about this are treated as background glow.
    pair_tolerance_px:  how close a spot must be to the point opposite another spot to count as its pair.
    """
    image = np.asarray(getattr(pattern, "data", pattern), dtype=float)
    if image.ndim != 2:
        raise ValueError(f"find_pattern_center needs one 2-D pattern, got shape {image.shape}")
    sharp = _sharp_features(image, glow_smoothing_px)
    symmetry_centre = _symmetry_centre(sharp, image.shape, search_radius_px)
    guesses = [symmetry_centre, _symmetry_centre(_without_noise(sharp), image.shape, search_radius_px),
               _brightest_point(image)]

    positions, brightness = _spot_positions(pattern)
    best_centre, best_rank = symmetry_centre, None
    for guess in guesses:
        centre, support, n_pairs = _refine_with_spot_pairs(guess, positions, brightness, pair_tolerance_px)
        if search_radius_px is not None and np.hypot(centre[0] - (image.shape[0] - 1) / 2,
                                                     centre[1] - (image.shape[1] - 1) / 2) > search_radius_px:
            continue
        if n_pairs < 3:
            continue
        # spot pairs also line up about points halfway between lattice spots; the true centre is the one
        # with the direct beam ON it, so a centre with a spot there ranks first, then the paired brightness
        direct_beam_there = bool(len(positions)) and np.linalg.norm(positions - np.asarray(centre), axis=1).min() < 2 * pair_tolerance_px
        rank = (direct_beam_there, support)
        if best_rank is None or rank > best_rank:
            best_centre, best_rank = centre, rank
    return float(best_centre[0]), float(best_centre[1])


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _sharp_features(image, glow_smoothing_px):
    """log-compressed intensities with the smooth glow (anything broader than the spots) removed."""
    compressed = np.log1p(np.clip(image - np.median(image), 0, None))
    return np.clip(compressed - ndimage.gaussian_filter(compressed, glow_smoothing_px), 0, None)


def _without_noise(sharp, noise_threshold=3.0):
    """Keep only what stands clearly above the noise (median + 3 robust standard deviations)."""
    noise = 1.4826 * np.median(np.abs(sharp - np.median(sharp)))
    return np.clip(sharp - (np.median(sharp) + noise_threshold * noise), 0, None)


def _symmetry_centre(sharp, shape, search_radius_px):
    """Centre of 180-degree symmetry: half the position of the maximum of the image convolved with itself."""
    self_convolution = fftconvolve(sharp, sharp, mode="full")     # entry (p, q): pixel pairs whose positions add up to (p, q)
    if search_radius_px is not None:
        rows, cols = np.indices(self_convolution.shape)
        outside = np.hypot(rows - (shape[0] - 1), cols - (shape[1] - 1)) > 2 * search_radius_px
        self_convolution[outside] = -np.inf
    row, col = np.unravel_index(np.argmax(self_convolution), self_convolution.shape)
    exact_row = row + _parabola_offset(self_convolution[row - 1:row + 2, col])
    exact_col = col + _parabola_offset(self_convolution[row, col - 1:col + 2])
    return exact_row / 2.0, exact_col / 2.0


def _brightest_point(image, smoothing_px=6):
    smoothed = ndimage.gaussian_filter(image, smoothing_px)
    return tuple(float(v) for v in np.unravel_index(np.argmax(smoothed), smoothed.shape))


def _spot_positions(pattern):
    """(row, col) positions and brightness of the spots (tem_analyses.saed.diffraction_spots), for any 2-D input."""
    from tem_analyses.saed.diffraction_spots import find_diffraction_spots
    if not hasattr(pattern, "axes"):                     # a plain numpy array: give it a pixel calibration
        from tem_analyses.file_readers.tem_data import Axis, TEMData, blank_core_metadata
        image = np.asarray(pattern, dtype=float)
        pattern = TEMData(image, [Axis("ky", image.shape[0]), Axis("kx", image.shape[1])], "diffraction",
                          blank_core_metadata())
    spots = find_diffraction_spots(pattern)
    return spots[["row", "col"]].to_numpy(float), spots["intensity"].to_numpy(float)


def _refine_with_spot_pairs(guess, positions, brightness, tolerance_px, max_brightness_ratio=2.0, rounds=5):
    """Move the guess to the brightness-weighted mean midpoint of +g / -g spot pairs; returns
    (centre, paired brightness, number of pairs).

    Only pairs of similar brightness count (Friedel's law: g and -g are equally strong). A spot
    lattice is also symmetric about every other lattice spot, but there the paired spots are
    different reflections, usually of different brightness.
    """
    centre = np.asarray(guess, dtype=float)
    support, n_pairs = 0.0, 0
    if len(positions) < 3:
        return tuple(centre), support, n_pairs
    for _ in range(rounds):
        opposite = 2 * centre - positions                                  # where each spot's partner should be
        distance = np.linalg.norm(opposite[:, None, :] - positions[None, :, :], axis=2)
        partner = distance.argmin(axis=1)
        brighter = np.maximum(brightness, brightness[partner])
        dimmer = np.maximum(np.minimum(brightness, brightness[partner]), 1e-12)
        is_pair = ((distance[np.arange(len(positions)), partner] < tolerance_px)
                   & (np.linalg.norm(positions - centre, axis=1) > tolerance_px)     # not the direct beam itself
                   & (brighter / dimmer <= max_brightness_ratio))
        if is_pair.sum() < 2:
            return tuple(centre), 0.0, 0
        midpoints = (positions[is_pair] + positions[partner[is_pair]]) / 2
        weights = np.minimum(brightness[is_pair], brightness[partner[is_pair]])
        centre = (midpoints * weights[:, None]).sum(axis=0) / weights.sum()
        support, n_pairs = float(weights.sum()), int(is_pair.sum() // 2)
    return tuple(centre), support, n_pairs


def _parabola_offset(three_values):
    """Sub-pixel position of a maximum from three neighbouring values (-0.5 ... 0.5)."""
    if len(three_values) != 3 or not np.all(np.isfinite(three_values)):
        return 0.0
    left, middle, right = three_values
    curvature = left - 2 * middle + right
    return 0.0 if curvature >= 0 else 0.5 * (left - right) / curvature
