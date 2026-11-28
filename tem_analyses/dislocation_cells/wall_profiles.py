"""
Width and contrast of dislocation-cell walls, and the number of dislocation lines
inside the cells, from a bright-field TEM image.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.dislocation_cells.cell_walls import find_cell_walls
    from tem_analyses.dislocation_cells.wall_profiles import interior_line_density, wall_width_and_contrast

    image = read_dm(r"C:\\path\\to\\bright_field_15kx.dm4")
    walls = find_cell_walls(image)

    profiles = wall_width_and_contrast(image, walls)
    print(profiles["median_fwhm_nm"], profiles["median_contrast"], profiles["median_integrated_darkness_nm"])
    print(profiles["number_accepted"], "of", profiles["number_sampled"], "profiles accepted")
    profiles["profiles"].to_csv("results/wall_profiles.csv", index=False)      # one row per profile

    interior = interior_line_density(image, walls["cell_interiors"], random_phase_area=walls["usable_area"])
    print(interior["crossings_per_um"], interior["random_phase_crossings_per_um"])

WHAT IT CALCULATES
  wall_width_and_contrast(image, walls): intensity profiles across the walls.
    - Points on the wall lines are picked automatically: at most one per
      sample_spacing_nm x sample_spacing_nm block, away from the image edge, then a
      random subset of max_profiles (seed fixes which).
    - At each point the wall normal is the eigenvector of the largest eigenvalue of the
      Hessian (second-derivative matrix, Gaussian scale 7 nm): a dark wall curves the
      intensity upward across it. (Frangi et al., MICCAI 1998, LNCS 1496, 130.)
    - The profile runs +-profile_half_length_nm along the normal (bilinear
      interpolation, 0.5-pixel steps, image smoothed by 1 pixel) and is averaged over
      +-6 nm along the wall.
    - Background I_bg = mean of the medians beyond +-50 nm on each side; the minimum
      I_min must lie within +-15 nm of the wall line.
    - FWHM = width of the dark band at half its depth (linear interpolation);
      contrast C = (I_bg - I_min) / I_bg, a ratio within the image, so the exposure
      cancels; integrated darkness A = integral of (I_bg - I) / I_bg over +-50 nm (nm).
      In the kinematic (unsaturated) regime A grows with the projected dislocation-line
      content per unit wall length (Hirsch et al., Electron Microscopy of Thin
      Crystals, Butterworths, 1965).
    - A profile is accepted if C >= min_contrast, the two background levels differ by
      no more than the depth of the dip, and the half maximum is reached within +-50 nm
      on both sides (otherwise it merges with a neighbouring wall).
    Result: "profiles" (pandas table: row, col, fwhm_nm, contrast, integrated_darkness_nm,
    background_level_difference_ok, accepted), "median_fwhm_nm", "median_contrast",
    "median_integrated_darkness_nm" (of the accepted profiles), "number_sampled",
    "number_accepted", "distance_nm" and "mean_normalised_profile" (mean of I / I_bg
    of the accepted profiles, for plotting).

  interior_line_density(image, mask): line intercepts with single dislocations inside
    the cell interiors (mask = walls["cell_interiors"]: the measured area minus the
    walls widened by 15 nm). A ridge filter for thin dark lines (half-widths 2-5 nm,
    i.e. 4-10 nm wide images), hysteresis threshold 4 / 2 robust standard deviations,
    pieces at least 30 nm long and at most 15 nm wide; then crossings N with test lines
    every 50 nm in four directions, N / L in crossings per um of test line (Ham's
    line-intercept count, Phil. Mag. 6 (1961) 1183). The same count on a random-phase
    copy of the image (same Fourier amplitudes, no lines) is the noise floor.
    Result: "number_of_crossings", "test_line_length_nm", "crossings_per_um",
    "random_phase_crossings_per_um", "counted_fraction" (fraction of the image counted).
    Turn N / L into a dislocation density with dislocation_density.py.

NOTES
  - The image is block-averaged to the walls' working resolution first (the same
    averaging as in find_cell_walls), so pass the same image.
  - Wall contrast and integrated darkness follow the diffraction condition (in the
    AM IN625 study they tracked each image's overall contrast, Spearman 0.7); the FWHM
    did not. Width is the more trustworthy wall measure.
  - At about 1.5 nm per pixel a 15 nm wall spans 10 pixels: single dislocations inside
    walls are not resolved. Dislocations with g.b = 0 are invisible, so interior counts
    are lower bounds.
  - The interiors are what the wall detector left: dislocations that it took as walls
    (on synthetic images about 80 % of their length; see cell_walls.py) are not in the
    interior count. Interior N/L is therefore a lower bound too, and depends on the
    find_cell_walls settings.
  - On synthetic images of short straight dislocations (60 / 150 nm long, 6 nm wide)
    the count was 16 % / 9 % above the true value, as if each detected line ran about
    5-7 nm past each end. Short segments are overcounted the most.
  - Time: for a 4096 x 4096 image, wall_width_and_contrast takes ~1-2 s and
    interior_line_density ~20 s (it redoes the 300 nm flattening of find_cell_walls).
  - random_phase_area: the area whose Fourier amplitudes the random-phase copy keeps.
    The AM IN625 study used the usable area (walls["usable_area"]); without it the mask
    itself is used, which gives a somewhat different noise floor.
"""

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import filters, morphology
from skimage.feature import hessian_matrix

from tem_analyses.dislocation_cells._line_features import (BACKGROUND_NM, block_average_image, check_bright_field_image,
                                              dark_ridge_strength, flatten_contrast, image_matching_mask,
                                              keep_line_like_components, line_intercept, phase_randomised_copy)

HESSIAN_SCALE_NM = 7.0           # Gaussian scale of the Hessian that gives the wall normal
ALONG_WALL_HALF_LENGTH_NM = 6.0  # profiles are averaged over +-6 nm along the wall
MINIMUM_WITHIN_NM = 15.0         # the darkest point must lie within +-15 nm of the wall line
BACKGROUND_BEYOND_NM = 50.0      # the background is taken beyond +-50 nm


def wall_width_and_contrast(image, walls, sample_spacing_nm=30.0, max_profiles=400, profile_half_length_nm=100.0,
                            min_contrast=0.05, seed=0):
    """FWHM, contrast and integrated darkness of the cell walls from profiles across them (see the top of this file)."""
    check_bright_field_image(image)
    working = block_average_image(image, walls["binning"])
    if working.shape != walls["wall_lines"].shape:
        raise ValueError("The image does not match the walls: use the image that went into find_cell_walls.")
    values = np.asarray(working.data, dtype=float)
    pixel_size_nm = walls["pixel_size_nm"]

    margin_px = int((profile_half_length_nm + 10.0) / pixel_size_nm)
    points = _wall_sample_points(walls["wall_lines"], walls["usable_area"], pixel_size_nm, sample_spacing_nm,
                                 max_profiles, margin_px, seed)
    distance_nm = np.arange(-profile_half_length_nm, profile_half_length_nm + 1e-9, 0.5 * pixel_size_nm)
    if len(points) == 0:
        return _no_profiles(distance_nm)
    normals = _wall_normals(values, pixel_size_nm, points)
    profiles = _profiles_across_walls(values, pixel_size_nm, points, normals, distance_nm)

    rows = []
    for (row, col), profile in zip(points, profiles):
        rows.append({"row": int(row), "col": int(col), **_measure_profile(distance_nm, profile)})
    table = pd.DataFrame(rows)
    table["accepted"] = ((table["contrast"] >= min_contrast) & table["background_level_difference_ok"]
                         & table["fwhm_nm"].notna())
    accepted = table[table["accepted"]]

    backgrounds = np.array([_background(distance_nm, profile)[0] for profile in profiles])
    keep = table["accepted"].to_numpy()
    mean_profile = (profiles[keep] / backgrounds[keep, None]).mean(axis=0) if keep.any() else np.full(len(distance_nm), np.nan)
    return {
        "profiles": table,
        "median_fwhm_nm": float(accepted["fwhm_nm"].median()) if len(accepted) else np.nan,
        "median_contrast": float(accepted["contrast"].median()) if len(accepted) else np.nan,
        "median_integrated_darkness_nm": float(accepted["integrated_darkness_nm"].median()) if len(accepted) else np.nan,
        "number_sampled": len(table),
        "number_accepted": int(keep.sum()),
        "distance_nm": distance_nm,
        "mean_normalised_profile": mean_profile,
    }


def interior_line_density(image, mask, line_half_widths_nm=(2.0, 3.5, 5.0), threshold_high=4.0, threshold_low=2.0,
                          min_length_nm=30.0, max_width_nm=15.0, line_spacing_nm=50.0, random_phase_area=None, seed=0):
    """Crossings per um of test line with thin dislocation lines inside `mask` (see the top of this file).

    mask: True where to count, normally walls["cell_interiors"] (at the walls' working resolution;
    the image is block-averaged to match it).
    """
    mask = np.asarray(mask, dtype=bool)
    working = image_matching_mask(image, mask)
    pixel_size_nm = float(working.pixel_size[0])
    flattened = flatten_contrast(np.asarray(working.data, dtype=float), pixel_size_nm, BACKGROUND_NM)
    settings = dict(line_half_widths_nm=line_half_widths_nm, threshold_high=threshold_high,
                    threshold_low=threshold_low, min_length_nm=min_length_nm, max_width_nm=max_width_nm,
                    line_spacing_nm=line_spacing_nm)
    counted = _count_thin_lines(flattened, mask, pixel_size_nm, settings)

    copy_area = mask if random_phase_area is None else np.asarray(random_phase_area, dtype=bool)
    copy = phase_randomised_copy(flattened, copy_area, seed)
    noise = _count_thin_lines(copy, mask, pixel_size_nm, settings)
    return {
        "number_of_crossings": counted["number_of_crossings"],
        "test_line_length_nm": counted["test_line_length_nm"],
        "crossings_per_um": _per_um(counted),
        "random_phase_crossings_per_um": _per_um(noise),
        "counted_fraction": float(mask.mean()),
        "pixel_size_nm": pixel_size_nm,
    }


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _wall_sample_points(wall_lines, usable, pixel_size_nm, spacing_nm, max_points, margin_px, seed):
    """(row, col) of wall-line pixels: the first one (in reading order) of every spacing_nm block,
    at least margin_px from the image edge; a random subset if there are more than max_points."""
    rows, cols = np.nonzero(wall_lines & usable)
    n_rows, n_cols = wall_lines.shape
    away_from_edge = (rows > margin_px) & (rows < n_rows - margin_px) & (cols > margin_px) & (cols < n_cols - margin_px)
    rows, cols = rows[away_from_edge], cols[away_from_edge]
    block_px = max(1, int(spacing_nm / pixel_size_nm))
    block_number = (rows // block_px) * 100000 + cols // block_px
    _, first_in_block = np.unique(block_number, return_index=True)
    points = np.c_[rows[first_in_block], cols[first_in_block]]
    if len(points) > max_points:
        chosen = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
        points = points[chosen]
    return points


def _wall_normals(values, pixel_size_nm, points):
    """Unit normal (row, col direction) of the wall at each point, from the Hessian."""
    h_rr, h_rc, h_cc = hessian_matrix(values, sigma=HESSIAN_SCALE_NM / pixel_size_nm, order="rc",
                                      use_gaussian_derivatives=True)
    a, b, c = (h[points[:, 0], points[:, 1]] for h in (h_rr, h_rc, h_cc))
    # direction of the largest second derivative: tan(2 angle) = 2 h_rc / (h_rr - h_cc)
    angle = 0.5 * np.arctan2(2 * b, a - c)
    return np.c_[np.cos(angle), np.sin(angle)]


def _profiles_across_walls(values, pixel_size_nm, points, normals, distance_nm):
    """Intensity along each normal, averaged over a few parallel lines along the wall: (n_points, n_distances)."""
    smoothed = ndimage.gaussian_filter(values, 1.0)                   # 1-pixel smoothing against noise
    steps_px = distance_nm / pixel_size_nm
    half_along_px = int(round(ALONG_WALL_HALF_LENGTH_NM / pixel_size_nm))
    along_px = np.arange(-half_along_px, half_along_px + 1, 2.0)
    profiles = np.empty((len(points), len(steps_px)))
    for i, ((row, col), (normal_row, normal_col)) in enumerate(zip(points, normals)):
        # the wall direction is (-normal_col, normal_row)
        sample_rows = row + steps_px[None, :] * normal_row - along_px[:, None] * normal_col
        sample_cols = col + steps_px[None, :] * normal_col + along_px[:, None] * normal_row
        samples = ndimage.map_coordinates(smoothed, [sample_rows.ravel(), sample_cols.ravel()], order=1, mode="nearest")
        profiles[i] = samples.reshape(sample_rows.shape).mean(axis=0)
    return profiles


def _background(distance_nm, profile):
    """(mean background, left level, right level): medians beyond +-50 nm on each side."""
    left = np.median(profile[distance_nm <= -BACKGROUND_BEYOND_NM])
    right = np.median(profile[distance_nm >= BACKGROUND_BEYOND_NM])
    return 0.5 * (left + right), left, right


def _measure_profile(distance_nm, profile):
    """FWHM (nm), contrast C, integrated darkness A (nm) and the background check of one profile."""
    core = np.abs(distance_nm) <= MINIMUM_WITHIN_NM
    darkest = int(np.argmin(np.where(core, profile, np.inf)))
    background, left, right = _background(distance_nm, profile)
    depth = background - profile[darkest]
    result = {"fwhm_nm": np.nan, "contrast": depth / background if background > 0 else np.nan,
              "integrated_darkness_nm": np.nan,
              "background_level_difference_ok": bool(abs(left - right) <= max(depth, 0))}
    if depth <= 0 or background <= 0:
        return result
    half_level = background - depth / 2
    j = darkest                                     # walk left until the profile is back above half depth
    while j > 0 and profile[j] < half_level:
        j -= 1
    k = darkest                                     # and right
    while k < len(profile) - 1 and profile[k] < half_level:
        k += 1
    if distance_nm[j] <= -BACKGROUND_BEYOND_NM or distance_nm[k] >= BACKGROUND_BEYOND_NM:
        return result                               # merges with a neighbouring wall, or too wide
    left_edge = distance_nm[j] + (half_level - profile[j]) * (distance_nm[j + 1] - distance_nm[j]) / (profile[j + 1] - profile[j])
    right_edge = distance_nm[k - 1] + (half_level - profile[k - 1]) * (distance_nm[k] - distance_nm[k - 1]) / (profile[k] - profile[k - 1])
    inner = np.abs(distance_nm) < BACKGROUND_BEYOND_NM
    darkness = np.clip(background - profile[inner], 0, None)
    result["fwhm_nm"] = float(right_edge - left_edge)
    result["integrated_darkness_nm"] = float(np.trapezoid(darkness, distance_nm[inner]) / background)
    return result


def _count_thin_lines(flattened, area, pixel_size_nm, settings):
    """Line intercepts of thin dark lines inside `area`."""
    strength = dark_ridge_strength(flattened, pixel_size_nm, settings["line_half_widths_nm"], area)
    candidates = filters.apply_hysteresis_threshold(strength, settings["threshold_low"],
                                                    settings["threshold_high"]) & area
    lines, _ = keep_line_like_components(candidates, pixel_size_nm, settings["min_length_nm"], settings["max_width_nm"])
    return line_intercept(morphology.skeletonize(lines), area, pixel_size_nm, settings["line_spacing_nm"])


def _per_um(counted):
    length_um = counted["test_line_length_nm"] / 1000.0
    return counted["number_of_crossings"] / length_um if length_um else np.nan


def _no_profiles(distance_nm):
    columns = ["row", "col", "fwhm_nm", "contrast", "integrated_darkness_nm", "background_level_difference_ok", "accepted"]
    return {"profiles": pd.DataFrame(columns=columns), "median_fwhm_nm": np.nan, "median_contrast": np.nan,
            "median_integrated_darkness_nm": np.nan, "number_sampled": 0, "number_accepted": 0,
            "distance_nm": distance_nm, "mean_normalised_profile": np.full(len(distance_nm), np.nan)}
