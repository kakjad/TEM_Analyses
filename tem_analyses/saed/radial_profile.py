"""
Radial (rotational) average of a diffraction pattern: the mean intensity at
each distance from the centre, in 1/nm. Rings of a polycrystalline pattern
become peaks.

HOW TO USE

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.saed.radial_profile import radial_profile, save_radial_profile_figure

    pattern = read_dm(r"C:\\path\\to\\ring_pattern.dm4")
    profile = radial_profile(pattern)                     # centre found automatically
    print(profile.head())                                 # k_per_nm, d_nm, mean_intensity, number_of_pixels
    save_radial_profile_figure(profile, "results/radial_profile")

WHAT IT CALCULATES
  Every pixel's distance from the centre is computed in pixels and grouped into rings
  bin_width_px wide. The mean intensity of each ring is listed against its mean distance,
  converted to reciprocal space (k = distance x pixel size, 1/nm; d = 1/k).
  This is the standard first step of ring-pattern analysis (e.g. Lábár, Ultramicroscopy
  103 (2005) 237, "ProcessDiffraction").

NOTES
  - The centre matters: 1 px off broadens every ring. For ring patterns,
    tem_analyses.saed.ring_d_spacings refines the centre by making the rings as sharp as possible.
  - Pixels at or above saturation_level (e.g. a saturated direct beam) can be left out.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tem_analyses.saed.pattern_center import find_pattern_center
from tem_analyses.shared_figures.figures import save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import PANEL_SIZE_IN, apply_journal_style


def radial_profile(pattern, center=None, bin_width_px=1.0, saturation_level=None):
    """Mean intensity against distance from the centre. Returns a table:
    k_per_nm, d_nm, mean_intensity, number_of_pixels (one row per ring of pixels)."""
    image = np.asarray(pattern.data, dtype=float)
    center = find_pattern_center(pattern) if center is None else center
    rows, cols = np.indices(image.shape)
    distance_px = np.hypot(rows - center[0], cols - center[1])
    usable = np.isfinite(image)
    if saturation_level is not None:
        usable &= image < saturation_level
    ring = (distance_px[usable] / bin_width_px).astype(int)
    counts = np.bincount(ring)
    sums = np.bincount(ring, weights=image[usable])
    distances = np.bincount(ring, weights=distance_px[usable])
    filled = counts > 0
    k_per_nm = distances[filled] / counts[filled] * pattern.axes[-1].scale
    with np.errstate(divide="ignore"):
        d_nm = 1.0 / k_per_nm
    profile = pd.DataFrame({"k_per_nm": k_per_nm, "d_nm": d_nm,
                            "mean_intensity": sums[filled] / counts[filled], "number_of_pixels": counts[filled]})
    profile.attrs = {"center_row_col": tuple(center), "pixel_size_per_nm": pattern.axes[-1].scale}
    return profile


def save_radial_profile_figure(profile, path, expected_rings=None, log_scale=True, k_limits_per_nm=None):
    """Plot of the radial profile (journal style, PNG + TIFF).

    expected_rings: optional table from tem_analyses.saed.ring_d_spacings (column expected_d_nm) to mark
                    the expected ring positions with thin vertical lines.
    """
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    ax.plot(profile.k_per_nm, profile.mean_intensity)
    if expected_rings is not None and "expected_d_nm" in expected_rings:
        for d in expected_rings.expected_d_nm.dropna():
            ax.axvline(1.0 / d, color="#9E1B32", linewidth=0.8, linestyle="--")
    ax.set_xlabel("k (nm$^{-1}$)")
    ax.set_ylabel("Mean intensity (counts)")
    if k_limits_per_nm:
        ax.set_xlim(*k_limits_per_nm)
    # y range from the part that is shown, ignoring the dark beam-stop / direct-beam region
    low_k, high_k = k_limits_per_nm or (profile.k_per_nm.max() * 0.05, profile.k_per_nm.max())
    shown = profile.mean_intensity[(profile.k_per_nm >= low_k) & (profile.k_per_nm <= high_k)]
    shown = shown[shown > 0] if log_scale else shown
    if len(shown):
        bottom, top = np.percentile(shown, 2), shown.max()
        ax.set_ylim(bottom * 0.7 if log_scale else bottom - 0.05 * (top - bottom), top * 1.4 if log_scale else top * 1.05)
    if log_scale:
        ax.set_yscale("log")
    return save_figure_png_and_tif(fig, path)
