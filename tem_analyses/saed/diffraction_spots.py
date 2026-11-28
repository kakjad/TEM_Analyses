"""
Find the diffraction spots in a spot pattern: their positions (to a fraction of
a pixel) and brightness.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.saed.diffraction_spots import find_diffraction_spots

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    spots = find_diffraction_spots(pattern)
    print(spots.head())            # row, col (pixels), ky_per_nm, kx_per_nm, intensity

WHAT IT CALCULATES
  1. The pattern is smoothed with a Gaussian (smoothing_px) to suppress pixel noise.
  2. Every local maximum at least min_separation_px from a brighter one is a candidate.
  3. Candidates must stand above the background (the median) by threshold_sigma times the
     noise. The noise is the median absolute deviation x 1.4826, which, unlike the standard
     deviation, is not inflated by the bright spots themselves (Rousseeuw & Croux,
     J. Am. Stat. Assoc. 88 (1993) 1273).
  4. A saturated, blooming spot can give several maxima close together; only the
     brightest within merge_distance_px is kept.
  5. Each position is refined to sub-pixel precision with the intensity-weighted centre
     (centroid) of a 5 x 5 pixel box.
  (Ported from the user's brass SAED code, SRO/Brass/diffuse_scattering/lattice.py.)

NOTES
  - The table's .attrs remember the pattern's pixel size and shape, which the lattice
    fit needs.
  - Very weak spots, Kikuchi bands or a beam stop can give extra or missing spots;
    look at the figure from tem_analyses.saed.zone_axis.save_indexed_pattern_figure.
"""

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.feature import peak_local_max


def find_diffraction_spots(pattern, min_separation_px=8, threshold_sigma=6.0, smoothing_px=2.0,
                           merge_distance_px=14.0, edge_margin_px=4):
    """Table of diffraction spots: row, col (pixels), ky_per_nm, kx_per_nm, intensity (smoothed peak height)."""
    image = np.asarray(pattern.data, dtype=float)
    smoothed = ndimage.gaussian_filter(image, smoothing_px)
    background = np.median(smoothed)
    noise = 1.4826 * np.median(np.abs(smoothed - background)) + 1e-12
    maxima = peak_local_max(smoothed, min_distance=int(min_separation_px),
                            threshold_abs=background + threshold_sigma * noise, exclude_border=int(edge_margin_px))
    heights = smoothed[maxima[:, 0], maxima[:, 1]] if len(maxima) else np.zeros(0)

    # keep only the brightest maximum within merge_distance_px (saturated spots bloom)
    kept = []
    for i in np.argsort(-heights):
        if all(np.hypot(*(maxima[i] - maxima[j])) > merge_distance_px for j in kept):
            kept.append(i)
    maxima, heights = maxima[kept], heights[kept]

    positions = np.array([_centroid(smoothed - background, row, col) for row, col in maxima]).reshape(-1, 2)
    ky_axis, kx_axis = pattern.axes[-2], pattern.axes[-1]
    spots = pd.DataFrame({"row": positions[:, 0], "col": positions[:, 1],
                          "ky_per_nm": ky_axis.offset + positions[:, 0] * ky_axis.scale,
                          "kx_per_nm": kx_axis.offset + positions[:, 1] * kx_axis.scale,
                          "intensity": heights})
    spots.attrs = {"pixel_size_per_nm": kx_axis.scale, "units": kx_axis.units, "pattern_shape": image.shape}
    return spots


def _centroid(image, row, col, half_width=2):
    """Intensity-weighted centre of a (2*half_width+1)^2 box around (row, col)."""
    box = np.clip(image[row - half_width:row + half_width + 1, col - half_width:col + half_width + 1], 0, None)
    if box.shape != (2 * half_width + 1,) * 2 or box.sum() <= 0:
        return float(row), float(col)
    offsets = np.arange(-half_width, half_width + 1)
    return row + (box.sum(axis=1) * offsets).sum() / box.sum(), col + (box.sum(axis=0) * offsets).sum() / box.sum()
