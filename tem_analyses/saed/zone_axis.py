"""
Identify the zone axis of a single-crystal diffraction pattern and index
every spot (give it its hkl), for any crystal.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.zone_axis import identify_zone_axis, save_indexed_pattern_figure

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    brass = make_crystal("alpha brass", a_nm=0.3694, space_group=225, atoms=[("Cu", (0, 0, 0))])
    match = identify_zone_axis(pattern, brass)
    print(match.zone_axis, match.calibration_factor)       # e.g. (1, 1, 1) 1.04
    print(match.indexed_spots.head())                     # hkl, measured and expected d of every spot
    print(match.other_candidates)                         # the next-best zone axes, for comparison
    save_indexed_pattern_figure(pattern, match, "results/indexed_pattern")

WHAT IT CALCULATES
  1. Spots are found (tem_analyses.saed.diffraction_spots) and a 2-D lattice is fitted to them
     (tem_analyses.saed.spot_lattice): the two shortest spot vectors a and b, their lengths and the
     angle between them.
  2. For every zone axis [uvw] up to max_zone_index, the reflections of the crystal that
     lie in that zone (Weiss zone law h u + k v + l w = 0) and are not extinct
     (tem_analyses.shared_physics_modules.crystal_lattice.allowed_reflections) form the expected 2-D
     lattice. Its two shortest vectors g1, g2 and their angle are computed the same way.
  3. The measured and expected lattices are compared by the RATIO |b|/|a| and the ANGLE,
     which do not depend on the camera calibration, and then by the absolute lengths
     within a looser calibration_tolerance (the file calibration is often off by a few %).
     This is the standard ratio method of indexing (Williams & Carter, Transmission
     Electron Microscopy, 2nd ed. 2009, ch. 18; Edington, Practical Electron Microscopy in
     Materials Science, Vol. 2, 1975).
  4. Every spot (h, k) of the fitted lattice gets hkl = h g1 + k g2.

THE RESULT (ZoneAxisMatch)
  zone_axis, hkl_a, hkl_b, calibration_factor (= expected / measured length; 1.00 means
  the file calibration agrees with the crystal you gave), length_ratio_error_percent,
  angle_error_deg, indexed_spots (table), other_candidates (table), spot_lattice.

NOTES
  - A single pattern determines the zone axis only up to its sign and the crystal's
    symmetry: [111] and [-1-1-1] (and equivalent axes) look identical.
  - calibration_factor assumes the lattice parameters you gave are right. It CHECKS the
    calibration; to MEASURE a lattice parameter, calibrate first with a known standard
    (diffraction_calibration).
  - If two zone axes give similar nets (e.g. at high index), compare other_candidates and
    use the expected extinctions, the spot intensities, or a second pattern after tilting.
"""

from dataclasses import dataclass
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from tem_analyses.saed.diffraction_spots import find_diffraction_spots
from tem_analyses.saed.pattern_center import find_pattern_center
from tem_analyses.saed.spot_lattice import fit_spot_lattice
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import IMAGE_COLORMAP, PANEL_SIZE_IN, apply_journal_style
from tem_analyses.shared_physics_modules.crystal_lattice import allowed_reflections, d_spacing_nm, reciprocal_metric_tensor


@dataclass
class ZoneAxisMatch:
    zone_axis: tuple
    hkl_a: tuple                     # reflection assigned to the fitted vector a
    hkl_b: tuple                     # reflection assigned to the fitted vector b
    calibration_factor: float        # expected |g| / measured |g|
    length_ratio_error_percent: float
    angle_error_deg: float
    indexed_spots: pd.DataFrame
    other_candidates: pd.DataFrame
    spot_lattice: object


def identify_zone_axis(pattern, crystal, spots=None, center=None, max_zone_index=5, angle_tolerance_deg=3.0,
                       ratio_tolerance_percent=3.0, calibration_tolerance_percent=15.0):
    """Find the zone axis [uvw] and the hkl of every spot; returns a ZoneAxisMatch."""
    spots = find_diffraction_spots(pattern) if spots is None else spots
    center = find_pattern_center(pattern) if center is None else center
    lattice = fit_spot_lattice(spots, center)
    length_a, length_b, angle = lattice.length_a_per_nm, lattice.length_b_per_nm, lattice.angle_deg
    measured_ratio = length_b / length_a

    reflections = allowed_reflections(crystal, min_d_spacing_nm=1.0 / (3.0 * length_b * (1 + calibration_tolerance_percent / 100)))
    hkl_all = reflections[["h", "k", "l"]].to_numpy()
    g_star = reciprocal_metric_tensor(crystal)

    rows, seen = [], set()
    for uvw in _zone_axes(max_zone_index):
        in_zone = hkl_all[hkl_all @ np.asarray(uvw) == 0]
        if len(in_zone) < 2:
            continue
        basis = _shortest_two(in_zone, g_star)
        if basis is None:
            continue
        g1, g2 = basis
        expected_1, expected_2 = np.sqrt(g1 @ g_star @ g1), np.sqrt(g2 @ g_star @ g2)
        expected_angle = np.degrees(np.arccos(np.clip(g1 @ g_star @ g2 / (expected_1 * expected_2), -1, 1)))
        net_key = (round(expected_1, 5), round(expected_2, 5), round(expected_angle, 3))
        if net_key in seen:                     # a symmetry-equivalent zone gives the same net
            continue
        seen.add(net_key)
        ratio_error = 100 * abs(expected_2 / expected_1 - measured_ratio) / measured_ratio
        angle_error = abs(expected_angle - angle)
        factor = 0.5 * (expected_1 / length_a + expected_2 / length_b)
        rows.append({"zone_axis": uvw, "hkl_a": tuple(int(i) for i in g1), "hkl_b": tuple(int(i) for i in g2),
                     "calibration_factor": factor, "length_ratio_error_percent": ratio_error,
                     "angle_error_deg": angle_error,
                     "score": ratio_error / ratio_tolerance_percent + angle_error / angle_tolerance_deg})
    candidates = pd.DataFrame(rows)
    acceptable = candidates[(candidates.length_ratio_error_percent <= ratio_tolerance_percent)
                            & (candidates.angle_error_deg <= angle_tolerance_deg)
                            & (abs(candidates.calibration_factor - 1) * 100 <= calibration_tolerance_percent)]
    if acceptable.empty:
        raise ValueError(f"No zone axis of {crystal.name} matches the measured lattice "
                         f"(|a| = {length_a:.3f} 1/nm, |b| = {length_b:.3f} 1/nm, angle {angle:.1f} deg). "
                         "Check the crystal, the calibration, or loosen the tolerances.")
    acceptable = acceptable.sort_values("score").reset_index(drop=True)
    best = acceptable.iloc[0]

    indexed = lattice.indexed_spots.copy()
    hkl = np.outer(indexed.index_along_a, best.hkl_a) + np.outer(indexed.index_along_b, best.hkl_b)
    indexed["h"], indexed["k"], indexed["l"] = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    distance_px = np.hypot(indexed.row - lattice.center_row_col[0], indexed.col - lattice.center_row_col[1])
    with np.errstate(divide="ignore"):
        indexed["d_measured_nm"] = 1.0 / (distance_px * lattice.pixel_size_per_nm)
        indexed["d_expected_nm"] = [d_spacing_nm(crystal, row) if np.any(row) else np.inf for row in hkl]
    indexed["difference_percent"] = 100 * (indexed.d_measured_nm - indexed.d_expected_nm) / indexed.d_expected_nm
    indexed = indexed[(indexed.h != 0) | (indexed.k != 0) | (indexed.l != 0)]          # leave out the direct beam
    indexed = indexed.assign(distance_px=distance_px).sort_values("distance_px").drop(columns="distance_px").reset_index(drop=True)
    return ZoneAxisMatch(tuple(best.zone_axis), best.hkl_a, best.hkl_b, float(best.calibration_factor),
                         float(best.length_ratio_error_percent), float(best.angle_error_deg), indexed,
                         acceptable.iloc[1:].drop(columns="score").reset_index(drop=True), lattice)


def save_indexed_pattern_figure(pattern, match, path, label_shells=2):
    """Save the pattern with circles and hkl labels on the indexed spots (journal style, PNG + TIFF).

    label_shells: label spots at most this many steps (along a plus along b) from the centre, to keep it readable.
    """
    apply_journal_style()
    image = np.asarray(pattern.data, dtype=float)
    pixel_size = pattern.axes[-1].scale
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * image.shape[0] / image.shape[1]))
    positive = image[image > 0]
    low, high = np.percentile(positive, [90, 99.95]) if positive.size else (1, 10)     # display only
    ax.imshow(np.where(image > 0, image, np.nan), cmap=IMAGE_COLORMAP, norm=LogNorm(low, high),
              extent=[0, image.shape[1] * pixel_size, image.shape[0] * pixel_size, 0], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()
    for _, spot in match.indexed_spots.iterrows():
        x, y = (spot.col + 0.5) * pixel_size, (spot.row + 0.5) * pixel_size
        ax.add_patch(plt.Circle((x, y), 6 * pixel_size, fill=False, edgecolor="#9E1B32", linewidth=1.2))
        if abs(spot.index_along_a) + abs(spot.index_along_b) <= label_shells and (spot.h or spot.k or spot.l):
            ax.annotate(_hkl_label((spot.h, spot.k, spot.l)), (x, y), xytext=(0, 9),
                        textcoords="offset points", ha="center", va="bottom", color="white", fontsize=11)
    ax.set_title("Zone axis " + _hkl_label(match.zone_axis, brackets="[]"))
    add_scale_bar(ax, image.shape[1] * pixel_size, pattern.axes[-1].units)
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _zone_axes(max_index):
    """All directions [uvw] with |u|, |v|, |w| <= max_index, without common factors, one sign of each pair."""
    axes = []
    for uvw in product(range(-max_index, max_index + 1), repeat=3):
        if not any(uvw) or np.gcd.reduce(np.abs([i for i in uvw if i])) != 1:
            continue
        first = next(i for i in uvw if i)
        if first > 0:
            axes.append(uvw)
    return sorted(axes, key=lambda uvw: (sum(abs(i) for i in uvw), uvw))


def _shortest_two(hkl, g_star):
    """The reduced basis (two shortest, acute) of the 2-D lattice formed by these reflections."""
    lengths = np.sqrt(np.einsum("ni,ij,nj->n", hkl, g_star, hkl))
    order = np.argsort(lengths)
    g1 = hkl[order[0]].astype(float)
    g2 = next((hkl[i].astype(float) for i in order[1:] if np.any(np.cross(g1, hkl[i]))), None)
    if g2 is None:
        return None
    dot = lambda p, q: p @ g_star @ q
    while True:                                          # Gauss-Lagrange reduction in the crystal metric
        if dot(g2, g2) < dot(g1, g1):
            g1, g2 = g2, g1
        multiple = np.round(dot(g1, g2) / dot(g1, g1))
        if multiple == 0:
            break
        g2 = g2 - multiple * g1
    if dot(g1, g2) < 0:
        g2 = -g2
    return g1.astype(int), g2.astype(int)


def _hkl_label(indices, brackets=""):
    """(1, -1, 0) -> '1 1̄ 0' written with an overbar for negatives, e.g. $1\\bar{1}0$."""
    text = "".join(rf"\bar{{{abs(int(i))}}}" if i < 0 else str(int(i)) for i in indices)
    return f"{brackets[:1]}${text}${brackets[1:]}"
