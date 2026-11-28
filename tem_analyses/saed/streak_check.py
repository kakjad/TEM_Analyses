"""
Is the streaking of the diffraction spots lattice rotation (deformation inside the
selected area) or an instrumental effect (lens astigmatism, drift)?

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.zone_axis import identify_zone_axis
    from tem_analyses.saed.streak_check import streak_origin_test, save_streak_check_figure

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    matrix = make_crystal("IN625 matrix", a_nm=0.3595, space_group=225, atoms=[("Ni", (0, 0, 0))])
    match = identify_zone_axis(pattern, matrix)
    streaks = streak_origin_test(pattern, match)          # the zero-layer (matrix) spots of the match
    print(streaks.summary())                              # verdict, tangential count, P, common direction
    print(streaks.spot_shapes.head())                     # aspect ratio, angle to g, widths of every spot
    save_streak_check_figure(pattern, streaks, "results/streak_check")

WHAT IT CALCULATES
  The two explanations predict different spot shapes:
    - lattice rotation about the beam within the selected area (bending, subgrains) turns
      every reflection g about the direct beam, so each spot is elongated along its OWN
      tangent (perpendicular to g), by a length that grows with |g|;
    - astigmatism of the diffraction (intermediate) lens and drift or shift of the pattern
      during the exposure elongate ALL spots, the direct beam included, along ONE common
      direction, by a length that does not depend on |g|.
  1. Background: the azimuthal median at each radius from the centre (halo, diffuse rings)
     and then a coarse median (background_box_px) are subtracted; the noise is the local
     median absolute deviation x 1.4826 (Rousseeuw & Croux, J. Am. Stat. Assoc. 88 (1993)
     1273). Signal-to-noise of each spot = smoothed background-free intensity / noise.
  2. Shape of each spot with signal-to-noise >= minimum_signal_to_noise that is neither
     saturated (more than 2 pixels at saturation_level) nor touching its measuring window:
     the intensity-weighted second moments (covariance) of the pixels >= 30 % of its peak
     that are connected to it. The eigenvectors give the major axis (direction phi) and the
     aspect ratio sqrt(major / minor eigenvalue); widths along g (radial) and across g
     (tangential) are corrected for the 30 % cut with a factor found on a Gaussian spot.
  3. Spots with aspect ratio >= minimum_aspect_ratio are "streaked". psi = angle between a
     streak and its g (0-90 deg); "tangential" means psi > 60 deg.
  4. Common-direction model: the axial mean of the streak directions phi_c (angles taken
     modulo 180 deg, averaged as 2 phi; resultant length R = 1 when all are parallel,
     0 when spread evenly; Mardia & Jupp, Directional Statistics, Wiley 2000, ch. 2-3) is the
     direction every streak would have if the cause were instrumental. From the azimuths of
     the same spots, the fraction that would then look tangential is computed; the observed
     tangential count is tested against it with a one-sided binomial test (P small: the
     streaks follow their own tangents, not one common direction).
  5. Theil-Sen slope (median of pairwise slopes; Sen, J. Am. Stat. Assoc. 63 (1968) 1379)
     of the tangential width (FWHM) against the distance from the centre, with its 95 %
     interval, in degrees: a positive slope is an angular spread that grows with |g|.
  6. Verdict (as in the paper): "lattice rotation" when P < 0.01 and the streaks deviate less
     from their tangents than from the common direction ("; width grows with |g|" when the
     lower end of the slope interval is above zero); "consistent with an instrumental common
     direction" when they deviate less from the common direction; otherwise "undecided".
  The direct beam's own aspect ratio is reported too: astigmatism or drift elongates it as
  well, lattice rotation does not.
  (Ported from the user's tested code, matsci-microscopy-toolkit mstk/saed/shape.py
  common_direction_test / spot_table, and the paper's analysis/saed_reindex/streak_checks.py.)

THE RESULT (StreakOriginTest)
  verdict, spots_measured, streaked_spots, tangential_observed, tangential_expected_fraction,
  p_value, common_direction_deg, common_direction_strength, mean_deviation_from_tangent_deg,
  mean_deviation_from_common_direction_deg, tangential_width_slope_deg (slope, low, high),
  radial_width_slope_percent (slope, low, high), aspect_ratio_median, direct_beam (dict),
  spot_shapes (table), center_row_col; .summary() gives a text.

NOTES
  - Angles (phi, azimuth, common direction) are in image coordinates: degrees from the
    +column direction toward +row, i.e. CLOCKWISE on the displayed pattern (rows grow
    downward), 0-180 deg.
  - Thick or strongly bent crystals and dynamical effects also change spot shapes; a spot
    that is a double-diffraction or HOLZ spot is not a matrix spot: test the zero-layer spots.
  - saturation_level: the camera's saturation value. Default: 99.5 % of the brightest pixel
    of the pattern (254 for an 8-bit export, as in the paper).
  - Fewer than 5 measured spots, or fewer than 3 streaked ones, give no test; the verdict says so.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy import ndimage
from scipy.stats import binom, theilslopes

from tem_analyses.saed._reciprocal_geometry import refine_zero_layer_net
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import IMAGE_COLORMAP, PANEL_SIZE_IN, apply_journal_style

FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))


@dataclass
class StreakOriginTest:
    verdict: str
    spots_measured: int
    streaked_spots: int
    tangential_observed: int              # streaked spots with psi > 60 deg
    tangential_expected_fraction: float   # that fraction if every streak followed the common direction
    p_value: float                        # one-sided binomial P of the tangential count under the common-direction model
    common_direction_deg: float
    common_direction_strength: float      # resultant length R of the streak directions (1 = all parallel)
    mean_deviation_from_tangent_deg: float
    mean_deviation_from_common_direction_deg: float
    tangential_width_slope_deg: tuple     # Theil-Sen slope of tangential FWHM vs distance (deg), 95 % low, high
    radial_width_slope_percent: tuple     # the same for the radial FWHM (% = spread in d)
    aspect_ratio_median: float
    direct_beam: dict
    spot_shapes: pd.DataFrame
    center_row_col: tuple

    def summary(self):
        """A few lines of text with the main numbers."""
        lines = [f"Verdict: {self.verdict}",
                 f"Spots measured {self.spots_measured}, streaked (aspect >= threshold) {self.streaked_spots}, "
                 f"median aspect ratio {self.aspect_ratio_median:.2f}"]
        if np.isfinite(self.p_value):
            lines.append(f"Tangential {self.tangential_observed}/{self.streaked_spots}; expected fraction if one common "
                         f"direction {self.tangential_expected_fraction:.2f}; P = {self.p_value:.3g}")
            lines.append(f"Common direction {self.common_direction_deg:.1f} deg (strength R = {self.common_direction_strength:.2f}); "
                         f"mean deviation from tangents {self.mean_deviation_from_tangent_deg:.1f} deg, from the common "
                         f"direction {self.mean_deviation_from_common_direction_deg:.1f} deg")
        if self.tangential_width_slope_deg:
            s = self.tangential_width_slope_deg
            lines.append(f"Tangential width vs distance: {s[0]:.2f} deg (95 % {s[1]:.2f} to {s[2]:.2f})")
        if self.direct_beam:
            lines.append(f"Direct beam: aspect {self.direct_beam['aspect_ratio']:.2f}, direction "
                         f"{self.direct_beam['direction_deg']:.1f} deg ({self.direct_beam['pixels']} px)")
        return "\n".join(lines)


def streak_origin_test(pattern, match=None, spots=None, center=None, minimum_signal_to_noise=10.0,
                       minimum_aspect_ratio=1.5, saturation_level=None, valid_mask=None, window_half_width_px=14,
                       threshold_fraction=0.3, background_box_px=61):
    """Test whether the spot streaks follow their own tangents (lattice rotation) or one common direction
    (astigmatism, drift); returns a StreakOriginTest.

    pattern:      the TEMData pattern.
    match:        its ZoneAxisMatch; then its zero-layer spots are measured (re-selected within 0.1 of a net node)
                  about their Friedel-pair centre.
    spots:        or any spot table (row, col) to measure instead (e.g. twin spots); then give center=(row, col)
                  unless a match is given too.
    valid_mask:   True where the detector is usable (e.g. False over a burned-in scale bar or a beam stop).
    """
    image = np.asarray(pattern.data, dtype=float)
    if match is not None:
        # Friedel-pair centre and the closely indexed zero-layer spots (see tem_analyses.saed._reciprocal_geometry)
        refined, _ = refine_zero_layer_net(match.indexed_spots, match)
        center = refined.spot_lattice.center_row_col
        spots = refined.indexed_spots if spots is None else spots
    if spots is None or center is None:
        raise ValueError("Give a ZoneAxisMatch (match=...), or a spot table together with center=(row, col).")
    center = (float(center[0]), float(center[1]))
    valid = np.ones(image.shape, bool) if valid_mask is None else np.asarray(valid_mask, bool)
    saturation = 0.995 * image.max() if saturation_level is None else float(saturation_level)

    background_free, signal_to_noise = _background_free_image(image, center, valid, background_box_px)
    smoothed = ndimage.gaussian_filter(background_free, 1.0)
    smoothed_snr = ndimage.gaussian_filter(signal_to_noise, 1.0)
    rows = [_spot_shape(smoothed, image, smoothed_snr, spot.row, spot.col, center, saturation,
                        window_half_width_px, threshold_fraction, label) for label, spot in spots.iterrows()]
    shapes = pd.DataFrame([row for row in rows if row is not None], columns=_SHAPE_COLUMNS)
    measured = shapes[(shapes.signal_to_noise >= minimum_signal_to_noise) & (shapes.saturated_pixels <= 2)
                      & ~shapes.touches_window & (shapes.distance_px >= 1)].reset_index(drop=True)
    result = _common_direction_test(measured, minimum_aspect_ratio)
    return StreakOriginTest(spot_shapes=measured, direct_beam=_direct_beam_shape(image, center, saturation),
                            center_row_col=center, **result)


def save_streak_check_figure(pattern, streaks, path, magnification=4.0):
    """Save the pattern with an ellipse on every measured spot (its shape, magnified): tangential streaks in
    blue, radial ones in green, the rest white; the common direction as a line through the centre. PNG + TIFF."""
    apply_journal_style()
    image = np.asarray(pattern.data, dtype=float)
    pixel_size = pattern.axes[-1].scale
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * image.shape[0] / image.shape[1]))
    positive = image[image > 0]
    low, high = np.percentile(positive, [60, 99.9]) if positive.size else (1.0, 10.0)        # display only
    ax.imshow(np.maximum(image, low), cmap=IMAGE_COLORMAP, norm=LogNorm(low, high),
              extent=[0, image.shape[1] * pixel_size, image.shape[0] * pixel_size, 0], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()
    colors = {"tangential": "#4D8BFF", "radial": "#7CFF6B", "other": "white", "round": "#9A9A9A"}
    for _, spot in streaks.spot_shapes.iterrows():
        kind = "round" if not spot.streaked else ("tangential" if spot.angle_to_g_deg > 60
                                                  else "radial" if spot.angle_to_g_deg < 30 else "other")
        width = magnification * FWHM_PER_SIGMA * spot.sigma_major_px * pixel_size
        height = magnification * FWHM_PER_SIGMA * spot.sigma_minor_px * pixel_size
        # image coordinates: the angle phi runs clockwise on screen, which is matplotlib's sense with y pointing down
        ax.add_patch(Ellipse(((spot.col + 0.5) * pixel_size, (spot.row + 0.5) * pixel_size), width, height,
                             angle=spot.major_axis_deg, fill=False, edgecolor=colors[kind], linewidth=1.2))
    if np.isfinite(streaks.common_direction_deg):
        angle = np.radians(streaks.common_direction_deg)
        half = 0.45 * min(image.shape) * pixel_size
        cx, cy = (streaks.center_row_col[1] + 0.5) * pixel_size, (streaks.center_row_col[0] + 0.5) * pixel_size
        ax.plot([cx - half * np.cos(angle), cx + half * np.cos(angle)], [cy - half * np.sin(angle), cy + half * np.sin(angle)],
                linestyle=":", color="white", linewidth=1.2)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor=colors[k], label=label)
               for k, label in (("tangential", "streak along tangent"), ("radial", "streak along g"),
                                ("other", "streak, oblique"), ("round", "not streaked"))]
    handles.append(Line2D([], [], linestyle=":", color="white", label="common direction"))
    legend = ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.6, facecolor="black",
                       edgecolor="none", handletextpad=0.3, borderpad=0.3)
    for text in legend.get_texts():
        text.set_color("white")
    ax.set_title(f"Streaks: {streaks.tangential_observed}/{streaks.streaked_spots} tangential, P = {streaks.p_value:.2g}"
                 if np.isfinite(streaks.p_value) else "Streaks: too few streaked spots")
    add_scale_bar(ax, image.shape[1] * pixel_size, pattern.axes[-1].units)
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
_SHAPE_COLUMNS = ["spot", "row", "col", "distance_px", "azimuth_deg", "major_axis_deg", "angle_to_g_deg", "aspect_ratio",
                  "streaked", "sigma_major_px", "sigma_minor_px", "sigma_radial_px", "sigma_tangential_px",
                  "fwhm_radial_px", "fwhm_tangential_px", "signal_to_noise", "saturated_pixels", "touches_window"]


def _coarse_median(values, size, step=4):
    """Median filter computed on a 1/step-scale copy and enlarged back (fast); as in the paper's code."""
    small = ndimage.median_filter(values[::step, ::step], size=max(3, size // step) | 1)
    large = ndimage.zoom(small, step, order=1)
    out = np.empty_like(values, dtype=float)
    rows, cols = min(large.shape[0], values.shape[0]), min(large.shape[1], values.shape[1])
    out[:rows, :cols] = large[:rows, :cols]
    out[rows:, :cols] = out[rows - 1:rows, :cols]
    out[:, cols:] = out[:, cols - 1:cols]
    return out


def _background_free_image(image, center, valid, box_px):
    """(intensity without the radial and smooth background, signal-to-noise map)."""
    rows, cols = np.indices(image.shape)
    radius = np.hypot(rows - center[0], cols - center[1]).astype(int)
    # median intensity at every whole-pixel radius (usable pixels only): the halo and diffuse rings
    labels = np.where(valid, radius + 1, 0)
    profile = np.nan_to_num(np.asarray(ndimage.median(image, labels=labels, index=np.arange(1, radius.max() + 2))))
    without_rings = np.where(valid, image - profile[radius], 0.0)
    background_free = without_rings - _coarse_median(without_rings, box_px)
    noise = 1.4826 * _coarse_median(np.abs(background_free), box_px)
    noise = np.maximum(noise, max(0.5, np.percentile(noise[valid], 5)))
    return background_free, np.where(valid, background_free / noise, 0.0)


def _moments(smoothed, raw, row, col, half_width, fraction, saturation):
    """Covariance (2 x 2, (x = col, y = row) px^2) of the pixels >= fraction x peak connected to the spot,
    saturated pixel count, touches-window flag; None if the window leaves the image or has no peak."""
    r0, c0 = int(round(row)), int(round(col))
    if r0 - half_width < 0 or c0 - half_width < 0:
        return None
    window = smoothed[r0 - half_width:r0 + half_width + 1, c0 - half_width:c0 + half_width + 1]
    if window.shape != (2 * half_width + 1, 2 * half_width + 1):
        return None
    peak = window[half_width - 1:half_width + 2, half_width - 1:half_width + 2].max()
    if peak <= 0:
        return None
    regions, _ = ndimage.label(window >= fraction * peak)
    keep = regions == regions[half_width - 1:half_width + 2, half_width - 1:half_width + 2].max()
    weights = np.where(keep, window, 0.0)
    total = weights.sum()
    yy, xx = np.mgrid[-half_width:half_width + 1, -half_width:half_width + 1]
    mean_x, mean_y = (weights * xx).sum() / total, (weights * yy).sum() / total
    covariance = np.array([[(weights * (xx - mean_x) ** 2).sum(), (weights * (xx - mean_x) * (yy - mean_y)).sum()],
                           [(weights * (xx - mean_x) * (yy - mean_y)).sum(), (weights * (yy - mean_y) ** 2).sum()]]) / total
    raw_window = raw[r0 - half_width:r0 + half_width + 1, c0 - half_width:c0 + half_width + 1]
    saturated = int((raw_window[keep] >= saturation).sum())
    touches = bool(keep[0].any() or keep[-1].any() or keep[:, 0].any() or keep[:, -1].any())
    return covariance, saturated, touches


def _threshold_correction(fraction=0.3, sigma=3.0):
    """sigma_true / sigma_measured for a round Gaussian spot under the fraction-of-peak cut (about 1.6 at 30 %)."""
    yy, xx = np.mgrid[-30:31, -30:31]
    spot = 100 * np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    covariance = _moments(spot, np.zeros_like(spot), 30, 30, 30, fraction, np.inf)[0]
    return float(sigma / np.sqrt(covariance[0, 0]))


def _spot_shape(smoothed, raw, smoothed_snr, row, col, center, saturation, half_width, fraction, label):
    """One row of the shape table, or None."""
    measured = _moments(smoothed, raw, row, col, half_width, fraction, saturation)
    if measured is None:
        return None
    covariance, saturated, touches = measured
    correction = _threshold_correction(fraction)
    offset = np.array([col - center[1], row - center[0]])              # (x, y) in image axes, y down
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        return None
    radial = offset / distance
    tangential = np.array([-radial[1], radial[0]])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, 1]
    r0, c0 = int(round(row)), int(round(col))
    snr = float(smoothed_snr[max(r0 - 1, 0):r0 + 2, max(c0 - 1, 0):c0 + 2].max())
    aspect = float(np.sqrt(eigenvalues[1] / max(eigenvalues[0], 1e-9)))
    sigma_radial = float(np.sqrt(radial @ covariance @ radial) * correction)
    sigma_tangential = float(np.sqrt(tangential @ covariance @ tangential) * correction)
    return [label, float(row), float(col), distance, float(np.degrees(np.arctan2(offset[1], offset[0])) % 180),
            float(np.degrees(np.arctan2(major[1], major[0])) % 180),
            float(np.degrees(np.arccos(min(1.0, abs(major @ radial))))), aspect, False,
            float(np.sqrt(eigenvalues[1]) * correction), float(np.sqrt(max(eigenvalues[0], 0)) * correction),
            sigma_radial, sigma_tangential, FWHM_PER_SIGMA * sigma_radial, FWHM_PER_SIGMA * sigma_tangential,
            snr, saturated, touches]


def _axial_mean(angles_deg):
    """Mean of axial angles (period 180 deg) and the resultant length R (1: all parallel, 0: evenly spread)."""
    doubled = np.radians(2 * np.asarray(angles_deg, dtype=float))
    c, s = np.cos(doubled).mean(), np.sin(doubled).mean()
    return float(np.degrees(np.arctan2(s, c)) / 2 % 180), float(np.hypot(c, s))


def _axial_difference(a, b):
    """|a - b| for axial angles, folded into 0-90 deg."""
    return np.abs((np.asarray(a, dtype=float) - b + 90) % 180 - 90)


def _common_direction_test(shapes, minimum_aspect, minimum_streaked=3):
    """The binomial common-direction test, deviations, Theil-Sen slopes and the verdict."""
    nan = float("nan")
    result = dict(verdict="too few spots", spots_measured=len(shapes), streaked_spots=0, tangential_observed=0,
                  tangential_expected_fraction=nan, p_value=nan, common_direction_deg=nan, common_direction_strength=nan,
                  mean_deviation_from_tangent_deg=nan, mean_deviation_from_common_direction_deg=nan,
                  tangential_width_slope_deg=(), radial_width_slope_percent=(), aspect_ratio_median=nan)
    if len(shapes) < 5:                     # as in the paper: no statistics on fewer than five spots
        result["verdict"] = f"too few spots measured ({len(shapes)}; at least 5 needed)"
        return result
    streaked = shapes.aspect_ratio.to_numpy() >= minimum_aspect
    shapes["streaked"] = streaked
    phi, azimuth = shapes.major_axis_deg.to_numpy(), shapes.azimuth_deg.to_numpy()
    result.update(streaked_spots=int(streaked.sum()), aspect_ratio_median=float(shapes.aspect_ratio.median()))
    slope = theilslopes(shapes.fwhm_tangential_px, shapes.distance_px)
    radial_slope = theilslopes(shapes.fwhm_radial_px, shapes.distance_px)
    result.update(tangential_width_slope_deg=tuple(float(np.degrees(v)) for v in (slope[0], slope[2], slope[3])),
                  radial_width_slope_percent=tuple(float(100 * v) for v in (radial_slope[0], radial_slope[2], radial_slope[3])))
    verdict = "no streaking above the instrumental width"
    if streaked.sum() >= minimum_streaked:
        common, strength = _axial_mean(phi[streaked])
        angle_to_g = _axial_difference(phi[streaked], azimuth[streaked])
        if_common = _axial_difference(common, azimuth[streaked])      # angle to g each streak WOULD have
        observed = int((angle_to_g > 60).sum())
        expected = float((if_common > 60).mean())
        p_value = float(binom.sf(observed - 1, int(streaked.sum()), max(expected, 1e-3)))
        tangent = (azimuth[streaked] + 90) % 180
        from_tangent = float(_axial_difference(phi[streaked], tangent).mean())
        from_common = float(_axial_difference(phi[streaked], common).mean())
        result.update(tangential_observed=observed, tangential_expected_fraction=expected, p_value=p_value,
                      common_direction_deg=common, common_direction_strength=strength,
                      mean_deviation_from_tangent_deg=from_tangent, mean_deviation_from_common_direction_deg=from_common)
        if p_value < 0.01 and from_tangent < from_common:
            verdict = "lattice rotation (tangential, not a common direction)"
            if result["tangential_width_slope_deg"][1] > 0:
                verdict += "; width grows with |g|"
        elif from_common < from_tangent:
            verdict = "consistent with an instrumental common direction"
        else:
            verdict = "undecided"
    result["verdict"] = verdict
    return result


def _direct_beam_shape(image, center, saturation):
    """Aspect ratio and direction (image axes) of the saturated core connected to the centre; when the centre is
    not saturated, of the pixels above half its peak."""
    r0, c0 = int(round(center[0])), int(round(center[1]))
    if not (0 <= r0 < image.shape[0] and 0 <= c0 < image.shape[1]):
        return {}
    peak = image[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4].max()
    level = saturation if peak >= saturation else 0.5 * peak
    regions, _ = ndimage.label(image >= level)
    label = regions[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4].max()
    if not label:
        return {}
    rows, cols = np.nonzero(regions == label)
    if len(rows) < 3:
        return {}
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(np.column_stack([cols, rows]).astype(float).T))
    return dict(pixels=int(len(rows)), aspect_ratio=float(np.sqrt(eigenvalues[1] / max(eigenvalues[0], 1e-9))),
                direction_deg=float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])) % 180),
                saturated=bool(peak >= saturation))
