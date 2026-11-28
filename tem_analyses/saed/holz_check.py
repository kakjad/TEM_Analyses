"""
Check the candidate HOLZ (higher-order Laue zone) spots of a zone-axis pattern:
do the spots that are NOT on the zero-layer net sit where the next Laue layers of
the crystal project, more often than chance, and how far are they from being
excited (their excitation error s)?

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.zone_axis import identify_zone_axis
    from tem_analyses.saed.holz_check import check_holz_spots, save_holz_check_figure

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    matrix = make_crystal("IN625 matrix", a_nm=0.3595, space_group=225, atoms=[("Ni", (0, 0, 0))])
    match = identify_zone_axis(pattern, matrix)
    holz = check_holz_spots(pattern, match, matrix)      # voltage from the file; or voltage_kv=200
    print(holz.summary())                                # layer, ring radius, chance test, best tilt
    print(holz.holz_spots.head())                        # order, hkl, residual, excitation error of every spot
    print(holz.tilt_fits)                                # one small crystal tilt for all spots, both beam senses
    save_holz_check_figure(pattern, holz, "results/holz_check")

WHAT IT CALCULATES
  1. Laue layers. For zone axis [uvw] the reflections with h u + k v + l w = n (the
     generalised Weiss zone law) lie on parallel planes of reciprocal space, one per n.
     n = 0 is the zero-order Laue zone (ZOLZ, the zero-layer net a, b fitted by
     identify_zone_axis). The first layer that holds an allowed reflection has n = N (for
     fcc N = 1 or 2); its spacing along the beam is H = N / |r[uvw]| (1/nm), and its first
     reflection h1 (the shortest with h1 . [uvw] = N) projects onto the zero-layer net
     shifted by t. Layer m (m = +-1, +-2, +-3) is the zero-layer net shifted by m t.
     At the exact zone axis a layer m is excited on a ring of radius sqrt(2 m H / lambda),
     the HOLZ ring (Williams & Carter, Transmission Electron Microscopy, 2nd ed., Springer
     2009, ch. 20 (Laue zones, HOLZ ring radius) and ch. 21).
  2. Assignment. Every candidate spot (by default every spot that is neither on the zero
     layer nor the direct beam) is given the nearest node i a + j b + m t; it is a HOLZ
     spot when that node is closer than max(0.2 1/nm, 2 % of |g|). Its 3-D index is
     hkl = i h_a + j h_b + m h1, so hkl . [uvw] = m N. Other orders that also fall within
     the tolerance are listed (then the order is ambiguous).
  3. Chance test. Friedel pairs (g, -g) count as one unit. The same units are turned to
     random azimuths (|g| kept) many times; the fraction of units that land on a HOLZ
     position by chance gives the expected count, and the observed count is tested with a
     one-sided binomial test. Accepted when P < 0.01 and at least minimum_holz_spots
     spots are on the positions.
  4. Excitation error, Williams & Carter sign (ch. 12): s > 0 when the reciprocal-lattice
     point lies INSIDE the Ewald sphere. At the exact zone axis
         s = m' H - lambda |g|^2 / 2,   |g|^2 = |g_2D|^2 + (m H)^2,
     with g_2D the measured position (1/nm) and m' the Laue order counted positive on the
     side of the Ewald sphere. A zero-layer net looks the same from both sides, so the
     sense of the beam along [uvw] is not known from the fit: both m' = +m ("sense +1")
     and m' = -m ("sense -1") are evaluated. The single-spot tilt |s| / |g_2D| (mrad) is
     the smallest crystal tilt that would put one spot on the sphere.
  5. One small crystal tilt w = (w_x, w_y) (in the pattern plane) for all HOLZ spots: to
     first order it changes s by ds = -(w_x g_y - w_y g_x); w is found by linear least
     squares of the sum of s^2. The same tilt is applied to the zero-layer spots
     (s = -lambda |g|^2 / 2 at the zone axis), to see whether it is consistent with them.
  (Ported from the user's tested code, matsci-microscopy-toolkit mstk/saed/holz.py and
  mstk/saed/index.py pos_test, with the crystal given as a Crystal object.)

THE RESULT (HolzCheckResult)
  zone_axis, laue_layer_step (N), layer_spacing_per_nm (H), holz_shift_per_nm (t, x right
  y up), shift_fractions (t in units of a, b), shift_is_ambiguous, first_order_ring_radius_per_nm,
  wavelength_nm, number_of_candidates, holz_spots (table), chance_test (dict), tilt_fits
  (table), best_beam_sense, zero_layer_residual_percent_median, match_used, zero_layer_refinement;
  .summary() gives a text.

NOTES
  - Vectors are measured from the fitted pattern centre and multiplied by
    match.calibration_factor (the zero-layer net is the internal standard). First the centre
    and a, b are refitted to the spots within the position tolerance of the net
    (refine_zero_layer): identify_zone_axis accepts spots up to 0.2 |a| from a node, and on a
    pattern with many HOLZ spots those shifted the centre of the IN625 Fig. 3(c) pattern by 3 px.
  - When a fraction of the shift t (in units of a, b) lies within 0.03 of 0, 1/3, 1/2 or 2/3
    (shift_is_ambiguous, the paper's rule), HOLZ positions line up with zero-layer rows or with
    half-order, third-order (twin, superlattice) positions: a match there proves little.
  - A large s after the best tilt (much more than about 0.15 1/nm) means the spot is not
    excited by a thin, flat crystal at this orientation: either the crystal is bent or thick
    (relrods), or the spot has another origin (double diffraction, a second crystal). The
    position test alone is then only a candidate assignment.
  - Pass candidate_spots (index labels of `spots`) to test only the spots that other
    explanations (twins, second phases) have not already taken.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.stats import binom

from tem_analyses.saed._reciprocal_geometry import (allowed_hkl_grid, cartesian_reciprocal_basis, friedel_groups, indices_label,
                                       lattice_vectors_per_nm, matrix_spot_mask, refine_zero_layer_net,
                                       rotate_groups_randomly, spot_vectors_per_nm,
                                       tolerance_per_nm, unit_direction, vectors_to_rows_cols, voltage_kv_of,
                                       zero_layer_nodes)
from tem_analyses.saed.diffraction_spots import find_diffraction_spots
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import IMAGE_COLORMAP, PANEL_SIZE_IN, apply_journal_style
from tem_analyses.shared_physics_modules.electron_wavelength import electron_wavelength_nm

LAUE_ORDERS = (-3, -2, -1, 1, 2, 3)
ORDER_COLORS = {1: "#4D8BFF", 2: "#7CFF6B", 3: "#FF3FD2"}      # HOLZ order |m| in the figure (no orange)


@dataclass
class HolzCheckResult:
    zone_axis: tuple
    hkl_a: tuple
    hkl_b: tuple
    laue_layer_step: int                 # N: the first layer holds reflections with hkl . [uvw] = N
    first_layer_reflection: tuple        # h1, the shortest allowed reflection of that layer
    layer_spacing_per_nm: float          # H = N / |r[uvw]|
    holz_shift_per_nm: np.ndarray        # t (x right, y up): layer m = zero-layer net shifted by m t
    shift_fractions: tuple               # t in units of a and b (0-1)
    shift_is_ambiguous: bool             # a fraction of t within 0.03 of 0, 1/3, 1/2, 2/3 or 1 (as the paper)
    first_order_ring_radius_per_nm: float
    wavelength_nm: float
    number_of_candidates: int
    holz_spots: pd.DataFrame
    chance_test: dict
    tilt_fits: pd.DataFrame
    best_beam_sense: int                 # +1 or -1: the sense with the smaller RMS s at the zone axis
    zero_layer_residual_percent_median: float
    match_used: object                   # the ZoneAxisMatch used (after refine_zero_layer)
    zero_layer_refinement: dict          # centre shift (px) and calibration factor before / after the refinement

    def summary(self):
        """A few lines of text with the main numbers."""
        chance = self.chance_test
        lines = [f"Zone axis [{' '.join(str(v) for v in self.zone_axis)}]: first Laue layer N = {self.laue_layer_step}, "
                 f"spacing H = {self.layer_spacing_per_nm:.4f} 1/nm, first-order HOLZ ring radius "
                 f"{self.first_order_ring_radius_per_nm:.2f} 1/nm (lambda = {self.wavelength_nm:.6f} nm)",
                 f"Shift t = {np.round(self.holz_shift_per_nm, 3).tolist()} 1/nm = {np.round(self.shift_fractions, 3).tolist()}"
                 f" of (a, b){' (a rational fraction: ambiguous)' if self.shift_is_ambiguous else ''}",
                 f"HOLZ spots: {len(self.holz_spots)} of {self.number_of_candidates} candidates; chance test: "
                 f"{chance['units_hit']} of {chance['units']} Friedel units hit, {chance['expected_units']} expected by chance, "
                 f"P = {chance['p_value']:.3g} -> {'accepted' if chance['accepted'] else 'NOT accepted'}"]
        if len(self.holz_spots):
            orders = self.holz_spots.laue_order.value_counts().sort_index().to_dict()
            lines.append(f"Orders m: {orders}; residual median {self.holz_spots.residual_percent.median():.2f} % "
                         f"(zero layer {self.zero_layer_residual_percent_median:.2f} %)")
            for sense in (1, -1):
                fit = self.tilt_fits[(self.tilt_fits.beam_sense == sense) & (self.tilt_fits.spots_used == "all orders")]
                if len(fit):
                    fit = fit.iloc[0]
                    lines.append(f"Beam sense {sense:+d}: RMS s at zone axis {fit.rms_s_zone_axis_per_nm:.3f} 1/nm; best tilt "
                                 f"{fit.best_tilt_mrad:.1f} mrad -> RMS s {fit.rms_s_after_tilt_per_nm:.3f} 1/nm, "
                                 f"{fit.spots_excited_after_tilt} of {fit.number_of_spots} within the excitation tolerance")
            lines.append(f"Best beam sense: {self.best_beam_sense:+d}")
        lines.append("Conclusion: " + self._conclusion())
        return "\n".join(lines)

    def _conclusion(self):
        """One plain sentence combining the position (chance) test, the shift ambiguity and the excitation test."""
        if not self.chance_test["accepted"] or not len(self.holz_spots):
            return "no evidence for higher-order Laue zone spots."
        best = self.tilt_fits[(self.tilt_fits.beam_sense == self.best_beam_sense)
                              & (self.tilt_fits.spots_used == "all orders")]
        excited = int(best.iloc[0].spots_excited_after_tilt) if len(best) else 0
        doubts = []
        if self.shift_is_ambiguous:
            doubts.append("the layer shift is a simple fraction of the net, so other spots (double diffraction, "
                          "twins, superlattice) sit at the same positions")
        if excited < len(self.holz_spots) / 2:
            doubts.append(f"only {excited} of {len(self.holz_spots)} spots can be excited by one small tilt")
        if doubts:
            return "the positions fit higher-order Laue zones, but " + "; and ".join(doubts) + \
                   ". Treat these as candidates, not as proof of HOLZ reflections."
        return "consistent higher-order Laue zone reflections (positions and excitation both fit)."


def check_holz_spots(pattern, match, crystal, spots=None, candidate_spots=None, voltage_kv=None,
                     laue_orders=LAUE_ORDERS, position_tolerance_per_nm=0.2, relative_tolerance=0.02,
                     excitation_tolerance_per_nm=0.15, minimum_holz_spots=4, number_of_random_trials=200, seed=0,
                     refine_zero_layer=True):
    """Laue order, 3-D index, position residual and excitation error of every candidate HOLZ spot; a HolzCheckResult.

    pattern, match, crystal:  the TEMData pattern, its ZoneAxisMatch (identify_zone_axis) and the matrix Crystal.
    spots:                    the spot table (default: find_diffraction_spots(pattern), as identify_zone_axis uses).
    candidate_spots:          index labels (or a True/False mask) of the spots to test; default every spot that is
                              neither on the zero-layer net nor the direct beam.
    voltage_kv:               only if the pattern's metadata has no voltage_kV.
    number_of_random_trials:  random-azimuth controls of the chance test (0 = skip the test).
    refine_zero_layer:        refit the centre and a, b to the spots that sit closely on the net first (recommended;
                              False uses the match exactly as given).
    """
    spots = find_diffraction_spots(pattern) if spots is None else spots
    refinement = dict(refined=False)
    if refine_zero_layer:
        match, refinement = refine_zero_layer_net(spots, match)
    wavelength = float(electron_wavelength_nm(voltage_kv_of(pattern, voltage_kv)))
    g = spot_vectors_per_nm(spots, match)
    a, b = lattice_vectors_per_nm(match)
    tolerances = (position_tolerance_per_nm, relative_tolerance)
    on_zero_layer, is_direct_beam, _ = zero_layer_nodes(g, a, b, *tolerances)
    on_zero_layer |= matrix_spot_mask(spots, match) & ~is_direct_beam    # the spots the zone-axis fit indexed
    candidates = _candidate_positions(spots, candidate_spots, on_zero_layer | is_direct_beam)

    layer = _laue_layer(crystal, match.zone_axis, match.hkl_a, match.hkl_b, a, b)
    t = layer["shift"]

    # 2. nearest node i a + j b + m t of every candidate; HOLZ spot when within the tolerance
    rows = []
    for position in candidates:
        order, i, j, distance, others = _nearest_holz_node(g[position], a, b, t, laue_orders, *tolerances)
        if distance >= tolerance_per_nm(g[position], *tolerances)[0]:
            continue
        rows.append(_spot_row(spots, position, g[position], order, i, j, distance, others, match, layer, crystal,
                              wavelength))
    holz_spots = pd.DataFrame(rows, columns=_SPOT_COLUMNS)

    # 3. chance test on Friedel units turned to random azimuths
    chance = _chance_test(g, candidates, a, b, t, laue_orders, tolerances, minimum_holz_spots,
                          number_of_random_trials, np.random.default_rng(seed))

    # 4-5. excitation errors and one best tilt for each beam sense
    zero_layer_g = g[on_zero_layer]
    tilt_fits, holz_spots = _tilt_fits(holz_spots, zero_layer_g, layer["spacing"], wavelength, excitation_tolerance_per_nm)
    best_sense = 1
    if len(tilt_fits):
        all_orders = tilt_fits[tilt_fits.spots_used == "all orders"].set_index("beam_sense")
        best_sense = 1 if all_orders.loc[1, "rms_s_zone_axis_per_nm"] <= all_orders.loc[-1, "rms_s_zone_axis_per_nm"] else -1

    zero_layer_residual = _zero_layer_residual_percent(zero_layer_g, a, b)
    fractions = tuple(float(v) for v in np.linalg.solve(np.column_stack([a, b]), t) % 1.0)
    ambiguous = min(abs(x - round(x * q) / q) for q in (2, 3) for x in fractions) < 0.03
    return HolzCheckResult(tuple(int(v) for v in match.zone_axis), tuple(int(v) for v in match.hkl_a),
                           tuple(int(v) for v in match.hkl_b), layer["N"], layer["h1"], layer["spacing"], t, fractions,
                           bool(ambiguous), float(np.sqrt(2 * layer["spacing"] / wavelength)), wavelength,
                           len(candidates), holz_spots, chance, tilt_fits, best_sense, zero_layer_residual, match,
                           refinement)


def save_holz_check_figure(pattern, holz, path, beam_sense=None):
    """Save the pattern with zero-layer spots (white), HOLZ spots coloured by order, and the HOLZ rings
    (first and second order) after the best single tilt, for beam_sense (default holz.best_beam_sense). PNG + TIFF."""
    apply_journal_style()
    match = holz.match_used
    image = np.asarray(pattern.data, dtype=float)
    pixel_size = pattern.axes[-1].scale
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * image.shape[0] / image.shape[1]))
    ax.imshow(_display_image(image), cmap=IMAGE_COLORMAP, norm=LogNorm(*_display_limits(image)),
              extent=[0, image.shape[1] * pixel_size, image.shape[0] * pixel_size, 0], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()

    for _, spot in match.indexed_spots.iterrows():
        ax.add_patch(plt.Circle(((spot.col + 0.5) * pixel_size, (spot.row + 0.5) * pixel_size), 7 * pixel_size,
                                fill=False, edgecolor="white", linewidth=0.8))
    for _, spot in holz.holz_spots.iterrows():
        ax.add_patch(plt.Rectangle(((spot.col + 0.5 - 7) * pixel_size, (spot.row + 0.5 - 7) * pixel_size),
                                   14 * pixel_size, 14 * pixel_size, fill=False, linewidth=1.4,
                                   edgecolor=ORDER_COLORS.get(abs(int(spot.laue_order)), "white")))

    sense = holz.best_beam_sense if beam_sense is None else beam_sense
    fit = holz.tilt_fits[(holz.tilt_fits.beam_sense == sense) & (holz.tilt_fits.spots_used == "all orders")]
    omega = np.zeros(2) if fit.empty else np.array([fit.iloc[0].tilt_x_mrad, fit.iloc[0].tilt_y_mrad]) * 1e-3
    centre = np.array([omega[1], -omega[0]]) / holz.wavelength_nm           # Laue-circle centre after the tilt (1/nm)
    angles = np.linspace(0, 2 * np.pi, 721)
    for order in (1, 2):
        radius_squared = (2 * order * holz.layer_spacing_per_nm / holz.wavelength_nm
                          - (order * holz.layer_spacing_per_nm) ** 2 + (omega @ omega) / holz.wavelength_nm ** 2)
        ring = centre + np.sqrt(radius_squared) * np.column_stack([np.cos(angles), np.sin(angles)])
        ring_rows, ring_cols = vectors_to_rows_cols(ring, match)
        ax.plot((ring_cols + 0.5) * pixel_size, (ring_rows + 0.5) * pixel_size, linestyle="--", linewidth=1.0,
                color=ORDER_COLORS[order])
    ax.set_xlim(0, image.shape[1] * pixel_size); ax.set_ylim(image.shape[0] * pixel_size, 0)

    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="white", label="zero layer")]
    handles += [Line2D([], [], marker="s", linestyle="", markerfacecolor="none", markeredgecolor=ORDER_COLORS[m],
                       label=f"HOLZ order {m}") for m in (1, 2, 3) if (holz.holz_spots.laue_order.abs() == m).any()]
    handles += [Line2D([], [], linestyle="--", color=ORDER_COLORS[1], label=f"ring, sense {sense:+d}, best tilt")]
    legend = ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.6, facecolor="black",
                       edgecolor="none", handletextpad=0.3, borderpad=0.3)
    for text in legend.get_texts():
        text.set_color("white")
    ax.set_title("HOLZ check, zone " + indices_label(holz.zone_axis))
    add_scale_bar(ax, image.shape[1] * pixel_size, pattern.axes[-1].units)
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _display_limits(image):
    """Log-display limits (display only): the 60th and 99.9th percentiles of the positive pixels."""
    positive = image[image > 0]
    return tuple(np.percentile(positive, [60, 99.9])) if positive.size else (1.0, 10.0)


def _display_image(image):
    """The pattern with pixels below the lower display limit raised to it (8-bit exports hold many zeros,
    which a logarithmic display cannot show)."""
    return np.maximum(image, _display_limits(image)[0])


_SPOT_COLUMNS = ["spot", "row", "col", "g_x_per_nm", "g_y_per_nm", "g_per_nm", "laue_order", "other_orders_within_tolerance",
                 "h", "k", "l", "hkl_dot_zone_axis", "g_3d_model_per_nm", "residual_per_nm", "residual_percent",
                 "s_zone_axis_sense_plus_per_nm", "single_spot_tilt_sense_plus_mrad",
                 "s_zone_axis_sense_minus_per_nm", "single_spot_tilt_sense_minus_mrad"]


def _candidate_positions(spots, candidate_spots, not_candidates):
    """Row positions (0 .. n-1) of the spots to test."""
    if candidate_spots is None:
        return np.flatnonzero(~not_candidates)
    selection = np.asarray(candidate_spots)
    if selection.dtype == bool:
        return np.flatnonzero(selection)
    positions = spots.index.get_indexer(selection)
    if (positions < 0).any():
        raise ValueError("Spots must be given as index labels of the spot table (e.g. spots.index[...]) or a True/False mask.")
    return positions


def _laue_layer(crystal, zone_axis, hkl_a, hkl_b, a, b, max_index=6):
    """N, h1, layer spacing H and the 2-D shift t of the first Laue layer, for the fitted net a, b."""
    reciprocal = cartesian_reciprocal_basis(crystal)
    zone = np.asarray(zone_axis, dtype=int)
    zone_direction = unit_direction(crystal, zone)
    hkl = allowed_hkl_grid(crystal, max_index)
    layer_number = hkl @ zone
    off_zero_layer = layer_number != 0
    step = int(np.abs(layer_number[off_zero_layer]).min())
    first_layer = hkl[layer_number == step]
    lengths = np.linalg.norm(first_layer @ reciprocal, axis=1)
    h1 = first_layer[np.argmin(lengths)]                        # shortest; ties: first in itertools order
    g1 = h1 @ reciprocal
    spacing = float(g1 @ zone_direction)                       # = N / |r[uvw]|
    # in-plane part of g1, written as a combination of the 3-D vectors of hkl_a and hkl_b; the same
    # combination of the measured a and b is its image in the pattern
    in_plane_basis = np.column_stack([np.asarray(hkl_a, float) @ reciprocal, np.asarray(hkl_b, float) @ reciprocal])
    coefficients = np.linalg.lstsq(in_plane_basis, g1 - spacing * zone_direction, rcond=None)[0]
    shift = coefficients[0] * np.asarray(a) + coefficients[1] * np.asarray(b)
    return dict(N=step, h1=tuple(int(v) for v in h1), spacing=spacing, shift=shift, reciprocal=reciprocal,
                zone_direction=zone_direction)


def _nearest_nodes(g, a, b, shift):
    """For each vector of g (n, 2): whole numbers (i, j) (n, 2) and distance (n,) of the nearest node
    i a + j b + shift. The 3 x 3 neighbours of the rounded position are checked, which is exact for the
    reduced (Gauss-reduced) bases used here."""
    g = np.atleast_2d(np.asarray(g, dtype=float))
    basis = np.column_stack([a, b])
    rounded = np.round(np.linalg.solve(basis, (g - shift).T).T)                      # (n, 2)
    neighbours = np.array([(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)])    # (9, 2)
    trial = rounded[:, None, :] + neighbours[None, :, :]                           # (n, 9, 2)
    distances = np.linalg.norm(g[:, None, :] - (trial @ basis.T + shift), axis=2)  # (n, 9)
    best = np.argmin(distances, axis=1)
    rows = np.arange(len(g))
    return trial[rows, best].astype(int), distances[rows, best]


def _nearest_holz_node(g, a, b, t, orders, absolute, relative):
    """(order m, i, j, distance) of the nearest node i a + j b + m t to one vector g, and the other orders
    within the tolerance."""
    nodes = {m: _nearest_nodes(g, a, b, m * t) for m in orders}
    order = min(nodes, key=lambda m: nodes[m][1][0])
    limit = tolerance_per_nm(g, absolute, relative)[0]
    others = [m for m in orders if m != order and nodes[m][1][0] < limit]
    (i, j), distance = nodes[order][0][0], nodes[order][1][0]
    return order, int(i), int(j), float(distance), others


def _excitation_error(order_toward_sphere, spacing, g_squared, wavelength):
    """s = m' H - lambda |g|^2 / 2 (1/nm); Williams & Carter sign: s > 0 inside the Ewald sphere."""
    return order_toward_sphere * spacing - wavelength * g_squared / 2.0


def _spot_row(spots, position, g, order, i, j, distance, others, match, layer, crystal, wavelength):
    """One row of the HOLZ spot table."""
    hkl = i * np.asarray(match.hkl_a) + j * np.asarray(match.hkl_b) + order * np.asarray(layer["h1"])
    length = float(np.linalg.norm(g))
    g_model = float(np.linalg.norm(hkl @ layer["reciprocal"]))
    g_squared = length ** 2 + (order * layer["spacing"]) ** 2          # measured in-plane part + layer height
    s_plus = float(_excitation_error(+order, layer["spacing"], g_squared, wavelength))
    s_minus = float(_excitation_error(-order, layer["spacing"], g_squared, wavelength))
    return [spots.index[position], float(spots["row"].iloc[position]), float(spots["col"].iloc[position]),
            float(g[0]), float(g[1]), length, int(order), " ".join(str(m) for m in others),
            int(hkl[0]), int(hkl[1]), int(hkl[2]), int(hkl @ np.asarray(match.zone_axis)), g_model,
            float(distance), 100.0 * distance / length,
            s_plus, 1e3 * abs(s_plus) / length, s_minus, 1e3 * abs(s_minus) / length]


def _on_holz_positions(g, a, b, t, orders, absolute, relative):
    """True for vectors on a HOLZ position (any order) and not on a zero-layer node (the direct beam included)."""
    if not len(g):
        return np.zeros(0, dtype=bool)
    limits = tolerance_per_nm(g, absolute, relative)
    zero_layer_distance = _nearest_nodes(g, a, b, np.zeros(2))[1]
    holz_distance = np.min([_nearest_nodes(g, a, b, m * t)[1] for m in orders], axis=0)
    return (holz_distance < limits) & (zero_layer_distance >= limits)


def _chance_test(g, candidates, a, b, t, orders, tolerances, minimum_hits, trials, rng):
    """Binomial test of the Friedel units on HOLZ positions against the same units at random azimuths."""
    groups = friedel_groups(g, candidates)
    local = {int(position): k for k, position in enumerate(candidates)}
    units = [[local[i] for i in group] for group in groups]
    hit = _on_holz_positions(g[candidates], a, b, t, orders, *tolerances)
    units_hit = int(sum(hit[unit].any() for unit in units))
    result = dict(spots_hit=int(hit.sum()), units_hit=units_hit, units=len(units), random_trials=int(trials),
                  chance_rate=None, expected_units=None, p_value=float("nan"), accepted=False)
    if trials <= 0 or not units:
        return result
    rates = []
    for _ in range(trials):
        moved = rotate_groups_randomly(g, groups, rng)[candidates]
        moved_hit = _on_holz_positions(moved, a, b, t, orders, *tolerances)
        rates.append(np.mean([moved_hit[unit].any() for unit in units]))
    chance_rate = float(np.mean(rates))
    p_value = float(binom.sf(units_hit - 1, len(units), chance_rate)) if units_hit else 1.0
    result.update(chance_rate=round(chance_rate, 4), expected_units=round(len(units) * chance_rate, 1), p_value=p_value,
                  accepted=bool(hit.sum() >= minimum_hits and p_value < 0.01))
    return result


def _best_tilt(g, s_zone_axis):
    """Small tilt w = (w_x, w_y) (rad) minimising the sum of s^2, with ds = -(w_x g_y - w_y g_x); returns (w, s after)."""
    design = -np.column_stack([g[:, 1], -g[:, 0]])
    omega = np.linalg.lstsq(design, -s_zone_axis, rcond=None)[0]
    return omega, s_zone_axis + design @ omega


def _tilt_term(g, omega):
    """Change of s of vectors g after the tilt omega: -(w_x g_y - w_y g_x)."""
    return -(omega[0] * g[:, 1] - omega[1] * g[:, 0])


def _tilt_fits(holz_spots, zero_layer_g, spacing, wavelength, s_tolerance):
    """Best tilt for each beam sense, using all HOLZ spots and only the first-order ones; adds s after the tilt."""
    fits = []
    if holz_spots.empty:
        return pd.DataFrame(fits), holz_spots
    g = holz_spots[["g_x_per_nm", "g_y_per_nm"]].to_numpy()
    s_zero_layer = -wavelength * (zero_layer_g ** 2).sum(axis=1) / 2.0
    for sense, column in ((1, "s_zone_axis_sense_plus_per_nm"), (-1, "s_zone_axis_sense_minus_per_nm")):
        for spots_used in ("all orders", "first order only"):
            used = np.ones(len(g), bool) if spots_used == "all orders" else (sense * holz_spots.laue_order.to_numpy() == 1)
            if used.sum() < 2:
                continue
            s0 = holz_spots[column].to_numpy()[used]
            omega, s1 = _best_tilt(g[used], s0)
            zero_after = s_zero_layer + _tilt_term(zero_layer_g, omega) if len(zero_layer_g) else np.zeros(0)
            fits.append(dict(beam_sense=sense, spots_used=spots_used, number_of_spots=int(used.sum()),
                             rms_s_zone_axis_per_nm=float(np.sqrt(np.mean(s0 ** 2))),
                             median_abs_s_zone_axis_per_nm=float(np.median(np.abs(s0))),
                             tilt_x_mrad=1e3 * float(omega[0]), tilt_y_mrad=1e3 * float(omega[1]),
                             best_tilt_mrad=1e3 * float(np.linalg.norm(omega)),
                             tilt_axis_azimuth_deg=float(np.degrees(np.arctan2(omega[1], omega[0])) % 180),
                             laue_centre_shift_per_nm=float(np.linalg.norm(omega) / wavelength),
                             rms_s_after_tilt_per_nm=float(np.sqrt(np.mean(s1 ** 2))),
                             median_abs_s_after_tilt_per_nm=float(np.median(np.abs(s1))),
                             spots_excited_after_tilt=int((np.abs(s1) < s_tolerance).sum()),
                             zero_layer_spots=int(len(zero_layer_g)),
                             zero_layer_excited_at_zone_axis=int((np.abs(s_zero_layer) < s_tolerance).sum()),
                             zero_layer_excited_after_tilt=int((np.abs(zero_after) < s_tolerance).sum()),
                             zero_layer_median_abs_s_after_tilt_per_nm=float(np.median(np.abs(zero_after)))
                             if len(zero_after) else float("nan")))
            if spots_used == "all orders":
                holz_spots = holz_spots.assign(**{column.replace("zone_axis", "after_best_tilt"): s1})
    return pd.DataFrame(fits), holz_spots


def _zero_layer_residual_percent(zero_layer_g, a, b):
    """Median distance of the zero-layer spots from their nodes, in % of |g| (same footing as the HOLZ residuals)."""
    if not len(zero_layer_g):
        return float("nan")
    basis = np.column_stack([a, b])
    nodes = np.round(np.linalg.solve(basis, zero_layer_g.T).T) @ basis.T
    return float(np.median(100 * np.linalg.norm(zero_layer_g - nodes, axis=1) / np.linalg.norm(zero_layer_g, axis=1)))
