"""
Grain refinement beneath a surface from a PED orientation map (NanoMegas ASTAR):
the mean linear intercept between high-angle boundaries, measured along lines
parallel to the surface, against depth, and the depth where the refined layer ends.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.ang import read_ang
    from tem_analyses.ped_maps.grain_refinement_depth import (intercept_length_vs_depth, refined_layer_depth,
                                                 save_intercept_profile_figure)

    scan = read_ang(r"C:\\path\\to\\WR LP RT.ang")       # surface at the top of the map
    # the metal starts at map row 42 (above it: the protective Pt cap; see NOTES)
    profile = intercept_length_vs_depth(scan, surface_row=42, min_reliability=0.10)
    print(profile.head())                                 # one row per 0.25 um depth bin
    print(refined_layer_depth(profile), "um")             # nan: coarse grains not reached in the map
    near_surface = profile[profile["depth_um"] < 1.0]
    print(near_surface["intercept_length_um"].median() * 1000, "nm in the outer 1 um")

    # how much the answer depends on the reliability limit (0.05 / 0.10 / 0.15)
    profiles = [intercept_length_vs_depth(scan, 42, min_reliability=r) for r in (0.05, 0.10, 0.15)]
    save_intercept_profile_figure(profiles, "results/intercept_vs_depth",
                                  labels=["Reliability ≥ 0.05", "Reliability ≥ 0.10", "Reliability ≥ 0.15"])

WHAT IT CALCULATES
  intercept_length_vs_depth(table, surface_row): for every pair of horizontal
    neighbours (along a map row, i.e. parallel to the surface) where both points are
    reliably indexed, the misorientation angle is computed with the crystal symmetry
    of the phase (orix; scan.attrs["phases"], as ped_maps does; for cubic m-3m the 24
    rotations of the cube). A pair misoriented by more than boundary_angle_deg
    (15 deg, the usual high-angle boundary limit: Humphreys & Hatherly,
    Recrystallization and Related Annealing Phenomena, 2nd ed., Elsevier, 2004)
    contains one boundary. In each depth bin (bin_width_um, depth = (row - surface_row)
    x step below the surface row) the mean linear intercept is
        L = (number of usable pairs x step) / (number of boundaries),
    the classical mean linear intercept (Underwood, Quantitative Stereology,
    Addison-Wesley, 1970; ASTM E112) along the surface direction. Points above the
    surface row are not used.
    "Reliably indexed": ASTAR reliability >= min_reliability (None = the table's
    'indexed' column, reliability >= 0.15 by default; see tem_analyses/file_readers/ang.py; Rauch &
    Dupuy, Arch. Metall. Mater. 50 (2005) 87). The wrought IN625 wear study used 0.10,
    with 0.05 and 0.15 as the sensitivity band.
    Result: a pandas table, one row per depth bin, with
      depth_um              bin centre, um below the surface row
      intercept_length_um   L (um); NaN when the bin has too few pairs or no boundary
      number_of_pairs, number_of_boundaries
      unreliable_fraction   fraction of the bin's map points that are not reliably
                            indexed (oxide, amorphous or very heavily strained material)
      enough_pairs          number_of_pairs >= min_pairs (fewer: L not given)
      no_boundaries         enough pairs but not a single boundary: the grains are
                            larger than this map can measure (L is NOT pairs x step)
    and profile.attrs: step_um, bin_width_um, boundary_angle_deg, min_reliability,
    surface_row, source_file.
  refined_layer_depth(profile): the refined layer ends at the shallowest depth below
    which the grains stay coarse (L > coarse_intercept_um, 0.5 um) over a whole
    window_um (1 um) window; reported as the START of that window (the centre of its
    first bin). Bins without any boundary count as coarse; bins with too few pairs
    break a window. The criterion is the one of the wrought IN625 wear study; choose
    coarse_intercept_um to suit your material and report it. Returns nan when no
    coarse window lies inside the map (the layer is then deeper than the deepest bin).
  save_intercept_profile_figure: L (log scale) against depth (down), one curve per
    profile, the map step as a dotted line (L near it is not resolved), the refined
    depth of each profile as a dashed line, and bins without a boundary as open
    triangles at the right edge.

NOTES
  - The surface must be at the top of the map (row 0 side) and run along the rows.
    surface_row is the first map row of metal: a number, or one number per map column
    for a tilted or rough surface. Find it from the index or reliability map
    (save_index_map_figure, save_reliability_map_figure), e.g. where a protective cap
    or an oxide ends; the row-averaged index shows it:
        scan["index"].to_numpy().reshape(scan.attrs["n_rows"], -1).mean(axis=1)
  - L cannot be smaller than the step: values within a few steps of it mean
    "unresolved, at most this", not a measured grain size.
  - Unreliable points are left out, not filled in. Where many points are unreliable
    (heavily deformed or oxidised material), the usable pairs come from the better-
    indexed grains and L is biased; look at unreliable_fraction.
  - Misorientations about the beam do not depend on the image-to-diffraction rotation
    of ASTAR (see ped_maps.py), so this measure is safe without that calibration.
  - Only one phase is used (phase=1 by default).
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from orix.quaternion import Orientation

from tem_analyses.ped_maps.ped_maps import laue_group
from tem_analyses.shared_figures.figures import save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import LINE_COLORS, PANEL_SIZE_IN, apply_journal_style

PAIRS_PER_CHUNK = 100_000          # misorientations are computed in chunks to limit memory


def intercept_length_vs_depth(table, surface_row, min_reliability=None, bin_width_um=0.25, boundary_angle_deg=15.0,
                              min_pairs=200, phase=1):
    """Mean linear intercept between high-angle boundaries along the rows, in depth bins below surface_row.

    table:            the orientation table from read_ang / read_oim (surface at the top of the map).
    surface_row:      first row of metal: one number, or one per map column.
    min_reliability:  0-1 limit on ASTAR's reliability; None = use the table's 'indexed' column.
    """
    n_rows, n_cols = int(table.attrs["n_rows"]), int(table.attrs["n_cols"])
    x_step_um, y_step_um = float(table.attrs["x_step"]), float(table.attrs["y_step"])
    usable = _usable_points(table, min_reliability, phase).reshape(n_rows, n_cols)
    depth_um = _depth_of_points(n_rows, n_cols, y_step_um, surface_row)

    # horizontal neighbour pairs (flat point numbers) where both points are usable
    point_number = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    both = usable[:, :-1] & usable[:, 1:]
    first, second = point_number[:, :-1][both], point_number[:, 1:][both]
    angles_deg = _misorientation_angles_deg(table, first, second, phase)
    pair_depth_um = 0.5 * (depth_um.ravel()[first] + depth_um.ravel()[second])

    rows = []
    edges = np.arange(0.0, np.max(depth_um) + bin_width_um, bin_width_um)
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (pair_depth_um >= low) & (pair_depth_um < high)
        points_in_bin = (depth_um >= low) & (depth_um < high)
        n_pairs = int(in_bin.sum())
        n_boundaries = int((angles_deg[in_bin] > boundary_angle_deg).sum())
        enough_pairs = n_pairs >= min_pairs
        intercept_um = n_pairs * x_step_um / n_boundaries if (enough_pairs and n_boundaries > 0) else np.nan
        rows.append({
            "depth_um": 0.5 * (low + high),
            "intercept_length_um": intercept_um,
            "number_of_pairs": n_pairs,
            "number_of_boundaries": n_boundaries,
            "unreliable_fraction": float(1 - usable[points_in_bin].mean()) if points_in_bin.any() else np.nan,
            "enough_pairs": enough_pairs,
            "no_boundaries": enough_pairs and n_boundaries == 0,
        })
    profile = pd.DataFrame(rows)
    profile.attrs.update({"step_um": x_step_um, "bin_width_um": bin_width_um, "boundary_angle_deg": boundary_angle_deg,
                          "min_reliability": min_reliability if min_reliability is not None
                          else table.attrs.get("min_reliability"),
                          "surface_row": surface_row, "source_file": table.attrs.get("source_file", "")})
    return profile


def refined_layer_depth(profile, coarse_intercept_um=0.5, window_um=1.0):
    """Depth (um) where the refined layer ends: start of the first window_um window whose bins all
    have L > coarse_intercept_um (or no boundary at all). nan if the map has no such window."""
    bin_width_um = profile.attrs.get("bin_width_um") or float(np.median(np.diff(profile["depth_um"])))
    bins_per_window = max(1, int(round(window_um / bin_width_um)))
    coarse = (profile["enough_pairs"] & ((profile["intercept_length_um"] > coarse_intercept_um)
                                         | profile["no_boundaries"])).to_numpy()
    depths = profile["depth_um"].to_numpy()
    for start in range(len(coarse) - bins_per_window + 1):
        if coarse[start:start + bins_per_window].all():
            return float(depths[start])
    return np.nan


def save_intercept_profile_figure(profiles, path, labels=None, title=None, coarse_intercept_um=0.5, window_um=1.0):
    """Save mean linear intercept against depth (PNG + TIFF) for one profile or a list of them."""
    if isinstance(profiles, pd.DataFrame):
        profiles = [profiles]
    labels = labels or [None] * len(profiles)
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))

    measured = pd.concat([p["intercept_length_um"] for p in profiles]).dropna()
    step_um = min(p.attrs["step_um"] for p in profiles)
    x_low = 0.7 * min(step_um, measured.min()) if len(measured) else 0.5 * step_um
    x_high = 1.6 * measured.max() if len(measured) else 10.0
    deepest = max(p["depth_um"].max() + 0.5 * p.attrs["bin_width_um"] for p in profiles)

    any_without_boundaries = False
    for number, (profile, label) in enumerate(zip(profiles, labels)):
        color = LINE_COLORS[number % len(LINE_COLORS)]
        ax.plot(profile["intercept_length_um"], profile["depth_um"], color=color, label=label)
        empty = profile[profile["no_boundaries"]]
        if len(empty):
            any_without_boundaries = True
            ax.plot(np.full(len(empty), x_high), empty["depth_um"], ls="", marker=">", markersize=7,
                    markerfacecolor="white", markeredgecolor=color, clip_on=False)
        depth = refined_layer_depth(profile, coarse_intercept_um, window_um)
        if np.isfinite(depth):
            ax.axhline(depth, color=color, lw=1.2, ls="--")

    ax.axvline(step_um, color="0.45", lw=1.2, ls=":")
    ax.text(step_um * 1.08, 0.02 * deepest, "Map\nstep", color="0.35", fontsize=12, va="top")
    ax.set_xscale("log")
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(deepest, 0)
    ax.set_xlabel("Mean linear intercept (µm)")
    ax.set_ylabel("Depth below surface (µm)")
    if title:
        ax.set_title(title)
    handles, names = ax.get_legend_handles_labels()
    if any_without_boundaries:
        handles.append(Line2D([], [], ls="", marker=">", markerfacecolor="white", markeredgecolor="0.3"))
        names.append("No boundary in bin")
    if any(names):     # near the surface the grains are fine, so the upper right is usually empty
        ax.legend(handles, names, loc="upper right", fontsize=12)
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _usable_points(table, min_reliability, phase):
    """True for points of `phase` that are reliably indexed (see intercept_length_vs_depth)."""
    of_phase = (table["phase"] == phase).to_numpy()
    if min_reliability is None:
        return table["indexed"].to_numpy(dtype=bool) & of_phase
    if not 0 <= min_reliability <= 1:
        raise ValueError(f"min_reliability is on the 0-1 scale (10 % = 0.10), not {min_reliability!r}")
    return (table["reliability"].to_numpy(dtype=float) >= min_reliability) & of_phase


def _depth_of_points(n_rows, n_cols, y_step_um, surface_row):
    """(n_rows, n_cols) depth in um below the surface row (negative above it)."""
    surface = np.broadcast_to(np.asarray(surface_row, dtype=float), (n_cols,))
    return (np.arange(n_rows)[:, None] - surface[None, :]) * y_step_um


def _misorientation_angles_deg(table, first, second, phase):
    """Smallest misorientation angle (deg) over the crystal symmetry, for each pair of points."""
    symmetry = laue_group(table, phase)
    euler = table[["phi1", "PHI", "phi2"]].to_numpy(dtype=float)
    angles = np.empty(len(first))
    for start in range(0, len(first), PAIRS_PER_CHUNK):
        stop = start + PAIRS_PER_CHUNK
        a = Orientation.from_euler(euler[first[start:stop]], symmetry=symmetry)
        b = Orientation.from_euler(euler[second[start:stop]], symmetry=symmetry)
        angles[start:stop] = a.angle_with(b, degrees=True)
    return angles
