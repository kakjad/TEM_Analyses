"""
Journal-ready maps of a PED orientation map (NanoMegas ASTAR): reliability, index,
phase and IPF-Z, plus the IPF colour key. Each is saved as PNG and TIFF (300 dpi)
in the paper style of shared_figures, with a scale bar.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.ang import read_ang
    from tem_analyses.ped_maps.ped_maps import (save_index_map_figure, save_ipf_color_key_figure, save_ipf_z_map_figure,
                                   save_phase_map_figure, save_reliability_map_figure)

    scan = read_ang(r"C:\\path\\to\\your\\map.ang")
    # or: from tem_analyses.file_readers.oim import read_oim
    #     scan = read_oim(r"C:\\path\\to\\project.oim", dataset="Composite", phase_symmetry=43)

    save_reliability_map_figure(scan, "results/reliability")    # -> reliability.png + reliability.tif
    save_index_map_figure(scan, "results/index")
    save_phase_map_figure(scan, "results/phase")
    save_ipf_z_map_figure(scan, "results/IPF-Z")
    save_ipf_color_key_figure(scan, "results/IPF_key")

WHAT EACH FUNCTION DRAWS
  save_reliability_map_figure  ASTAR's reliability (0-1, viridis, 0 to the map's highest
                               value). Low values mark points where two orientations fit
                               almost equally well, e.g. overlapping patterns at boundaries
                               (Rauch et al., Z. Kristallogr. 225 (2010) 103). Points without
                               a value (reliability -1 or -2) are light grey.
  save_index_map_figure        the correlation index (grey scale, 0.5-99.5 percentiles):
                               how well the best template matches; it shows thickness,
                               bending and vacuum like a virtual bright/dark-field image.
  save_phase_map_figure        each reliably indexed point coloured by its phase; not
                               indexed points black.
  save_ipf_z_map_figure        IPF-Z: each reliably indexed point coloured by the crystal
                               direction along the beam (sample Z), with orix's
                               IPFColorKeyTSL, the EDAX/TSL key (for cubic crystals red =
                               <001>, green = <101>, blue = <111>), as EBSD_Analyses' ipf
                               package does. Not indexed points black.
  save_ipf_color_key_figure    the colour triangle that explains the IPF-Z colours.
  "Reliably indexed" = the table's 'indexed' column (reliability >= 0.15 by default; see
  tem_analyses/file_readers/ang.py). Points outside the region of a cropped OIM dataset are light
  grey in every map when the project marks them (reliability -2, OLE2 projects); HDF5
  projects mark them like not-indexed points (-1), so there they look not indexed.
  Every function returns the files it wrote.

NOTES
  - IPF-Z only, on purpose. ASTAR's orientations are given in the frame of the
    diffraction pattern, which in the TEM is rotated relative to the scan directions
    (the image-to-diffraction rotation) and can be mirrored (for the Cu indent
    composite: turned 62 deg and mirrored). A rotation about the beam does not move
    Z, and a mirror only turns Z into -Z, which gives the same colour because the
    crystal symmetry used for colouring includes inversion. IPF-X and IPF-Y maps
    would be wrong until that rotation and mirror are calibrated, so none are offered.
  - The colours follow orix's TSL key. OIM Analysis draws the same key paler towards
    the middle of the triangle; corners and hues agree.
  - The colour key and IPF colours use the crystal symmetry in
    scan.attrs["phases"][phase]["symmetry"] (OIM code, 43 = cubic m-3m). HDF5 .oim
    projects do not store it readably: pass phase_symmetry=... to read_oim.
  - Only one phase is coloured in the IPF map (phase=1 by default).
  - Pixels must be square (x and y steps equal), as in all ASTAR maps seen so far.
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from orix.plot import IPFColorKeyTSL
from orix.quaternion import Orientation
from orix.quaternion import symmetry as orix_symmetry
from orix.vector import Vector3d

from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif, save_map_figure
from tem_analyses.shared_figures.journal_style import IMAGE_COLORMAP, NO_DATA_GREY, PANEL_SIZE_IN, VALUE_COLORMAP, apply_journal_style

PHASE_COLORS = ["#466BE3", "#2A9D8F", "#9E1B32", "#6C3060", "#828A8F"]     # blue, teal, crimson, purple, grey
NOT_INDEXED_COLOR = "black"

# OIM's symmetry codes (the "Symmetry" line of an .ang header) -> the Laue group used for colouring
OIM_SYMMETRY_TO_LAUE_GROUP = {
    1: orix_symmetry.Ci, 2: orix_symmetry.C2h, 22: orix_symmetry.D2h,        # triclinic, monoclinic, orthorhombic
    4: orix_symmetry.C4h, 42: orix_symmetry.D4h,                              # tetragonal
    3: orix_symmetry.S6, 32: orix_symmetry.D3d,                               # trigonal
    6: orix_symmetry.C6h, 62: orix_symmetry.D6h,                              # hexagonal
    23: orix_symmetry.Th, 43: orix_symmetry.Oh,                               # cubic (43 = m-3m: fcc, bcc metals)
}


def save_reliability_map_figure(scan, path, title=None, value_limits=None):
    """Save the reliability map (PNG + TIFF). value_limits: (low, high); None = 0 to the highest value."""
    reliability = _as_map(scan, "reliability")
    reliability[reliability < 0] = np.nan                     # -1 = no solution, -2 = outside the region
    if value_limits is None:
        value_limits = (0.0, float(np.nanmax(reliability)))
    pixel_size_nm = _pixel_size_nm(scan)
    return save_map_figure(reliability, path, pixel_size_nm, "nm", colorbar_label="Reliability",
                           title=title, colormap=VALUE_COLORMAP, value_limits=value_limits)


def save_index_map_figure(scan, path, title=None, value_limits=None):
    """Save the correlation-index map (PNG + TIFF). value_limits: (low, high); None = 0.5 and 99.5 percentiles."""
    index = _as_map(scan, "index")
    index[_outside_region(scan)] = np.nan
    return save_map_figure(index, path, _pixel_size_nm(scan), "nm", colorbar_label="Correlation index",
                           title=title, colormap=IMAGE_COLORMAP, value_limits=value_limits)


def save_phase_map_figure(scan, path, title=None):
    """Save the phase map (PNG + TIFF): reliably indexed points by phase, the rest black, with a legend."""
    phase = _as_map(scan, "phase").astype(int)
    indexed = _as_map(scan, "indexed").astype(bool)
    rgb = np.zeros(phase.shape + (3,))                         # black = not indexed
    legend = [Patch(facecolor=NOT_INDEXED_COLOR, edgecolor="black", label="Not indexed")]
    for number, info in sorted(scan.attrs["phases"].items()):
        color = PHASE_COLORS[(number - 1) % len(PHASE_COLORS)]
        rgb[indexed & (phase == number)] = to_rgb(color)
        legend.append(Patch(facecolor=color, edgecolor="black", label=info.get("name") or f"Phase {number}"))
    rgb[_outside_region(scan)] = to_rgb(NO_DATA_GREY)
    fig, ax = _rgb_map_axes(scan, rgb, title)
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(len(legend), 3),
              frameon=False, handlelength=1.2, columnspacing=1.0)
    return save_figure_png_and_tif(fig, path)


def save_ipf_z_map_figure(scan, path, phase=1, title=None):
    """Save the IPF-Z map (PNG + TIFF): colour = crystal direction along the beam."""
    rgb = ipf_z_colors(scan, phase)
    rgb[_outside_region(scan)] = to_rgb(NO_DATA_GREY)
    fig, _ = _rgb_map_axes(scan, rgb, title)
    return save_figure_png_and_tif(fig, path)


def save_ipf_color_key_figure(scan, path, phase=1):
    """Save the IPF colour key (the coloured triangle) for the phase's crystal symmetry (PNG + TIFF),
    with the phase name and its Laue group written underneath."""
    apply_journal_style()
    laue = laue_group(scan, phase)
    fig = IPFColorKeyTSL(laue).plot(return_figure=True)
    fig.set_size_inches(0.5 * PANEL_SIZE_IN, 0.5 * PANEL_SIZE_IN)
    ax = fig.axes[0]
    for location in ("left", "center", "right"):
        ax.set_title("", loc=location)     # orix writes the Laue group as a title, where it hits the [111] label
    name = scan.attrs["phases"][phase].get("name") or f"Phase {phase}"
    fig.text(0.5, 0.0, f"{name} ({laue.name})", ha="center", va="top")   # orix's axes have their own text()
    return save_figure_png_and_tif(fig, path)


def ipf_z_colors(scan, phase=1):
    """IPF-Z colour (RGB, 0-1) of every point as an (n_rows, n_cols, 3) array; black = not indexed."""
    euler = scan[["phi1", "PHI", "phi2"]].to_numpy(dtype=float)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    rgb = np.zeros((len(scan), 3))
    if usable.any():
        orientations = Orientation.from_euler(euler[usable], symmetry=laue_group(scan, phase))
        key = IPFColorKeyTSL(laue_group(scan, phase), direction=Vector3d.zvector())
        rgb[usable] = key.orientation2color(orientations)
    n_rows, n_cols = _map_shape(scan)
    return rgb.reshape(n_rows, n_cols, 3)


def laue_group(scan, phase=1):
    """The orix Laue group of one phase, from scan.attrs["phases"] (OIM symmetry code)."""
    info = scan.attrs["phases"].get(phase, {})
    code = info.get("symmetry")
    if code is None:
        raise ValueError(f"The table has no crystal symmetry for phase {phase} (HDF5 .oim projects do not store it "
                         "readably). Read the file again with read_oim(..., phase_symmetry=43) for a cubic m-3m "
                         "crystal (fcc or bcc metal), or set scan.attrs['phases'][1]['symmetry'].")
    if code not in OIM_SYMMETRY_TO_LAUE_GROUP:
        raise ValueError(f"Unknown OIM symmetry code {code} for phase {phase}.")
    return OIM_SYMMETRY_TO_LAUE_GROUP[code]


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _map_shape(scan):
    return int(scan.attrs["n_rows"]), int(scan.attrs["n_cols"])


def _as_map(scan, column):
    """One column of the table as an (n_rows, n_cols) array (a copy, safe to change)."""
    return scan[column].to_numpy().reshape(_map_shape(scan)).copy()


def _pixel_size_nm(scan):
    x_step, y_step = float(scan.attrs["x_step_nm"]), float(scan.attrs["y_step_nm"])
    if not np.isclose(x_step, y_step, rtol=1e-6):
        raise ValueError(f"The map's pixels are not square ({x_step} x {y_step} nm); these figures need square pixels.")
    return x_step


def _outside_region(scan):
    """Points outside the selected region of a cropped OIM dataset (OLE2 projects write CI -2 there)."""
    return _as_map(scan, "reliability") <= -2


def _rgb_map_axes(scan, rgb, title):
    """A journal-style figure showing an RGB map with a scale bar; returns (fig, ax)."""
    apply_journal_style()
    n_rows, n_cols = _map_shape(scan)
    pixel_size = _pixel_size_nm(scan)
    width, height = n_cols * pixel_size, n_rows * pixel_size
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * n_rows / n_cols + (0.5 if title else 0.15)))
    ax.imshow(np.clip(rgb, 0, 1), extent=[0, width, height, 0], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()
    if title:
        ax.set_title(title)
    add_scale_bar(ax, width, "nm")
    return fig, ax
