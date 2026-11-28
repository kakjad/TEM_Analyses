"""
Find dislocation-cell walls in a bright-field TEM image: the dark, 10-30 nm wide
lines that outline the cells of a deformed (or additively manufactured) metal.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.dislocation_cells.cell_walls import find_cell_walls, save_cell_walls_figure, usable_area_mask

    image = read_dm(r"C:\\path\\to\\bright_field_15kx.dm4")      # TEMData, kind "image", nm
    walls = find_cell_walls(image, wall_width_range_nm=(10, 30))
    print(walls["pixel_size_nm"], walls["measured_fraction"], walls["wall_area_fraction"])
    save_cell_walls_figure(walls, "results/cell_walls")           # -> cell_walls.png + cell_walls.tif

    usable = usable_area_mask(image)       # True where there is foil (no vacuum, holes or aperture shadow)

  Then measure the cells with tem_analyses/dislocation_cells/cell_size.py and the walls with
  tem_analyses/dislocation_cells/wall_profiles.py.

WHAT IT CALCULATES
  find_cell_walls(image, wall_width_range_nm) works on a block-averaged copy of the
  image at about 1.5 nm per pixel (working_pixel_size_nm), so every magnification is
  analysed at the same resolution:
    1. usable_area_mask: vacuum and holes (bright and featureless: low local
       coefficient of variation), no-signal areas (below 15 % of the bright level,
       e.g. the aperture shadow) and very bright areas are removed, grown by 150 nm
       (their edges carry fringes that look like walls), and a 60 nm frame at the
       image edge is dropped (filter edge effects).
    2. flattening: (I - smooth I) / local standard deviation, with a 300 nm Gaussian,
       so one threshold means the same in thick / thin and bright / dark areas.
    3. a ridge filter for dark lines (Sato et al., Med. Image Anal. 2 (1998) 143) at
       Gaussian widths equal to the wall half-widths (5, 10 and 15 nm for walls
       10-30 nm wide), in robust-z units (median and 1.4826 x median absolute deviation).
    4. hysteresis threshold (Canny, IEEE Trans. Pattern Anal. Mach. Intell. 8 (1986)
       679): pixels above threshold_high, plus connected pixels above threshold_low.
    5. each connected piece is kept only if it is line-like: not lying mostly on a
       broad dark band (bend contour, thickness band, dense tangle: dark after smoothing
       and wider than 2 x dark_band_half_width_nm), at least min_length_nm long (dots,
       FIB speckle) and at most max_width_nm wide on average (area / length). Broad
       dark bands also leave the measured area: walls cannot be seen inside them.
    6. unresolved tangles leave the measured area too: where the kept walls are packed
       so closely that their intercept spacing pi / (2 L_A) is below tangle_spacing_nm
       (L_A = wall length per area, the stereological relation of Underwood,
       Quantitative Stereology, Addison-Wesley, 1970).
    7. the kept walls are thinned to 1-pixel lines (skeleton) for the line intercept.
  The method was written for the AM IN625 surface-integrity study (BF TEM, 15 kx,
  0.71 nm/px raw, walls 10-30 nm), where its settings were fixed before any
  comparison between conditions; there the detected cell size depended strongly on
  the settings (about 160-810 nm for the same images), so absolute values must always
  be quoted with their settings, and only comparisons at the same settings mean much.

  The result is a dict (all masks are True/False arrays at the working resolution):
    "wall_lines"            the walls as 1-pixel lines (what cell_size_by_line_intercept counts)
    "wall_mask"             the walls at their detected width
    "rejected_candidates"   dark line pieces that were not accepted as walls
    "measured_area"         where cells are measured: usable, no broad dark band, no tangle
    "cell_interiors"        measured area minus the walls widened by interior_guard_nm
    "usable_area", "dark_bands", "tangles"     the excluded areas, separately
    "working_image"         the block-averaged TEMData the walls were found in
    "flattened_image"       step 2 (used again by random_phase_check)
    "pixel_size_nm", "binning"                 working pixel size and averaging factor
    "usable_fraction", "measured_fraction", "wall_area_fraction", "dark_band_fraction",
    "tangle_fraction", "rejected_pieces" (counts per reason), "settings"
  save_cell_walls_figure draws the image with the counted walls (crimson), rejected
  pieces (blue) and the areas that were not measured (darkened).

NOTES
  - Look at the figure of every image before trusting a number: bend contours that
    survive step 5, FIB damage and images with the objective aperture in the beam are
    the usual failures. Check the random-phase test (cell_size.py) as well.
  - Anything dark and line-like that is longer than min_length_nm, or that touches the
    wall network through the low threshold, counts as a wall: outlines of particles and
    holes, edges of dark patches, and single dislocations. On synthetic test images,
    about 80 % of the length of dislocations placed 40 nm or more inside the cells
    (60 or 150 nm long) was taken as wall, and the measured cell size fell from about
    250 to 140 nm. This fits the AM IN625 study, where the detector found ~1.5 x more
    crossings than a hand count on the same lines.
  - Bright-field contrast depends on the diffraction condition: walls of a grain far
    from a strong reflection look faint and can be missed. Compare like with like.
  - The 150 nm margin (and interior_guard_nm) are grown along rows and columns one pixel
    at a time, as in the original analysis: along diagonals the margin is about 0.7 x
    as wide.
  - In as-built additively manufactured alloys the dislocation walls sit on the
    solidification-cell boundaries; bright field alone cannot tell deformation cells
    from solidification cells.
  - working_pixel_size_nm changes the noise per pixel and therefore what the
    thresholds pick up: keep it the same for images you want to compare.
  - Time: about 20-40 s per 4096 x 4096 image (the 300 nm smoothing and the ridge
    filter); random_phase_check takes about as long again.
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from scipy import ndimage
from skimage import morphology

from tem_analyses.dislocation_cells._line_features import (BACKGROUND_NM, binning_factor, block_average_image,
                                              check_bright_field_image, detect_walls, flatten_contrast, grow_mask)
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import PANEL_SIZE_IN, apply_journal_style

WALL_COLOR = "#9E1B32"          # crimson
REJECTED_COLOR = "#466BE3"      # blue
NOT_MEASURED_DARKENING = 0.45   # excluded areas are shown at this brightness


def usable_area_mask(image, edge_margin_nm=60.0, mask_margin_nm=150.0):
    """True where the image shows foil that can be measured; same size as the image.

    Removed: vacuum and holes (bright and featureless), no-signal areas (aperture shadow) and
    very bright areas, each grown by mask_margin_nm, plus an edge_margin_nm frame at the border.
    """
    pixel_size_nm = check_bright_field_image(image)
    values = np.asarray(image.data, dtype=float)
    smoothing_px = 50.0 / pixel_size_nm                         # 50 nm neighbourhood
    local_mean = ndimage.gaussian_filter(values, smoothing_px)
    local_variance = ndimage.gaussian_filter(values * values, smoothing_px) - local_mean ** 2
    local_sd = np.sqrt(np.clip(local_variance, 0, None))
    # relative variation: shot noise makes the absolute spread of a bright hole large, so use sd / mean
    variation = local_sd / (np.abs(local_mean) + 1e-9)
    median, level_95, level_99 = np.percentile(local_mean, [50, 95, 99])
    spread = 1.4826 * np.median(np.abs(local_mean - median)) + 1e-9

    hole = (variation < 0.5 * np.median(variation)) & (local_mean > median + 3 * spread)
    no_signal = local_mean < 0.15 * level_99
    very_bright = local_mean > 1.3 * level_95
    bad = hole | no_signal | very_bright
    smallest_area_px = int((100.0 / pixel_size_nm) ** 2)        # ignore bad specks below 100 x 100 nm
    bad = morphology.remove_small_objects(bad, max_size=smallest_area_px - 1)
    bad = grow_mask(bad, int(mask_margin_nm / pixel_size_nm))

    usable = ~bad
    edge_px = int(round(edge_margin_nm / pixel_size_nm))
    if edge_px > 0:
        usable[:edge_px], usable[-edge_px:] = False, False
        usable[:, :edge_px], usable[:, -edge_px:] = False, False
    return usable


def find_cell_walls(image, wall_width_range_nm=(10.0, 30.0), working_pixel_size_nm=1.5,
                    threshold_high=4.0, threshold_low=2.0, min_length_nm=80.0, max_width_nm=45.0,
                    dark_band_half_width_nm=20.0, tangle_spacing_nm=100.0, interior_guard_nm=15.0):
    """Find the dark dislocation-cell walls of a bright-field TEMData image (see the top of this file).

    wall_width_range_nm:      (narrowest, widest) wall width to look for.
    working_pixel_size_nm:    the image is block-averaged to about this pixel size first.
    threshold_high / _low:    hysteresis thresholds of the ridge filter, in robust standard deviations.
    min_length_nm, max_width_nm:  shorter or (on average) wider pieces are not walls.
    dark_band_half_width_nm:  dark bands wider than 2 x this are bend contours / tangles, not walls.
    tangle_spacing_nm:        walls packed closer than this = an unresolved tangle (not measured).
    interior_guard_nm:        cell interiors start this far from a wall ("cell_interiors").
    """
    raw_pixel_size_nm = check_bright_field_image(image)
    if not wall_width_range_nm[0] < wall_width_range_nm[1]:
        raise ValueError(f"wall_width_range_nm must be (narrowest, widest), got {wall_width_range_nm}")
    binning = binning_factor(raw_pixel_size_nm, working_pixel_size_nm)
    working = block_average_image(image, binning)
    pixel_size_nm = float(working.pixel_size[0])

    usable = usable_area_mask(working)
    flattened = flatten_contrast(np.asarray(working.data, dtype=float), pixel_size_nm, BACKGROUND_NM)
    settings = {"wall_width_range_nm": tuple(float(w) for w in wall_width_range_nm),
                "working_pixel_size_nm": working_pixel_size_nm,
                "threshold_high": threshold_high, "threshold_low": threshold_low,
                "min_length_nm": min_length_nm, "max_width_nm": max_width_nm,
                "dark_band_half_width_nm": dark_band_half_width_nm, "tangle_spacing_nm": tangle_spacing_nm,
                "interior_guard_nm": interior_guard_nm}
    walls = detect_walls(flattened, usable, pixel_size_nm, settings)

    near_wall = grow_mask(walls["wall_mask"], max(1, int(interior_guard_nm / pixel_size_nm)))
    walls.update({
        "cell_interiors": walls["measured_area"] & ~near_wall,
        "usable_area": usable,
        "working_image": working,
        "flattened_image": flattened,
        "pixel_size_nm": pixel_size_nm,
        "binning": binning,
        "settings": settings,
        "source_file": image.source_file,
    })
    return walls


def save_cell_walls_figure(walls, path, title=None):
    """Save the image with the detected walls drawn on it (PNG + TIFF); returns the files written.

    Crimson = walls that are counted; blue = dark pieces rejected as not wall-like;
    darkened = not measured (vacuum, edges, broad dark bands, tangles).
    """
    apply_journal_style()
    working = walls["working_image"]
    values = np.asarray(working.data, dtype=float)
    low, high = np.percentile(values[walls["usable_area"]] if walls["usable_area"].any() else values, [1, 99])
    grey = np.clip((values - low) / (high - low + 1e-12), 0, 1)
    rgb = np.repeat(grey[..., None], 3, axis=2) * 0.9

    rgb[~walls["measured_area"]] *= NOT_MEASURED_DARKENING
    # draw the lines a little wider than one pixel so they survive the reduction to the figure size
    widen_px = max(1, int(np.ceil(values.shape[1] / 1200)))
    rejected = grow_mask(walls["rejected_candidates"], widen_px - 1) if widen_px > 1 else walls["rejected_candidates"]
    lines = grow_mask(walls["wall_lines"], widen_px)
    rgb[rejected] = to_rgb(REJECTED_COLOR)
    rgb[lines] = to_rgb(WALL_COLOR)

    n_rows, n_cols = values.shape
    pixel_size_nm = walls["pixel_size_nm"]
    width_nm, height_nm = n_cols * pixel_size_nm, n_rows * pixel_size_nm
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * n_rows / n_cols + (0.5 if title else 0.15)))
    ax.imshow(rgb, extent=[0, width_nm, height_nm, 0], interpolation="antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()
    if title:
        ax.set_title(title)
    add_scale_bar(ax, width_nm, "nm")
    legend = [Patch(facecolor=WALL_COLOR, edgecolor="black", label="Cell walls"),
              Patch(facecolor=REJECTED_COLOR, edgecolor="black", label="Rejected"),
              Patch(facecolor=str(NOT_MEASURED_DARKENING * 0.5), edgecolor="black", label="Not measured")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False,
              handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
    return save_figure_png_and_tif(fig, path)
