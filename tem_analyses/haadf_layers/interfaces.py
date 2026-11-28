"""
Layer interfaces in a HAADF-STEM cross-section (e.g. protective cap / oxide / tribologically
transformed structure (TTS) / matrix of a wear track), traced column by column, three ways:
from the image brightness near a guide line you draw, at the bright protective cap, or from
an EDS element map (e.g. the O fraction) laid onto the image.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers, eds and haadf_layers folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps
    from tem_analyses.eds.interface_profiles import bin_element_maps, oxygen_fraction_map
    from tem_analyses.haadf_layers.registration import register_image
    from tem_analyses.haadf_layers.interfaces import cap_interface, interfaces_from_element_map, trace_interface

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    haadf = read_emd(DATA_DIR / "HAADF image.emd", detector="HAADF")

    # 1. from the brightness: the interface lies within +-550 nm of a guide line that you read off
    #    the image (points (x, y) in nm from the top-left corner; a single number = a horizontal line)
    oxide_bottom = trace_interface(haadf, guide_rows=[(0, 5900), (3000, 1900), (12000, 2900)],
                                   search_half_width_nm=550)
    cap = cap_interface(haadf, interface_below=oxide_bottom)     # top of the oxide, under the bright cap
    print(oxide_bottom["y_nm"][:5], cap["y_nm"][:5])             # depth (nm) in the first columns

    # 2. from chemistry: the O fraction of an EDS map, laid onto the HAADF image
    eds_haadf = read_emd(DATA_DIR / "EDS map.emd", detector="HAADF")
    spectrum_image = read_emd(DATA_DIR / "EDS map.emd", detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, ["O_Ka", "Cr_Ka", "Fe_Ka", "Ni_Ka"],
                        elements_in_sample=["Ni", "Cr", "Fe", "Mo", "Nb", "O", "Pt"])
    maps = bin_element_maps(maps, block_size_px=4)               # sum 4 x 4 pixels: less noise
    o_fraction = oxygen_fraction_map(maps, metal_lines=["Cr_Ka", "Fe_Ka", "Ni_Ka"], smoothing_sigma_px=1)
    registration = register_image(eds_haadf, haadf)
    upper, lower = interfaces_from_element_map(o_fraction, levels=None, image=haadf, registration=registration)
    cap = cap_interface(haadf, interface_below=upper)
    # then: tem_analyses.haadf_layers.layer_thickness.layer_thicknesses([cap, upper, lower], ["Oxide", "TTS"])

WHAT IT CALCULATES (the method of the IN625 wear-track paper: analysis/fig6_haadf/fig6_haadf.py,
eds_interfaces.py and haadf_thickness.py, tested as mstk/haadf.py)
  Every function looks at image columns every column_step_px (15 px), edge_margin_px (20 px) in
  from the sides, and returns one "interface" record (see tem_analyses/haadf_layers/_image_values.py): the depth
  of the interface in each of those columns, in nm (y_nm) and in image rows (row_px).

  trace_interface: an interface between layers of different brightness (HAADF brightness grows
    with atomic number and thickness) is where the brightness changes fastest with depth.
    1. The image is smoothed (Gaussian, sigma 12 px), smoothed again along the depth (10 px), the
       absolute vertical gradient |dI/dy| is taken and smoothed along the depth (6 px).
    2. In every column, the interface is the row of the largest |dI/dy| within
       +-search_half_width_nm of the guide line (straight lines between your guide points).
    3. Along the line, a running median (7 columns) and a Gaussian (sigma 4 columns) remove single
       columns that jumped to a grain or particle edge inside a layer.
    The guide decides WHICH brightness change is meant; it must come from what you know about the
    layers (e.g. EDS / EELS maps), not from the contrast alone.

  cap_interface: the top of the first layer under a bright protective cap (Pt or W deposited for
    FIB milling). In every column (mean of +-20 columns of the image smoothed with sigma 6 px):
    1. surface = first row brighter than vacuum_fraction (0.25) x the column's maximum;
    2. the cap maximum = brightest row within cap_search_nm (800 nm) below the surface;
    3. the level of the layer below = median brightness from gap_nm (150 nm) under the cap maximum
       to gap_nm above interface_below, and at most max_cap_depth_nm (1200 nm) under the surface;
    4. the interface is the first row below the cap maximum darker than half-way between the cap
       maximum and that level (the half-maximum position of the brightness step);
    5. the same median (7) and Gaussian (3) smoothing along the line.

  interfaces_from_element_map: interfaces from chemistry instead of contrast.
    1. The map (e.g. the O fraction, tem_analyses/eds/interface_profiles.oxygen_fraction_map) is resampled
       (bilinear) to the image's pixel size and laid onto the image at the position found by
       register_image; outside the map the image has no map values.
    2. levels: one interface per level. None = the levels that split the map values inside the image
       into number_of_otsu_classes (3) classes, by multi-level Otsu thresholding (N. Otsu, IEEE Trans.
       Syst. Man Cybern. 9 (1979) 62; P.-S. Liao, T.-S. Chen, P.-C. Chung, J. Inf. Sci. Eng. 17 (2001)
       713), e.g. oxide / O-bearing TTS / matrix. The highest level gives the upper interface.
    3. The map on the image is smoothed (Gaussian, sigma 4 px). In every column inside the map:
       start at the first row where the map reaches the level (the top of the O-rich layer) and go
       down to the first row below which it STAYS under the level for stays_below_nm (300 nm). That
       row is the interface, so short dips inside the layer (pores, holes) do not end the layer.
    4. Columns within edge_hold_px (80 px) of the map's left and right edges take the depth of the
       nearest inner column (the smoothing blurs the map edges).
    5. In columns outside the map (or where the map never reaches the level), the interface is
       continued on the image: the largest |dI/dy| (as in trace_interface) within
       +-outside_search_half_width_nm (200 nm) of the mean depth found from the map. These columns
       are marked defined = False.
    6. Running median (11 columns) and Gaussian (sigma 3 columns) along the line.
    7. protective_cap=True: no interface may lie above the cap (cap_interface of the upper interface).

NOTES
  - Positions: column x pixel size and row x pixel size, measured from the centre of the image's
    top-left pixel (row 0 = 0 nm). Depth is measured straight down the image: the layers must run
    roughly left to right (rotate the image first otherwise).
  - The smoothing widths are in pixels, chosen for 5.9 nm pixels (12 px = 71 nm). For images with
    much smaller or larger pixels, scale image_smoothing_px etc. (in _image_values.py) accordingly or
    resample the image first.
  - search_half_width_nm must be smaller than half the distance to the next brightness step,
    otherwise the trace jumps to the stronger step. Look at the figure (save_layer_figure).
  - cap_interface assumes a cap brighter than the layer below (Pt, W). It does not work for a
    carbon cap (darker than the oxide).
  - cap_interface finds the surface as the first row brighter than vacuum_fraction x the column's
    BRIGHTEST row. Where the cap is thin or dim and a layer deeper down is much brighter, the
    "surface" is found inside the specimen and the cap interface jumps down. In the paper's SP 700 C
    image (cap about 30, TTS about 200 grey levels) it dips by up to 1.5 um near x = 5 um; with
    vacuum_fraction=0.10 the oxide there comes out 1.95 +- 0.31 um instead of 1.78 +- 0.39 um. Always
    look at the figure; lower vacuum_fraction when the cap line leaves the cap.
  - The element map must cover the image region of interest; columns outside it are only
    continued from the image (defined = False) and should not be used for thicknesses.
  - An EDS O fraction from window counts is a ratio of counts, not an atomic fraction; its levels
    separate the layers but are not compositions. With an O-K window, Cr-L counts add to "O".
  - The O map decides the interfaces. The paper used 4 x 4 binned maps, their 3 x 3 mean (no
    Gaussian), and its own windows (eV): O 460-590, Cr 5330-5500, Fe 6320-6490, Ni 7370-7590, with
    side bands half the window wide on each side (give them to element_maps as peak_windows_ev and
    background_windows_ev). With those the LP 700 C layers come out 640 +- 225 nm (oxide) and
    2881 +- 1430 nm (TTS) from the raw files (paper 637 +- 229 and 2882 +- 1430); with the toolkit's
    automatic windows and smoothing_sigma_px=1 as above, 561 +- 289 and 3025 +- 1543 nm.
  - Trace only where the lamella is even: its thick, bright side walls (left and right edges of a
    whole-lamella image) pull the traces. Crop the image to the region of interest, e.g.
        from tem_analyses.file_readers.tem_data import Axis
        pixel = haadf.pixel_size[0]
        crop = haadf.copy_with_new_data(haadf.data[0:1120, 301:1828],
                                        axes=[Axis("y", 1120, pixel, 0, "nm"), Axis("x", 1527, pixel, 0, "nm")])
    If you registered the EDS map in the whole image, give interfaces_from_element_map
    crop_corner_px=(0, 301) (row, column of the crop's top-left corner in the whole image).
"""

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.transform import resize

from tem_analyses.haadf_layers._image_values import (image_values, make_interface, pixel_size_nm, search_columns, smooth_line,
                                        vertical_gradient_map)

MINIMUM_CAP_SEARCH_PX = 20       # cap_interface looks at least this far (px) below the surface (as in the paper)


# ------------------------------------------------------------------------------
# 1. from the brightness near a guide line
# ------------------------------------------------------------------------------
def trace_interface(image, guide_rows, search_half_width_nm, column_step_px=15, edge_margin_px=20,
                    line_median_window=7, line_smoothing_sigma=4):
    """Interface at the strongest change of brightness with depth near a guide line (see the top of this file).

    image:                 TEMData HAADF image in nm (e.g. from read_emd).
    guide_rows:            where the interface roughly lies: [(x_nm, y_nm), ...] points from the image's
                           top-left (x increasing), joined by straight lines; or one number y_nm for a
                           horizontal guide.
    search_half_width_nm:  the interface is searched within +- this distance (nm) of the guide.
    column_step_px, edge_margin_px:  which columns are traced.
    line_median_window, line_smoothing_sigma:  smoothing along the traced line (in traced columns).

    Returns an interface record (dict with column_px, row_px, x_nm, y_nm, defined, pixel_size_nm, found_by).
    """
    values = image_values(image)
    pixel = pixel_size_nm(image)
    gradient = vertical_gradient_map(values)
    columns = search_columns(values, column_step_px, edge_margin_px)
    guide_x_px, guide_y_px = _guide_in_pixels(guide_rows, pixel, values.shape[1])
    half_width_px = search_half_width_nm / pixel

    rows = []
    for column in columns:
        centre = np.interp(column, guide_x_px, guide_y_px)          # guide depth (rows) in this column
        top, bottom = _search_window(centre, half_width_px, values.shape[0])
        rows.append(top + int(np.argmax(gradient[top:bottom, column])))
    rows = smooth_line(rows, line_median_window, line_smoothing_sigma)
    return make_interface(columns, rows, pixel,
                          f"strongest HAADF brightness change within +-{search_half_width_nm:g} nm of the guide")


# ------------------------------------------------------------------------------
# 2. under a bright protective cap
# ------------------------------------------------------------------------------
def cap_interface(image, interface_below=None, vacuum_fraction=0.25, cap_search_nm=800.0, gap_nm=150.0,
                  max_cap_depth_nm=1200.0, min_oxide_nm=200.0, smoothing_sigma_px=6.0, column_half_width_px=20,
                  column_step_px=15, edge_margin_px=20, line_median_window=7, line_smoothing_sigma=3):
    """Interface between a bright protective cap and the darker layer under it (half-way brightness).

    image:            TEMData HAADF image in nm.
    interface_below:  the next interface down (e.g. from trace_interface or interfaces_from_element_map);
                      the layer's brightness is measured above it, and the cap interface is found at
                      its defined columns. None = every column_step_px, using max_cap_depth_nm only.
    vacuum_fraction:  rows brighter than this fraction of the column maximum are on the specimen.
    cap_search_nm:    the cap maximum lies within this depth under the surface.
    gap_nm:           distance kept from the cap maximum and from interface_below when the brightness
                      of the layer is measured.
    max_cap_depth_nm: the cap interface lies at most this deep under the surface.
    min_oxide_nm:     if the layer is thinner than this, its brightness is taken just above the limit.
    smoothing_sigma_px, column_half_width_px:  smoothing of the image, and the +-columns averaged.

    Returns an interface record (see the top of this file).
    """
    values = image_values(image)
    pixel = pixel_size_nm(image)
    if interface_below is None:
        columns = search_columns(values, column_step_px, edge_margin_px)
        rows_below = np.full(len(columns), np.nan)
    else:
        _check_pixel_size(interface_below, pixel)
        defined = np.asarray(interface_below["defined"], dtype=bool)
        columns = np.asarray(interface_below["column_px"])[defined]
        rows_below = np.asarray(interface_below["row_px"], dtype=float)[defined]

    smoothed = ndimage.gaussian_filter(values, smoothing_sigma_px)
    settings = dict(pixel=pixel, vacuum_fraction=vacuum_fraction, cap_search_nm=cap_search_nm, gap_nm=gap_nm,
                    max_cap_depth_nm=max_cap_depth_nm, min_oxide_nm=min_oxide_nm,
                    column_half_width_px=column_half_width_px)
    rows = [_cap_row(smoothed, int(column), row_below, **settings) for column, row_below in zip(columns, rows_below)]
    rows = smooth_line(rows, line_median_window, line_smoothing_sigma)
    return make_interface(columns, rows, pixel, "bright cap / layer below: half-way brightness")


# ------------------------------------------------------------------------------
# 3. from an element map laid onto the image
# ------------------------------------------------------------------------------
def interfaces_from_element_map(fraction_map, levels=None, *, image, registration=None, crop_corner_px=(0, 0),
                                number_of_otsu_classes=3, map_smoothing_sigma_px=4.0, stays_below_nm=300.0,
                                edge_hold_px=80, outside_search_half_width_nm=200.0, protective_cap=True,
                                column_step_px=15, edge_margin_px=20, line_median_window=11, line_smoothing_sigma=3):
    """One interface per level of an element map (e.g. the O fraction), laid onto a HAADF image.

    fraction_map:   TEMData map in nm (e.g. tem_analyses.eds.interface_profiles.oxygen_fraction_map); its pixel
                    size may differ from the image's.
    levels:         map values that separate the layers, e.g. [0.21, 0.51]; None = multi-level Otsu
                    with number_of_otsu_classes classes (3 classes -> 2 levels).
    image:          the TEMData HAADF image the interfaces are traced on.
    registration:   from tem_analyses.haadf_layers.registration.register_image(EDS HAADF image, image or the larger
                    image it was cropped from); None = the map's top-left corner is the image's.
    crop_corner_px: (row, column) of image's top-left corner in the image used for the registration.
    The other settings are explained at the top of this file (steps 3-7).

    Returns a list of interface records, the upper interface first; each has "level" (the map value)
    and "defined" (False where the interface was only continued on the image).
    """
    values = image_values(image)
    pixel = pixel_size_nm(image)
    map_on_image, box = _map_on_image_grid(fraction_map, values.shape, pixel, registration, crop_corner_px)
    if levels is None:
        levels = _otsu_levels(map_on_image, number_of_otsu_classes)
    smoothed_map = ndimage.gaussian_filter(np.nan_to_num(map_on_image, nan=0.0), map_smoothing_sigma_px)
    columns = search_columns(values, column_step_px, edge_margin_px)
    run_px = max(1, int(round(stays_below_nm / pixel)))
    gradient = vertical_gradient_map(values)

    interfaces = []
    for level in sorted((float(level) for level in levels), reverse=True):    # highest level = upper interface
        rows = _rows_where_map_drops_below(smoothed_map, columns, box, level, run_px)
        rows = _hold_field_edges(columns, rows, box, edge_hold_px)
        defined = np.isfinite(rows)
        if not defined.any():
            raise ValueError(f"The map never reaches the level {level:.3g} inside the image; check the "
                             "registration and the levels.")
        rows = _continue_outside_map(gradient, columns, rows, outside_search_half_width_nm / pixel)
        rows = smooth_line(rows, line_median_window, line_smoothing_sigma)
        interface = make_interface(columns, rows, pixel, f"element map falls below {level:.3g}", defined)
        interface["level"] = level
        interfaces.append(interface)

    if protective_cap:                       # no interface above the cap (found at every column of the upper one)
        upper_everywhere = dict(interfaces[0], defined=np.ones(len(columns), dtype=bool))
        cap_rows = cap_interface(image, upper_everywhere)["row_px"]
        for interface in interfaces:
            interface["row_px"] = np.maximum(interface["row_px"], cap_rows)
            interface["y_nm"] = interface["row_px"] * pixel
    return interfaces


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _guide_in_pixels(guide_rows, pixel, number_of_columns):
    """Guide points (x_nm, y_nm) or one depth y_nm -> (x, y) in pixels, x increasing."""
    if np.ndim(guide_rows) == 0:                                    # one number: a horizontal guide
        depth_px = float(guide_rows) / pixel
        return np.array([0.0, float(number_of_columns)]), np.array([depth_px, depth_px])
    points = np.asarray(guide_rows, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("guide_rows must be [(x_nm, y_nm), ...] or one depth in nm.")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError("The x values of guide_rows must increase from left to right.")
    return points[:, 0] / pixel, points[:, 1] / pixel


def _search_window(centre, half_width, number_of_rows):
    """(first row, end row) of the search window centre +- half_width, kept inside the image (>= 1 row)."""
    top = int(min(max(0, centre - half_width), number_of_rows - 2))
    bottom = int(max(min(number_of_rows - 1, centre + half_width), top + 1))
    return top, bottom


def _check_pixel_size(interface, pixel):
    if not np.isclose(interface["pixel_size_nm"], pixel, rtol=1e-6):
        raise ValueError(f"The interface belongs to an image with {interface['pixel_size_nm']:.4g} nm pixels, "
                         f"this image has {pixel:.4g} nm pixels.")


def _cap_row(smoothed, column, row_below, pixel, vacuum_fraction, cap_search_nm, gap_nm, max_cap_depth_nm,
             min_oxide_nm, column_half_width_px):
    """Row of the cap / layer interface in one column (steps 1-4 of cap_interface)."""
    profile = smoothed[:, max(0, column - column_half_width_px):column + column_half_width_px].mean(axis=1)
    surface = int(np.argmax(profile > vacuum_fraction * profile.max()))     # first row out of the vacuum
    if not np.isfinite(row_below):
        row_below = surface + max_cap_depth_nm / pixel
    limit = int(min(max(surface + MINIMUM_CAP_SEARCH_PX, row_below - gap_nm / pixel),
                    surface + max_cap_depth_nm / pixel, len(profile)))
    search_end = max(surface + int(cap_search_nm / pixel), surface + 1)
    cap_top = surface + int(np.argmax(profile[surface:search_end]))         # brightest row of the cap
    if limit - cap_top > int(min_oxide_nm / pixel):
        layer_level = np.median(profile[min(cap_top + int(gap_nm / pixel), limit - 1):limit])
    else:
        layer_level = profile[limit - 1]
    half_level = 0.5 * (profile[cap_top] + layer_level)
    darker = np.flatnonzero(profile[cap_top:limit] < half_level)
    return cap_top + (darker[0] if len(darker) else limit - cap_top)


def _map_on_image_grid(fraction_map, image_shape, pixel, registration, crop_corner_px):
    """The map resampled to the image's pixels and placed on it: (grid with NaN outside, box (left, top, right, bottom))."""
    map_values = np.nan_to_num(image_values(fraction_map), nan=0.0)     # pixels without counts count as 0
    map_pixel = pixel_size_nm(fraction_map)
    if registration is not None and not np.isclose(registration["large_image_pixel_size_nm"], pixel, rtol=1e-6):
        raise ValueError("The registration was done on an image with another pixel size than this image.")
    scale = map_pixel / pixel
    new_shape = (max(1, round(map_values.shape[0] * scale)), max(1, round(map_values.shape[1] * scale)))
    resized = resize(map_values, new_shape, order=1, mode="edge", anti_aliasing=False)

    top, left = registration["top_left_px"] if registration is not None else (0, 0)
    top, left = top - crop_corner_px[0], left - crop_corner_px[1]          # map corner on this image
    grid = np.full(image_shape, np.nan)
    row_start, row_end = max(0, top), min(image_shape[0], top + resized.shape[0])
    column_start, column_end = max(0, left), min(image_shape[1], left + resized.shape[1])
    if row_start >= row_end or column_start >= column_end:
        raise ValueError("The element map does not overlap the image; check the registration and crop_corner_px.")
    grid[row_start:row_end, column_start:column_end] = resized[row_start - top:row_end - top,
                                                               column_start - left:column_end - left]
    return grid, (int(column_start), int(row_start), int(column_end), int(row_end))


def _otsu_levels(map_on_image, number_of_classes):
    """Thresholds (ascending) that split the map values into number_of_classes classes (Otsu)."""
    finite = map_on_image[np.isfinite(map_on_image)]
    if number_of_classes == 2:
        return [float(threshold_otsu(finite))]
    return [float(level) for level in threshold_multiotsu(finite, classes=number_of_classes)]


def _first_row_staying_below(profile, level, run):
    """First row, at or below the first row where profile >= level, from which the next `run` rows are all
    below the level. None if the profile never reaches the level; the last possible start if it never stays below."""
    reached = np.flatnonzero(profile >= level)
    if len(reached) == 0:
        return None
    start, last_start = reached[0], len(profile) - run
    if start >= last_start:
        return int(start)
    # running count: how many of the rows j ... j + run - 1 are below the level
    counts = np.r_[0, np.cumsum(profile < level)]
    all_below = (counts[run:] - counts[:-run]) == run
    candidates = np.flatnonzero(all_below[start:last_start])
    return int(start + candidates[0]) if len(candidates) else int(last_start)


def _rows_where_map_drops_below(smoothed_map, columns, box, level, run_px):
    """Step 3: interface row in every column inside the map (NaN outside or where the level is never reached)."""
    left, top, right, bottom = box
    rows = np.full(len(columns), np.nan)
    for index, column in enumerate(columns):
        if left <= column < right:
            row = _first_row_staying_below(smoothed_map[top:bottom, column], level, run_px)
            if row is not None:
                rows[index] = top + row
    return rows


def _hold_field_edges(columns, rows, box, edge_hold_px):
    """Step 4: found columns near the map's left / right edge take the depth of the nearest inner found column."""
    left, _, right, _ = box
    rows = np.array(rows, dtype=float)
    inner = np.isfinite(rows) & (columns >= left + edge_hold_px) & (columns < right - edge_hold_px)
    if inner.any():
        inner_columns, inner_rows = columns[inner], rows[inner]
        for index in np.flatnonzero(np.isfinite(rows) & ~inner):
            rows[index] = inner_rows[np.argmin(np.abs(inner_columns - columns[index]))]
    return rows


def _continue_outside_map(gradient, columns, rows, half_width_px):
    """Step 5: columns without a map value get the strongest |dI/dy| within +-half_width_px of the mean map depth."""
    rows = np.array(rows, dtype=float)
    found = np.isfinite(rows)
    mean_depth = rows[found].mean()
    for index in np.flatnonzero(~found):
        top, bottom = _search_window(mean_depth, half_width_px, gradient.shape[0])
        rows[index] = top + int(np.argmax(gradient[top:bottom, columns[index]]))
    return rows
