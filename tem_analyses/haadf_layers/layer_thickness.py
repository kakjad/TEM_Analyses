"""
Thickness of the layers between traced interfaces (e.g. oxide and TTS of a wear track),
and a journal-ready figure of the HAADF image with the interfaces drawn on it.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and haadf_layers folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.haadf_layers.interfaces import cap_interface, trace_interface
    from tem_analyses.haadf_layers.layer_thickness import layer_thicknesses, save_layer_figure

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    haadf = read_emd(DATA_DIR / "HAADF image.emd", detector="HAADF")

    # horizontal guides (nm below the image top), here those of the paper's SP RT wear track
    oxide_bottom = trace_interface(haadf, guide_rows=1575, search_half_width_nm=325)
    tts_bottom = trace_interface(haadf, guide_rows=2593, search_half_width_nm=707)
    cap = cap_interface(haadf, interface_below=oxide_bottom)

    thicknesses = layer_thicknesses([cap, oxide_bottom, tts_bottom], layer_names=["Oxide", "TTS"])
    print(thicknesses["Oxide"]["mean_nm"], "+/-", thicknesses["Oxide"]["standard_deviation_nm"])
    save_layer_figure(haadf, [cap, oxide_bottom, tts_bottom], "results/layers",
                      region_labels=["Pt", "Oxide", "TTS", "Matrix"])

WHAT IT CALCULATES
  layer_thicknesses: the thickness of the layer between two successive interfaces is their
    vertical distance (nm) in each traced column, y_lower - y_upper. Only columns where EVERY
    interface is defined are used (not the columns where an interface was only continued on the
    image, see interfaces.py), so all layers are measured at the same places. Reported: the mean
    and the standard deviation over those columns (np.std, i.e. divided by N), as in the IN625
    wear-track paper (analysis/fig6_haadf/haadf_thickness.py, mstk/haadf.py layer_thicknesses),
    plus the value of every column. The standard deviation describes how much the layer thickness
    varies along the cross-section, not a measurement uncertainty.
  save_layer_figure: the image in grey (0.5-99.5 % brightness range), each interface as a yellow
    line, solid where defined and dashed where only continued, optional labels of the regions at the
    left side (half-way between the interfaces there), a scale bar at the lower right; 300 dpi PNG +
    LZW TIFF in the style of tem_analyses/shared_figures/journal_style.py.

NOTES
  - Thickness is measured straight down the image (vertical distance), the layer's true thickness
    only if it runs left to right in the image and the lamella was cut perpendicular to the surface.
    A layer inclined by an angle a in the image is measured 1/cos(a) too thick (5 deg: +0.4 %,
    20 deg: +6 %).
  - The interfaces must be in order from top to bottom. If two of them cross, some thicknesses are
    negative; a warning tells you.
  - For a buried layer (e.g. an oxide band under another layer), pass just the interfaces above and
    below it: layer_thicknesses([band_top, band_bottom], ["Oxide"]).
  - For a TIFF exported from Velox (an RGB display image with a data bar), read it with read_tif,
    keep one grey channel and cut off the data bar before tracing; the .emd original is better.
"""

import warnings

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np

from tem_analyses.haadf_layers._image_values import image_values, pixel_size_nm
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import AXIS_LABEL_SIZE_PT, IMAGE_COLORMAP, PANEL_SIZE_IN, apply_journal_style

INTERFACE_COLOR = "#FFE100"          # yellow (as in the paper's Fig. 6); never orange


def layer_thicknesses(interfaces, layer_names=None):
    """Thickness (nm) of every layer between successive interfaces (listed from top to bottom).

    interfaces:   list of interface records (from tem_analyses.haadf_layers.interfaces), top first, all from one image.
    layer_names:  one name per layer (len(interfaces) - 1), e.g. ["Oxide", "TTS"];
                  None = "layer 1", "layer 2", ...

    Returns {layer name: {"mean_nm", "standard_deviation_nm", "number_of_columns",
                          "thickness_nm" (one value per column used), "x_nm" (those columns)}}.
    """
    if len(interfaces) < 2:
        raise ValueError("Need at least two interfaces (the top and the bottom of a layer).")
    pixel = interfaces[0]["pixel_size_nm"]
    for interface in interfaces[1:]:
        if not np.isclose(interface["pixel_size_nm"], pixel, rtol=1e-6):
            raise ValueError("The interfaces come from images with different pixel sizes.")
    layer_names = layer_names or [f"layer {number + 1}" for number in range(len(interfaces) - 1)]
    if len(layer_names) != len(interfaces) - 1:
        raise ValueError(f"{len(interfaces)} interfaces bound {len(interfaces) - 1} layers; "
                         f"got {len(layer_names)} layer names.")

    columns = _columns_defined_in_all(interfaces)
    depths_nm = [_depth_at_columns(interface, columns) for interface in interfaces]
    results = {}
    for name, upper, lower in zip(layer_names, depths_nm[:-1], depths_nm[1:]):
        thickness = lower - upper
        if np.any(thickness < 0):
            warnings.warn(f"{name}: in {np.sum(thickness < 0)} columns the lower interface lies above the upper "
                          "one (the interfaces cross); check the order and the figure.", stacklevel=2)
        has_columns = len(thickness) > 0
        results[name] = {"mean_nm": float(thickness.mean()) if has_columns else float("nan"),
                         "standard_deviation_nm": float(thickness.std()) if has_columns else float("nan"),
                         "number_of_columns": int(len(thickness)),
                         "thickness_nm": thickness,
                         "x_nm": columns * pixel}
    return results


def save_layer_figure(image, interfaces, path, region_labels=None, title=None, intensity_limits=None):
    """Save the image with the interfaces drawn on it (PNG + TIFF, journal style); returns the files written.

    image:           the TEMData image the interfaces were traced on.
    interfaces:      list of interface records, top first.
    path:            e.g. "results/layers" (-> layers.png and layers.tif).
    region_labels:   names of the regions from top to bottom: above the first interface, between the
                     interfaces, below the last (len(interfaces) + 1 names), e.g.
                     ["Pt", "Oxide", "TTS", "Matrix"]; None = no labels.
    intensity_limits:  (low, high) of the grey scale; None = 0.5 and 99.5 percentiles.
    """
    apply_journal_style()
    values = image_values(image)
    pixel = pixel_size_nm(image)
    number_of_rows, number_of_columns = values.shape
    low, high = intensity_limits if intensity_limits is not None else np.percentile(values, [0.5, 99.5])

    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN * number_of_rows / number_of_columns
                                    + (0.5 if title else 0.15)))
    # extent: pixel centres at (column x pixel, row x pixel), where the interface positions are
    extent = [-pixel / 2, (number_of_columns - 0.5) * pixel, (number_of_rows - 0.5) * pixel, -pixel / 2]
    ax.imshow(values, cmap=IMAGE_COLORMAP, vmin=low, vmax=high, extent=extent, interpolation="nearest")
    for interface in interfaces:
        x, y = interface["x_nm"], interface["y_nm"]
        defined = np.asarray(interface["defined"], dtype=bool)
        ax.plot(x, y, color=INTERFACE_COLOR, linewidth=1.2, linestyle=(0, (4, 3)))    # dashed: whole line
        ax.plot(x, np.where(defined, y, np.nan), color=INTERFACE_COLOR, linewidth=2.0)  # solid: defined parts
    if region_labels is not None:
        _label_regions(ax, interfaces, region_labels, number_of_rows * pixel, number_of_columns * pixel)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()
    if title:
        ax.set_title(title)
    add_scale_bar(ax, number_of_columns * pixel, "nm")
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _columns_defined_in_all(interfaces):
    """Image columns traced in every interface and defined in every one of them (sorted)."""
    common = None
    for interface in interfaces:
        defined_columns = set(np.asarray(interface["column_px"])[np.asarray(interface["defined"], dtype=bool)].tolist())
        common = defined_columns if common is None else common & defined_columns
    return np.array(sorted(common), dtype=int)


def _depth_at_columns(interface, columns):
    """y_nm of an interface at the given image columns (all of which it contains)."""
    position = {int(column): index for index, column in enumerate(interface["column_px"])}
    return np.array([interface["y_nm"][position[int(column)]] for column in columns], dtype=float)


def _label_regions(ax, interfaces, region_labels, image_height_nm, image_width_nm):
    """Write each region's name at the left side (the scale bar is at the lower right), half-way between
    the interfaces that bound it there (the image top and bottom for the first and last region)."""
    if len(region_labels) != len(interfaces) + 1:
        raise ValueError(f"{len(interfaces)} interfaces bound {len(interfaces) + 1} regions; "
                         f"got {len(region_labels)} region labels.")
    label_x = 0.12 * image_width_nm                       # where the interface depths are read
    depths = [float(np.interp(label_x, interface["x_nm"], interface["y_nm"])) for interface in interfaces]
    bounds = [0.0] + depths + [image_height_nm]
    outline = [patheffects.withStroke(linewidth=3, foreground="black")]
    for name, top, bottom in zip(region_labels, bounds[:-1], bounds[1:]):
        ax.text(0.03 * image_width_nm, (top + bottom) / 2, name, color="white", ha="left", va="center",
                fontsize=AXIS_LABEL_SIZE_PT, path_effects=outline)
