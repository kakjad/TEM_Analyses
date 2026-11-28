"""
Saving journal-ready figures: images, maps and line plots, all in the paper style
of tem_analyses/shared_figures/journal_style.py, each saved as PNG and TIFF at 300 dpi.

HOW TO USE

    import numpy as np
    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_figures.figures import save_image_figure, save_map_figure, save_plot_figure

    haadf = read_emd(r"C:\\path\\to\\stem.emd", detector="HAADF")
    save_image_figure(haadf, "results/HAADF")              # -> results/HAADF.png and results/HAADF.tif

    values = np.random.default_rng(0).random((100, 120)) * 80    # any 2-D map, e.g. thickness in nm
    save_map_figure(values, "results/thickness", pixel_size=74.4, pixel_units="nm",
                    colorbar_label="Thickness (nm)")
    energy_eV = np.linspace(0, 100, 500)
    save_plot_figure(energy_eV, [np.exp(-energy_eV / 30)], "results/spectrum",
                     x_label="Energy loss (eV)", y_label="Counts")

WHAT EACH FUNCTION DRAWS
  save_image_figure   a TEMData image or diffraction pattern: grey scale, black frame,
                      no tick numbers, a scale bar (1-2-5 length, white bar and label on a
                      see-through dark box, lower right). Diffraction patterns are shown on
                      a logarithmic intensity scale by default, so weak spots are visible.
  save_map_figure     any 2-D array of values (thickness, counts, ...), same frame and scale
                      bar, plus a colour bar with its label. NaN pixels are light grey.
  save_plot_figure    one or more curves against one x axis, 5 x 5 in, with legend.
  Every function returns the list of files it wrote.

  For your own figures: apply_journal_style() (journal_style.py), then add_scale_bar(ax, width, units)
  and save_figure_png_and_tif(fig, path) from this file.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as font_manager

from tem_analyses.shared_figures.journal_style import (AXIS_LABEL_SIZE_PT, DPI, FONT, IMAGE_COLORMAP, NO_DATA_GREY, PANEL_SIZE_IN,
                                          VALUE_COLORMAP, apply_journal_style)

SCALE_BAR_BOX_OPACITY = 0.55


def save_image_figure(data, path, title=None, log_scale=None, intensity_limits=None, colormap=IMAGE_COLORMAP):
    """Save a TEMData image or diffraction pattern as a journal-ready figure (PNG + TIFF).

    log_scale:         True / False; None = True for diffraction patterns, False for images.
    intensity_limits:  (low, high) of the grey scale; None = 0.5 and 99.5 percentiles for images,
                       90 and 99.95 percentiles for diffraction patterns (so the camera's background
                       noise is black and the spots stand out). This changes the display only.
    """
    values = np.asarray(data.data, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"save_image_figure needs one 2-D image; got kind '{data.kind}' with shape {values.shape}")
    if log_scale is None:
        log_scale = "diffraction" in data.kind
    if intensity_limits is None and "diffraction" in data.kind:
        positive = values[values > 0]
        intensity_limits = tuple(np.percentile(positive, [90, 99.95])) if positive.size else None
    pixel_size, pixel_units = data.pixel_size
    return save_map_figure(values, path, pixel_size, pixel_units, colorbar_label=None, title=title,
                           colormap=colormap, value_limits=intensity_limits, log_scale=log_scale,
                           centre_on_zero=pixel_units == "1/nm" and _is_centred(data))


def save_map_figure(values, path, pixel_size, pixel_units, colorbar_label=None, title=None,
                    colormap=VALUE_COLORMAP, value_limits=None, log_scale=False, centre_on_zero=False):
    """Save a 2-D array as a journal-ready map (PNG + TIFF), with a scale bar and (optionally) a colour bar.

    pixel_size, pixel_units:  size of one pixel, e.g. 74.4, "nm" (or 0.0585, "1/nm").
    colorbar_label:           e.g. "Thickness (nm)"; None = no colour bar.
    value_limits:             (low, high) of the colour scale; None = 0.5 and 99.5 percentiles.
    """
    apply_journal_style()
    values = np.asarray(values, dtype=float)
    n_rows, n_cols = values.shape
    width, height = n_cols * pixel_size, n_rows * pixel_size
    extent = [-width / 2, width / 2, height / 2, -height / 2] if centre_on_zero else [0, width, height, 0]

    finite = values[np.isfinite(values)]
    if log_scale:
        finite = finite[finite > 0]
    low, high = value_limits if value_limits is not None else (
        np.percentile(finite, [0.5, 99.5]) if finite.size else (0, 1))
    norm = LogNorm(vmin=max(low, 1e-12), vmax=high) if log_scale else Normalize(vmin=low, vmax=high)
    shown = np.where(values > 0, values, np.nan) if log_scale else values

    colorbar_width_in = 0.9 if colorbar_label else 0.0
    figure_height_in = PANEL_SIZE_IN * n_rows / n_cols
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN + colorbar_width_in, figure_height_in + (0.5 if title else 0.15)))
    cmap = plt.get_cmap(colormap).with_extremes(bad=NO_DATA_GREY)      # NaN pixels light grey
    picture = ax.imshow(shown, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.minorticks_off()
    if title:
        ax.set_title(title)
    add_scale_bar(ax, width, pixel_units)
    if colorbar_label:
        divider = make_axes_locatable(ax)
        colorbar_axes = divider.append_axes("right", size="5%", pad=0.12)
        colorbar = fig.colorbar(picture, cax=colorbar_axes)
        colorbar.set_label(colorbar_label)
        colorbar.ax.tick_params(direction="in", which="both")
    return save_figure_png_and_tif(fig, path)


def save_plot_figure(x, curves, path, x_label, y_label, curve_labels=None, title=None,
                     x_limits=None, y_limits=None, log_y=False, markers=False):
    """Save one or more curves (a list of y arrays, all against x) as a journal-ready plot (PNG + TIFF)."""
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    curve_labels = curve_labels or [None] * len(curves)
    for y, label in zip(curves, curve_labels):
        ax.plot(x, y, marker="o" if markers else None, label=label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if x_limits:
        ax.set_xlim(*x_limits)
    if y_limits:
        ax.set_ylim(*y_limits)
    if log_y:
        ax.set_yscale("log")
    if title:
        ax.set_title(title)
    if any(curve_labels):
        ax.legend()
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _is_centred(data):
    """True when the pattern's calibration puts k = 0 inside the pattern (Velox does, DM usually not)."""
    kx = data.axes[-1]
    return kx.offset < 0 < kx.offset + kx.scale * kx.size


def nice_scale_bar_length(span):
    """The largest 1, 2 or 5 x 10^n that is at most 30 % of `span`."""
    best = None
    for exponent in range(-4, 7):
        for mantissa in (1, 2, 5):
            length = mantissa * 10.0 ** exponent
            if length <= 0.3 * span:
                best = length
    return best


def scale_bar_label(length, units):
    """'500 nm', '2 µm', '5 nm⁻¹'."""
    if units == "nm" and length >= 1000:
        return f"{length / 1000:g} µm"
    if units == "1/nm":
        return f"{length:g} nm$^{{-1}}$"
    return f"{length:g} {units}"


def add_scale_bar(ax, image_width, units):
    """Draw the journal-style scale bar (1-2-5 length, white on a see-through dark box) at the lower right."""
    length = nice_scale_bar_length(image_width)
    y_low, y_high = ax.get_ylim()
    # the label is the paper's 14 pt, but on very wide, short maps it shrinks so the bar
    # stays below about a quarter of the map height
    axes_height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    font_size = max(7.0, min(AXIS_LABEL_SIZE_PT, 0.12 * axes_height_pt))
    map_height = abs(y_high - y_low)
    bar_thickness = max(0.012 * map_height, 1.5 * map_height / axes_height_pt)    # at least 1.5 pt thick
    bar = AnchoredSizeBar(ax.transData, length, scale_bar_label(length, units), "lower right",
                          pad=0.35, borderpad=0.6, sep=4 * font_size / AXIS_LABEL_SIZE_PT, color="white",
                          frameon=True, label_top=True, size_vertical=bar_thickness,
                          fontproperties=font_manager.FontProperties(family=FONT, weight="bold", size=font_size))
    bar.patch.set_facecolor("black")
    bar.patch.set_alpha(SCALE_BAR_BOX_OPACITY)
    bar.patch.set_edgecolor("none")
    ax.add_artist(bar)


def save_figure_png_and_tif(fig, path):
    """Save `fig` as <path>.png and <path>.tif (LZW) at 300 dpi, then close it; returns both paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("") if path.suffix.lower() in (".png", ".tif", ".tiff") else path
    written = []
    for suffix, extra in ((".png", {}), (".tif", {"pil_kwargs": {"compression": "tiff_lzw"}})):
        target = stem.parent / (stem.name + suffix)
        fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.03, **extra)
        written.append(target)
    plt.close(fig)
    return written
