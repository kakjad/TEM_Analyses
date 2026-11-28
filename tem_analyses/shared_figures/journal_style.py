"""
The figure style used for every figure this toolkit saves: the style of the AM
IN625 room-temperature fretting-wear paper (Tripathy et al., Additive
Manufacturing 67 (2023) 103492), read from that paper's own plotting scripts
(Figures_Python: Wear_Volume.py, EBSD_BarPlots.py, EBSD_Grain_Size.py, COF.py).

HOW TO USE (the save_..._figure functions do this for you)

    import matplotlib.pyplot as plt
    from tem_analyses.shared_figures.journal_style import apply_journal_style, PANEL_SIZE_IN

    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))

THE STYLE
  - one panel is 5 x 5 inches (maps keep their width-to-height ratio)
  - Times New Roman, bold, for all text; near-black text (#262626)
  - axis labels 14 pt, tick labels and legend 16.5 pt
  - full black frame, 1.5 pt; ticks pointing inward on all four sides,
    minor ticks on, major ticks 10 pt long, minor 5 pt
  - no grid, white background, framed legend with rounded corners
  - saved at 300 dpi as PNG and as TIFF (LZW compression)
  - never orange (lab rule): grey for micrographs and patterns, viridis for
    value maps, a blue-white-crimson scale for maps with + and - values
"""

import logging

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

PANEL_SIZE_IN = 5.0
DPI = 300
FONT = "Times New Roman"
TEXT_COLOR = "#262626"
AXIS_LABEL_SIZE_PT = 14
TICK_LABEL_SIZE_PT = 16.5
LEGEND_SIZE_PT = 16.5
TITLE_SIZE_PT = 18
FRAME_WIDTH_PT = 1.5
MAJOR_TICK_LENGTH_PT = 10
MINOR_TICK_LENGTH_PT = 5

IMAGE_COLORMAP = "gray"            # micrographs and diffraction patterns
VALUE_COLORMAP = "viridis"         # maps of one quantity (thickness, counts, ...)
SIGNED_COLORMAP = LinearSegmentedColormap.from_list(
    "blue_white_crimson", ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#F2D4DA", "#C9566A", "#9E1B32"])
NO_DATA_GREY = "0.8"               # pixels without a value
LINE_COLORS = ["#222222", "#466BE3", "#9E1B32", "#2A9D8F", "#6C3060", "#828A8F"]   # no orange


def apply_journal_style():
    """Set matplotlib to the paper's style (fonts, sizes, frame, ticks)."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # no notes about fallback fonts
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": [FONT, "Times", "DejaVu Serif"],
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "font.size": TICK_LABEL_SIZE_PT, "axes.labelsize": AXIS_LABEL_SIZE_PT, "axes.titlesize": TITLE_SIZE_PT,
        "xtick.labelsize": TICK_LABEL_SIZE_PT, "ytick.labelsize": TICK_LABEL_SIZE_PT,
        "legend.fontsize": LEGEND_SIZE_PT,
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.bf": f"{FONT}:bold",
        "mathtext.it": f"{FONT}:italic:bold", "mathtext.default": "bf", "mathtext.fallback": "stix",
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR, "ytick.color": TEXT_COLOR,
        "axes.edgecolor": "black", "axes.linewidth": FRAME_WIDTH_PT, "axes.facecolor": "white",
        "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
        "axes.prop_cycle": mpl.cycler(color=LINE_COLORS),
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "xtick.bottom": True, "ytick.left": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.size": MAJOR_TICK_LENGTH_PT, "ytick.major.size": MAJOR_TICK_LENGTH_PT,
        "xtick.minor.size": MINOR_TICK_LENGTH_PT, "ytick.minor.size": MINOR_TICK_LENGTH_PT,
        "xtick.major.width": FRAME_WIDTH_PT, "ytick.major.width": FRAME_WIDTH_PT,
        "xtick.minor.width": 1.2, "ytick.minor.width": 1.2,
        "lines.linewidth": 2.0, "lines.markeredgecolor": "black", "patch.linewidth": FRAME_WIDTH_PT,
        "legend.frameon": True, "legend.fancybox": True, "legend.edgecolor": "0.8",
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": DPI,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
