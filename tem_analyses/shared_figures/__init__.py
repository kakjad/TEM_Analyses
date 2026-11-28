"""
shared_figures: the figure style and figure-saving code used by every package,
so all figures look the same and are ready for a journal (300 dpi, PNG + TIFF).

    from tem_analyses.shared_figures.journal_style import apply_journal_style    # the paper's style settings
    from tem_analyses.shared_figures.figures import (
        save_image_figure,      # a TEMData image or diffraction pattern, with scale bar
        save_map_figure,        # any 2-D map of values, with scale bar and colour bar
        save_plot_figure,       # curves against one x axis
    )
"""
