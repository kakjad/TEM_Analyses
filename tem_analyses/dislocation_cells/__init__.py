"""
dislocation_cells: dislocation-cell walls, cell size, wall width / contrast and
dislocation density from bright-field TEM images (TEMData of kind "image", nm,
e.g. from tem_analyses/file_readers/dm.py read_dm). Every module starts with a HOW TO USE example.

    from tem_analyses.dislocation_cells.cell_walls import (
        usable_area_mask,              # True where there is foil (no vacuum, holes, aperture shadow, edges)
        find_cell_walls,               # the dark cell walls, as lines, plus the measured area and cell interiors
        save_cell_walls_figure,        # the image with the detected walls drawn on it (PNG + TIFF)
    )
    from tem_analyses.dislocation_cells.cell_size import (
        cell_size_by_line_intercept,   # mean intercept length between walls (nm), test lines in 4 directions
        random_phase_check,            # same detector on a random-phase copy: real network or texture?
    )
    from tem_analyses.dislocation_cells.wall_profiles import (
        wall_width_and_contrast,       # FWHM, contrast and integrated darkness of the walls, from profiles
        interior_line_density,         # crossings per um with single dislocations inside the cells
    )
    from tem_analyses.dislocation_cells.dislocation_density import (
        density_from_cell_size,        # Holt: rho = (K / d)^2, in m^-2
        density_from_line_density,     # Ham: rho = 2 N / (L t), in m^-2
    )
"""
