"""
Dislocation-cell size from a bright-field TEM image by the line-intercept method,
and a random-phase test that the counted walls are a real network, not texture.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.dislocation_cells.cell_walls import find_cell_walls
    from tem_analyses.dislocation_cells.cell_size import cell_size_by_line_intercept, random_phase_check

    image = read_dm(r"C:\\path\\to\\bright_field_15kx.dm4")
    walls = find_cell_walls(image)
    cells = cell_size_by_line_intercept(walls)
    print(cells["mean_intercept_length_nm"], cells["number_of_crossings"], cells["anisotropy"])

    check = random_phase_check(image, walls)
    print(check["fraction"], check["looks_like_texture"])     # e.g. 0.01, False

    # a wall map of your own works too: True on 1-pixel-wide walls (e.g. traced by hand)
    import numpy as np
    my_wall_lines = np.zeros((1000, 1000), dtype=bool)
    my_wall_lines[:, ::200] = True                        # straight walls every 200 pixels
    mine = cell_size_by_line_intercept(my_wall_lines, pixel_size_nm=1.5)
    print(mine["intercept_length_by_angle_nm"])            # 0 deg: 300 nm; 45, 135 deg: ~420 (300 x sqrt 2); 90 deg: nan

WHAT IT CALCULATES
  cell_size_by_line_intercept: parallel test lines, line_spacing_nm apart, are laid over
  the measured area in four directions (0, 45, 90, 135 degrees). Every entry of a test
  line into a wall is one crossing N. The mean intercept length is
        L = (total test-line length inside the measured area) / N,
  pooled over the four directions (the classical mean linear intercept: Underwood,
  Quantitative Stereology, Addison-Wesley, 1970; ASTM E112). L per direction and the
  anisotropy (largest / smallest of the four) are returned as well.
  The result: "mean_intercept_length_nm", "number_of_crossings", "test_line_length_nm",
  "intercept_length_by_angle_nm" ({0: ..., 45: ..., 90: ..., 135: ...}), "anisotropy",
  "too_few_crossings" (True if N < min_crossings: no usable wall network).

  random_phase_check: the flattened image is replaced by a copy with the same Fourier
  amplitudes but random phases (a surrogate: Theiler et al., Physica D 58 (1992) 77).
  The copy keeps the speckle, noise and contrast scale but has no connected lines.
  The same wall detector is run on it. If it finds a similar number of crossings, the
  "cell size" reflects texture, not walls. In the AM IN625 study the copies gave a
  median 1.2 % (at most 8.7 %) of the real crossings; images above 30 % (max_fraction)
  were set aside as texture-like.
  The result: "crossings_in_image", "crossings_in_random_phase_copy", "fraction",
  "looks_like_texture" (fraction > max_fraction), "random_phase_walls" (the masks the
  detector found in the copy, e.g. its "wall_lines", if you want to look at them).

NOTES
  - L is a 2-D projected quantity: walls through the whole foil thickness are seen on
    top of each other, so L underestimates the 3-D cell size unless the foil is much
    thinner than the cells.
  - L depends strongly on the detector settings (find_cell_walls); in the AM IN625
    study a hand count gave about 1.5 x fewer crossings than the detector (single
    dislocations and contour edges are counted too). Quote L with its settings and
    compare images analysed with the same settings.
  - Accuracy on a synthetic cell network (random Voronoi cells, 15 nm walls, noise): L
    came out ~10 % below the exact value (264 against 295 nm). The 1-pixel wall lines
    have short side branches and small wiggles, which add crossings, mostly for the
    45 and 135 degree test lines. Counting entries into the full-width walls instead
    gave -1 %; the original analysis (and this port) count the 1-pixel lines.
  - A test line with fewer than ~10 pixels inside the image is not used.
  - Partly overlapping fields of one specimen are not independent; report how many
    independent fields went into a mean.
"""

import numpy as np

from tem_analyses.dislocation_cells._line_features import TEST_LINE_ANGLES_DEG, detect_walls, line_intercept, phase_randomised_copy

MIN_CROSSINGS = 20           # fewer crossings than this: no usable wall network (AM IN625 study)
MAX_RANDOM_PHASE_FRACTION = 0.3


def cell_size_by_line_intercept(walls, pixel_size_nm=None, measured_area=None, line_spacing_nm=100.0,
                                angles_deg=TEST_LINE_ANGLES_DEG, min_crossings=MIN_CROSSINGS):
    """Mean intercept length (nm) between cell walls, by test lines in four directions.

    walls:          the result of find_cell_walls, or a True/False array of 1-pixel wall lines.
    pixel_size_nm:  needed only for an array (taken from the find_cell_walls result otherwise).
    measured_area:  for an array: True where to count (default: the whole image).
    """
    if isinstance(walls, dict):
        if pixel_size_nm is not None and not np.isclose(pixel_size_nm, walls["pixel_size_nm"]):
            raise ValueError(f"pixel_size_nm={pixel_size_nm} differs from the walls' working pixel size "
                             f"{walls['pixel_size_nm']:.4g} nm (the walls were found in a block-averaged copy). "
                             "Leave pixel_size_nm out.")
        lines, area, pixel_size_nm = walls["wall_lines"], walls["measured_area"], walls["pixel_size_nm"]
    else:
        lines = np.asarray(walls, dtype=bool)
        if pixel_size_nm is None:
            raise ValueError("For a wall array, give pixel_size_nm (the size of one pixel of that array, in nm).")
        area = np.ones_like(lines) if measured_area is None else np.asarray(measured_area, dtype=bool)
        if area.shape != lines.shape:
            raise ValueError(f"measured_area {area.shape} and the wall array {lines.shape} differ in size.")
    result = line_intercept(lines, area, pixel_size_nm, line_spacing_nm, angles_deg)
    result["too_few_crossings"] = result["number_of_crossings"] < min_crossings
    return result


def random_phase_check(image, walls=None, seed=0, max_fraction=MAX_RANDOM_PHASE_FRACTION, line_spacing_nm=100.0):
    """Run the wall detector on a random-phase copy of the image and compare the crossings.

    image:  the bright-field TEMData; walls: its find_cell_walls result (found with the
    default settings if not given). seed: the random phases (the same seed gives the same copy).
    """
    if walls is None:
        from tem_analyses.dislocation_cells.cell_walls import find_cell_walls     # here, to keep the two files independent
        walls = find_cell_walls(image)
    elif walls["source_file"] != image.source_file:
        raise ValueError(f"walls were found in {walls['source_file']!r}, not in {image.source_file!r}.")
    pixel_size_nm = walls["pixel_size_nm"]
    real = line_intercept(walls["wall_lines"], walls["measured_area"], pixel_size_nm, line_spacing_nm)

    copy = phase_randomised_copy(walls["flattened_image"], walls["usable_area"], seed)
    fake_walls = detect_walls(copy, walls["usable_area"], pixel_size_nm, walls["settings"])
    fake = line_intercept(fake_walls["wall_lines"], fake_walls["measured_area"], pixel_size_nm, line_spacing_nm)

    fraction = fake["number_of_crossings"] / real["number_of_crossings"] if real["number_of_crossings"] else np.nan
    return {"crossings_in_image": real["number_of_crossings"],
            "crossings_in_random_phase_copy": fake["number_of_crossings"],
            "fraction": fraction,
            "looks_like_texture": bool(not fraction <= max_fraction),     # NaN (no crossings) counts as texture-like
            "random_phase_walls": fake_walls}
