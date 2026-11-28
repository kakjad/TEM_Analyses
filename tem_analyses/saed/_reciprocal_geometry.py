"""
Small helpers shared by the SAED validation checks (holz_check, streak_check,
twin_check, second_phase_search). Students do not call these directly.

  spot_vectors_per_nm(spots, match)        every spot as a reciprocal vector g (1/nm), measured from the
                                           fitted pattern centre, x to the right and y UP, internally calibrated
  lattice_vectors_per_nm(match)            the fitted zero-layer vectors a and b in the same frame
  zero_layer_nodes(...)                    which spots sit on the zero-layer net (and which is the direct beam)
  matrix_spot_mask(spots, match)           which spots of a table are the ones identify_zone_axis indexed
  friedel_pair_center(positions, center)   pattern centre from the midpoints of Friedel pairs
  refine_zero_layer_net(spots, match)      Friedel-pair centre, and a, b refitted to the spots close to the net
  cartesian_reciprocal_basis(crystal)      rows a*, b*, c* in a Cartesian frame (1/nm), so g(hkl) = hkl @ B
  cartesian_direct_basis(crystal)          rows a, b, c (nm), so r[uvw] = uvw @ A
  allowed_hkl_grid(crystal, max_index)     every (h, k, l) with |h|, |k|, |l| <= max_index that is not extinct
  friedel_groups(g, indices)               spots grouped into Friedel pairs (g, -g) and single spots
  rotate_groups_randomly(g, groups, rng)   every group turned by its own random angle about the centre
  voltage_kv_of(pattern, voltage_kv)       the accelerating voltage from the pattern's metadata (or the argument)
  indices_label(indices, brackets)         [1 -4 -1] written with overbars for a figure title

Why "y up": the pattern is stored with row 0 at the top, so rows grow DOWNWARD.
Physics formulas (cross products, rotations, the tilt of the crystal) assume a
right-handed frame, x to the right and y up, with z = x cross y pointing out of
the screen. Converting once here, in one place, keeps every check consistent:
    g_x = (column - centre column) * pixel size,   g_y = -(row - centre row) * pixel size.
The beam is taken to travel along +z; the opposite sense is the mirror image and is
treated by each check where it matters (see holz_check and twin_check).
"""

from itertools import product

import numpy as np

from tem_analyses.shared_physics_modules.crystal_lattice import allowed_reflections

#  tolerances of the paper's code (mstk.saed.index.on_net / pos_test): a spot "sits on"
#  a predicted position when it is closer than max(0.2 1/nm, 2 % of |g|)
POSITION_TOLERANCE_PER_NM = 0.2
RELATIVE_TOLERANCE = 0.02


# ------------------------------------------------------------------------------
# spots -> reciprocal vectors
# ------------------------------------------------------------------------------
def spot_vectors_per_nm(spots, match):
    """(n, 2) array of g = (g_x, g_y) in 1/nm, x right, y up, from the fitted centre, times the calibration factor."""
    center_row, center_col = match.spot_lattice.center_row_col
    pixel_size = match.spot_lattice.pixel_size_per_nm * match.calibration_factor
    rows = spots["row"].to_numpy(dtype=float)
    cols = spots["col"].to_numpy(dtype=float)
    return np.column_stack([(cols - center_col) * pixel_size, -(rows - center_row) * pixel_size])


def lattice_vectors_per_nm(match):
    """The fitted zero-layer vectors a, b (1/nm, x right, y up), indexed as match.hkl_a and match.hkl_b."""
    pixel_size = match.spot_lattice.pixel_size_per_nm * match.calibration_factor
    row_col_a, row_col_b = match.spot_lattice.vector_a_px, match.spot_lattice.vector_b_px
    a = np.array([row_col_a[1], -row_col_a[0]]) * pixel_size
    b = np.array([row_col_b[1], -row_col_b[0]]) * pixel_size
    return a, b


def vectors_to_rows_cols(g, match):
    """Inverse of spot_vectors_per_nm: (rows, cols) in pixels of reciprocal vectors g (1/nm, y up)."""
    center_row, center_col = match.spot_lattice.center_row_col
    pixel_size = match.spot_lattice.pixel_size_per_nm * match.calibration_factor
    g = np.atleast_2d(g)
    return center_row - g[:, 1] / pixel_size, center_col + g[:, 0] / pixel_size


def matrix_spot_mask(spots, match, distance_px=0.5):
    """True for the spots of `spots` that are among match.indexed_spots (the zero-layer spots the zone-axis fit
    indexed), recognised by their position (within distance_px)."""
    indexed = getattr(match, "indexed_spots", None)
    if indexed is None or len(indexed) == 0:
        return np.zeros(len(spots), dtype=bool)
    mine = spots[["row", "col"]].to_numpy(dtype=float)
    theirs = indexed[["row", "col"]].to_numpy(dtype=float)
    nearest = np.min(np.linalg.norm(mine[:, None, :] - theirs[None, :, :], axis=2), axis=1)
    return nearest < distance_px


def friedel_pair_center(positions, center, tolerances_px=(12.0, 8.0, 4.0, 4.0, 4.0)):
    """Pattern centre (row, col) as the mean midpoint of Friedel pairs: spots x_i, x_j with x_j within the
    tolerance of 2 c - x_i (the tolerance shrinks from round to round, so a start a few pixels off still finds
    the pairs). A radial lens distortion moves g and -g alike, so the midpoints stay at the centre even when
    the spots are unevenly spread (ported from the paper, mstk.saed.detect.refine_centre; here a spot is never
    paired with itself, so a saturated direct beam does not vote)."""
    center = np.asarray(center, dtype=float)
    pairs = 0
    for tolerance_px in tolerances_px:
        mirrored = 2 * center - positions
        distance = np.linalg.norm(positions[:, None, :] - mirrored[None, :, :], axis=2)
        partner = distance.argmin(axis=1)
        paired = (distance[np.arange(len(positions)), partner] < tolerance_px) & (partner != np.arange(len(positions)))
        pairs = int(paired.sum())
        if pairs >= 4:
            center = ((positions[paired] + positions[partner[paired]]) / 2).mean(axis=0)
    return center, pairs


def _net_coordinates(positions, center, vector_a, vector_b):
    """Whole-number net indices (i, j) of each position and how far it is from that node, as the larger of the
    two fractional offsets (0 = on the node, 0.5 = half-way between nodes)."""
    fractional = np.linalg.solve(np.column_stack([vector_a, vector_b]), (positions - center).T).T
    indices = np.round(fractional)
    return indices.astype(int), np.abs(fractional - indices).max(axis=1)


def refine_zero_layer_net(spots, match, fraction_tolerance=0.1):
    """A copy of `match` with the centre and zero-layer vectors a, b measured more precisely.

    Why: identify_zone_axis (via fit_spot_lattice) accepts spots up to 0.2 x |a| from a node and fits the
    centre together with a and b. That is right for indexing, but HOLZ, twin or precipitate spots near a node
    and a slight lens distortion of an unevenly filled pattern pull the centre by a few pixels; the checks
    compare positions to max(0.2 1/nm, 2 % of |g|) and need the net more precisely. As in the paper's code
    (mstk.saed.detect.refine_centre, mstk.saed.index.refine_basis / lattice_labels):
      1. centre = mean midpoint of the Friedel pairs of all spots (friedel_pair_center);
      2. a, b = linear least squares of  position - centre = i a + j b  (through the centre) on the spots whose
         fractional net coordinates are within fraction_tolerance of whole numbers (the direct beam left out),
         repeated four times; these spots are the zero-layer (matrix) spots of the result.
    The calibration factor is scaled by the change of the vector lengths (expected / measured length).
    Returns (refined match, dict with the centre shift in px, Friedel pairs, the factor before / after, spots used).
    """
    from dataclasses import replace

    lattice = match.spot_lattice
    positions = spots[["row", "col"]].to_numpy(dtype=float)
    center, pairs = friedel_pair_center(positions, lattice.center_row_col)
    if pairs < 4:
        center = np.array(lattice.center_row_col, dtype=float)
    vector_a, vector_b = np.array(lattice.vector_a_px, dtype=float), np.array(lattice.vector_b_px, dtype=float)
    used = np.zeros(len(positions), dtype=bool)
    for _ in range(4):
        indices, fraction_off = _net_coordinates(positions, center, vector_a, vector_b)
        candidate = (fraction_off < fraction_tolerance) & np.any(indices != 0, axis=1)
        if candidate.sum() < 3:
            break
        used = candidate
        fitted = np.linalg.lstsq(indices[used], positions[used] - center, rcond=None)[0]   # rows: a, b (row, col)
        vector_a, vector_b = fitted[0], fitted[1]
    if used.sum() < 3:
        return match, dict(refined=False, reason="fewer than 3 spots close to the net")

    indices, fraction_off = _net_coordinates(positions, center, vector_a, vector_b)
    used = (fraction_off < fraction_tolerance) & np.any(indices != 0, axis=1)
    residual_px = np.linalg.norm(positions - center - indices @ np.column_stack([vector_a, vector_b]).T, axis=1)
    indexed = spots[used].copy()
    indexed["index_along_a"], indexed["index_along_b"] = indices[used, 0], indices[used, 1]
    hkl = np.outer(indexed.index_along_a, match.hkl_a) + np.outer(indexed.index_along_b, match.hkl_b)
    indexed["h"], indexed["k"], indexed["l"] = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    indexed["residual_px"] = residual_px[used]
    old_lengths = np.array([np.linalg.norm(lattice.vector_a_px), np.linalg.norm(lattice.vector_b_px)])
    new_lengths = np.array([np.linalg.norm(vector_a), np.linalg.norm(vector_b)])
    factor = match.calibration_factor * float(np.mean(old_lengths / new_lengths))
    new_lattice = replace(lattice, center_row_col=tuple(center), vector_a_px=vector_a, vector_b_px=vector_b,
                          indexed_spots=indexed.reset_index(drop=True),
                          rms_residual_px=float(np.sqrt(np.mean(residual_px[used] ** 2))))
    refined = replace(match, calibration_factor=factor, indexed_spots=indexed.reset_index(drop=True), spot_lattice=new_lattice)
    info = dict(refined=True, centre_shift_px=float(np.linalg.norm(center - np.asarray(lattice.center_row_col))),
                friedel_pairs=pairs, calibration_factor_before=float(match.calibration_factor),
                calibration_factor_after=factor, spots_used=int(used.sum()), rms_residual_px=new_lattice.rms_residual_px)
    return refined, info


def tolerance_per_nm(g, absolute=POSITION_TOLERANCE_PER_NM, relative=RELATIVE_TOLERANCE):
    """Position tolerance of each vector: max(absolute, relative * |g|)."""
    return np.maximum(absolute, relative * np.linalg.norm(np.atleast_2d(g), axis=1))


def zero_layer_nodes(g, a, b, absolute=POSITION_TOLERANCE_PER_NM, relative=RELATIVE_TOLERANCE):
    """For every vector g: (on_zero_layer, is_direct_beam, whole-number indices (i, j) of the nearest node i a + j b).

    on_zero_layer: within the tolerance of a node other than (0, 0); is_direct_beam: within it of (0, 0).
    """
    basis = np.column_stack([a, b])
    indices = np.round(np.linalg.solve(basis, np.atleast_2d(g).T).T)
    distance = np.linalg.norm(np.atleast_2d(g) - indices @ basis.T, axis=1)
    near = distance < tolerance_per_nm(g, absolute, relative)
    at_origin = np.all(indices == 0, axis=1)
    return near & ~at_origin, near & at_origin, indices.astype(int)


# ------------------------------------------------------------------------------
# crystal geometry in a Cartesian frame
# ------------------------------------------------------------------------------
def cartesian_direct_basis(crystal):
    """Rows a, b, c of the unit cell (nm) in a Cartesian frame: a along x, b in the x-y plane.

    The same construction as the paper's code (mstk.saed.crystal.lattice); any orthonormal
    frame would do, because every check only uses lengths and angles inside the crystal.
    """
    a, b, c = crystal.a_nm, crystal.b_nm, crystal.c_nm
    alpha, beta, gamma = np.radians([crystal.alpha_deg, crystal.beta_deg, crystal.gamma_deg])
    cell = np.array([[a, 0.0, 0.0],
                     [b * np.cos(gamma), b * np.sin(gamma), 0.0],
                     [c * np.cos(beta), c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma), 0.0]])
    cell[2, 2] = np.sqrt(c ** 2 - cell[2, 0] ** 2 - cell[2, 1] ** 2)
    return cell


def cartesian_reciprocal_basis(crystal):
    """Rows a*, b*, c* (1/nm): g(hkl) = (h, k, l) @ B and g . r[uvw] = h u + k v + l w (no 2 pi)."""
    return np.linalg.inv(cartesian_direct_basis(crystal)).T


def unit_direction(crystal, uvw):
    """Cartesian unit vector of the direct-lattice direction [uvw] (the zone axis)."""
    vector = np.asarray(uvw, dtype=float) @ cartesian_direct_basis(crystal)
    return vector / np.linalg.norm(vector)


def allowed_hkl_grid(crystal, max_index):
    """Every (h, k, l) (not 000) with |h|, |k|, |l| <= max_index that is not extinct, in itertools order.

    Extinction comes from the crystal's structure factor (tem_analyses.shared_physics_modules.crystal_lattice).
    """
    grid = np.array([hkl for hkl in product(range(-max_index, max_index + 1), repeat=3) if any(hkl)], dtype=int)
    longest = np.linalg.norm(grid @ cartesian_reciprocal_basis(crystal), axis=1).max()
    table = allowed_reflections(crystal, min_d_spacing_nm=0.999 / longest)
    allowed = {tuple(row) for row in table[["h", "k", "l"]].to_numpy()}
    return grid[[tuple(row) in allowed for row in grid]]


# ------------------------------------------------------------------------------
# the units of every chance test: Friedel groups at random azimuths
# ------------------------------------------------------------------------------
def friedel_groups(g, indices, absolute=0.3, relative=0.02):
    """Spots (by position in g) grouped into Friedel pairs [i, j] with g_j close to -g_i, and single spots [i].

    A pair counts as one unit in the chance tests: g and -g are excited together, so they
    are not independent evidence (ported from the paper, mstk.saed.detect.friedel_groups).
    """
    left = [int(i) for i in indices]
    remaining = set(left)
    groups = []
    for i in left:
        if i not in remaining:
            continue
        remaining.discard(i)
        limit = max(absolute, relative * np.linalg.norm(g[i]))
        partners = [j for j in remaining if np.linalg.norm(g[i] + g[j]) < limit]
        if partners:
            j = min(partners, key=lambda j: np.linalg.norm(g[i] + g[j]))
            remaining.discard(j)
            groups.append([i, j])
        else:
            groups.append([i])
    return groups


def rotate_groups_randomly(g, groups, rng):
    """Copy of g with each group turned rigidly about the centre by its own random angle (|g| and pairs kept)."""
    rotated = np.array(g, dtype=float, copy=True)
    for group, angle in zip(groups, rng.uniform(0.0, 2.0 * np.pi, len(groups))):
        cosine, sine = np.cos(angle), np.sin(angle)
        rotated[group] = rotated[group] @ np.array([[cosine, sine], [-sine, cosine]])
    return rotated


# ------------------------------------------------------------------------------
# settings read from the pattern
# ------------------------------------------------------------------------------
def voltage_kv_of(pattern, voltage_kv=None):
    """Accelerating voltage (kV): the argument if given, else pattern.metadata['voltage_kV']."""
    if voltage_kv is not None:
        return float(voltage_kv)
    value = (getattr(pattern, "metadata", None) or {}).get("voltage_kV")
    if value is None:
        raise ValueError("The pattern's metadata has no voltage_kV; give voltage_kv=... (e.g. 200).")
    return float(value)


def indices_label(indices, brackets="[]"):
    """(1, -4, -1) -> '[1 4 1]' with an overbar on each negative index (matplotlib mathtext), for figure titles."""
    text = "".join(rf"\bar{{{abs(int(i))}}}" if i < 0 else str(int(i)) for i in indices)
    return f"{brackets[:1]}${text}${brackets[1:]}"
