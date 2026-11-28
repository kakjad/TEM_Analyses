"""
Are the spots left over after indexing the matrix explained by a twin (or by the
matrix itself) that is slightly OFF the zone axis, so that a few of its reflections
touch the Ewald sphere outside the zero-layer net?

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.zone_axis import identify_zone_axis
    from tem_analyses.saed.twin_check import off_zone_twin_test

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    matrix = make_crystal("IN625 matrix", a_nm=0.3595, space_group=225, atoms=[("Ni", (0, 0, 0))])
    match = identify_zone_axis(pattern, matrix)
    twins = off_zone_twin_test(pattern, match, matrix)     # fcc: the four {111} (Sigma 3) twins by default
    print(twins.summary())                                 # best source, hits, random controls, accepted?
    print(twins.explained_spots)                           # the spots it explains, with their hkl

WHAT IT CALCULATES
  1. The matrix orientation follows from the indexed zero-layer net: the reflections h_a, h_b
     lie along the measured a, b, and the zone axis along the beam. A zero-layer net does not
     fix the orientation completely: turning the crystal 180 deg about the beam (indices
     (h_a, h_b) or (-h_a, -h_b)) gives the same zero-layer pattern, and so does a 180 deg turn
     about an in-plane mirror line of the net. All these orientations are tried
     (all_equivalent_orientations; the paper's code tried only the second kind).
  2. Sources: the matrix itself and its twins. A twin is the matrix turned 180 deg about the
     normal of the twin plane, which for a centrosymmetric crystal gives the same reflections as
     the mirror image in that plane (for fcc, Sigma 3 twins on {111}); the standard construction of
     twin reflections, e.g. Edington, Practical Electron Microscopy in Materials Science, Vol. 2,
     Electron Diffraction in the Electron Microscope, Macmillan 1975.
  3. Each source is tilted by small angles (+- maximum_tilt_deg about two axes in the pattern
     plane, steps tilt_step_deg). Every reflection whose excitation error |s| is below the
     tolerance is predicted, s = -(g_z + lambda |g|^2 / 2) with the beam along +z
     (Williams & Carter ch. 12 sign: s > 0 inside the Ewald sphere). Predictions on a node of
     the matrix zero-layer net are dropped (they cannot tell the sources apart).
  4. Score: the number of remaining spots within max(0.2 1/nm, 2 % of |g|) of a prediction.
     A candidate counts only if it explains at least as many spots as it predicts strong
     reflections (|g| < strong_g_per_nm) where no spot was detected.
  5. Control: the remaining spots, as Friedel pairs (g, -g) kept together, are turned to random
     azimuths (|g| kept) and the whole search is repeated number_of_random_trials times.
     Accepted when the best score >= the largest random score + margin.
  (Ported from the user's code, matsci-microscopy-toolkit mstk/saed/index.py offzone_test and
  the paper's analysis/saed_reindex/twin_excitation.py, with the crystal given as a Crystal.)

THE RESULT (OffZoneTwinTest)
  source ("matrix (tilted)" or "twin about (h k l)"), hits, unobserved_strong, tilt_deg (about x,
  about y), random_scores, random_max, random_mean, accepted, remaining_spots, explained_spots
  (table with hkl of the source), wavelength_nm; .summary() gives a text.

NOTES
  - remaining_spots: the spots no other explanation has taken (index labels of `spots`).
    Default: every spot that is neither on the zero-layer net nor the direct beam.
  - It is a slow test (a full orientation search for every random control): 10-60 s per
    pattern with the defaults.
  - An inclined twin a degree or two off a low-index zone excites only a handful of reflections
    (3-5 in synthetic tests), so the test needs few, clean remaining spots to have power.
  - Kinematic: dynamical effects (double diffraction) can light up reflections this test does
    not predict, and thick or bent crystals excite reflections with larger |s|.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from tem_analyses.saed._reciprocal_geometry import (allowed_hkl_grid, cartesian_reciprocal_basis, friedel_groups,
                                       lattice_vectors_per_nm, refine_zero_layer_net, rotate_groups_randomly,
                                       spot_vectors_per_nm, tolerance_per_nm, voltage_kv_of, zero_layer_nodes)
from tem_analyses.saed.diffraction_spots import find_diffraction_spots
from tem_analyses.shared_physics_modules.electron_wavelength import electron_wavelength_nm

FCC_TWIN_PLANES = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))


@dataclass
class OffZoneTwinTest:
    source: str                   # "matrix (tilted)", "twin about (h k l)" or "" (nothing explained)
    hits: int                     # remaining spots on the predicted reflections of the best candidate
    unobserved_strong: int        # its strong predicted reflections without a detected spot
    tilt_deg: tuple               # (about x, about y) of the best candidate
    random_scores: list           # best score of every random control
    random_max: int
    random_mean: float
    accepted: bool
    remaining_spots: int
    explained_spots: pd.DataFrame
    wavelength_nm: float

    def summary(self):
        """A few lines of text with the main numbers."""
        if not self.source:
            best = "no candidate explains a remaining spot (with at least as many spots as unobserved strong reflections)"
        else:
            best = (f"best: {self.source}, tilt ({self.tilt_deg[0]:+.2f}, {self.tilt_deg[1]:+.2f}) deg, {self.hits} spots "
                    f"explained, {self.unobserved_strong} strong predicted reflections not seen")
        return (f"Off-zone twin / tilted matrix test on {self.remaining_spots} remaining spots: {best}\n"
                f"Random controls: max {self.random_max}, mean {self.random_mean:.1f} ({len(self.random_scores)} trials)"
                f" -> {'ACCEPTED' if self.accepted else 'not accepted'}")


def off_zone_twin_test(pattern, match, crystal, spots=None, remaining_spots=None, twin_planes=FCC_TWIN_PLANES,
                       voltage_kv=None, maximum_tilt_deg=2.0, tilt_step_deg=0.25, excitation_tolerance_per_nm=0.06,
                       maximum_g_per_nm=20.0, strong_g_per_nm=12.0, number_of_random_trials=40, margin=2, seed=0,
                       all_equivalent_orientations=True, refine_zero_layer=True):
    """Test whether the remaining spots come from the tilted matrix or one of its twins; an OffZoneTwinTest.

    pattern, match, crystal:   the TEMData pattern, its ZoneAxisMatch and the matrix Crystal.
    spots:                     the spot table (default find_diffraction_spots(pattern)).
    remaining_spots:           index labels (or a True/False mask) of the spots to explain; default every spot
                               that is neither on the zero-layer net nor the direct beam.
    twin_planes:               the twin plane normals (hkl); default the four {111} of fcc.
    """
    spots = find_diffraction_spots(pattern) if spots is None else spots
    if refine_zero_layer:
        match, _ = refine_zero_layer_net(spots, match)
    wavelength = float(electron_wavelength_nm(voltage_kv_of(pattern, voltage_kv)))
    g = spot_vectors_per_nm(spots, match)
    a, b = lattice_vectors_per_nm(match)
    on_zero_layer, is_direct_beam, _ = zero_layer_nodes(g, a, b)
    remaining = _positions(spots, remaining_spots, ~(on_zero_layer | is_direct_beam))

    reciprocal = cartesian_reciprocal_basis(crystal)
    hkl = _reflections_within(crystal, reciprocal, maximum_g_per_nm + 2.0)
    g_crystal = hkl @ reciprocal
    orientations = _matrix_orientations(match, a, b, reciprocal, all_equivalent_orientations)
    variants = [("matrix (tilted)", np.eye(3))] + [
        (f"twin about ({' '.join(str(v) for v in plane)})", _turn_about_plane_normal(plane, reciprocal)) for plane in twin_planes]
    steps = np.arange(-maximum_tilt_deg, maximum_tilt_deg + 1e-9, tilt_step_deg)
    tilts = [((tx, ty), _rotation((1, 0, 0), np.radians(tx)) @ _rotation((0, 1, 0), np.radians(ty))) for tx in steps for ty in steps]
    zero_layer = np.array([i * a + j * b for i in range(-12, 13) for j in range(-12, 13)])
    search = dict(g_crystal=g_crystal, orientations=orientations, variants=variants, tilts=tilts,
                  zero_layer_tree=cKDTree(zero_layer), all_spots_tree=cKDTree(g), wavelength=wavelength,
                  s_tolerance=excitation_tolerance_per_nm, g_max=maximum_g_per_nm, strong_g=strong_g_per_nm)

    observed = _best_candidate(g[remaining], **search)
    rng = np.random.default_rng(seed)
    groups = friedel_groups(g, remaining)
    random_scores = []
    for _ in range(number_of_random_trials):
        control = _best_candidate(rotate_groups_randomly(g, groups, rng)[remaining], **search)
        random_scores.append(control["hits"] if control else 0)
    random_max = int(max(random_scores)) if random_scores else 0

    if observed is None:
        return OffZoneTwinTest("", 0, 0, (0.0, 0.0), random_scores, random_max,
                               float(np.mean(random_scores)) if random_scores else 0.0, False, len(remaining),
                               pd.DataFrame(columns=["spot", "row", "col", "h", "k", "l", "distance_per_nm"]), wavelength)
    explained = pd.DataFrame({"spot": spots.index[remaining[observed["spot_positions"]]],
                              "row": spots["row"].to_numpy()[remaining[observed["spot_positions"]]],
                              "col": spots["col"].to_numpy()[remaining[observed["spot_positions"]]],
                              "h": hkl[observed["reflections"], 0], "k": hkl[observed["reflections"], 1],
                              "l": hkl[observed["reflections"], 2], "distance_per_nm": observed["distances"]})
    accepted = bool(number_of_random_trials > 0 and observed["hits"] >= random_max + margin)
    return OffZoneTwinTest(observed["source"], observed["hits"], observed["unobserved_strong"], observed["tilt_deg"],
                           random_scores, random_max, float(np.mean(random_scores)) if random_scores else 0.0, accepted,
                           len(remaining), explained, wavelength)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _positions(spots, selection, default_mask):
    """Row positions (0 .. n-1) of the selected spots."""
    if selection is None:
        return np.flatnonzero(default_mask)
    selection = np.asarray(selection)
    if selection.dtype == bool:
        return np.flatnonzero(selection)
    positions = spots.index.get_indexer(selection)
    if (positions < 0).any():
        raise ValueError("Spots must be given as index labels of the spot table (e.g. spots.index[...]) or a True/False mask.")
    return positions


def _reflections_within(crystal, reciprocal, g_max):
    """Allowed (h, k, l) with |g| < g_max."""
    # |h| = |g . a| <= |g| |a|, so no index can exceed g_max times the longest cell edge
    hkl = allowed_hkl_grid(crystal, int(np.ceil(g_max * max(crystal.a_nm, crystal.b_nm, crystal.c_nm))))
    return hkl[np.linalg.norm(hkl @ reciprocal, axis=1) < g_max]


def _rotation(axis, angle_rad):
    """Rotation matrix about `axis` by angle_rad (Rodrigues' formula)."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(angle_rad) * cross + (1 - np.cos(angle_rad)) * cross @ cross


def _frame(x, y):
    """Orthonormal right-handed frame (columns): e1 along x, e3 along x cross y."""
    e1 = x / np.linalg.norm(x)
    e3 = np.cross(x, y)
    e3 /= np.linalg.norm(e3)
    return np.column_stack([e1, np.cross(e3, e1), e3])


def _turn_about_plane_normal(plane, reciprocal):
    """180 deg rotation about the normal of `plane` (in the crystal's Cartesian frame): 2 n n^T - 1."""
    normal = np.asarray(plane, dtype=float) @ reciprocal
    normal /= np.linalg.norm(normal)
    return 2 * np.outer(normal, normal) - np.eye(3)


def _matrix_orientations(match, a, b, reciprocal, all_equivalent):
    """Crystal-to-pattern rotations that give the observed zero-layer net (beam along +z)."""
    g_a = np.asarray(match.hkl_a, dtype=float) @ reciprocal
    g_b = np.asarray(match.hkl_b, dtype=float) @ reciprocal
    base = _frame(np.r_[a, 0.0], np.r_[b, 0.0]) @ _frame(g_a, g_b).T      # sends g_a along a and g_b towards b
    candidates = [base]
    net = np.array([i * a + j * b for i in range(-4, 5) for j in range(-4, 5)])
    for axis in (a, np.array([-a[1], a[0]]), b, np.array([-b[1], b[0]])):
        turn = _rotation(np.r_[axis, 0.0], np.pi)             # 180 deg about an in-plane line of the net
        turned = (np.c_[net, np.zeros(len(net))] @ turn.T)[:, :2]
        if cKDTree(net).query(turned)[0].max() < 0.05:         # the line is a mirror line of the net
            candidates.append(turn @ base)
    if all_equivalent:
        about_beam = _rotation((0, 0, 1), np.pi)               # same zero-layer net, every other reflection inverted
        candidates += [about_beam @ c for c in candidates]
    unique = []
    for c in candidates:
        if not any(np.allclose(c, u) for u in unique):
            unique.append(c)
    return unique


def _best_candidate(g_remaining, g_crystal, orientations, variants, tilts, zero_layer_tree, all_spots_tree, wavelength,
                    s_tolerance, g_max, strong_g):
    """The orientation x source x tilt whose excited reflections fall on most of the remaining spots, or None."""
    if len(g_remaining) == 0:
        return None
    remaining_tree = cKDTree(g_remaining)
    best = None
    for orientation in orientations:
        for source, turn in variants:
            rotated = g_crystal @ (orientation @ turn).T
            for tilt_deg, tilt in tilts:
                vectors = rotated @ tilt.T
                s = np.abs(vectors[:, 2] + wavelength * (vectors ** 2).sum(axis=1) / 2)
                index = np.flatnonzero(s < s_tolerance)
                predicted = vectors[index, :2]
                radius = np.linalg.norm(predicted, axis=1)
                keep = radius < g_max
                index, predicted, radius = index[keep], predicted[keep], radius[keep]
                if not len(predicted):
                    continue
                limit = tolerance_per_nm(predicted)
                off_zero_layer = zero_layer_tree.query(predicted)[0] >= limit     # not on a matrix zero-layer node
                index, predicted, radius, limit = index[off_zero_layer], predicted[off_zero_layer], radius[off_zero_layer], limit[off_zero_layer]
                if not len(predicted):
                    continue
                distance, nearest = remaining_tree.query(predicted)
                on_spot = distance < limit
                hits = np.unique(nearest[on_spot])
                unobserved = int(((all_spots_tree.query(predicted)[0] >= limit) & (radius < strong_g)).sum())
                if len(hits) and len(hits) >= unobserved and (best is None or len(hits) > best["hits"]):
                    # for each explained spot, the closest predicted reflection
                    reflection_of = {}
                    for d, spot, reflection in zip(distance[on_spot], nearest[on_spot], index[on_spot]):
                        if spot not in reflection_of or d < reflection_of[spot][0]:
                            reflection_of[spot] = (d, reflection)
                    order = sorted(reflection_of)
                    best = dict(hits=len(hits), unobserved_strong=unobserved, source=source, tilt_deg=tilt_deg,
                                spot_positions=np.array(order, int),
                                reflections=np.array([reflection_of[k][1] for k in order], int),
                                distances=np.array([reflection_of[k][0] for k in order]))
    return best
