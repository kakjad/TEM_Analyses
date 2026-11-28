"""
Fit a two-dimensional lattice to the spots of a single-crystal diffraction
pattern: the two shortest reciprocal-lattice vectors a and b, so that every
spot sits at  centre + h a + k b  (h, k whole numbers).

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.saed.diffraction_spots import find_diffraction_spots
    from tem_analyses.saed.pattern_center import find_pattern_center
    from tem_analyses.saed.spot_lattice import fit_spot_lattice

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    spots = find_diffraction_spots(pattern)
    lattice = fit_spot_lattice(spots, find_pattern_center(pattern))
    print(lattice.length_a_per_nm, lattice.length_b_per_nm, lattice.angle_deg)
    print(lattice.indexed_spots.head())       # every spot with its whole-number indices along a and b

WHAT IT CALCULATES
  1. Candidate pairs of vectors are taken from the brightest spots nearest the centre.
  2. Each pair is reduced to the two shortest vectors spanning the same lattice, with an
     acute angle between them (Gauss-Lagrange reduction; e.g. Nguyen & Stehle, ACM Trans.
     Algorithms 5 (2009) 46).
  3. Every spot gets the nearest whole-number (h, k); the centre, a and b are then refined
     by linear least squares on all diffracted spots, and the spots are re-indexed
     (repeated). The direct beam is not used in the fit: it is usually saturated, so its
     position is less certain. The fitted centre is then effectively the average midpoint
     of the +g / -g spot pairs.
     Spots further than tolerance x |a| (0.2) from a lattice point are left out (double
     diffraction, higher-order Laue zones, noise); the final fit uses only spots within
     final_tolerance x |a| (0.1), as the user's IN625 paper code did.
  4. The candidate kept is the one that best explains the pattern: the product of
     completeness (fraction of predicted lattice points that have a spot) and the
     brightness-weighted fraction of spots it indexes. A too-small lattice predicts spots
     that are missing; a too-large one leaves bright spots unexplained.
  (Ported from the user's brass SAED code, SRO/Brass/diffuse_scattering/lattice.py, fit_net.)

NOTES
  - Lengths are in 1/nm using the pattern's own calibration. If that calibration is off
    (it often is by a few %), all lengths are off by the same factor;
    diffraction_calibration corrects it with a known standard.
  - The fitted centre is an independent estimate of the pattern centre; it should agree
    with tem_analyses.saed.pattern_center.find_pattern_center to within a pixel or so.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SpotLattice:
    """A fitted 2-D reciprocal lattice. Vectors are (row, col) in pixels."""
    center_row_col: tuple
    vector_a_px: np.ndarray
    vector_b_px: np.ndarray
    pixel_size_per_nm: float
    indexed_spots: pd.DataFrame      # spots used, with index_along_a, index_along_b (whole numbers) and residual_px
    rms_residual_px: float
    completeness: float              # fraction of predicted lattice points that have a spot

    @property
    def length_a_per_nm(self):
        return float(np.linalg.norm(self.vector_a_px) * self.pixel_size_per_nm)

    @property
    def length_b_per_nm(self):
        return float(np.linalg.norm(self.vector_b_px) * self.pixel_size_per_nm)

    @property
    def angle_deg(self):
        a, b = self.vector_a_px, self.vector_b_px
        return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))

    def position_px(self, h, k):
        """(row, col) where spot (h, k) of this lattice lies."""
        return tuple(np.asarray(self.center_row_col) + h * self.vector_a_px + k * self.vector_b_px)


def fit_spot_lattice(spots, center, tolerance=0.2, number_of_strong_spots=12, refinement_rounds=6,
                     final_tolerance=0.1):
    """Fit centre + h a + k b to the spots (table from find_diffraction_spots); returns a SpotLattice.

    tolerance:        while searching, spots within this fraction of |a| from a lattice point count.
    final_tolerance:  the final fit uses only spots this close (fraction of |a|), as in the user's IN625
                      paper code, so higher-order Laue-zone spots do not pull the result.
    """
    positions = spots[["row", "col"]].to_numpy(dtype=float)
    heights = spots["intensity"].to_numpy(dtype=float)
    center = np.asarray(center, dtype=float)
    shape = spots.attrs.get("pattern_shape", (int(positions[:, 0].max()) + 9, int(positions[:, 1].max()) + 9))
    vectors = positions - center
    distance = np.linalg.norm(vectors, axis=1)
    candidates = np.where(distance > 4)[0]              # not the direct beam itself
    if len(candidates) < 3:
        raise ValueError("Too few spots to fit a lattice (need at least 3 besides the direct beam).")
    strong = candidates[heights[candidates] >= np.median(heights[candidates])]
    strong = strong[np.argsort(distance[strong])][:number_of_strong_spots]

    best_score, best = None, None
    tried = set()
    for i in range(len(strong)):
        for j in range(i + 1, len(strong)):
            a0, b0 = vectors[strong[i]], vectors[strong[j]]
            cross = abs(a0[0] * b0[1] - a0[1] * b0[0])
            if cross < 0.25 * np.linalg.norm(a0) * np.linalg.norm(b0):        # nearly parallel
                continue
            a0, b0 = reduce_basis(a0, b0)
            key = tuple(np.round(np.concatenate([a0, b0])))
            if key in tried:
                continue
            tried.add(key)
            fit = _refine(positions, a0, b0, center.copy(), refinement_rounds, tolerance)
            if fit is None:
                continue
            c, a, b, hk, used, residuals = fit
            reach = np.linalg.norm(positions[used] - c, axis=1).max()
            completeness = _completeness(positions, c, a, b, shape, tolerance * np.linalg.norm(a), reach)
            indexed_fraction = heights[used].sum() / heights.sum()
            score = (completeness * indexed_fraction, int(used.sum()))
            if best_score is None or score > best_score:
                best_score, best = score, (c, a, b, hk, used, residuals, completeness)
    if best is None:
        raise ValueError("No consistent lattice found; check the spots (find_diffraction_spots).")

    c, a, b, hk, used, residuals, completeness = best
    # final fit with a tighter tolerance: spots between final_tolerance and tolerance (e.g. HOLZ spots
    # or double diffraction close to a lattice point) would otherwise pull the centre and the lengths
    final = _refine(positions, a, b, c.copy(), refinement_rounds, final_tolerance)
    if final is not None:
        c, a, b, hk, used, residuals = final
    indexed = spots[used].copy()
    indexed["index_along_a"], indexed["index_along_b"] = hk[used, 0].astype(int), hk[used, 1].astype(int)
    indexed["residual_px"] = residuals[used]
    return SpotLattice(tuple(c), a, b, spots.attrs.get("pixel_size_per_nm", 1.0), indexed.reset_index(drop=True),
                       float(np.sqrt(np.mean(residuals[used] ** 2))), float(completeness))


def reduce_basis(a, b):
    """The two shortest vectors spanning the same 2-D lattice as a and b, with an acute angle between them."""
    a, b = np.asarray(a, float).copy(), np.asarray(b, float).copy()
    while True:
        if b @ b < a @ a:
            a, b = b, a
        multiple = np.round((a @ b) / (a @ a))
        if multiple == 0:
            break
        b = b - multiple * a
    if a @ b < 0:
        b = -b
    return a, b


def _refine(positions, a, b, c, rounds, tolerance):
    """Least-squares refinement of centre c and vectors a, b with repeated re-indexing."""
    hk = used = None
    for _ in range(rounds):
        basis = np.column_stack([a, b])
        hk = np.round(np.linalg.solve(basis, (positions - c).T).T)
        residuals = np.linalg.norm((positions - c) - hk @ basis.T, axis=1)
        used = residuals < tolerance * np.linalg.norm(a)
        # the direct beam (0, 0) is left out of the fit: it is usually saturated and blooms,
        # so its measured position is less reliable than the diffracted spots'
        fit_rows = used & np.any(hk != 0, axis=1)
        if fit_rows.sum() < 4:
            return None
        design = np.column_stack([np.ones(fit_rows.sum()), hk[fit_rows, 0], hk[fit_rows, 1]])
        rows, *_ = np.linalg.lstsq(design, positions[fit_rows, 0], rcond=None)
        cols, *_ = np.linalg.lstsq(design, positions[fit_rows, 1], rcond=None)
        c, a, b = np.array([rows[0], cols[0]]), np.array([rows[1], cols[1]]), np.array([rows[2], cols[2]])
    basis = np.column_stack([a, b])
    residuals = np.linalg.norm((positions - c) - hk @ basis.T, axis=1)
    used = residuals < tolerance * np.linalg.norm(a)
    return c, a, b, hk, used, residuals


def _completeness(positions, c, a, b, shape, tolerance_px, reach_px):
    """Fraction of lattice points inside the image (and within reach_px of the centre) that have a spot."""
    n = int(np.ceil(max(shape) / min(np.linalg.norm(a), np.linalg.norm(b)))) + 1
    h, k = np.mgrid[-n:n + 1, -n:n + 1]
    points = c + np.column_stack([h.ravel(), k.ravel()]) @ np.column_stack([a, b]).T
    inside = ((points[:, 0] > 8) & (points[:, 0] < shape[0] - 8) & (points[:, 1] > 8) & (points[:, 1] < shape[1] - 8)
              & ~((h.ravel() == 0) & (k.ravel() == 0)) & (np.linalg.norm(points - c, axis=1) <= reach_px))
    points = points[inside]
    if len(points) == 0:
        return 0.0
    nearest = np.linalg.norm(points[:, None, :] - positions[None, :, :], axis=2).min(axis=1)
    return float((nearest < tolerance_px).mean())
