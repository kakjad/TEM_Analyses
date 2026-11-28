"""
Search the spots that the matrix does not explain for a second phase (a carbide,
an oxide, a second grain): the best zone-axis net of each candidate crystal, its
fitted lattice parameter, and random-rotation controls that say whether the fit is
more than chance. Also a general "full-search" null test for any count a search returns.

HOW TO USE

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.diffraction_spots import find_diffraction_spots
    from tem_analyses.saed.zone_axis import identify_zone_axis
    from tem_analyses.saed.second_phase_search import second_phase_test, random_rotation_null_test

    pattern = read_emd(r"C:\\path\\to\\saed.emd", detector="Ceta")
    matrix = make_crystal("IN625 matrix", a_nm=0.3595, space_group=225, atoms=[("Ni", (0, 0, 0))])
    nbc = make_crystal("NbC", a_nm=0.447, space_group=225, atoms=[("Nb", (0, 0, 0)), ("C", (0.5, 0.5, 0.5))])
    m23c6 = make_crystal("M23C6", a_nm=1.065, space_group=225, atoms=[("Cr", (0, 0, 0))])   # F rule only;
    #                       read_crystal_cif(...) gives the full structure and its weaker extinctions
    spots = find_diffraction_spots(pattern)
    match = identify_zone_axis(pattern, matrix, spots=spots)
    phases = second_phase_test(spots, [nbc, m23c6, matrix], match=match)   # matrix too: a second grain
    print(phases.summary())
    print(phases.candidates)              # one row per crystal: zone, spots on its net, lattice parameter, P

    # is the number of spots on the best M23C6 net more than the whole search finds on random patterns?
    count = lambda moved: second_phase_test(moved, [m23c6], match=match, number_of_random_trials=0).candidates.spots_on_net[0]
    null = random_rotation_null_test(spots, count, match=match, number_of_null_patterns=99)
    print(null.summary())

WHAT IT CALCULATES
  second_phase_test
  1. The spots off the matrix zero-layer net (more than max(0.2 1/nm, 2 % of |g|) from every
     node; the direct beam left out) are searched, as reciprocal vectors from the pattern
     centre, calibrated on the matrix net (match.calibration_factor).
  2. Every pair of the strongest_spots brightest spots is a trial basis; it is reduced to the
     two shortest vectors (Gauss reduction), refined by least squares on the spots it indexes
     and kept when at least minimum_spots spots lie on its net (within max(0.2 1/nm, 2.5 % of
     |g|)) and they are not all on one row.
  3. The net (|a|, |b|, angle) is compared with the zero-layer nets of every zone [uvw] of each
     candidate crystal (allowed reflections from the crystal's structure factor), with the
     overall scale free within +- lattice_parameter_tolerance_percent: lengths after removing
     the scale within length_tolerance_percent, angle within angle_tolerance_deg. This is the
     ratio method of indexing (Williams & Carter, Transmission Electron Microscopy, 2nd ed.,
     Springer 2009, ch. 18). The scale gives the fitted lattice parameter (given cell / scale).
     Best net: most spots, then the lowest indices, then the smallest misfit.
  4. Control: the searched spots, with Friedel pairs (g, -g) kept together, are turned to
     random azimuths (|g| kept) and the whole search is repeated number_of_random_trials times.
     P = (1 + number of trials with at least as many spots) / (trials + 1); accepted when the
     spots on the net exceed the largest random count by at least margin.
  random_rotation_null_test
     The full-search null test of the paper: the matrix spots stay where they are; every other
     Friedel group is turned rigidly about the centre by its own random angle, redrawn until it
     lands where the detector could have found it (usable pixel, >= border_px from the edge,
     more than minimum_separation_px from every spot already placed). Your `search` (any
     function of a spot table that returns a number, or a dict of numbers) is rerun on every
     null pattern, so everything the search tries is inside the null distribution.
     P = (1 + #{null >= observed}) / (N + 1) (Davison & Hinkley, Bootstrap Methods and their
     Application, Cambridge University Press 1997, ch. 4). Null pattern r uses
     numpy SeedSequence([seed, r]) (child 0 draws the rotations), as in the paper's code.
  (Ported from the user's code, matsci-microscopy-toolkit mstk/saed/index.py best_net / net_test
  and mstk/saed/null.py, and the paper's analysis/saed_reindex/second_phase_4cd.py, with the
  phases given as Crystal objects.)

THE RESULTS
  SecondPhaseTest: candidates (table: crystal, zone_axis, spots_on_net, spots_searched,
  length_error_percent, angle_error_deg, lattice_scale, fitted_a_nm / b / c, random_max,
  random_mean, p_value, accepted), best_crystal (the accepted crystal whose count exceeds its own
  largest random count the most), spots_on_nets (dict: crystal -> table with hkl),
  .summary().  NullTestResult: observed, null_values, p_value (per quantity), null_mean,
  null_95th_percentile, null_max, number_of_null_patterns, failed_placements, .summary().

NOTES
  - The lattice parameter comes out only as well as the calibration: it is measured against
    the matrix (internal standard). Several crystals with the same net shape (all rock-salt
    carbides, say) fit equally; then the fitted lattice parameter tells them apart.
  - The smallest possible P is 1 / (trials + 1): 20 trials cannot give P below 0.048.
  - A large cell (M23C6, M6C) has nets for almost any set of spots; that is exactly why the
    random controls are needed, and why spots on the matrix net never count.
"""

from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np
import pandas as pd

from tem_analyses.saed._reciprocal_geometry import (cartesian_reciprocal_basis, friedel_groups, matrix_spot_mask,
                                       refine_zero_layer_net, rotate_groups_randomly, spot_vectors_per_nm,
                                       zero_layer_nodes, lattice_vectors_per_nm)
from tem_analyses.shared_physics_modules.crystal_lattice import allowed_reflections


@dataclass
class SecondPhaseTest:
    candidates: pd.DataFrame
    best_crystal: str                    # the accepted crystal with the largest excess over its random controls
    spots_on_nets: dict                  # crystal name -> table of its spots with hkl
    spots_searched: int

    def summary(self):
        """One line per candidate crystal."""
        lines = [f"Second-phase search on {self.spots_searched} spots:"]
        for _, row in self.candidates.iterrows():
            if not row.spots_on_net:
                lines.append(f"  {row.crystal}: no net with enough spots")
                continue
            zone = "[" + " ".join(str(v) for v in row.zone_axis) + "]"
            lines.append(f"  {row.crystal} {zone}: {row.spots_on_net} spots, length error {row.length_error_percent:.2f} %, "
                         f"angle error {row.angle_error_deg:.2f} deg, a = {row.fitted_a_nm:.4f} nm; random max "
                         f"{row.random_max}, P = {row.p_value:.3g} -> {'ACCEPTED' if row.accepted else 'not accepted'}")
        lines.append(f"Best accepted: {self.best_crystal or 'none'}")
        return "\n".join(lines)


@dataclass
class NullTestResult:
    observed: dict
    null_values: dict                    # quantity -> array of the null patterns' values
    p_value: dict
    null_mean: dict
    null_95th_percentile: dict
    null_max: dict
    number_of_null_patterns: int
    failed_placements: int               # groups that found no free place in max_tries (left where last drawn)
    redraws_mean: float = field(default=0.0)

    def summary(self):
        """One line per quantity."""
        lines = [f"Full-search null test, {self.number_of_null_patterns} random-rotation patterns "
                 f"({self.failed_placements} group placements failed):"]
        for key in self.observed:
            lines.append(f"  {key}: observed {self.observed[key]}, null mean {self.null_mean[key]:.2f}, 95 % "
                         f"{self.null_95th_percentile[key]:.1f}, max {self.null_max[key]} -> P = {self.p_value[key]:.4f}")
        return "\n".join(lines)


def second_phase_test(spots, candidate_crystals, match=None, center=None, lattice_parameter_tolerance_percent=6.0,
                      length_tolerance_percent=3.0, angle_tolerance_deg=2.5, minimum_spots=5, strongest_spots=36,
                      max_zone_index=6, max_hkl_index=10, number_of_random_trials=20, margin=2, seed=0,
                      exclude_matrix_spots=True, refine_zero_layer=True):
    """Best zone-axis net of each candidate crystal on the spots off the matrix net, with random controls.

    spots:               spot table (find_diffraction_spots, or a selection of it).
    candidate_crystals:  list of Crystal objects (your physical prior: which phases can be there).
    match:               the matrix ZoneAxisMatch: gives the centre, the calibration and the spots to leave out.
                         Without it give center=(row, col); the file calibration is then used.
    """
    g, keep = _searchable_vectors(spots, match, center, exclude_matrix_spots, refine_zero_layer)
    searched = np.flatnonzero(keep)
    weights = spots["intensity"].to_numpy(dtype=float)
    groups = friedel_groups(g, searched)
    rows, on_nets = [], {}
    for number, crystal in enumerate(candidate_crystals):
        nets = _net_arrays(zone_net_table(crystal, max_zone_index, max_hkl_index))
        settings = dict(nets=nets, scale_tolerance=lattice_parameter_tolerance_percent / 100,
                        length_tolerance=length_tolerance_percent / 100, angle_tolerance=angle_tolerance_deg,
                        minimum_spots=minimum_spots, strongest=strongest_spots)
        best = _best_net(g, searched, weights, **settings)
        rng = np.random.default_rng([seed, number])
        null = []
        for _ in range(number_of_random_trials):
            control = _best_net(rotate_groups_randomly(g, groups, rng), searched, weights, **settings)
            null.append(control["spots"] if control else 0)
        rows.append(_candidate_row(crystal, best, len(searched), null, margin))
        if best is not None:
            on_nets[crystal.name] = _spots_on_net_table(spots, searched, best)
    candidates = pd.DataFrame(rows)
    # best: the accepted crystal that beats its own random controls by the most spots (a large cell such as M23C6
    # also collects many spots on random patterns, so its raw count alone says less); ties: more spots
    accepted = candidates[candidates.accepted].assign(excess=lambda t: t.spots_on_net - t.random_max)
    best_crystal = (accepted.sort_values(["excess", "spots_on_net"], ascending=False).crystal.iloc[0]
                    if len(accepted) else "")
    return SecondPhaseTest(candidates, best_crystal, on_nets, len(searched))


def random_rotation_null_test(spots, search, match=None, center=None, fixed_spots=None, number_of_null_patterns=199,
                              seed=0, valid_mask=None, border_px=16, minimum_separation_px=4, max_tries=1000,
                              refine_zero_layer=True):
    """Rerun `search` (spot table -> number or dict of numbers) on random-rotation null patterns; a NullTestResult.

    match / center:   the centre of rotation (the match's Friedel-pair centre, or center=(row, col)).
    fixed_spots:      index labels (or a True/False mask) of spots that stay in place; default the matrix spots
                      (zero layer and direct beam) when a match is given, otherwise none.
    valid_mask:       True where the detector could record a spot (default: the whole pattern).
    """
    positions_xy = spots[["col", "row"]].to_numpy(dtype=float)        # (x, y) = (column, row) as the paper's code
    if match is not None:
        if refine_zero_layer:
            match, _ = refine_zero_layer_net(spots, match)
        g = spot_vectors_per_nm(spots, match)
        center_xy = np.array(match.spot_lattice.center_row_col[::-1], dtype=float)
        if fixed_spots is None:
            a, b = lattice_vectors_per_nm(match)
            on_zero_layer, is_direct_beam, _ = zero_layer_nodes(g, a, b)
            fixed_spots = on_zero_layer | is_direct_beam | matrix_spot_mask(spots, match)
    elif center is not None:
        center_xy = np.array([center[1], center[0]], dtype=float)
        pixel = spots.attrs.get("pixel_size_per_nm", 1.0)
        g = (positions_xy - center_xy) * pixel * np.array([1, -1])
    else:
        raise ValueError("Give match=... or center=(row, col).")
    fixed = _positions(spots, fixed_spots) if fixed_spots is not None else np.zeros(0, int)
    moving = np.setdiff1d(np.arange(len(spots)), fixed)
    groups = friedel_groups(g, moving)
    shape = valid_mask.shape if valid_mask is not None else spots.attrs.get("pattern_shape")

    observed = _as_dict(search(spots))
    values = {key: [] for key in observed}
    failed, redraws = 0, []
    for run in range(number_of_null_patterns):
        rotation_seed = np.random.SeedSequence([seed, run]).spawn(2)[0]
        moved_xy, info = _randomised_positions(positions_xy, center_xy, groups, fixed, np.random.default_rng(rotation_seed),
                                               valid_mask, shape, border_px, minimum_separation_px, max_tries)
        failed += info["failed_groups"]
        redraws.append(info["redraws"])
        result = _as_dict(search(_moved_spot_table(spots, moved_xy)))
        for key in observed:
            values[key].append(result.get(key, 0))
    values = {key: np.asarray(v, dtype=float) for key, v in values.items()}
    p_value = {key: (1 + int((values[key] >= observed[key]).sum())) / (number_of_null_patterns + 1) for key in observed}
    return NullTestResult(observed, values, p_value,
                          {k: float(v.mean()) if len(v) else float("nan") for k, v in values.items()},
                          {k: float(np.percentile(v, 95)) if len(v) else float("nan") for k, v in values.items()},
                          {k: float(v.max()) if len(v) else float("nan") for k, v in values.items()},
                          number_of_null_patterns, failed, float(np.mean(redraws)) if redraws else 0.0)


_NET_TABLES = {}          # zone_net_table results, kept so that repeated searches (null tests) do not redo them


def zone_net_table(crystal, max_zone_index=6, max_hkl_index=10):
    """Zero-layer net of every zone [uvw] (|u|, |v|, |w| <= max_zone_index): reduced basis lengths |a| <= |b| (1/nm),
    angle (deg) and the hkl of a and b. One row per zone with at least two independent allowed reflections.

    The reflections searched have |h|, |k|, |l| <= max_hkl_index; the basis is the shortest allowed reflection and
    the next shortest one not parallel to it, then Gauss-reduced (as in the paper's mstk.saed.crystal.zone_net).
    """
    key = (crystal.name, crystal.a_nm, crystal.b_nm, crystal.c_nm, crystal.alpha_deg, crystal.beta_deg, crystal.gamma_deg,
           crystal.space_group, tuple(crystal.atom_elements), np.asarray(crystal.atom_positions).tobytes(),
           max_zone_index, max_hkl_index)
    if key in _NET_TABLES:
        return _NET_TABLES[key].copy()
    reciprocal = cartesian_reciprocal_basis(crystal)
    span = np.arange(-max_hkl_index, max_hkl_index + 1)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[np.any(grid != 0, axis=1)]
    longest = np.linalg.norm(grid @ reciprocal, axis=1).max()
    table = allowed_reflections(crystal, min_d_spacing_nm=0.999 / longest)
    allowed_set = {tuple(row) for row in table[["h", "k", "l"]].to_numpy()}
    allowed_hkl = grid[np.array([tuple(row) in allowed_set for row in grid])]
    rows = []
    for zone in _zone_axes(max_zone_index):
        in_zone = allowed_hkl[allowed_hkl @ np.asarray(zone) == 0]
        net = _reduced_zone_net(in_zone, reciprocal)
        if net is not None:
            rows.append(dict(zone_axis=zone, **net))
    _NET_TABLES[key] = pd.DataFrame(rows)
    return _NET_TABLES[key].copy()


# ------------------------------------------------------------------------------
# internal helpers: the net search
# ------------------------------------------------------------------------------
def _zone_axes(max_index):
    """All [uvw] with |u|, |v|, |w| <= max_index, no common factor, first non-zero index positive (itertools order)."""
    axes = []
    for uvw in product(range(-max_index, max_index + 1), repeat=3):
        if not any(uvw) or np.gcd.reduce(np.abs([i for i in uvw if i])) != 1:
            continue
        if next(i for i in uvw if i) > 0:
            axes.append(uvw)
    return axes


def _reduced_zone_net(hkl, reciprocal):
    """Gauss-reduced basis of the 2-D lattice of these reflections: dict(length_a, length_b, angle_deg, hkl_a, hkl_b)."""
    if len(hkl) < 2:
        return None
    vectors = hkl.astype(float) @ reciprocal
    lengths = np.linalg.norm(vectors, axis=1)
    order = np.argsort(lengths)
    vectors, lengths, hkl = vectors[order], lengths[order], hkl[order]
    second = next((j for j in range(1, len(vectors))
                   if np.linalg.norm(np.cross(vectors[0], vectors[j])) > 1e-6 * lengths[j] * lengths[0]), None)
    if second is None:
        return None
    va, vb, ha, hb = vectors[0], vectors[second], hkl[0].copy(), hkl[second].copy()
    for _ in range(50):                                 # Gauss-Lagrange reduction, keeping track of the indices
        if np.linalg.norm(vb) < np.linalg.norm(va):
            va, vb, ha, hb = vb, va, hb, ha
        multiple = np.round(va @ vb / (va @ va))
        if multiple == 0:
            break
        vb, hb = vb - multiple * va, hb - int(multiple) * ha
    if va @ vb < 0:
        vb, hb = -vb, -hb
    angle = np.degrees(np.arccos(np.clip(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb), -1, 1)))
    return dict(length_a=float(np.linalg.norm(va)), length_b=float(np.linalg.norm(vb)), angle_deg=float(angle),
                hkl_a=tuple(int(v) for v in ha), hkl_b=tuple(int(v) for v in hb))


def _reduce(a, b):
    """Gauss-reduced 2-D basis: |a| <= |b|, a . b >= 0."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    for _ in range(50):
        if np.linalg.norm(b) < np.linalg.norm(a):
            a, b = b, a
        if a @ a == 0:
            break
        multiple = np.round(a @ b / (a @ a))
        if multiple == 0:
            break
        b = b - multiple * a
    if a @ b < 0:
        b = -b
    return a, b


def _on_net(g, a, b, absolute=0.2, relative=0.025):
    """Vectors within max(absolute, relative |g|) of a non-zero node of (a, b), and their whole-number indices."""
    indices = np.round(np.linalg.solve(np.column_stack([a, b]), g.T).T)
    distance = np.linalg.norm(indices @ np.array([a, b]) - g, axis=1)
    on = (distance < np.maximum(absolute, relative * np.linalg.norm(g, axis=1))) & (np.abs(indices).sum(axis=1) > 0)
    return on, indices


def _degenerate(a, b):
    return abs(a[0] * b[1] - a[1] * b[0]) < 1e-3 * max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)


def _refine(g, a, b, rounds=4):
    """Least-squares refinement of a, b on the vectors they index (stops before a degenerate basis)."""
    for _ in range(rounds):
        on, indices = _on_net(g, a, b)
        if on.sum() < 3:
            break
        fitted = np.linalg.lstsq(indices[on], g[on], rcond=None)[0]
        if _degenerate(fitted[0], fitted[1]):
            break
        a, b = fitted[0], fitted[1]
    return a, b


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _net_arrays(table):
    """The zone-net table as plain arrays (fast to compare against many trial bases)."""
    return dict(length_a=table.length_a.to_numpy() if len(table) else np.zeros(0),
                length_b=table.length_b.to_numpy() if len(table) else np.zeros(0),
                angle_deg=table.angle_deg.to_numpy() if len(table) else np.zeros(0),
                rows=table.to_dict("records"))


def _match_nets(length_a, length_b, angle, nets, scale_tolerance, top=2):
    """Up to `top` distinct net shapes of the table that fit (|a|, |b|, angle) with the scale free, best first."""
    if not len(nets["rows"]):
        return []
    scale = (length_a / nets["length_a"] + length_b / nets["length_b"]) / 2
    ok = np.flatnonzero(np.abs(scale - 1) <= scale_tolerance)
    length_error = np.maximum(np.abs(length_a / nets["length_a"][ok] / scale[ok] - 1),
                              np.abs(length_b / nets["length_b"][ok] / scale[ok] - 1))
    angle_error = np.abs(angle - nets["angle_deg"][ok])
    order = np.argsort(length_error + angle_error / 100, kind="stable")
    seen, out = set(), []
    for o in order:
        net = nets["rows"][ok[o]]
        key = (round(net["length_a"], 3), round(net["length_b"], 3), round(net["angle_deg"], 1))
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(net=net, length_error=float(length_error[o]), angle_error=float(angle_error[o]),
                        scale=float(scale[ok[o]])))
        if len(out) == top:
            break
    return out


def _best_net(g_all, searched, weights, nets, scale_tolerance, length_tolerance, angle_tolerance, minimum_spots, strongest):
    """Best zone-axis net of one crystal on the searched spots (ported from mstk.saed.index.best_net)."""
    if len(searched) < minimum_spots:
        return None
    g = g_all[searched]
    trial_spots = sorted(searched, key=lambda i: -weights[i])[:strongest]
    best = None
    for i, j in combinations(trial_spots, 2):
        a, b = _reduce(g_all[i], g_all[j])
        length_a, length_b = np.linalg.norm(a), np.linalg.norm(b)
        if min(length_a, length_b) < 1.0 or abs(a[0] * b[1] - a[1] * b[0]) < 0.15 * length_a * length_b:
            continue                                          # too short, or nearly parallel
        on, _ = _on_net(g, a, b)
        if on.sum() < minimum_spots:
            continue
        a, b = _reduce(*_refine(g, a, b))
        on, indices = _on_net(g, a, b)
        if on.sum() < minimum_spots:
            continue
        on_net = g[on]
        singular_values = np.linalg.svd(on_net - on_net.mean(axis=0), compute_uv=False)
        if (singular_values[1] < 0.2 * singular_values[0] or len(set(indices[on][:, 0])) < 2
                or len(set(indices[on][:, 1])) < 2):
            continue                                          # one row of spots is not a net
        angle = _angle_deg(a, b)
        for fit in _match_nets(np.linalg.norm(a), np.linalg.norm(b), angle, nets, scale_tolerance):
            if fit["length_error"] > length_tolerance or fit["angle_error"] > angle_tolerance:
                continue
            complexity = sum(v * v for v in fit["net"]["hkl_a"]) + sum(v * v for v in fit["net"]["hkl_b"])
            key = (int(on.sum()), -complexity, -(fit["length_error"] + fit["angle_error"] / 100))
            if best is None or key > best["key"]:
                best = dict(key=key, spots=int(on.sum()), fit=fit, a=a, b=b, on=on, indices=indices)
    return best


def _candidate_row(crystal, best, searched, null_counts, margin):
    """One row of the candidates table (null_counts: spots on the best net of each random control)."""
    trials = len(null_counts)
    null = np.asarray(null_counts if trials else [0])
    if best is None:
        return dict(crystal=crystal.name, zone_axis=None, spots_on_net=0, spots_searched=searched,
                    length_error_percent=np.nan, angle_error_deg=np.nan, lattice_scale=np.nan, fitted_a_nm=np.nan,
                    fitted_b_nm=np.nan, fitted_c_nm=np.nan, basis_lengths_per_nm=None,
                    random_max=int(null.max()), random_mean=float(null.mean()), p_value=np.nan, accepted=False)
    fit, spots_on_net = best["fit"], best["spots"]
    p_value = (1 + int((null >= spots_on_net).sum())) / (len(null) + 1) if trials else np.nan
    return dict(crystal=crystal.name, zone_axis=tuple(int(v) for v in fit["net"]["zone_axis"]), spots_on_net=spots_on_net,
                spots_searched=searched, length_error_percent=100 * fit["length_error"], angle_error_deg=fit["angle_error"],
                lattice_scale=fit["scale"], fitted_a_nm=crystal.a_nm / fit["scale"], fitted_b_nm=crystal.b_nm / fit["scale"],
                fitted_c_nm=crystal.c_nm / fit["scale"],
                basis_lengths_per_nm=(float(np.linalg.norm(best["a"])), float(np.linalg.norm(best["b"]))),
                random_max=int(null.max()), random_mean=float(null.mean()), p_value=p_value,
                accepted=bool(trials and spots_on_net >= null.max() + margin))


def _spots_on_net_table(spots, searched, best):
    """The spots on the best net with their (i, j) along a, b and hkl."""
    on = best["on"]
    net = best["fit"]["net"]
    indices = best["indices"][on].astype(int)
    hkl = np.outer(indices[:, 0], net["hkl_a"]) + np.outer(indices[:, 1], net["hkl_b"])
    positions = searched[on]
    return pd.DataFrame({"spot": spots.index[positions], "row": spots["row"].to_numpy()[positions],
                         "col": spots["col"].to_numpy()[positions], "index_along_a": indices[:, 0],
                         "index_along_b": indices[:, 1], "h": hkl[:, 0], "k": hkl[:, 1], "l": hkl[:, 2]})


def _searchable_vectors(spots, match, center, exclude_matrix_spots, refine_zero_layer):
    """Reciprocal vectors of all spots and the mask of those to search."""
    if match is not None:
        if refine_zero_layer:
            match, _ = refine_zero_layer_net(spots, match)
        g = spot_vectors_per_nm(spots, match)
        a, b = lattice_vectors_per_nm(match)
        on_zero_layer, is_direct_beam, _ = zero_layer_nodes(g, a, b)
        keep = ~is_direct_beam
        if exclude_matrix_spots:
            keep &= ~on_zero_layer & ~matrix_spot_mask(spots, match)
        return g, keep
    if center is None:
        raise ValueError("Give match=... (recommended) or center=(row, col).")
    pixel = spots.attrs.get("pixel_size_per_nm", 1.0)
    g = np.column_stack([(spots["col"].to_numpy() - center[1]) * pixel, -(spots["row"].to_numpy() - center[0]) * pixel])
    return g, np.linalg.norm(g, axis=1) > 1.0                       # leave out the direct beam


# ------------------------------------------------------------------------------
# internal helpers: the null test
# ------------------------------------------------------------------------------
def _positions(spots, selection):
    selection = np.asarray(selection)
    if selection.dtype == bool:
        return np.flatnonzero(selection)
    positions = spots.index.get_indexer(selection)
    if (positions < 0).any():
        raise ValueError("Spots must be given as index labels of the spot table (e.g. spots.index[...]) or a True/False mask.")
    return positions


def _as_dict(value):
    """A search result as {quantity: number}."""
    return {str(k): float(v) for k, v in value.items()} if isinstance(value, dict) else {"value": float(value)}


def _randomised_positions(positions_xy, center_xy, groups, fixed, rng, valid_mask, shape, border, minimum_separation,
                          max_tries):
    """Copy of the (x, y) positions with each group turned about the centre by its own random angle (ported from
    mstk.saed.null.randomise, same random-number sequence)."""
    moved = positions_xy.copy()
    placed = [positions_xy[i] for i in fixed]
    redraws = failed = 0

    def free(xy):
        x, y = int(round(xy[0])), int(round(xy[1]))
        if shape is not None and not (border <= x < shape[1] - border and border <= y < shape[0] - border):
            return False
        if valid_mask is not None and not valid_mask[y, x]:
            return False
        return not placed or (np.abs(np.asarray(placed) - xy).max(axis=1) > minimum_separation).all()

    for group_number in rng.permutation(len(groups)):
        group = list(groups[group_number])
        for _ in range(max_tries):
            angle = rng.uniform(0, 2 * np.pi)
            cosine, sine = np.cos(angle), np.sin(angle)
            new = (positions_xy[group] - center_xy) @ np.array([[cosine, sine], [-sine, cosine]]) + center_xy
            if all(free(q) for q in new) and (len(group) == 1 or np.abs(new[0] - new[1]).max() > minimum_separation):
                break
            redraws += 1
        else:
            failed += 1
        moved[group] = new
        placed.extend(list(new))
    return moved, dict(redraws=redraws, failed_groups=failed)


def _moved_spot_table(spots, moved_xy):
    """Copy of the spot table with new positions (row, col and, if present, ky_per_nm, kx_per_nm)."""
    moved = spots.copy()
    shift_rows, shift_cols = moved_xy[:, 1] - spots["row"].to_numpy(), moved_xy[:, 0] - spots["col"].to_numpy()
    moved["row"], moved["col"] = moved_xy[:, 1], moved_xy[:, 0]
    pixel = spots.attrs.get("pixel_size_per_nm")
    if pixel is not None and "ky_per_nm" in moved and "kx_per_nm" in moved:
        moved["ky_per_nm"] = spots["ky_per_nm"].to_numpy() + shift_rows * pixel
        moved["kx_per_nm"] = spots["kx_per_nm"].to_numpy() + shift_cols * pixel
    moved.attrs = dict(spots.attrs)
    return moved
