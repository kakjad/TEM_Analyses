"""
Measure the rings of a ring (polycrystalline / nanocrystalline) diffraction
pattern: ring positions, d-spacings and, if you give the crystal, which
reflection family each ring belongs to.

HOW TO USE

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.saed.ring_d_spacings import ring_d_spacings
    from tem_analyses.saed.radial_profile import radial_profile, save_radial_profile_figure

    pattern = read_dm(r"C:\\path\\to\\ring_pattern.dm4")
    nickel = make_crystal("Ni", a_nm=0.3524, space_group=225, atoms=[("Ni", (0, 0, 0))])
    rings = ring_d_spacings(pattern, nickel)
    print(rings)               # ring, k_per_nm, d_nm, hkl_family, expected_d_nm, difference_percent
    profile = radial_profile(pattern, center=rings.attrs["center_row_col"])
    save_radial_profile_figure(profile, "results/rings", expected_rings=rings)

WHAT IT CALCULATES
  1. The centre is found (tem_analyses.saed.pattern_center) and refined so that the rings are as
     sharp as possible: the radial profile is recomputed for centres on a fine grid around
     the first guess, and the centre giving the highest ring peaks above the smooth
     background is kept (rings blur when the centre is wrong).
  2. Radial profile (tem_analyses.saed.radial_profile). A smooth background (a running minimum,
     smoothed) is subtracted, and peaks clearly above the noise are the rings.
  3. Each ring position is refined to a fraction of a bin (intensity-weighted centre of
     the peak top); d = 1/k.
  4. With a crystal: the expected reflection families are the allowed reflections
     (tem_analyses.shared_physics_modules.crystal_lattice) grouped by d-spacing; each ring is matched to
     the nearest family within match_tolerance_percent.
  Method as in standard ring-pattern analysis (Williams & Carter, Transmission Electron
  Microscopy, 2nd ed. 2009, ch. 18; Lábár, Ultramicroscopy 103 (2005) 237).

NOTES
  - The measured d-spacings use the file's calibration. If rings do not match, the
    calibration may be off: diffraction_calibration.calibration_factor_from_rings finds the
    factor from a known standard.
  - Textured or coarse-grained samples give spotty, incomplete rings; the radial average
    still finds them, but intensities are then not meaningful.
"""

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import find_peaks

from tem_analyses.saed.pattern_center import find_pattern_center
from tem_analyses.saed.radial_profile import radial_profile
from tem_analyses.shared_physics_modules.crystal_lattice import allowed_reflections


def ring_d_spacings(pattern, crystal=None, center=None, refine_center=True, min_k_per_nm=None, max_k_per_nm=None,
                    match_tolerance_percent=3.0, noise_threshold=5.0):
    """Table of rings: ring, k_per_nm, d_nm, peak_height, and with a crystal: hkl_family,
    expected_d_nm, difference_percent. The refined centre is in .attrs["center_row_col"].

    min_k_per_nm / max_k_per_nm: range searched for rings. Defaults: from 20 pixels out to the
    largest full circle inside the image (partial circles in the corners are noisy).
    Rings with no hkl_family near the centre are usually the edge of the direct-beam glow or
    of the beam stop, not real reflections.
    """
    center = find_pattern_center(pattern) if center is None else tuple(center)
    pixel_size = pattern.axes[-1].scale
    min_k_per_nm = 20 * pixel_size if min_k_per_nm is None else min_k_per_nm
    if refine_center:
        center = _sharpest_center(pattern, center, min_k_per_nm)

    profile = radial_profile(pattern, center)
    if max_k_per_nm is None:      # the largest full circle that fits inside the image
        rows, cols = np.asarray(pattern.data).shape[-2:]
        max_k_per_nm = min(center[0], center[1], rows - 1 - center[0], cols - 1 - center[1]) * pixel_size
    profile = profile[(profile.k_per_nm >= min_k_per_nm) & (profile.k_per_nm <= max_k_per_nm)].reset_index(drop=True)
    signal = _above_background(profile.mean_intensity.to_numpy())
    noise = 1.4826 * np.median(np.abs(np.diff(signal))) / np.sqrt(2) + 1e-12
    peaks, _ = find_peaks(signal, prominence=noise_threshold * noise)

    k = profile.k_per_nm.to_numpy()
    rings = []
    for p in peaks:
        window = slice(max(p - 2, 0), p + 3)
        weights = np.clip(signal[window], 0, None)
        k_ring = (k[window] * weights).sum() / weights.sum() if weights.sum() > 0 else k[p]
        rings.append({"k_per_nm": k_ring, "d_nm": 1.0 / k_ring, "peak_height": signal[p]})
    table = pd.DataFrame(rings, columns=["k_per_nm", "d_nm", "peak_height"])
    table.insert(0, "ring", np.arange(1, len(table) + 1))
    if crystal is not None and len(table):
        families = reflection_families(crystal, min_d_spacing_nm=0.8 * table.d_nm.min())
        matched = [_nearest_family(d, families, match_tolerance_percent) for d in table.d_nm]
        table["hkl_family"] = [m[0] for m in matched]
        table["expected_d_nm"] = [m[1] for m in matched]
        table["difference_percent"] = 100 * (table.d_nm - table.expected_d_nm) / table.expected_d_nm
    table.attrs = {"center_row_col": tuple(center)}
    return table


def reflection_families(crystal, min_d_spacing_nm):
    """Allowed reflections grouped by d-spacing: one row per family, with a label like {111}
    and how many reflections (multiplicity) share that d."""
    reflections = allowed_reflections(crystal, min_d_spacing_nm)
    reflections = reflections.assign(d_rounded=reflections.d_nm.round(6))
    rows = []
    for d, group in reflections.groupby("d_rounded", sort=False):
        hkl = group[["h", "k", "l"]].to_numpy()
        label = max(map(tuple, hkl), key=lambda x: (min(x) >= 0, x))          # prefer all-positive indices
        rows.append({"hkl_family": "{" + "".join(str(i) for i in label) + "}", "d_nm": group.d_nm.iloc[0],
                     "multiplicity": len(group), "relative_strength": group.relative_strength.max()})
    return pd.DataFrame(rows).sort_values("d_nm", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _above_background(intensity):
    """Intensity minus a smooth background. The background is a running minimum over 21 bins,
    smoothed, taken on a logarithmic scale: the glow around the direct beam falls off roughly
    exponentially, which is close to a straight line on a log scale, so the minimum follows it
    without leaving false bumps where it bends."""
    log_intensity = np.log(np.clip(intensity, 1e-9, None))
    log_background = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(log_intensity, size=21), 5)
    return intensity - np.minimum(np.exp(log_background), intensity)


def _ring_sharpness(pattern, center, min_k_per_nm):
    profile = radial_profile(pattern, center)
    signal = _above_background(profile.mean_intensity.to_numpy()[profile.k_per_nm.to_numpy() >= min_k_per_nm])
    return float(np.sum(np.clip(signal, 0, None) ** 2))


def _sharpest_center(pattern, center, min_k_per_nm):
    """Search around `center` (+-3 px in 1 px steps, then +-1 px in 0.25 px steps) for the sharpest rings."""
    best = tuple(center)
    for half_range, step in ((3.0, 1.0), (1.0, 0.25)):
        offsets = np.arange(-half_range, half_range + step / 2, step)
        trials = [(best[0] + dr, best[1] + dc) for dr in offsets for dc in offsets]
        best = max(trials, key=lambda c: _ring_sharpness(pattern, c, min_k_per_nm))
    return best


def _nearest_family(d, families, tolerance_percent):
    differences = 100 * np.abs(families.d_nm - d) / families.d_nm
    i = int(np.argmin(differences))
    if differences.iloc[i] > tolerance_percent:
        return None, np.nan
    return families.hkl_family.iloc[i], families.d_nm.iloc[i]
