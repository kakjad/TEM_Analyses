"""
Correct the pixel size of diffraction patterns (1/nm per pixel) using a
pattern of a known standard, taken with the same camera length and settings.

HOW TO USE

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
    from tem_analyses.diffraction_calibration.calibrate_from_standard import (calibration_factor_from_rings,
                                                                 apply_calibration_factor)

    gold = make_crystal("Au", a_nm=0.40782, space_group=225, atoms=[("Au", (0, 0, 0))])
    standard = read_dm(r"C:\\path\\to\\gold_rings_same_camera_length.dm4")
    result = calibration_factor_from_rings(standard, gold)
    print(result.factor, "+/-", result.uncertainty)        # e.g. 1.032 +/- 0.002
    print(result.details)                                  # every ring used

    my_pattern = read_dm(r"C:\\path\\to\\my_sample_pattern.dm4")
    corrected = apply_calibration_factor(my_pattern, result.factor)   # use `corrected` from now on

WHAT IT CALCULATES
  The camera constant relation  R d = lambda L  means that, at a fixed camera length, a
  pixel corresponds to a fixed step in k = 1/d (Williams & Carter, Transmission Electron
  Microscopy, 2nd ed. 2009, ch. 9 and 18). A standard with accurately known lattice
  parameters fixes that step:
    factor = k_expected / k_measured   (the same for every ring or spot of one pattern),
  found by a least-squares line through the origin over all matched rings (or, for a
  spot pattern, the median over all indexed spots). The uncertainty is the standard
  error of that fit (or of the median).
  - calibration_factor_from_rings: a polycrystalline standard (e.g. evaporated Au, Al, or
    a TlCl / Au cross-grating). The factor is searched between 0.85 and 1.15 so that the
    rings line up with the standard's reflection families, then refined.
  - calibration_factor_from_spots: a single-crystal standard at a zone axis (e.g. Si [110]),
    indexed with tem_analyses.saed.zone_axis.identify_zone_axis.
  - apply_calibration_factor: multiplies the pattern's axis calibration by the factor.

NOTES
  - The factor is only valid for the same camera length, voltage, camera, binning and
    lens settings (projector excitation). Elliptical distortion is not corrected.
  - Using your sample's own pattern with its nominal lattice parameter just CHECKS the
    calibration; it cannot then be used to measure that lattice parameter (circular).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tem_analyses.file_readers.tem_data import Axis
from tem_analyses.saed.ring_d_spacings import reflection_families, ring_d_spacings
from tem_analyses.saed.zone_axis import identify_zone_axis


@dataclass
class CalibrationResult:
    factor: float          # multiply the file's 1/nm-per-pixel by this
    uncertainty: float     # one standard error
    method: str            # "rings" or "spots"
    details: pd.DataFrame  # the rings or spots used


def calibration_factor_from_rings(pattern, crystal, search_range=(0.85, 1.15), match_tolerance_percent=1.0):
    """Calibration factor from a ring pattern of a known polycrystalline standard."""
    rings = ring_d_spacings(pattern, crystal=None)
    if len(rings) < 2:
        raise ValueError("Fewer than two rings found; check the pattern and the standard.")
    families = reflection_families(crystal, min_d_spacing_nm=0.5 * rings.d_nm.min() * search_range[0])
    expected_k = 1.0 / families.d_nm.to_numpy()
    measured_k = rings.k_per_nm.to_numpy()

    # coarse search: the factor that lines up the most rings (ties: smallest mismatch)
    best = None
    for factor in np.arange(search_range[0], search_range[1], 0.0005):
        mismatch = np.abs(expected_k[None, :] - factor * measured_k[:, None]).min(axis=1) / (factor * measured_k)
        matched = mismatch < match_tolerance_percent / 100
        score = (matched.sum(), -mismatch[matched].sum())
        if best is None or score > best[0]:
            best = (score, factor)
    factor = best[1]
    nearest = np.abs(expected_k[None, :] - factor * measured_k[:, None]).argmin(axis=1)
    mismatch = np.abs(expected_k[nearest] - factor * measured_k) / (factor * measured_k)
    use = mismatch < match_tolerance_percent / 100
    if use.sum() < 2:
        raise ValueError("Could not match two or more rings to the standard's reflections.")

    # least-squares line through the origin: expected_k = factor x measured_k
    x, y = measured_k[use], expected_k[nearest[use]]
    factor = float((x @ y) / (x @ x))
    residuals = y - factor * x
    uncertainty = float(np.sqrt((residuals @ residuals) / max(len(x) - 1, 1) / (x @ x)))
    details = rings[use].copy()
    details["hkl_family"] = families.hkl_family.to_numpy()[nearest[use]]
    details["expected_d_nm"] = families.d_nm.to_numpy()[nearest[use]]
    details["corrected_d_nm"] = details.d_nm / factor
    details["difference_after_correction_percent"] = 100 * (details.corrected_d_nm - details.expected_d_nm) / details.expected_d_nm
    return CalibrationResult(factor, uncertainty, "rings", details.reset_index(drop=True))


def calibration_factor_from_spots(pattern, crystal, **zone_axis_options):
    """Calibration factor from a single-crystal spot pattern of a known standard at a zone axis."""
    match = identify_zone_axis(pattern, crystal, **zone_axis_options)
    spots = match.indexed_spots
    ratios = (spots.d_measured_nm / spots.d_expected_nm).to_numpy()      # = k_expected / k_measured
    factor = float(np.median(ratios))
    uncertainty = float(1.2533 * np.std(ratios, ddof=1) / np.sqrt(len(ratios)))   # standard error of a median
    details = spots[["h", "k", "l", "d_measured_nm", "d_expected_nm"]].copy()
    details["zone_axis"] = [match.zone_axis] * len(details)
    return CalibrationResult(factor, uncertainty, "spots", details)


def apply_calibration_factor(pattern, factor):
    """A copy of the pattern (or 4D-STEM scan) with its 1/nm axes multiplied by `factor`."""
    axes = [Axis(axis.name, axis.size, axis.scale * factor, axis.offset * factor, axis.units)
            if axis.units == "1/nm" else axis for axis in pattern.axes]
    corrected = pattern.copy_with_new_data(pattern.data, axes=axes)
    corrected.metadata["calibration_factor_applied"] = factor
    return corrected
