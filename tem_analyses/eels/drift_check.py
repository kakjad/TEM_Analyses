"""
Energy drift during a spectrum-image scan, measured from the zero-loss peak (ZLP)
of every pixel: a smooth drift model along the slow scan direction and how far the
pixels scatter around it.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\STEM SI- raw.dm4"                          # a DualEELS spectrum image
    low_loss = read_dm(path, dataset="EELS LL SI")
    drift = zero_loss_drift(low_loss)
    print(drift["slow_scan_axis"])                  # 'y': the scan went row by row, so the drift is along y
    print(drift["drift_range_eV"])                  # 1.00 eV: how far the ZLP moved during the scan
    print(drift["spread_95_percent_eV"])            # 0.98 eV: 95 % of the pixels lie in a range this wide
    print(drift["residual_robust_sd_eV"])           # 0.05 eV: scatter of single pixels around the drift model

    # correct the core-loss half with the smooth drift model (instead of the noisier single-pixel values)
    core_loss = read_dm(path, dataset="EELS HL SI")
    core_loss_aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=drift["drift_model_eV"])

WHAT IT CALCULATES
  1. The ZLP energy of every pixel (tem_analyses.eels.zero_loss_peak.find_zero_loss_peak: three-point parabola
     through the top of the peak).
  2. The spectrometer drifts with TIME, and time runs along the slow scan direction, so the drift
     is a function of the row number (scan row by row) or of the column number (scan column by
     column). The median ZLP energy of every row and of every column is taken; the slow scan axis
     is the one whose medians change more. Medians ignore the few pixels whose ZLP was not found
     or was found at a wrong energy.
  3. That profile is smoothed with a running median over smoothing_lines rows (or columns), which
     keeps a ramp or a sudden jump but removes single odd lines, and spread over the map: the
     drift model.
  4. The scatter of single pixels around the model is given robustly as 1.4826 x the median
     absolute deviation (MAD; for normally distributed values this equals the standard deviation,
     but a handful of failed pixels cannot inflate it) and, for comparison, as the plain standard
     deviation. This is the procedure of the IN625 paper (zlp_align.drift_model and
     drift_residuals.py, which used a +-40-channel ZLP centroid instead of the parabola).
  The idea of measuring the drift from the simultaneously recorded ZLP and moving each core-loss
  spectrum by it is that of DualEELS (Scott et al., Ultramicroscopy 108 (2008) 1567).

NOTES
  - The robust scatter is the precision with which a single pixel's energy zero is known; it is a
    lower limit for how precisely a chemical shift can be measured from one pixel.
  - On the IN625 DualEELS files the drift model ranged from 0.20 to 1.0 eV, except SP 350 C, where
    the energy zero moved by 24 eV during the scan: without correction its white lines are smeared
    into a plateau. Always look at drift["zero_loss_peak_energies_eV"] as a map.
  - The model assumes the drift depends only on the scan line. If the map shows changes ALONG
    the lines (e.g. a jump in the middle of a row), use the single-pixel ZLP energies instead
    (align_zero_loss_peaks without zero_loss_peak_energies_eV).
  - Pixels without a ZLP (NaN) are left out of the medians and the scatter; the model still has a
    value there, so align_zero_loss_peaks with the model shifts them too.
  - Which ZLP position? This module uses the peak top (parabola). The IN625 paper used the
    centroid of +-40 channels (+-10 eV) around the maximum, which also weighs the 0-10 eV losses
    beside the ZLP; these differ between oxide and metal. Fed with that centroid
    (zero_loss_peak_energies_eV=...), this function gives the paper's numbers exactly (robust
    scatter 0.064-0.106 eV); with the peak top the scatter is 0.051-0.075 eV, and on the two
    room-temperature IN625 scans the centroid model differs between oxide and metal rows by 0.16
    and 0.26 eV (peak top: 0.02 and 0.05 eV), which moves oxide-minus-metal Cr-L3 shifts by
    0.1-0.2 eV. Prefer the peak top for chemical shifts.
  - Energies are in the low-loss file's own channel width (0.25 eV in the IN625 files; the white
    lines of the core-loss half say the true width is 1.0-1.5 % larger). The drift correction
    itself is unaffected: it works in channels, and both halves share the stored width.
"""

import warnings

import numpy as np

from tem_analyses.eels.zero_loss_peak import find_zero_loss_peak

_ROBUST_SD_PER_MAD = 1.4826          # standard deviation = 1.4826 x median absolute deviation (normal values)


def zero_loss_drift(spectrum_image, smoothing_lines=9, search_range_eV=None, zero_loss_peak_energies_eV=None):
    """Drift of the zero-loss peak over a low-loss spectrum image, as a dict:

      zero_loss_peak_energies_eV   (y, x) map of the ZLP energy of every pixel (NaN = not found)
      drift_model_eV               (y, x) map of the smooth drift model (same along each scan line)
      slow_scan_axis               "y" (drift changes from row to row) or "x" (from column to column)
      drift_range_eV               highest minus lowest value of the model
      spread_95_percent_eV         range holding the middle 95 % of the pixel ZLP energies
      residual_robust_sd_eV        1.4826 x median absolute deviation of (pixel ZLP - model)
      residual_sd_eV               plain standard deviation of (pixel ZLP - model)
      number_of_pixels             pixels with a ZLP

    smoothing_lines:  width of the running median along the slow axis (lines); 1 = no smoothing.
    search_range_eV:  passed to find_zero_loss_peak (where to look for the ZLP).
    zero_loss_peak_energies_eV:  a (y, x) map of ZLP energies found another way; None = find them here.
    """
    if spectrum_image.kind != "spectrum_image":
        raise ValueError(f"'{spectrum_image.title}' is a '{spectrum_image.kind}'; the drift needs a spectrum image.")
    if zero_loss_peak_energies_eV is None:
        peak_energies = find_zero_loss_peak(spectrum_image, search_range_eV)
    else:
        peak_energies = np.array(zero_loss_peak_energies_eV, dtype=float)
        if peak_energies.shape != spectrum_image.shape[:2]:
            raise ValueError(f"zero_loss_peak_energies_eV has shape {peak_energies.shape}; "
                             f"the spectrum image has {spectrum_image.shape[:2]} pixels.")
    found = np.isfinite(peak_energies)
    if found.sum() < 2:
        raise ValueError("A zero-loss peak was found in fewer than 2 pixels; there is no drift to measure.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN rows/columns give NaN medians
        row_medians = np.nanmedian(peak_energies, axis=1)         # one value per row: changes along y
        column_medians = np.nanmedian(peak_energies, axis=0)      # one value per column: changes along x
    if _value_range(column_medians) >= _value_range(row_medians):
        slow_axis, profile = "x", column_medians
    else:
        slow_axis, profile = "y", row_medians

    profile = _fill_missing_lines(profile)
    profile = _running_median(profile, smoothing_lines)
    model = (np.broadcast_to(profile[None, :], peak_energies.shape) if slow_axis == "x"
             else np.broadcast_to(profile[:, None], peak_energies.shape)).copy()

    residual = (peak_energies - model)[found]
    pixel_values = peak_energies[found]
    return {
        "zero_loss_peak_energies_eV": peak_energies,
        "drift_model_eV": model,
        "slow_scan_axis": slow_axis,
        "drift_range_eV": float(profile.max() - profile.min()),
        "spread_95_percent_eV": float(np.percentile(pixel_values, 97.5) - np.percentile(pixel_values, 2.5)),
        "residual_robust_sd_eV": float(_ROBUST_SD_PER_MAD * np.median(np.abs(residual - np.median(residual)))),
        "residual_sd_eV": float(np.std(residual)),
        "number_of_pixels": int(found.sum()),
    }


def _value_range(values):
    """Highest minus lowest finite value (0 if there are none)."""
    finite = values[np.isfinite(values)]
    return float(finite.max() - finite.min()) if finite.size else 0.0


def _fill_missing_lines(profile):
    """Lines without any ZLP (NaN median) get a value interpolated from their neighbours."""
    index = np.arange(profile.size)
    known = np.isfinite(profile)
    return np.interp(index, index[known], profile[known])


def _running_median(profile, width):
    """Median of each value and its neighbours (width values in total); the two ends are padded with the end value."""
    width = int(width)
    if width <= 1 or profile.size <= width:
        return profile.copy()
    if width % 2 == 0:
        width += 1                                        # an odd width keeps the window centred
    padded = np.pad(profile, width // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)     # one row per position
    return np.median(windows, axis=1)
