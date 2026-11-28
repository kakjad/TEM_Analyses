"""
A correct energy-loss axis for a core-loss spectrum image, found from white lines
(sharp L3 peaks of transition metals) whose energies are known.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.energy_calibration import calibrate_energy_from_white_lines
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\STEM SI- raw.dm4"                       # DualEELS spectrum image of IN625
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")
    # first remove the drift (in channels, with the low-loss ZLPs), THEN calibrate the axis
    drift = zero_loss_drift(low_loss)
    aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=drift["drift_model_eV"])

    # the IN625 paper pinned the Cr-L3 peak of the whole-area spectrum at 576.0 eV and Ni-L3 at 855.0 eV
    calibrated, calibration = calibrate_energy_from_white_lines(aligned, {"Cr-L3": 576.0, "Ni-L3": 855.0})
    print(calibration["dispersion_eV_per_channel"])     # 0.2527 eV per channel (the file says 0.25)
    print(calibration["line_energies_before_eV"])       # {'Cr-L3': 578.3, 'Ni-L3': 854.3}: where they were

WHAT IT CALCULATES
  1. The whole-area spectrum (mean of all pixels) is smoothed (Savitzky-Golay, 2.75 eV wide, cubic).
  2. Sharp peaks are made to stand out from the smooth background: from the logarithm of the
     smoothed spectrum its broad trend (a second Savitzky-Golay curve 50 eV wide) is subtracted.
     White lines are 2-4 eV wide, so they remain; the edges' slow rise and the falling background
     do not.
  3. For every line in reference_energies_eV, the most prominent sharp peak within
     search_half_width_eV of its reference energy (on the present axis) is that line; a parabola
     through its top three channels gives its position to a fraction of a channel.
  4. A straight line energy = first_channel_energy + dispersion x channel is drawn through the
     (channel, reference energy) pairs (least squares when there are three or more; exactly
     through two; with one line the dispersion is kept and only the axis is moved).
  This is the self-calibration of the IN625 paper (eels_hl.calibrate_axis, Ni-L3 + Cr-L3), which
  found the peaks in the same detrended log spectrum but to the nearest channel. Calibrating the
  energy scale with features of known energy is the standard practice described by Egerton,
  Electron Energy-Loss Spectroscopy in the Electron Microscope, 3rd ed., Springer 2011, ch. 2.

NOTES
  - Order matters for DualEELS: correct the drift FIRST (align_zero_loss_peaks with the low-loss
    ZLP energies works in channels of the recorded axis), then calibrate. Calibrating first would
    change the channel width and make the drift shifts slightly wrong (1 % of 23 eV = 0.2 eV for
    the IN625 SP 350 C file).
  - After calibration, ABSOLUTE energies inherit your reference values (here Cr-L3 = 576.0 eV in
    the average of metal and oxide). Chemical shifts are then meaningful only as DIFFERENCES within
    the same spectrum image (e.g. oxide minus metal; tem_analyses.eels.fine_structure.chemical_shift).
  - The whole-area peak is a mixture: with oxide present, its "Cr-L3" sits between the metal and
    oxide L3 energies, so pinning it at the metal value stretches the axis slightly (synthetic test
    with an oxide L3 1.5 eV higher in half the map: channel width +0.24 %, metal Cr-L3 at 575.3
    instead of 576.0 eV). Differences of a few eV change by less than 0.01 eV.
  - Checked on the six IN625 DualEELS files: channel widths 0.2527-0.2537 eV, within 0.07 % of the
    paper's (which found the peaks to the nearest channel); Fe-L3 maxima within 0.3 eV.
  - The function stops with a message if no sharp peak lies within search_half_width_eV of a
    reference energy, or if the new channel width differs from the old one by more than 5 %
    (probably a wrong peak). Look at the whole-area spectrum and widen or narrow the search.
  - Use lines far apart (Cr-L3 and Ni-L3 are 279 eV apart) for a precise channel width; two
    lines 9 eV apart (L3 and L2 of one element) determine it poorly.
  - The data are not changed, only the energy axis.
"""

import warnings

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from tem_analyses.eels._spectrum_arrays import energy_and_spectra
from tem_analyses.file_readers.tem_data import Axis

_SMOOTHING_WIDTH_EV = 2.75          # 11 channels at 0.25 eV (the paper's Savitzky-Golay window)
_TREND_WIDTH_EV = 50.0              # 201 channels at 0.25 eV: removes everything broader than white lines
_MINIMUM_PROMINENCE = 0.01          # in ln(counts): a peak must stand 1 % above its surroundings
_LARGEST_DISPERSION_CHANGE = 0.05   # a new channel width more than 5 % away from the old one is refused


def calibrate_energy_from_white_lines(spectrum_image, reference_energies_eV, search_half_width_eV=6.0):
    """(calibrated copy, calibration): the same data with an energy axis fitted to known white-line energies.

    reference_energies_eV:  {name: energy in eV} of the peaks to use, e.g. {"Cr-L3": 576.0, "Ni-L3": 855.0}.
    search_half_width_eV:   each peak is searched within this distance of its reference energy.
    calibration:            dict with dispersion_eV_per_channel, first_channel_energy_eV, line_channels,
                            line_energies_before_eV and (3 or more lines) line_misfit_eV.
    """
    if not reference_energies_eV:
        raise ValueError("Give at least one reference line, e.g. {'Ni-L3': 855.0}.")
    energy, spectra, _ = energy_and_spectra(spectrum_image)
    channel_width = energy[1] - energy[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # channels that are NaN in every pixel
        whole_area = np.nanmean(spectra, axis=0)
    sharp = _sharp_feature_curve(whole_area, channel_width)

    channels, references, energies_before = [], [], {}
    line_channels = {}
    for name, reference in reference_energies_eV.items():
        channel = _most_prominent_peak(sharp, energy, float(reference), search_half_width_eV, name)
        line_channels[name] = channel
        energies_before[name] = float(energy[0] + channel * channel_width)
        channels.append(channel)
        references.append(float(reference))
    channels, references = np.array(channels), np.array(references)

    if len(channels) == 1:
        dispersion = channel_width                      # one line: only move the axis
        first_energy = references[0] - dispersion * channels[0]
    else:
        if np.ptp(channels) < 1:
            raise ValueError("The reference lines were found in the same channel; give lines further apart.")
        dispersion, first_energy = np.polyfit(channels, references, 1)   # energy = first + dispersion * channel
    if abs(dispersion / channel_width - 1) > _LARGEST_DISPERSION_CHANGE:
        raise ValueError(f"The fitted channel width {dispersion:.4f} eV differs by more than 5 % from the recorded "
                         f"{channel_width:.4f} eV: probably a wrong peak was found {energies_before}.")

    calibration = {"dispersion_eV_per_channel": float(dispersion), "first_channel_energy_eV": float(first_energy),
                   "line_channels": line_channels, "line_energies_before_eV": energies_before}
    if len(channels) >= 3:
        calibration["line_misfit_eV"] = {name: float(first_energy + dispersion * c - r) for name, c, r
                                         in zip(reference_energies_eV, channels, references)}
    energy_axis = Axis("energy", energy.size, float(dispersion), float(first_energy), "eV")
    names = ", ".join(reference_energies_eV)
    calibrated = spectrum_image.copy_with_new_data(spectrum_image.data, axes=[*spectrum_image.axes[:-1], energy_axis],
                                                   title=f"{spectrum_image.title} (energy calibrated on {names})")
    return calibrated, calibration


def _sharp_feature_curve(spectrum, channel_width):
    """ln(smoothed spectrum) minus its broad trend: sharp peaks (white lines) stand out, smooth edges vanish.

    NaN channels at the two ends (e.g. after aligning) are filled with the nearest value first and
    set back to NaN at the end, so the smoothing does not spread them.
    """
    finite = np.isfinite(spectrum)
    if finite.sum() < 10:
        raise ValueError("The whole-area spectrum has fewer than 10 channels with numbers.")
    index = np.arange(spectrum.size)
    filled = np.interp(index, index[finite], spectrum[finite])
    smoothed = savgol_filter(filled, _odd_channels(_SMOOTHING_WIDTH_EV, channel_width, filled.size), 3)
    log_counts = np.log(np.clip(smoothed, 1e-6, None))
    trend = savgol_filter(log_counts, _odd_channels(_TREND_WIDTH_EV, channel_width, filled.size), 2)
    sharp = log_counts - trend
    sharp[~finite] = np.nan
    return sharp


def _most_prominent_peak(sharp, energy, reference_eV, search_half_width_eV, name):
    """Sub-channel position (channels) of the most prominent sharp peak within the search window."""
    values = np.nan_to_num(sharp, nan=np.nanmin(sharp))
    peaks, properties = find_peaks(values, prominence=_MINIMUM_PROMINENCE)
    inside = np.abs(energy[peaks] - reference_eV) <= search_half_width_eV
    inside &= (peaks > 0) & (peaks < len(values) - 1)                 # the parabola needs both neighbours
    if not inside.any():
        raise ValueError(f"No sharp peak for '{name}' within {search_half_width_eV} eV of {reference_eV} eV "
                         f"(this axis runs from {energy[0]:.1f} to {energy[-1]:.1f} eV). Check the line, or "
                         f"widen search_half_width_eV.")
    candidates = peaks[inside]
    top = int(candidates[np.argmax(properties["prominences"][inside])])
    # parabola through the top channel and its two neighbours (the usual three-point interpolation)
    left, centre, right = values[top - 1], values[top], values[top + 1]
    curvature = left - 2 * centre + right
    offset = 0.0 if curvature >= 0 else float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    return top + offset


def _odd_channels(width_eV, channel_width, number_of_channels):
    """An odd number of channels covering width_eV (at least 5, at most the spectrum length).

    Savitzky-Golay windows need an odd length (a centre channel and equal numbers on both sides);
    an even count is rounded UP (200 -> 201, the paper's 50 eV trend at 0.25 eV per channel).
    """
    channels = max(int(round(width_eV / abs(channel_width))), 5)
    if channels % 2 == 0:
        channels += 1
    longest_odd = number_of_channels if number_of_channels % 2 else number_of_channels - 1
    return min(channels, longest_odd)
