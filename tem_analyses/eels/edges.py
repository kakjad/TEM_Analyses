"""
Ionisation-edge signals in EELS spectra: the counts an edge adds above the
background, with their counting uncertainty, for one spectrum or every pixel
of a spectrum image, and the ratio of two edge signals.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.edges import EDGE_ONSET_ENERGIES_EV, edge_signal, edge_signal_map, edge_signal_ratio
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks, find_zero_loss_peak

    path = r"C:\\path\\to\\STEM SI- raw.dm4"                       # a DualEELS spectrum image
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")
    # put every core-loss spectrum on the true energy-loss scale, using the ZLPs of the low-loss half
    core_loss = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=find_zero_loss_peak(low_loss))

    print(EDGE_ONSET_ENERGIES_EV["Ni-L2,3"], EDGE_ONSET_ENERGIES_EV["Cr-L2,3"])     # 855 575 (eV)
    # windows (eV): background fitted before the edge, signal summed from just below the L3 line;
    # the Cr background starts at 550 eV, after the strongest part of the O-K edge (532 eV)
    nickel_map, nickel_uncertainty = edge_signal_map(core_loss, background_window_eV=(800, 845),
                                                     signal_window_eV=(850, 900))   # counts_per_electron: NOTES
    chromium_map, chromium_uncertainty = edge_signal_map(core_loss, background_window_eV=(550, 568),
                                                         signal_window_eV=(570, 620))
    ratio_map, ratio_uncertainty = edge_signal_ratio((nickel_map, nickel_uncertainty),
                                                     (chromium_map, chromium_uncertainty))

    # one spectrum: here the sum of all pixels
    whole_area = core_loss.copy_with_new_data(np.nansum(core_loss.data, axis=(0, 1)),
                                              axes=[core_loss.get_axis("energy")], kind="spectrum")
    nickel, nickel_error = edge_signal(whole_area, background_window_eV=(800, 845), signal_window_eV=(850, 900))
    print(f"Ni-L2,3 signal {nickel:.4g} +- {nickel_error:.2g} counts")

WHAT IT CALCULATES
  edge_signal / edge_signal_map
    1. A power law A * E^-r is fitted to the counts in background_window_eV (just below the
       edge; tem_analyses.eels.background, Egerton, Electron Energy-Loss Spectroscopy in the Electron
       Microscope, 3rd ed., Springer 2011, §4.4) and extrapolated under the edge.
    2. Signal S = (counts summed over signal_window_eV) - (extrapolated background B summed
       over the same window).
    3. Uncertainty from counting (Poisson) statistics, in Egerton's form (2011, §4.4)
           variance(S) = S + h * B,
       where h > 1 accounts for the uncertainty of the extrapolated background. Instead of
       Egerton's approximate formula for h, h is worked out exactly for the actual fit: the
       Poisson noise of every channel in the background window is carried through the
       straight-line fit to the extrapolated background (standard error propagation).
  edge_signal_ratio
    S_a / S_b, with uncertainty  ratio * sqrt((dS_a / S_a)^2 + (dS_b / S_b)^2)
    (the two signals are taken as independent: use windows that do not overlap).
  EDGE_ONSET_ENERGIES_EV
    Edge energies (eV) as tabulated for EELS in the EELS Atlas (Ahn & Krivanek, Gatan /
    Arizona State University, 1983); see also the edge-energy table of Egerton 2011,
    Appendix D. For L2,3 edges the value is the L3 edge, for M4,5 edges the M5 edge.
    Second source: every value was compared with the X-ray absorption-edge energies of
    Elam, Ravel & Sieber, Radiation Physics and Chemistry 63 (2002) 121 (python package
    xraydb): all agree within 2.3 eV, except N-K, O-K and F-K, whose X-ray values (409.9,
    543.1, 696.7 eV) are for the free gas molecules and lie 9-12 eV above the onsets seen in
    solids. Checked on IN625 DualEELS data (350C file of the example): O-K rises at 532.0 eV.

NOTES
  - This gives edge SIGNALS (counts), not concentrations. Turning a signal ratio into an
    atomic ratio needs the ratio of partial ionisation cross-sections for the same
    collection angle and window (Egerton 2011, §4.5); that is not done here.
  - For the white-line L2,3 edges of Ti ... Zn the tabulated energy is close to the TOP of the
    L3 line, not its foot: start the signal window 3-5 eV below the tabulated value, as in the
    example above, or half of the L3 line is lost. Chemical shifts of a few eV are normal.
  - Check the energy axis first: with DualEELS, align the core-loss half with the low-loss
    ZLPs (example above). An energy axis that is off by a few eV moves every window.
  - Keep the background window free of other edges, a few eV below the onset; keep the two
    windows apart (the signal window must start at or above the end of the background window).
  - The uncertainty is pure counting statistics. With the default counts_per_electron=1 it
    assumes one count per electron (true for electron-counting cameras). CCD-type detectors
    record several counts per electron (the camera's conversion factor): pass that number, or
    the uncertainty is too small. In the IN625 example file the real pixel-to-pixel noise of
    the edge maps is 4-6 times the counts_per_electron=1 value.
  - Pixels where the background fit fails (fewer than 3 positive channels) give NaN.
"""

import numpy as np

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra, shape_like_input
from tem_analyses.eels.background import _fit_power_law

EDGE_ONSET_ENERGIES_EV = {
    # K edges
    "B-K": 188.0, "C-K": 284.0, "N-K": 401.0, "O-K": 532.0, "F-K": 685.0,
    "Na-K": 1072.0, "Mg-K": 1305.0, "Al-K": 1560.0, "Si-K": 1839.0,
    # L2,3 edges (energy of the L3 edge)
    "Al-L2,3": 73.0, "Si-L2,3": 99.0, "Ca-L2,3": 346.0,
    "Ti-L2,3": 456.0, "V-L2,3": 513.0, "Cr-L2,3": 575.0, "Mn-L2,3": 640.0, "Fe-L2,3": 708.0,
    "Co-L2,3": 779.0, "Ni-L2,3": 855.0, "Cu-L2,3": 931.0, "Zn-L2,3": 1020.0,
    # M4,5 edges (energy of the M5 edge)
    "Mo-M4,5": 227.0,
}


def edge_signal(spectrum, background_window_eV, signal_window_eV, counts_per_electron=1.0):
    """(signal, uncertainty) in counts of one edge in one spectrum.

    background_window_eV:  (low, high) eV, below the edge, where the power-law background is fitted.
    signal_window_eV:      (low, high) eV, above the onset, where the edge counts are summed.
    counts_per_electron:   detector counts recorded per electron (1 = electron counting); see NOTES.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum)      # also checks that this is EELS data
    if map_shape is not None:
        raise ValueError(f"'{spectrum.title}' is a spectrum image; use edge_signal_map for it.")
    signal, uncertainty = _edge_signals(energy, spectra, background_window_eV, signal_window_eV, counts_per_electron)
    return float(signal[0]), float(uncertainty[0])


def edge_signal_map(spectrum_image, background_window_eV, signal_window_eV, counts_per_electron=1.0):
    """(signal map, uncertainty map) in counts: edge_signal for every pixel of a spectrum image."""
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)   # also checks that this is EELS data
    if map_shape is None:
        raise ValueError(f"'{spectrum_image.title}' is a single spectrum; use edge_signal for it.")
    signal, uncertainty = _edge_signals(energy, spectra, background_window_eV, signal_window_eV, counts_per_electron)
    return shape_like_input(signal, map_shape), shape_like_input(uncertainty, map_shape)


def edge_signal_ratio(signal_a, signal_b):
    """(ratio, uncertainty) of two edge signals, each given as the (signal, uncertainty) pair that
    edge_signal or edge_signal_map returns. Works for single numbers and for maps."""
    value_a, uncertainty_a = (np.asarray(part, dtype=float) for part in signal_a)
    value_b, uncertainty_b = (np.asarray(part, dtype=float) for part in signal_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = value_a / value_b
        uncertainty = np.abs(ratio) * np.sqrt((uncertainty_a / value_a) ** 2 + (uncertainty_b / value_b) ** 2)
    if ratio.ndim == 0:
        return float(ratio), float(uncertainty)
    return ratio, uncertainty


def _edge_signals(energy, spectra, background_window_eV, signal_window_eV, counts_per_electron=1.0):
    """Signal and uncertainty for every row of `spectra` (see WHAT IT CALCULATES)."""
    if signal_window_eV[0] < background_window_eV[1]:
        raise ValueError(f"The signal window {signal_window_eV} starts inside the background window "
                         f"{background_window_eV}; the background must be fitted below the edge.")
    in_signal = channels_inside(energy, signal_window_eV, "signal_window_eV")
    fit = _fit_power_law(energy, spectra, background_window_eV)

    # extrapolated background in every channel of the signal window: exp(ln A + slope * ln E)
    log_energy = np.log(energy[in_signal])
    background_per_channel = np.exp(fit["log_amplitude"][:, None] + fit["slope"][:, None] * log_energy[None, :])
    background = background_per_channel.sum(axis=1)
    window_counts = spectra[:, in_signal].sum(axis=1, dtype=float)
    signal = window_counts - background

    # variance of the extrapolated background B, from the variances of ln A and slope:
    #   dB/d(ln A) = B,   dB/d(slope) = sum over channels of (background * ln E)
    derivative_slope = (background_per_channel * log_energy[None, :]).sum(axis=1)
    background_variance = (background ** 2 * fit["log_amplitude_variance"]
                           + 2 * background * derivative_slope * fit["covariance"]
                           + derivative_slope ** 2 * fit["slope_variance"])
    # the window counts themselves (S + B) are Poisson: their variance equals their expected number
    window_variance = np.clip(spectra[:, in_signal], 0, None).sum(axis=1, dtype=float)
    # S + B + background_variance  =  S + h * B   with   h = 1 + background_variance / B
    # With g counts per electron, N counts are N/g electrons: every variance above is g times larger.
    uncertainty = np.sqrt(counts_per_electron * (window_variance + background_variance))
    return signal, uncertainty
