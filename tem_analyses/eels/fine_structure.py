"""
Energy-loss near-edge fine structure of one spectrum: the L3/L2 white-line ratio,
the energy of the L3 peak, the chemical shift of that peak between two spectra,
and the jump ratio of an edge.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.edges import edge_signal_map
    from tem_analyses.eels.energy_calibration import calibrate_energy_from_white_lines
    from tem_analyses.eels.fine_structure import chemical_shift, edge_jump_ratio, l3_peak_energy, white_line_ratio
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\STEM SI- raw.dm4"                       # IN625 DualEELS spectrum image (LP 350 C)
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")
    aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=zero_loss_drift(low_loss)["drift_model_eV"])
    calibrated, _ = calibrate_energy_from_white_lines(aligned, {"Cr-L3": 576.0, "Ni-L3": 855.0})

    # one spectrum per region: the 20 % of pixels with the most oxygen and the 30 % with the least
    oxygen, _ = edge_signal_map(calibrated, background_window_eV=(497, 527), signal_window_eV=(534, 562))
    def region_spectrum(pixels):                       # pixels: a True/False map
        return calibrated.copy_with_new_data(np.nansum(calibrated.data[pixels], axis=0),
                                             axes=[calibrated.get_axis("energy")], kind="spectrum")
    oxide = region_spectrum(oxygen > np.nanpercentile(oxygen, 80))
    metal = region_spectrum(oxygen < np.nanpercentile(oxygen, 30))

    # windows (eV) of the IN625 paper: Cr background 552-571 eV (after the O-K edge), a stretch without
    # edges at 600-680 eV for the noise estimate, O-K background 497-527 eV and signal 534-562 eV
    ratio = white_line_ratio(metal, "Cr-L2,3", background_window_eV=(552, 571), featureless_window_eV=(600, 680))
    print(ratio["ratio"], ratio["uncertainty"])        # 1.49 +- 0.003
    peak = l3_peak_energy(oxide, "Cr-L2,3", background_window_eV=(552, 571), featureless_window_eV=(600, 680))
    print(peak["energy_eV"], peak["fwhm_eV"])           # 576.6 eV, 3.8 eV wide
    shift = chemical_shift(oxide, metal, "Cr-L2,3", background_window_eV=(552, 571), featureless_window_eV=(600, 680))
    print(shift["shift_eV"], shift["uncertainty_eV"])   # +0.91 +- 0.04 eV: oxide Cr-L3 above the metal's
    jump = edge_jump_ratio(oxide, "O-K", background_window_eV=(497, 527), signal_window_eV=(534, 562))
    print(jump["ratio"])                                # 0.20: O-K edge counts / background counts

WHAT IT CALCULATES
  Common first steps (the IN625 paper's eels_full3.py and valence_shift.py, ported via mstk.eels):
    the spectrum is smoothed with a Savitzky-Golay filter 2.75 eV wide (11 channels at 0.25 eV,
    cubic), which removes the detector's channel-to-channel pattern but keeps 3-4 eV wide white
    lines; a power law A E^-r fitted over background_window_eV (tem_analyses.eels.background) is subtracted.
    L3 and L2 positions, when not given, are the highest net channel within 4 eV of the tabulated
    L3 energy (tem_analyses.eels.edges.EDGE_ONSET_ENERGIES_EV) and within 2.5 eV of L3 + the 2p spin-orbit
    splitting above it (L2 - L3 binding energies of Elam, Ravel & Sieber, Radiation Physics and
    Chemistry 63 (2002) 121; e.g. Cr 9.7, Ni 17.3 eV).
  white_line_ratio   Two Gaussian peaks of one shared width (0.8-4 eV) at L3 and L2 (each free
                     within 1.5 eV) on a straight-line continuum, fitted by least squares from
                     L3 - 7 eV to L2 + 9 eV. Ratio = area(L3) / area(L2). White-line ratios measure
                     the 3d occupancy / valence of transition metals (Pearson, Ahn & Fultz, Phys.
                     Rev. B 47 (1993) 8471). NOTE: Pearson et al. removed the continuum with a
                     double step function (2:1 steps at L3 and L2); the paper and this code use a
                     straight line under both peaks instead, so values are comparable only with
                     each other, not with tabulated Pearson-type ratios.
  l3_peak_energy     One Gaussian on a straight line fitted from L3 - 5 eV to L3 + 4.5 eV (stops
                     before L2 rises; L3 + half the splitting for Ti and V); energy = its centre.
  chemical_shift     l3_peak_energy of `spectrum` minus that of `reference_spectrum`, both fitted in
                     the same window. Within one spectrum image the calibration offset cancels.
                     Cr3+ (Cr2O3) has its L3 peak about 1-2 eV above Cr metal (Daulton & Little,
                     Ultramicroscopy 106 (2006) 561).
  significance       peak height / standard deviation of the fit residual; "resolved" = both peaks
                     (or both spectra) at 3 or more, the paper's rule.
  uncertainty        Only when featureless_window_eV is given (else NaN): the detector's fixed
                     channel pattern is the same in every pixel, so adding pixels does not average
                     it away. As in the paper, the high-frequency part of a stretch of the SAME
                     spectrum without edges (spectrum minus a 7.75 eV Savitzky-Golay curve) is
                     pasted, circularly shifted, over the fit region of a smoothed copy, the fit is
                     repeated `repeats` times, and the standard deviation of the results is given.
  edge_jump_ratio    Edge signal / extrapolated background, both summed over signal_window_eV
                     (tem_analyses.eels.edges.edge_signal; Egerton, Electron Energy-Loss Spectroscopy in the
                     Electron Microscope, 3rd ed., Springer 2011, §4.4). The uncertainty is counting
                     statistics (with counts_per_electron, see tem_analyses.eels.edges); no smoothing is applied
                     (the paper smoothed first; this changes the IN625 values by < 0.2 %).

NOTES
  - Pass ONE spectrum (kind "spectrum"): the sum of a region or of a phase (tem_analyses.eels.phase_mapping.
    phase_spectra), not a single noisy pixel. For maps see tem_analyses.eels.chemical_state_maps.
  - Calibrate and drift-correct the energy axis first (tem_analyses.eels.energy_calibration); then compare
    peak energies only within one spectrum image.
  - The background window must end below the L3 onset and avoid other edges: for Cr-L2,3 in an
    oxide, start after the strong part of O-K (the paper: 552-571 eV); for Ni-L2,3 e.g. 831-850 eV.
  - featureless_window_eV must contain no edge or white line; the IN625 paper used 600-680 eV
    (between Cr-L2,3 and Fe-L2,3). If it is too short (< 4 channels) the uncertainty is NaN.
  - The straight-line continuum is a simplification: for very weak L2 lines the ratio depends on
    the fit window. Check "resolved" before quoting a ratio.
  - The starting positions matter a little, because each peak centre may move only 1.5 eV (2 eV
    for l3_peak_energy) from its start. On the IN625 region spectra, letting the function find L3
    and L2 instead of using the paper's whole-area positions changed the metal Cr L3/L2 ratio by
    up to 0.04 (oxide: up to 0.01), and the chemical shift by up to 0.04 eV when the shared window
    centre was found from the two spectra. For a series of spectra, give the SAME l3_energy_eV
    (and l2_energy_eV) to all, e.g. those of the whole-area spectrum, as the paper did.
  - Checked against the IN625 paper (results_v8 region spectra): Cr-L3 shifts (e.g. +0.82, +1.36,
    +0.67 eV), Cr and Ni L3/L2 ratios reproduced to 4 decimals; O-K jump ratios within 0.0005.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra
from tem_analyses.eels.background import _fit_power_law
from tem_analyses.eels.edges import EDGE_ONSET_ENERGIES_EV, _edge_signals
from tem_analyses.eels.energy_calibration import _odd_channels

_SMOOTHING_WIDTH_EV = 2.75          # Savitzky-Golay window: 11 channels at 0.25 eV (paper)
_PATTERN_SMOOTHING_WIDTH_EV = 7.75  # 31 channels at 0.25 eV: what is left above it is the channel pattern
_L3_SEARCH_HALF_WIDTH_EV = 4.0      # L3 = highest net channel within 4 eV of the tabulated energy (paper, Ni)
_L2_SEARCH_HALF_WIDTH_EV = 2.5      # L2 = highest net channel within 2.5 eV of L3 + splitting
_GAUSSIAN_SIGMA_LIMITS_EV = (0.8, 4.0)
_MINIMUM_SIGNIFICANCE = 3.0

# L2 minus L3 binding energy (2p1/2 - 2p3/2 spin-orbit splitting, eV), Elam, Ravel & Sieber (2002)
# (python package xraydb). The splitting seen in EELS can be up to ~1.5 eV smaller for Ti-Cr.
_SPIN_ORBIT_SPLITTING_EV = {"Ti-L2,3": 6.4, "V-L2,3": 7.7, "Cr-L2,3": 9.7, "Mn-L2,3": 11.2, "Fe-L2,3": 13.1,
                            "Co-L2,3": 15.1, "Ni-L2,3": 17.3, "Cu-L2,3": 19.6, "Zn-L2,3": 23.1}


def white_line_ratio(spectrum, edge, background_window_eV, l3_energy_eV=None, l2_energy_eV=None,
                     featureless_window_eV=None, repeats=40, seed=0):
    """L3/L2 white-line ratio of one spectrum, as a dict:

      ratio, uncertainty            area(L3) / area(L2), and its fixed-pattern-noise s.d. (NaN without
                                    featureless_window_eV)
      l3_energy_eV, l2_energy_eV    fitted peak centres;  l3_area, l2_area  fitted peak areas (counts x eV)
      l3_significance, l2_significance, resolved   (see WHAT IT CALCULATES)

    edge:                    a white-line edge, e.g. "Cr-L2,3" or "Ni-L2,3".
    background_window_eV:    (low, high) eV before the edge for the power-law background.
    l3_energy_eV, l2_energy_eV:  starting peak positions; None = found in this spectrum.
    featureless_window_eV:   (low, high) eV without edges, for the uncertainty (e.g. (600, 680) in IN625).
    """
    energy, counts = _one_spectrum(spectrum)
    net = _smoothed_net(energy, counts, background_window_eV)
    l3, l2 = _white_line_positions(energy, net, edge, l3_energy_eV, l2_energy_eV)
    fit = _fit_two_white_lines(energy, net, l3, l2)

    def ratio_of(perturbed_counts):                    # the same fit on a copy with a redrawn channel pattern
        perturbed_net = _smoothed_net(energy, perturbed_counts, background_window_eV)
        return _fit_two_white_lines(energy, perturbed_net, l3, l2)["ratio"]
    uncertainty = _pattern_noise_sd(energy, counts, ratio_of, (l3 - 30.0, l2 + 20.0), featureless_window_eV,
                                    repeats, seed)
    fit["uncertainty"] = uncertainty
    return fit


def l3_peak_energy(spectrum, edge, background_window_eV, l3_energy_eV=None, featureless_window_eV=None,
                   repeats=60, seed=7):
    """Energy of the L3 white line of one spectrum, as a dict:

      energy_eV, uncertainty_eV   centre of the fitted Gaussian; fixed-pattern-noise s.d. (NaN without
                                  featureless_window_eV)
      fwhm_eV                     full width at half maximum of that Gaussian
      significance                peak height / s.d. of the fit residual (3 or more = resolved)

    l3_energy_eV:  the centre of the fit window; None = the highest net channel near the tabulated L3.
    Other arguments as in white_line_ratio.
    """
    energy, counts = _one_spectrum(spectrum)
    net = _smoothed_net(energy, counts, background_window_eV)
    l3 = _l3_position(energy, net, edge, l3_energy_eV)
    fit = _fit_l3_line(energy, net, l3, _l3_fit_end_eV(edge))

    def centre_of(perturbed_counts):                   # the same fit on a copy with a redrawn channel pattern
        perturbed_net = _smoothed_net(energy, perturbed_counts, background_window_eV)
        return _fit_l3_line(energy, perturbed_net, l3, _l3_fit_end_eV(edge))["energy_eV"]
    fit["uncertainty_eV"] = _pattern_noise_sd(energy, counts, centre_of, (l3 - 30.0, l3 + 20.0),
                                              featureless_window_eV, repeats, seed)
    return fit


def chemical_shift(spectrum, reference_spectrum, edge, background_window_eV, l3_energy_eV=None,
                   featureless_window_eV=None, repeats=60, seed=7):
    """L3 peak energy of `spectrum` minus that of `reference_spectrum` (e.g. oxide minus metal), as a dict:

      shift_eV, uncertainty_eV     the difference and the two fixed-pattern s.d. added in quadrature
      energy_eV, reference_energy_eV, significance, reference_significance
      resolved                     both L3 fits at least 3 times their residual noise

    l3_energy_eV:  centre of the (shared) fit window; None = found in the sum of the two spectra.
    Other arguments as in l3_peak_energy; both spectra must have the same energy axis.
    """
    energy, counts = _one_spectrum(spectrum)
    reference_energy, reference_counts = _one_spectrum(reference_spectrum)
    if reference_energy.size != energy.size or not np.allclose(reference_energy, energy):
        raise ValueError("The two spectra have different energy axes; take both from the same spectrum image.")
    if l3_energy_eV is None:
        both = _smoothed_net(energy, counts + reference_counts, background_window_eV)
        l3_energy_eV = _l3_position(energy, both, edge, None)
    settings = dict(edge=edge, background_window_eV=background_window_eV, l3_energy_eV=l3_energy_eV,
                    featureless_window_eV=featureless_window_eV, repeats=repeats, seed=seed)
    measured = l3_peak_energy(spectrum, **settings)
    reference = l3_peak_energy(reference_spectrum, **settings)
    return {"shift_eV": measured["energy_eV"] - reference["energy_eV"],
            "uncertainty_eV": float(np.hypot(measured["uncertainty_eV"], reference["uncertainty_eV"])),
            "resolved": bool(measured["significance"] >= _MINIMUM_SIGNIFICANCE
                             and reference["significance"] >= _MINIMUM_SIGNIFICANCE),
            "energy_eV": measured["energy_eV"], "reference_energy_eV": reference["energy_eV"],
            "significance": measured["significance"], "reference_significance": reference["significance"]}


def edge_jump_ratio(spectrum, edge, background_window_eV, signal_window_eV, counts_per_electron=1.0):
    """Jump ratio of an edge in one spectrum, as a dict:

      ratio, uncertainty     (edge signal) / (extrapolated background), both summed over signal_window_eV
      signal, background     the two sums (counts)

    edge:  e.g. "O-K" (checked against tem_analyses.eels.edges.EDGE_ONSET_ENERGIES_EV).
    background_window_eV, signal_window_eV, counts_per_electron:  as in tem_analyses.eels.edges.edge_signal.
    """
    _check_edge_name(edge)
    energy, counts = _one_spectrum(spectrum)
    signal, signal_uncertainty = _edge_signals(energy, counts[None, :], background_window_eV, signal_window_eV,
                                               counts_per_electron)
    signal, signal_uncertainty = float(signal[0]), float(signal_uncertainty[0])
    window_counts = float(counts[channels_inside(energy, signal_window_eV, "signal_window_eV")].sum())
    background = window_counts - signal
    # tem_analyses.eels.edges gives variance(signal) = g * (window counts + variance of the extrapolated background B);
    # take variance(B) back out of it, then propagate both into ratio = window counts / B - 1
    gain = counts_per_electron
    background_variance = gain * max(signal_uncertainty ** 2 / gain - window_counts, 0.0)
    ratio = signal / background
    uncertainty = np.sqrt(gain * window_counts / background ** 2
                          + window_counts ** 2 * background_variance / background ** 4)
    return {"ratio": ratio, "uncertainty": float(uncertainty), "signal": signal, "background": background}


# ------------------------------------------------------------------------------
# helpers (also used by tem_analyses.eels.chemical_state_maps)
# ------------------------------------------------------------------------------
def _one_spectrum(spectrum):
    """(energy, counts) of a single spectrum; refuses spectrum images."""
    energy, spectra, map_shape = energy_and_spectra(spectrum)
    if map_shape is not None:
        raise ValueError(f"'{spectrum.title}' is a spectrum image; pass one spectrum (e.g. the sum of a region, or "
                         f"tem_analyses.eels.phase_mapping.phase_spectra). For maps use tem_analyses.eels.chemical_state_maps.")
    return energy, spectra[0].astype(float)


def _check_edge_name(edge):
    if edge not in EDGE_ONSET_ENERGIES_EV:
        raise ValueError(f"Unknown edge '{edge}'. Known edges: {sorted(EDGE_ONSET_ENERGIES_EV)}")


def _smoothed(energy, counts, width_eV=_SMOOTHING_WIDTH_EV):
    """Savitzky-Golay smoothed copy (cubic, width_eV wide). NaN channels (spectrum ends) stay NaN."""
    finite = np.isfinite(counts)
    index = np.arange(counts.size)
    filled = np.interp(index, index[finite], counts[finite])          # NaN must not spread through the filter
    smoothed = savgol_filter(filled, _odd_channels(width_eV, energy[1] - energy[0], counts.size), 3)
    smoothed[~finite] = np.nan
    return smoothed


def _power_law_background(energy, spectra, background_window_eV):
    """The power law fitted over background_window_eV, evaluated at every energy, for every row of `spectra`."""
    fit = _fit_power_law(energy, spectra, background_window_eV)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_energy = np.log(energy)
    return np.exp(fit["log_amplitude"][:, None] + fit["slope"][:, None] * log_energy[None, :])


def _smoothed_net(energy, counts, background_window_eV):
    """Smoothed spectrum minus the power-law background fitted to the smoothed spectrum (the paper's order)."""
    smoothed = _smoothed(energy, counts)
    return smoothed - _power_law_background(energy, smoothed[None, :], background_window_eV)[0]


def _net_counts_in_window(energy, spectra, background_window_eV, window_eV):
    """(energies in window_eV, counts minus each row's own power-law background there): used by the maps.

    background_window_eV None: the spectra are already background-free (e.g. Fourier-ratio output);
    nothing is subtracted.
    """
    inside = channels_inside(energy, window_eV, "window")
    if background_window_eV is None:
        return energy[inside], spectra[:, inside].astype(float)
    fit = _fit_power_law(energy, spectra, background_window_eV)          # one power law per row
    background = np.exp(fit["log_amplitude"][:, None] + fit["slope"][:, None] * np.log(energy[inside])[None, :])
    return energy[inside], spectra[:, inside] - background


def _white_line_positions(energy, net, edge, l3_energy_eV, l2_energy_eV):
    """(L3, L2) energies: the given ones, or the highest net channel near the tabulated L3 / L3 + splitting."""
    l3 = _l3_position(energy, net, edge, l3_energy_eV)
    l2 = (_highest_channel(energy, net, l3 + _SPIN_ORBIT_SPLITTING_EV[edge], _L2_SEARCH_HALF_WIDTH_EV, "L2")
          if l2_energy_eV is None else float(l2_energy_eV))
    return l3, l2


def _l3_position(energy, net, edge, l3_energy_eV):
    """The given L3 energy, or the highest net channel within 4 eV of the tabulated L3 energy of `edge`."""
    _check_edge_name(edge)
    if edge not in _SPIN_ORBIT_SPLITTING_EV:
        raise ValueError(f"'{edge}' is not a white-line edge; use one of {sorted(_SPIN_ORBIT_SPLITTING_EV)}.")
    if l3_energy_eV is not None:
        return float(l3_energy_eV)
    return _highest_channel(energy, net, EDGE_ONSET_ENERGIES_EV[edge], _L3_SEARCH_HALF_WIDTH_EV, "L3")


def _highest_channel(energy, net, centre_eV, half_width_eV, what):
    inside = np.abs(energy - centre_eV) <= half_width_eV
    inside &= np.isfinite(net)
    if not inside.any():
        raise ValueError(f"No channels within {half_width_eV} eV of {centre_eV:.1f} eV to look for {what}.")
    return float(energy[inside][np.argmax(net[inside])])


def _l3_fit_end_eV(edge):
    """The L3 fit stops 4.5 eV above L3, or half-way to L2 for small splittings (Ti, V)."""
    return min(4.5, 0.5 * _SPIN_ORBIT_SPLITTING_EV.get(edge, 9.0))


def _gaussian_on_line(E, height, centre, sigma, intercept, slope):
    return height * np.exp(-0.5 * ((E - centre) / sigma) ** 2) + intercept + slope * (E - centre)


def _two_gaussians_on_line(E, height3, height2, centre3, centre2, sigma, intercept, slope):
    peak3 = height3 * np.exp(-0.5 * ((E - centre3) / sigma) ** 2)
    peak2 = height2 * np.exp(-0.5 * ((E - centre2) / sigma) ** 2)
    return peak3 + peak2 + intercept + slope * (E - centre3)


def _fit_two_white_lines(energy, net, l3, l2):
    """The two-Gaussian + straight-line fit of white_line_ratio (one shared width, so area ratio = height ratio)."""
    inside = (energy >= l3 - 7.0) & (energy <= l2 + 9.0) & np.isfinite(net)
    E, y = energy[inside], net[inside]
    start_height = max(float(y.max()), 1e-3) if y.size else 1e-3
    low, high = _GAUSSIAN_SIGMA_LIMITS_EV
    failed = {"ratio": np.nan, "l3_energy_eV": np.nan, "l2_energy_eV": np.nan, "l3_area": np.nan, "l2_area": np.nan,
              "l3_significance": 0.0, "l2_significance": 0.0, "resolved": False}
    try:
        p, _ = curve_fit(_two_gaussians_on_line, E, y, p0=[start_height, start_height / 2, l3, l2, 1.5, 0, 0],
                         bounds=([0, 0, l3 - 1.5, l2 - 1.5, low, -np.inf, -np.inf],
                                 [np.inf, np.inf, l3 + 1.5, l2 + 1.5, high, np.inf, np.inf]), maxfev=4000)
    except (RuntimeError, ValueError):
        return failed                                   # the fit did not converge
    residual_sd = float(np.std(y - _two_gaussians_on_line(E, *p))) + 1e-12
    height3, height2, centre3, centre2, sigma = p[:5]
    area = np.sqrt(2 * np.pi) * sigma                   # area of a Gaussian of height 1
    significance3, significance2 = height3 / residual_sd, height2 / residual_sd
    return {"ratio": float(height3 / height2) if height2 > 1e-6 else np.nan,
            "l3_energy_eV": float(centre3), "l2_energy_eV": float(centre2),
            "l3_area": float(height3 * area), "l2_area": float(height2 * area),
            "l3_significance": float(significance3), "l2_significance": float(significance2),
            "resolved": bool(significance3 >= _MINIMUM_SIGNIFICANCE and significance2 >= _MINIMUM_SIGNIFICANCE)}


def _fit_l3_line(energy, net, l3, fit_end_eV):
    """One Gaussian + straight line from l3 - 5 eV to l3 + fit_end_eV; centre free within 2 eV of l3."""
    inside = (energy >= l3 - 5.0) & (energy <= l3 + fit_end_eV) & np.isfinite(net)
    E, y = energy[inside], net[inside]
    low, high = _GAUSSIAN_SIGMA_LIMITS_EV
    try:
        p, _ = curve_fit(_gaussian_on_line, E, y, p0=[max(float(y.max()), 1e-3), l3, 1.5, 0, 0], maxfev=4000,
                         bounds=([0, l3 - 2.0, low, -np.inf, -np.inf], [np.inf, l3 + 2.0, high, np.inf, np.inf]))
    except (RuntimeError, ValueError):
        return {"energy_eV": np.nan, "fwhm_eV": np.nan, "significance": 0.0}
    residual_sd = float(np.std(y - _gaussian_on_line(E, *p))) + 1e-12
    return {"energy_eV": float(p[1]), "fwhm_eV": float(2 * np.sqrt(2 * np.log(2)) * p[2]),
            "significance": float(p[0] / residual_sd)}


def _pattern_noise_sd(energy, counts, measure, perturbed_window_eV, featureless_window_eV, repeats, seed):
    """Standard deviation of measure(spectrum) when the fixed channel pattern is redrawn (see WHAT IT CALCULATES)."""
    if featureless_window_eV is None:
        return np.nan
    smooth = _smoothed(energy, counts, _PATTERN_SMOOTHING_WIDTH_EV)
    donor_channels = (energy >= featureless_window_eV[0]) & (energy <= featureless_window_eV[1]) & np.isfinite(counts)
    pattern = (counts - smooth)[donor_channels]          # the channel-to-channel pattern of a stretch without edges
    window = (energy >= perturbed_window_eV[0]) & (energy <= perturbed_window_eV[1])
    if pattern.size < 4:
        return np.nan
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repeats):
        perturbed = np.array(counts, dtype=float)
        shifted = np.roll(pattern, int(rng.integers(0, pattern.size)))
        perturbed[window] = smooth[window] + np.resize(shifted, int(window.sum()))   # repeat it to fill the window
        results.append(measure(perturbed))
    results = np.asarray(results, dtype=float)
    results = results[np.isfinite(results)]
    return float(results.std()) if results.size > 3 else np.nan
