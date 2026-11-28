"""
Checks of how far EELS maps can be trusted: the detector gain (counts recorded per
electron) from the noise itself, split-half correlation of any map made from a
spectrum image, and Fourier-ratio removal of plural scattering from core-loss edges.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.chemical_state_maps import oxidised_fraction_map, reference_pixels_by_percentile
    from tem_analyses.eels.denoising import pca_denoise
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.edges import edge_signal_map
    from tem_analyses.eels.energy_calibration import calibrate_energy_from_white_lines
    from tem_analyses.eels.reliability_checks import detector_gain_from_noise, fourier_ratio_deconvolution, split_half_correlation
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\Raw_Data.dm4"                                   # IN625 SP 700 C DualEELS file
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")                       # RAW counts: no alignment, no binning
    drift = zero_loss_drift(low_loss)
    gain = detector_gain_from_noise(core_loss, fast_scan_axis="x")        # the fast axis is the one that is NOT
    print(gain["counts_per_electron"])                                    # drift["slow_scan_axis"]; 7.0 here

    # the map to be checked, made from the full data (reference pixels as in tem_analyses.eels.chemical_state_maps)
    aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=drift["drift_model_eV"])
    calibrated, _ = calibrate_energy_from_white_lines(aligned, {"Cr-L3": 576.0, "Ni-L3": 855.0})
    denoised, _ = pca_denoise(calibrated, 10)
    oxygen, _ = edge_signal_map(denoised, (497, 527), (534, 562))
    chromium, _ = edge_signal_map(denoised, (552, 571), (574, 604))
    nickel, _ = edge_signal_map(denoised, (823, 850), (853, 885))
    references = reference_pixels_by_percentile(oxygen, chromium, nickel, valid_element_fraction=0.2,
                                                metal_oxygen_percentile=30, oxide_oxygen_percentile=80,
                                                oxide_element_percentiles=(50, 40, 30, 20, 10, 0))

    def oxidised_fraction_of(half):               # every step after the raw counts, WITHOUT the PCA
        half = align_zero_loss_peaks(half, zero_loss_peak_energies_eV=drift["drift_model_eV"])
        half = half.copy_with_new_data(half.data, axes=calibrated.axes)          # the same energy axis
        return oxidised_fraction_map(half, "Cr-L2,3", references["metal"], references["oxide"],
                                     background_window_eV=(552, 571), fit_window_eV=(571, 592),
                                     valid_pixels=references["valid"])

    check = split_half_correlation(core_loss, oxidised_fraction_of, gain["counts_per_electron"],
                                   valid_pixels=references["valid"])
    print(check["r"])                             # 0.97: the map is far above its counting noise

    # Fourier-ratio deconvolution: needs the low-loss spectra with every ZLP at 0 eV, same pixels
    single = fourier_ratio_deconvolution(calibrated, align_zero_loss_peaks(low_loss), background_window_eV=(552, 571),
                                         end_energy_eV=696)
    # `single` is a spectrum image from 552 to 696 eV: the Cr-L2,3 edge without plural scattering

WHAT IT CALCULATES
  detector_gain_from_noise
    For Poisson-counted electrons recorded as x = g n (g counts per electron), variance(x) = g x
    mean(x): the photon-transfer (variance-to-mean) method (Janesick, Photon Transfer, SPIE Press
    2007). The difference of two NEIGHBOURING pixels along the fast scan axis removes the spectrum
    shape and the detector's fixed channel pattern, leaving only the noise, with variance 2 g mean.
    A CCD spreads each electron over a few channels, so the per-channel variance understates g; the
    power spectrum of the difference along energy divided by 2 x mean gives the variance-to-mean at
    each energy frequency, and its mean over frequency_band (0.05-0.15 cycles per channel: 1.7-5 eV
    at 0.25 eV per channel, the scale of white lines) is the gain. Channels in energy_window_eV, up
    to 20000 evenly spaced pixel pairs, a straight line removed from each pair, the noisiest 10 % of
    pairs dropped. This is the method (and these are the settings) of the IN625 paper's
    eels_validation.py (mstk.eels_checks.noise_gain).
  split_half_correlation
    The raw counts are converted to electrons (counts / counts_per_electron, rounded) and every
    electron is given at random to half A or half B (binomial thinning, p = 1/2): for Poisson data
    the two halves are independent measurements with half the dose (Frank & Al-Ali, Nature 256
    (1975) 376, for split-data resolution tests; here per counted electron). make_map is applied
    to each half and the Pearson correlation r of the two maps over valid_pixels is returned,
    leaving out pixels outside the clip_percentiles (1st-99th) of half A (single fit failures would
    otherwise decide r). r near 1: the map pattern is far above the counting noise; r near 0: it
    is noise. Same procedure as the IN625 paper (E3 in eels_validation.py).
  fourier_ratio_deconvolution
    Fourier-ratio method (Egerton, Williams & Sparrow, Proc. R. Soc. Lond. A 398 (1985) 395;
    Egerton, Electron Energy-Loss Spectroscopy in the Electron Microscope, 3rd ed., Springer
    2011, §4.3): J = core loss minus its power-law background (fitted over background_window_eV),
    from the start of that window up to end_energy_eV with a cosine taper over the last
    taper_width_eV; L = the same pixel's low-loss spectrum (ZLP at 0 eV), tapered over its last
    50 channels. Single scattering S = inverse FT[ FT(G) FT(J) / FT(L) ] x (total of L), where G
    is a Gaussian with the ZLP width (the "reconvolution" function that keeps the noise from
    exploding at high frequency). Both are zero-padded to a power of two longer than J + L, so
    nothing wraps around. Ported from the IN625 paper (mstk.eels_checks.fourier_ratio).

NOTES
  - Gain: use the RAW core-loss data (never aligned, binned or denoised: interpolation and
    averaging change the noise). Give the FAST scan axis: the one that is not
    zero_loss_drift(...)["slow_scan_axis"] (on the IN625 files "x", except SP 350 C: "y").
    The IN625 PEELS CCD gave 6.9-7.1 counts per electron. Give this number as counts_per_electron
    to tem_analyses.eels.edges and tem_analyses.eels.fine_structure.edge_jump_ratio for honest counting uncertainties.
  - Split halves must be made from the RAW counts with the right gain: the halves are thinned
    before alignment and binning, so make_map must contain every later step. With gain 1 on data
    in ADU the halves are correlated and r is too high (IN625 LP 350 C: 0.98 instead of 0.88).
    r checks the processing against counting noise only; it is not a repeat measurement (the
    specimen, drift and detector pattern are the same in both halves).
  - make_map receives a TEMData like spectrum_image (same axes and metadata) and must return a
    (y, x) map; with reference pixels chosen on the full data, both halves use the same pixels.
  - Fourier ratio: the low loss and the core loss must come from the same pixels (DualEELS), with
    the same channel width and the same binning. It assumes the spectrometer collected all
    scattering angles alike for both (true for DualEELS).
"""

import numpy as np
from scipy.signal import savgol_filter

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra
from tem_analyses.eels.background import _fit_power_law
from tem_analyses.eels.zero_loss_peak import zero_loss_peak_width
from tem_analyses.file_readers.tem_data import Axis

_LOW_LOSS_TAPER_CHANNELS = 50       # paper: the last 50 low-loss channels are tapered to 0
_HIGH_PASS_CHANNELS = 31            # Savitzky-Golay high-pass for the per-channel noise numbers
_FREQUENCY_BANDS = ((0.005, 0.05), (0.05, 0.15), (0.15, 0.3), (0.45, 0.5))   # cycles per channel


def detector_gain_from_noise(spectrum_image, fast_scan_axis="x", energy_window_eV=None, frequency_band=(0.05, 0.15),
                             maximum_pixel_pairs=20000):
    """Detector gain (counts per electron) of a RAW core-loss spectrum image from its own noise, as a dict:

      counts_per_electron            variance-to-mean ratio in frequency_band (the gain)
      mean_counts                    mean counts per channel of the pixel pairs used
      gain_by_frequency_band         {"0.005-0.05": ..., "0.05-0.15": ..., ...} the same for other bands
      per_channel_variance_over_mean, neighbour_channel_correlation   (after a 31-channel high-pass)

    fast_scan_axis:    "x" or "y": neighbouring pixels along it are compared.
    energy_window_eV:  (low, high) eV of the channels used; None = the middle half of the spectrum.
    """
    if spectrum_image.kind != "spectrum_image":
        raise ValueError(f"'{spectrum_image.title}' is a '{spectrum_image.kind}'; the gain needs a spectrum image.")
    if fast_scan_axis not in ("x", "y"):
        raise ValueError(f"fast_scan_axis must be 'x' or 'y', not '{fast_scan_axis}'.")
    energy = spectrum_image.get_axis("energy").calibrated_values()
    if energy_window_eV is None:
        first, last = energy.size // 4, 3 * energy.size // 4                    # middle half (paper: 512:1536 of 2048)
    else:
        inside = np.flatnonzero(channels_inside(energy, energy_window_eV, "energy_window_eV"))
        first, last = inside[0], inside[-1] + 1
    counts = np.asarray(spectrum_image.data)[:, :, first:last]

    # neighbouring pixels along the fast axis: their difference holds noise only, their mean the signal level
    if fast_scan_axis == "x":
        earlier, later = counts[:, :-1, :], counts[:, 1:, :]
    else:
        earlier, later = counts[:-1, :, :], counts[1:, :, :]
    number_of_pairs = earlier.shape[0] * earlier.shape[1]
    chosen = np.linspace(0, number_of_pairs - 1, min(maximum_pixel_pairs, number_of_pairs)).astype(int)
    earlier = earlier.reshape(number_of_pairs, -1)[chosen].astype(np.float64)
    later = later.reshape(number_of_pairs, -1)[chosen].astype(np.float64)
    difference, level = later - earlier, 0.5 * (later + earlier)
    del earlier, later

    # remove a straight line from every difference (slow changes of the beam current between the two pixels)
    channels = np.arange(difference.shape[1], dtype=float)
    design = np.vstack([np.ones_like(channels), channels]).T
    line_coefficients = np.linalg.lstsq(design, difference.T, rcond=None)[0]
    residual = difference - (design @ line_coefficients).T
    pair_noise = np.sqrt((residual ** 2).mean(axis=1))
    keep = pair_noise < np.percentile(pair_noise, 90)                       # drop the 10 % noisiest pairs
    residual, mean_counts = residual[keep], float(level[keep].mean())

    # power spectrum along energy (Hann window), averaged over the pairs; / (2 x mean) = variance-to-mean
    window = np.hanning(residual.shape[1])
    power = (np.abs(np.fft.rfft(residual * window[None, :], axis=1)) ** 2).mean(axis=0) / (window ** 2).sum()
    frequency = np.fft.rfftfreq(residual.shape[1])

    def band_gain(band):
        in_band = (frequency >= band[0]) & (frequency < band[1])
        return float(power[in_band].mean() / (2 * mean_counts))

    high_pass = difference[keep] - savgol_filter(difference[keep], _HIGH_PASS_CHANNELS, 2, axis=1)
    high_pass = high_pass[:, 20:-20]                                       # filter edges are less reliable
    variance = float(np.mean(high_pass ** 2))
    return {"counts_per_electron": band_gain(frequency_band), "mean_counts": mean_counts,
            "gain_by_frequency_band": {f"{low:g}-{high:g}": band_gain((low, high)) for low, high in _FREQUENCY_BANDS},
            "per_channel_variance_over_mean": variance / (2 * mean_counts),
            "neighbour_channel_correlation": float(np.mean(high_pass[:, :-1] * high_pass[:, 1:]) / variance)}


def split_half_correlation(spectrum_image, make_map, counts_per_electron, valid_pixels=None, seed=1,
                           clip_percentiles=(1, 99)):
    """Correlation of the maps made from two independent halves of the counts, as a dict:

      r                  Pearson r over valid pixels inside clip_percentiles of half A (see WHAT IT CALCULATES)
      r_unclipped        the same over all valid pixels
      number_of_pixels, number_of_pixels_unclipped
      map_a, map_b       the two half maps

    spectrum_image:       the RAW spectrum image (counts as recorded).
    make_map:             a function: half spectrum image (TEMData) -> (y, x) map.
    counts_per_electron:  detector gain, e.g. detector_gain_from_noise(...)["counts_per_electron"].
    """
    if spectrum_image.kind != "spectrum_image":
        raise ValueError(f"'{spectrum_image.title}' is a '{spectrum_image.kind}'; split halves need a spectrum image.")
    # Half A is made, mapped and dropped before half B is made, so only one extra copy is in memory at a time.
    # Both passes draw the same random numbers (same seed), so B is exactly "all electrons not in A".
    map_a = np.asarray(make_map(_thinned_half(spectrum_image, counts_per_electron, seed, "A")), dtype=float)
    map_b = np.asarray(make_map(_thinned_half(spectrum_image, counts_per_electron, seed, "B")), dtype=float)

    used = np.isfinite(map_a) & np.isfinite(map_b)
    if valid_pixels is not None:
        used &= np.asarray(valid_pixels, bool)
    result = {"map_a": map_a, "map_b": map_b, "number_of_pixels_unclipped": int(used.sum()),
              "r": np.nan, "r_unclipped": np.nan, "number_of_pixels": 0}
    if used.sum() <= 20:
        return result
    low, high = np.percentile(map_a[used], clip_percentiles)
    inside = used & (map_a >= low) & (map_a <= high) & (map_b >= low) & (map_b <= high)
    result["r_unclipped"] = float(np.corrcoef(map_a[used], map_b[used])[0, 1])
    result["number_of_pixels"] = int(inside.sum())
    if inside.sum() > 20:
        result["r"] = float(np.corrcoef(map_a[inside], map_b[inside])[0, 1])
    return result


def fourier_ratio_deconvolution(core_loss, low_loss, background_window_eV, end_energy_eV, taper_width_eV=20.0,
                                zero_loss_width_eV=None):
    """Single-scattering core-loss spectrum image (Fourier-ratio method, see WHAT IT CALCULATES).

    core_loss:             core-loss spectrum image (drift-corrected, calibrated, binned as wanted).
    low_loss:              low-loss spectrum image of the same pixels with every ZLP at 0 eV (align_zero_loss_peaks).
    background_window_eV:  (low, high) eV of the power-law background; the result starts at its low end.
    end_energy_eV:         the result ends here (keep it well above the edge you study).
    zero_loss_width_eV:    width (FWHM) of the reconvolution Gaussian; None = median ZLP width of low_loss.
    Returns a spectrum image (y, x, energy) from background_window_eV[0] to end_energy_eV.
    """
    energy, core_spectra, map_shape = energy_and_spectra(core_loss)
    low_energy, low_spectra, low_shape = energy_and_spectra(low_loss)
    if map_shape is None or low_shape is None or tuple(map_shape) != tuple(low_shape):
        raise ValueError("core_loss and low_loss must be spectrum images of the same pixels (same binning).")
    channel_width, low_channel_width = energy[1] - energy[0], low_energy[1] - low_energy[0]
    if abs(channel_width / low_channel_width - 1) > 0.05:
        raise ValueError(f"The channel widths differ ({channel_width:.4f} and {low_channel_width:.4f} eV); "
                         f"the Fourier ratio works channel by channel and needs the same spectrometer setting.")
    zero_channel = int(np.argmin(np.abs(low_energy)))                       # the ZLP sits here after alignment
    if zero_loss_width_eV is None:
        zero_loss_width_eV = float(np.nanmedian(zero_loss_peak_width(low_loss)))
    width_channels = zero_loss_width_eV / low_channel_width

    # J: the edge above its own power-law background, from the background window up to end_energy_eV
    first = int(np.searchsorted(energy, background_window_eV[0]))
    last = int(np.searchsorted(energy, end_energy_eV))
    segment_energy = energy[first:last]
    fit = _fit_power_law(energy, core_spectra, background_window_eV)
    background = np.exp(fit["log_amplitude"][:, None] + fit["slope"][:, None] * np.log(segment_energy)[None, :])
    taper = _cosine_taper(segment_energy, end_energy_eV - taper_width_eV, end_energy_eV)
    edge = np.nan_to_num(core_spectra[:, first:last] - background) * taper[None, :]

    # L: the low-loss spectra, tapered to 0 over their last channels so their end does not ring
    low = np.nan_to_num(low_spectra).astype(float)
    low[:, -_LOW_LOSS_TAPER_CHANNELS:] *= 0.5 * (1 + np.cos(np.pi * np.arange(_LOW_LOSS_TAPER_CHANNELS)
                                                            / _LOW_LOSS_TAPER_CHANNELS))[None, :]
    length = int(2 ** np.ceil(np.log2(edge.shape[1] + low.shape[1])))     # zero-padded: nothing wraps around
    gaussian = np.exp(-0.5 * ((np.arange(length) - zero_channel) / (width_channels / 2.3548)) ** 2)
    gaussian_transform = np.fft.rfft(gaussian / gaussian.sum())

    single = np.empty(edge.shape)
    for start in range(0, len(edge), 2048):                                 # pixel chunks keep memory small
        rows = slice(start, start + 2048)
        edge_transform = np.fft.rfft(edge[rows], length, axis=1)
        low_transform = np.fft.rfft(low[rows], length, axis=1)
        ratio = gaussian_transform[None, :] * edge_transform / low_transform       # FT(G) FT(J) / FT(L)
        single[rows] = np.fft.irfft(ratio, length, axis=1)[:, :edge.shape[1]] * low[rows].sum(axis=1)[:, None]

    energy_axis = Axis("energy", segment_energy.size, float(channel_width), float(segment_energy[0]), "eV")
    return core_loss.copy_with_new_data(single.reshape(*map_shape, -1).astype(np.float32),
                                        axes=[*core_loss.axes[:-1], energy_axis],
                                        title=f"{core_loss.title} (Fourier-ratio single scattering)")


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
def _thinned_half(spectrum_image, counts_per_electron, seed, which):
    """Half "A" or "B" of the electrons, back in the recorded units (x counts_per_electron), as a TEMData."""
    rng = np.random.default_rng(seed)
    counts = np.asarray(spectrum_image.data)
    half = np.empty(counts.shape, dtype=np.float32)
    for row in range(counts.shape[0]):                                   # one scan row at a time: little memory
        electrons = np.clip(np.rint(counts[row] / counts_per_electron), 0, None).astype(np.int64)
        in_a = rng.binomial(electrons, 0.5)
        half[row] = (in_a if which == "A" else electrons - in_a) * counts_per_electron
    return spectrum_image.copy_with_new_data(half, title=f"{spectrum_image.title} (split half {which})")


def _cosine_taper(energy, start_eV, end_eV):
    """1 below start_eV, falling as half a cosine to 0 at end_eV."""
    taper = np.ones(energy.size)
    falling = energy > start_eV
    taper[falling] = 0.5 * (1 + np.cos(np.pi * (energy[falling] - start_eV) / (end_eV - start_eV)))
    return taper
