"""
Specimen thickness from low-loss EELS: the relative thickness t/lambda by the
log-ratio method (one spectrum, or a map from a spectrum image), the inelastic
mean free path lambda from two published formulas, and t in nm.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.thickness import (mean_free_path_iakoubovskii, mean_free_path_malis, relative_thickness_log_ratio,
                                save_thickness_map_figure, thickness_map, thickness_nm)

    spectrum = read_dm(r"C:\\path\\to\\EELS_0341-center-point.dm4")       # one low-loss spectrum
    t_over_lambda = relative_thickness_log_ratio(spectrum)
    print(t_over_lambda)                                                 # 1.32

    settings = spectrum.metadata                                         # kV and angles read from the file
    mean_free_path = mean_free_path_iakoubovskii(settings["voltage_kV"], settings["convergence_semiangle_mrad"],
                                                 settings["collection_semiangle_mrad"], density_g_cm3=8.49)
    print(mean_free_path)                                                # 132.4 nm (brass, 300 kV, beta 39 mrad)
    print(mean_free_path_malis(settings["voltage_kV"], settings["collection_semiangle_mrad"],
                               atomic_fractions={"Cu": 0.70, "Zn": 0.30}))   # 93.4 nm
    print(thickness_nm(t_over_lambda, mean_free_path))                   # 175 nm

    spectrum_image = read_dm(r"C:\\path\\to\\STEM SI.dm4", dataset="EELS Spectrum Image")
    relative_map = thickness_map(spectrum_image)                         # t/lambda per pixel (NaN = no ZLP)
    save_thickness_map_figure(relative_map, spectrum_image, "results/relative_thickness")
    nm_map = thickness_map(spectrum_image, mean_free_path_nm=mean_free_path)
    save_thickness_map_figure(nm_map, spectrum_image, "results/thickness_nm", units="nm")

WHAT IT CALCULATES
  relative_thickness_log_ratio, thickness_map   (log-ratio method)
      t / lambda = ln( I_total / I_zero_loss )
    The electrons that lost no energy (zero-loss peak, I_zero_loss) fall off as exp(-t/lambda)
    with thickness t, while the total I_total stays the same, so the ratio gives t in units of
    the inelastic mean free path lambda (Egerton, Electron Energy-Loss Spectroscopy in the
    Electron Microscope, 3rd ed., Springer 2011, §5.1; Malis, Cheng & Egerton, J. Electron
    Microsc. Tech. 8 (1988) 193). I_zero_loss = counts from the start of the spectrum up to
    the first minimum after the zero-loss peak, where the peak meets the inelastic intensity
    (Egerton 2011, §5.1); the minimum is found in a 5-channel running mean, so a single noisy
    channel is not taken for it. Starting at the first channel keeps the far tails of the
    zero-loss electrons (spread by the detector) in I_zero_loss. I_total = counts of the
    whole recorded spectrum. Each pixel uses its own ZLP position, so a spectrum image does
    NOT need aligning first (use the spectrum image as recorded, not an aligned copy).
  mean_free_path_malis   (Malis, Cheng & Egerton 1988; Egerton 2011, §5.1)
      lambda = 106 F E0 / ( Em ln(2 beta E0 / Em) )            [nm; E0 in keV, beta in mrad]
      Em = 7.6 Z_eff^0.36 eV,   F = (1 + E0/1022) / (1 + E0/511)^2   (relativistic factor)
      Z_eff = sum(f_i Z_i^1.3) / sum(f_i Z_i^0.3)   with f_i the ATOMIC fractions
    E0 = beam energy (keV, = accelerating voltage in kV), beta = collection semi-angle.
  mean_free_path_iakoubovskii   (Iakoubovskii, Mitsuishi, Nakayama & Furuya, Microsc. Res.
    Tech. 71 (2008) 626, their density-based formula with the convergence/collection-angle term)
      1/lambda = 11 rho^0.3 / (200 F E0)
                 * ln[ (thetaC^2 / thetaE^2) * (a^2 + b^2 + 2 thetaE^2 + |a^2 - b^2|)
                                              / (a^2 + b^2 + 2 thetaC^2 + |a^2 - b^2|) ]
      thetaE = 5.5 rho^0.3 / (F E0) mrad,  thetaC = 20 mrad,  a = alpha (convergence),
      b = beta (collection) in mrad, rho = density in g/cm^3, lambda in nm.
  thickness_nm:  t = (t / lambda) * lambda.

NOTES
  - The thickness is measured along the beam. For the foil thickness of a tilted specimen
    multiply by cos(tilt) (stage tilt in spectrum.metadata["stage_alpha_tilt_deg"]).
  - The two formulas for lambda can differ by tens of %: for the brass data above (300 kV,
    alpha 30, beta 39 mrad) Malis gives 93 nm and Iakoubovskii 132 nm. Malis et al. ignore the
    convergence angle and were tested at small collection angles; Iakoubovskii et al. include
    both angles. Quote which one you used; if you know the thickness somewhere (e.g. from
    convergent-beam diffraction), use it to check lambda.
  - The spectrum must reach well past the plasmon region: counts beyond the recorded range
    are missing from I_total, so a short spectrum gives too small a t/lambda. For the brass
    spectrum above (t/lambda 1.32 with the full range to 554 eV), stopping I_total at 100 eV
    gives 0.93, at 200 eV 1.16, at 400 eV 1.30. Record the low-loss spectrum to several
    hundred eV when thickness matters.
  - Very thick areas (t/lambda above roughly 4): the zero-loss peak is tiny and the result
    is uncertain. Pixels with no recognisable zero-loss peak (no beam, or far too thick)
    give NaN; see tem_analyses.eels.zero_loss_peak.
  - If the spectrum has no clear minimum after the ZLP, give zero_loss_end_above_peak_eV
    (e.g. 3.0: the zero-loss integral stops 3 eV above the peak maximum).
  - Gatan DigitalMicrograph's "log-ratio" uses another zero-loss model ("reflected tail"),
    so its t/lambda differs slightly: on the brass data of the example this code gives
    values 1.0-1.3 % (about 0.016) lower than Gatan, for single spectra and pixel by pixel.
"""

import numpy as np

from tem_analyses.eels._spectrum_arrays import energy_and_spectra
from tem_analyses.eels.zero_loss_peak import _peak_position_in_channels, _search_channels
from tem_analyses.shared_figures.figures import save_map_figure

RUNNING_MEAN_CHANNELS = 5          # smoothing used only to find the minimum after the zero-loss peak

ELEMENT_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
                   "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy "
                   "Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()


def relative_thickness_log_ratio(spectrum, search_range_eV=None, zero_loss_end_above_peak_eV=None):
    """Relative thickness t/lambda of one low-loss spectrum (log-ratio method).

    search_range_eV:              where to look for the zero-loss peak; None = everywhere.
    zero_loss_end_above_peak_eV:  stop the zero-loss integral this many eV above the peak;
                                  None = at the first minimum after the peak.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum)      # also checks that this is EELS data
    if map_shape is not None:
        raise ValueError(f"'{spectrum.title}' is a spectrum image; use thickness_map for it.")
    return _log_ratio_of_one_spectrum(energy, spectra[0], search_range_eV, zero_loss_end_above_peak_eV)


def thickness_map(spectrum_image, mean_free_path_nm=None, search_range_eV=None, zero_loss_end_above_peak_eV=None):
    """(y, x) map of t/lambda, or of t in nm when mean_free_path_nm is given. NaN where no ZLP was found.

    Use the spectrum image as recorded (no alignment needed). The other two settings are as in
    relative_thickness_log_ratio and apply to every pixel.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)   # also checks that this is EELS data
    if map_shape is None:
        raise ValueError(f"'{spectrum_image.title}' is a single spectrum; use relative_thickness_log_ratio for it.")
    values = [_log_ratio_of_one_spectrum(energy, counts, search_range_eV, zero_loss_end_above_peak_eV)
              for counts in spectra]
    t_over_lambda = np.array(values).reshape(map_shape)
    if mean_free_path_nm is None:
        return t_over_lambda
    return thickness_nm(t_over_lambda, mean_free_path_nm)


def thickness_nm(t_over_lambda, mean_free_path_nm):
    """Thickness in nm = (t/lambda) * lambda. Works for one number or a whole map."""
    return np.asarray(t_over_lambda, dtype=float) * mean_free_path_nm


def mean_free_path_malis(voltage_kV, collection_semiangle_mrad, atomic_fractions):
    """Inelastic mean free path (nm), Malis, Cheng & Egerton (1988).

    voltage_kV:                 accelerating voltage (kV), e.g. spectrum.metadata["voltage_kV"].
    collection_semiangle_mrad:  spectrometer collection semi-angle beta (mrad).
    atomic_fractions:           e.g. {"Cu": 0.70, "Zn": 0.30} (atomic, not weight, fractions; need not add up to 1).
    """
    mean_energy_loss_eV = 7.6 * effective_atomic_number(atomic_fractions) ** 0.36      # Em
    beam_energy_keV = voltage_kV
    return (106 * _relativistic_factor(beam_energy_keV) * beam_energy_keV
            / (mean_energy_loss_eV * np.log(2 * collection_semiangle_mrad * beam_energy_keV / mean_energy_loss_eV)))


def effective_atomic_number(atomic_fractions):
    """Z_eff = sum(f Z^1.3) / sum(f Z^0.3) for a compound or alloy (Malis et al. 1988), f = atomic fractions."""
    numerator, denominator = 0.0, 0.0
    for element, fraction in atomic_fractions.items():
        if isinstance(element, str) and element not in ELEMENT_SYMBOLS:
            raise ValueError(f"Unknown element symbol '{element}'; write it like 'Cu' or 'Zn'.")
        z = ELEMENT_SYMBOLS.index(element) + 1 if isinstance(element, str) else int(element)   # atomic number
        numerator += fraction * z ** 1.3
        denominator += fraction * z ** 0.3
    return numerator / denominator


def mean_free_path_iakoubovskii(voltage_kV, convergence_semiangle_mrad, collection_semiangle_mrad, density_g_cm3):
    """Inelastic mean free path (nm), Iakoubovskii et al. (2008), from the density and both semi-angles.

    voltage_kV (kV), convergence_semiangle_mrad = alpha and collection_semiangle_mrad = beta (mrad),
    density_g_cm3 = density of the specimen (g/cm^3), e.g. 8.49 for alpha-brass.
    """
    beam_energy_keV = voltage_kV
    f_e0 = _relativistic_factor(beam_energy_keV) * beam_energy_keV
    theta_e = 5.5 * density_g_cm3 ** 0.3 / f_e0           # characteristic angle (mrad)
    theta_c = 20.0                                        # cut-off angle (mrad)
    alpha2, beta2 = convergence_semiangle_mrad ** 2, collection_semiangle_mrad ** 2
    angle_term = ((alpha2 + beta2 + 2 * theta_e ** 2 + abs(alpha2 - beta2))
                  / (alpha2 + beta2 + 2 * theta_c ** 2 + abs(alpha2 - beta2)))
    inverse_mean_free_path = (11 * density_g_cm3 ** 0.3 / (200 * f_e0)
                              * np.log(theta_c ** 2 / theta_e ** 2 * angle_term))
    return 1.0 / inverse_mean_free_path


def save_thickness_map_figure(thickness, spectrum_image, path, units="t/lambda", title=None, value_limits=None):
    """Save a thickness map (from thickness_map) as a journal-ready figure (PNG + TIFF) with scale bar.

    units:         "t/lambda" (relative thickness) or "nm".
    value_limits:  (low, high) of the colour scale; None = 0.5 and 99.5 percentiles.
    """
    labels = {"t/lambda": "Relative thickness t/λ", "nm": "Thickness (nm)"}
    if units not in labels:
        raise ValueError(f"units must be 't/lambda' or 'nm', not '{units}'.")
    x_axis = spectrum_image.get_axis("x")
    return save_map_figure(thickness, path, x_axis.scale, x_axis.units, colorbar_label=labels[units],
                           title=title, value_limits=value_limits)


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
def _relativistic_factor(beam_energy_keV):
    """F = (1 + E0/1022) / (1 + E0/511)^2 with E0 in keV (Malis et al. 1988; Egerton 2011, §5.1)."""
    return (1 + beam_energy_keV / 1022) / (1 + beam_energy_keV / 511) ** 2


def _log_ratio_of_one_spectrum(energy, counts, search_range_eV, zero_loss_end_above_peak_eV):
    """t/lambda = ln(I_total / I_zero_loss) of one spectrum; NaN when it cannot be measured."""
    first, last = _search_channels(energy, search_range_eV)
    top, position = _peak_position_in_channels(counts, first, last, energy[1] - energy[0])
    if not np.isfinite(position):
        return np.nan
    if zero_loss_end_above_peak_eV is None:
        end = _first_minimum_after_peak(counts, top)
    else:
        peak_energy = energy[0] + position * (energy[1] - energy[0])
        end = np.flatnonzero(energy <= peak_energy + zero_loss_end_above_peak_eV)[-1]
    if end is None:
        return np.nan
    zero_loss = counts[:end + 1].sum(dtype=float)
    total = counts.sum(dtype=float)
    if zero_loss <= 0 or total <= 0:          # no counts: the logarithm has no meaning
        return np.nan
    return float(np.log(total / zero_loss))


def _first_minimum_after_peak(counts, top):
    """Channel of the first minimum after the peak at channel `top`, in a 5-channel running mean; None if none."""
    running_mean = np.convolve(counts, np.ones(RUNNING_MEAN_CHANNELS) / RUNNING_MEAN_CHANNELS, mode="same")
    half = RUNNING_MEAN_CHANNELS // 2
    for channel in range(top + 1, len(counts) - half - 1):   # stay clear of the incomplete averages at the end
        if running_mean[channel + 1] >= running_mean[channel]:
            return channel
    return None
