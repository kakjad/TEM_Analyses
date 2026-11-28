"""
The smooth background under an EELS ionisation edge, modelled as a power law
A * E^-r, fitted just before the edge and extrapolated under it.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.background import fit_power_law_background, subtract_power_law_background

    core_loss = read_dm(r"C:\\path\\to\\STEM SI- raw.dm4", dataset="EELS HL SI")       # a spectrum image

    # whole-area spectrum: add up all pixels (numpy's nansum skips NaN, e.g. after aligning)
    whole_area = core_loss.copy_with_new_data(np.nansum(core_loss.data, axis=(0, 1)),
                                              axes=[core_loss.get_axis("energy")], kind="spectrum")

    amplitude, exponent = fit_power_law_background(whole_area, fit_range_eV=(800, 845))   # before Ni-L2,3
    print(exponent)                                     # r, typically 2 to 6
    net = subtract_power_law_background(whole_area, fit_range_eV=(800, 845))
    # net.data: counts minus background from 800 eV upwards; NaN below 800 eV

    amplitude_map, exponent_map = fit_power_law_background(core_loss, fit_range_eV=(800, 845))   # per pixel

WHAT IT CALCULATES
  Well above the plasmon region, the background under an edge (the tails of all lower-energy
  losses) falls with energy loss E roughly as A * E^-r (Egerton, Electron Energy-Loss
  Spectroscopy in the Electron Microscope, 3rd ed., Springer 2011, §4.4). Taking logarithms
  gives a straight line, ln(counts) = ln(A) - r * ln(E), so A and r are found by an ordinary
  least-squares straight-line fit of ln(counts) against ln(E) over the fit range (the pre-edge
  window), as described there. The fitted line is then extrapolated under the edge.

NOTES
  - The fit range must lie BELOW the edge onset, ending a few eV before it, and contain
    no other edge. A longer fit range gives a steadier extrapolation.
  - Channels with zero or negative counts (possible after dark subtraction) have no
    logarithm; they are left out of the fit. A pixel with fewer than 3 usable channels
    in the fit range gets NaN.
  - With very few counts per channel the log-log fit is biased (the average of ln(counts)
    is lower than ln of the average), so the background comes out low and an edge signal
    high: in a synthetic test with ~50 counts per channel in the fit window the edge signal
    was 3.5 % too high (0.35 of its uncertainty); with ~1400 counts per channel, 0.1 %. Add
    pixels together (binning) first if counts are low.
  - subtract_power_law_background returns NaN below the start of the fit range: the power
    law is not a model of the spectrum there.
"""

import numpy as np

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra, shape_like_input


def fit_power_law_background(spectrum, fit_range_eV):
    """(A, r) of the background A * E^-r fitted over fit_range_eV = (low, high) in eV.

    Single spectrum: two numbers. Spectrum image: two (y, x) maps.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum)
    fit = _fit_power_law(energy, spectra, fit_range_eV)
    amplitude = np.exp(fit["log_amplitude"])
    exponent = -fit["slope"]
    return shape_like_input(amplitude, map_shape), shape_like_input(exponent, map_shape)


def subtract_power_law_background(spectrum, fit_range_eV):
    """A new TEMData: counts minus the fitted power-law background, from the start of fit_range_eV upwards.

    Channels below the fit range are NaN (no background model there).
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum)
    fit = _fit_power_law(energy, spectra, fit_range_eV)
    modelled = energy >= fit_range_eV[0]
    log_energy = np.log(energy[modelled])
    background = np.exp(fit["log_amplitude"][:, None] + fit["slope"][:, None] * log_energy[None, :])
    net = np.full(spectra.shape, np.nan)
    net[:, modelled] = spectra[:, modelled] - background
    return spectrum.copy_with_new_data(net.reshape(spectrum.shape),
                                       title=f"{spectrum.title} (power-law background subtracted)")


# ------------------------------------------------------------------------------
# the fit itself (also used by tem_analyses.eels.edges, which needs its uncertainty)
# ------------------------------------------------------------------------------
def _fit_power_law(energy, spectra, fit_range_eV):
    """Straight-line least-squares fit of ln(counts) against ln(E), one fit per row of `spectra`.

    Returns a dict of arrays (one value per spectrum):
      log_amplitude, slope           ln(A) and -r
      log_amplitude_variance, slope_variance, covariance
                                     their counting-statistics (co)variances (used by tem_analyses.eels.edges)
    """
    if fit_range_eV[0] <= 0:
        raise ValueError(f"fit_range_eV {fit_range_eV}: a power law needs positive energy losses.")
    inside = channels_inside(energy, fit_range_eV, "fit_range_eV")
    x = np.log(energy[inside])                                   # ln(E), same for every spectrum
    counts = spectra[:, inside].astype(float)                     # (spectra, channels)
    usable = counts > 0                                           # ln(counts) exists only for counts > 0
    weight = usable.astype(float)                                 # 1 = channel used, 0 = left out
    y = np.log(np.where(usable, counts, 1.0))                     # ln(counts); 1.0 is a placeholder (weight 0)

    # the textbook straight-line fit y = intercept + slope * x, written as sums so that
    # every spectrum (row) is fitted at once, each with its own usable channels
    n = weight.sum(axis=1)
    sum_x = (weight * x).sum(axis=1)
    sum_xx = (weight * x * x).sum(axis=1)
    sum_y = (weight * y).sum(axis=1)
    sum_xy = (weight * x * y).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        determinant = n * sum_xx - sum_x ** 2
        slope = (n * sum_xy - sum_x * sum_y) / determinant
        intercept = (sum_xx * sum_y - sum_x * sum_xy) / determinant

        # Uncertainty. Both results are weighted sums of the y values:
        #   slope = sum(c_i * y_i),  intercept = sum(d_i * y_i)
        # A channel with N counts has a Poisson variance N, so ln(N) has a variance of about 1/N.
        c = weight * (n[:, None] * x[None, :] - sum_x[:, None]) / determinant[:, None]
        d = weight * (sum_xx[:, None] - sum_x[:, None] * x[None, :]) / determinant[:, None]
        variance_of_y = np.where(usable, 1.0 / np.where(usable, counts, 1.0), 0.0)
        slope_variance = (c * c * variance_of_y).sum(axis=1)
        intercept_variance = (d * d * variance_of_y).sum(axis=1)
        covariance = (c * d * variance_of_y).sum(axis=1)

    too_few = n < 3
    for values in (slope, intercept, slope_variance, intercept_variance, covariance):
        values[too_few] = np.nan
    return {"log_amplitude": intercept, "slope": slope, "log_amplitude_variance": intercept_variance,
            "slope_variance": slope_variance, "covariance": covariance}
