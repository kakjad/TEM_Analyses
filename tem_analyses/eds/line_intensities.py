"""
Net X-ray line intensities from EDS spectra and spectrum images, by the window
method: the counts in a window around a line, minus the background under it,
which is estimated from two windows, one on each side of the line.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eds folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps, line_intensity, save_element_maps_figure

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    EDS_FILE = DATA_DIR / "STEM map.emd"
    ELEMENTS = ["Ni", "Cr", "Mo", "Nb", "Fe", "O", "C", "Si", "Pt"]    # everything in your sample
    LINES = ["Ni_Ka", "Cr_Ka", "Fe_Ka", "Mo_Ka", "Nb_Ka", "O_Ka", "Si_Ka", "Pt_La"]

    # one spectrum: here the sum over the whole map, as Velox stores it
    spectrum = read_emd(EDS_FILE, detector="EDS (spectrum)")
    nickel = line_intensity(spectrum, "Ni_Ka", elements_in_sample=ELEMENTS)
    print(nickel["net_counts"], "+/-", nickel["net_counts_error"])
    print(nickel["peak_window_eV"], nickel["background_windows_eV"], nickel["overlapping_lines"])

    # one map per line, from the spectrum image (keep_on_disk=True: the cube is 1.3 GB)
    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, LINES, elements_in_sample=ELEMENTS)
    print(maps["Ni_Ka"].data)                 # net counts in every pixel (a 2-D numpy array)
    save_element_maps_figure(maps, "results/element_maps", smoothing_size_px=3)

WHAT IT CALCULATES (the window method, D. B. Williams and C. B. Carter,
Transmission Electron Microscopy, 2nd ed., Springer 2009, ch. 34 (peak overlaps)
and ch. 35 (background subtraction and peak integration))
  1. Detector resolution at the line energy E (full width at half maximum):
         FWHM(E) = sqrt( FWHM_Mn^2 + 2.5 eV x (E - E_Mn) )
     with FWHM_Mn the resolution at Mn K-alpha (E_Mn = 5895 eV); C. E. Fiori and
     D. E. Newbury, Scanning Electron Microscopy 1978/I, 401, also in J. I. Goldstein
     et al., Scanning Electron Microscopy and X-Ray Microanalysis, 4th ed., Springer 2018.
     The 2.5 eV comes from the counting statistics of silicon detectors.
     K-alpha peaks hold two lines, K-alpha1 and K-alpha2 (2 : 1, tem_analyses/eds/xray_lines.py);
     when these are far apart (Nb, Mo, Ag, Sn: 95-230 eV) the peak is wider than one
     line. Its width is then taken from the spread of the two lines:
         FWHM_peak = sqrt( FWHM(E)^2 + 8 ln2 x (2/9) x (E_Ka1 - E_Ka2)^2 )
     (two Gaussians in the ratio 2 : 1 have the variance sigma^2 + (2/9) x spacing^2).
     For Ti to Ga this widens the peak by less than 2 %; Nb 12 %, Mo 14 %.
  2. Peak window: centred on the line, 1.2 x FWHM wide. For a Gaussian peak on a
     flat background this width gives the best ratio of peak counts to background
     noise (the optimum is 1.19 x FWHM); the window holds 84 % of the peak's counts
     (84 +/- 1.5 %, as the window edges snap to whole channels).
  3. Background windows: one on each side, from 1.5 to 2.5 x FWHM away from the
     line, so that the peak itself puts less than 0.03 % of its counts into them.
  4. Background under the peak: a straight line through the mean counts per channel
     of the two background windows (each at its mean energy), summed over the
     channels of the peak window.
  5. net counts = counts in the peak window - background. Its error (one standard
     deviation, from counting statistics, i.e. Poisson noise) is
     sqrt(counts in the peak window + variance of the background estimate).
  A channel belongs to a window when its energy (the energy axis value) lies inside.

  Overlaps: a line of another element (of those in elements_in_sample) closer than
  one FWHM to the peak window or to a background window puts about 1 % or more of
  its counts into that window. Such lines are listed in "overlapping_lines" and
  reported as a warning; the net counts are then biased (peak window: too high;
  background window: too low). Then fit the overlapping peaks together (e.g. with
  Gaussians), use another line of the element, or choose windows by hand
  (peak_window_ev, background_windows_ev). Lines of the same element (e.g. Si K-beta
  next to Si K-alpha) are not reported: they grow with the same element, so they
  only change the k-factor, which must be measured with the same windows anyway.

NOTES
  - The net counts are only the part of the peak inside the window (84 % of it for
    the default width). That is fine for Cliff-Lorimer quantification as long as the
    k-factors were measured with the same windows; see cliff_lorimer.py.
  - The straight-line background is a good approximation above about 2 keV. At low
    energy (C, N, O K lines; L lines of Ti to Zn) and next to absorption edges, the
    background is curved and the net counts are less accurate: for a background of
    the shape (E0 - E) / E (Kramers' law, H. A. Kramers, Phil. Mag. 46 (1923) 836)
    the straight line misses by 0.1 % of the background under the peak at Ni K-alpha,
    1 % at Si K-alpha, 5 % at O K-alpha and 15 % at C K-alpha.
  - Velox starts counting at about 150 eV (BeginEnergy in its record): background
    windows below that see no counts. For C K-alpha (277 eV) the left background window
    (about 145-200 eV) sits just above that edge: check it, or set the windows by hand.
  - detector_resolution_ev: modern silicon-drift detectors have 121-136 eV at Mn
    K-alpha; measure yours as the FWHM of a strong isolated peak in your own summed
    spectrum (e.g. Ni K-alpha) and convert it with the formula in 1. (For the Super-X
    detector of the IN625 test data, the measured K-alpha widths from Al to Mo agree with
    130 eV within 3 %.)
  - Maps from single pixels are noisy (often only a few counts per line). Sum pixels
    over a region for composition; smooth (smoothing_size_px) only for display.
  - Spectrum of a region of a spectrum image: sum its pixels and wrap it as a spectrum,
        region = spectrum_image.data[100:200, 50:80].sum(axis=(0, 1))
        spectrum = spectrum_image.copy_with_new_data(region, axes=[spectrum_image.get_axis("energy")],
                                                     kind="spectrum")
"""

import warnings

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import ndimage

from tem_analyses.eds.xray_lines import K_ALPHA_1_AND_2_EV, XRAY_LINE_ENERGIES_KEV, element_of_line
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import NO_DATA_GREY, PANEL_SIZE_IN, VALUE_COLORMAP, apply_journal_style

MN_K_ALPHA_EV = XRAY_LINE_ENERGIES_KEV["Mn_Ka"] * 1000     # reference energy of the detector resolution
RESOLUTION_SLOPE_EV = 2.5                                   # the 2.5 eV of the resolution formula
BACKGROUND_WINDOW_START_FWHM = 1.5                          # background windows start 1.5 FWHM from the line ...
BACKGROUND_WINDOW_END_FWHM = 2.5                            # ... and end 2.5 FWHM from it
GREEK_LINE_LETTERS = {"a": "\u03b1", "b": "\u03b2", "g": "\u03b3"}   # for figure labels: Ka -> K-alpha


def detector_fwhm_ev(energy_ev, detector_resolution_ev=130.0):
    """Detector resolution (FWHM, eV) at energy_ev, from the resolution at Mn K-alpha (Fiori and Newbury 1978)."""
    return np.sqrt(detector_resolution_ev ** 2 + RESOLUTION_SLOPE_EV * (energy_ev - MN_K_ALPHA_EV))


def _peak_fwhm_ev(line, detector_resolution_ev):
    """Width (FWHM, eV) of a line's peak: the detector resolution, for K-alpha widened by the K-alpha1/2 spacing."""
    fwhm = detector_fwhm_ev(XRAY_LINE_ENERGIES_KEV[line] * 1000, detector_resolution_ev)
    element = element_of_line(line)
    if line.endswith("_Ka") and element in K_ALPHA_1_AND_2_EV:
        k_alpha_1, k_alpha_2 = K_ALPHA_1_AND_2_EV[element]
        # two Gaussians in the ratio 2 : 1, `spacing` apart, have the variance sigma^2 + (2/9) spacing^2;
        # FWHM^2 = 8 ln2 x variance
        fwhm = np.sqrt(fwhm ** 2 + 8 * np.log(2) * (2 / 9) * (k_alpha_1 - k_alpha_2) ** 2)
    return float(fwhm)


def line_intensity(spectrum, line, detector_resolution_ev=130.0, window_width_fwhm=1.2,
                   peak_window_ev=None, background_windows_ev=None, elements_in_sample=None):
    """Net counts of one X-ray line in a spectrum (window method; see the top of this file).

    spectrum:                TEMData of kind "spectrum" (energy axis in eV).
    line:                    e.g. "Ni_Ka" (names in tem_analyses/eds/xray_lines.py).
    detector_resolution_ev:  detector FWHM at Mn K-alpha (eV).
    window_width_fwhm:       width of the peak window, in FWHM of the peak (returned as fwhm_eV).
    peak_window_ev:          (low, high) in eV, to set the peak window by hand.
    background_windows_ev:   ((low, high), (low, high)) in eV, to set the background windows by hand.
    elements_in_sample:      e.g. ["Ni", "Cr", "O"]: only lines of these elements are checked for
                             overlaps. None = every element in XRAY_LINE_ENERGIES_KEV.

    Returns a dict: line, line_energy_eV, fwhm_eV, peak_window_eV, background_windows_eV,
    gross_counts, background_counts, net_counts, net_counts_error, overlapping_lines.
    """
    if len(spectrum.axes) != 1:
        raise ValueError(f"line_intensity needs one spectrum; got kind '{spectrum.kind}' with shape "
                         f"{spectrum.shape}. For a spectrum image use element_maps.")
    energies = _energy_values(spectrum)
    windows = _line_windows(line, energies, detector_resolution_ev, window_width_fwhm,
                            peak_window_ev, background_windows_ev)
    sums = _window_sums(spectrum.data, energies, windows)
    gross, left, right = _compute_now(sums)
    gross_counts, background, net, error = _net_counts(gross, left, right, energies, windows)
    overlaps = _overlapping_lines(line, windows, detector_resolution_ev, elements_in_sample)
    _warn_about_overlaps(line, overlaps, elements_in_sample)
    return {"line": line,
            "line_energy_eV": windows["line_energy_ev"],
            "fwhm_eV": windows["fwhm_ev"],
            "peak_window_eV": windows["peak"],
            "background_windows_eV": windows["background"],
            "gross_counts": float(gross_counts),
            "background_counts": float(background),
            "net_counts": float(net),
            "net_counts_error": float(error),
            "overlapping_lines": overlaps}


def element_maps(spectrum_image, lines, detector_resolution_ev=130.0, window_width_fwhm=1.2,
                 peak_windows_ev=None, background_windows_ev=None, elements_in_sample=None):
    """One map of net counts per X-ray line, every pixel done at once (window method).

    spectrum_image:   TEMData of kind "spectrum_image" (y, x, energy); its data may be a dask
                      array (read with keep_on_disk=True): the file is then read once, for all lines.
    lines:            e.g. ["Ni_Ka", "Cr_Ka", "O_Ka"].
    peak_windows_ev, background_windows_ev:  dicts {line: windows} to set some windows by hand
                      (same form as in line_intensity); other lines get the automatic windows.
    The other settings are those of line_intensity.

    Returns {line: TEMData image of net counts}; .data of each is a 2-D numpy array.
    """
    if spectrum_image.kind != "spectrum_image":
        raise ValueError(f"element_maps needs a spectrum image (y, x, energy); got kind '{spectrum_image.kind}'.")
    energies = _energy_values(spectrum_image)
    peak_windows_ev = peak_windows_ev or {}
    background_windows_ev = background_windows_ev or {}

    # windows of every line, and the (still lazy) window sums of every pixel
    all_windows, all_sums = {}, []
    for line in lines:
        all_windows[line] = _line_windows(line, energies, detector_resolution_ev, window_width_fwhm,
                                          peak_windows_ev.get(line), background_windows_ev.get(line))
        all_sums.extend(_window_sums(spectrum_image.data, energies, all_windows[line]))
    all_sums = _compute_now(all_sums)                   # reads the data (once, for all lines)

    maps = {}
    for number, line in enumerate(lines):
        gross, left, right = all_sums[3 * number: 3 * number + 3]
        net = _net_counts(gross, left, right, energies, all_windows[line])[2]
        maps[line] = spectrum_image.copy_with_new_data(net, axes=spectrum_image.axes[:2], kind="image",
                                                       title=f"{line} net counts")
        overlaps = _overlapping_lines(line, all_windows[line], detector_resolution_ev, elements_in_sample)
        _warn_about_overlaps(line, overlaps, elements_in_sample)
    return maps


def save_element_maps_figure(maps, path, smoothing_size_px=1, columns=3):
    """Save the maps from element_maps as one journal-ready figure (PNG + TIFF), one panel per line.

    smoothing_size_px:  1 = the raw counts; 3 = each pixel shows the mean of the 3 x 3 pixels
                        around it (like Velox's 3 x 3 mean filter). For display only.
    columns:            number of panels side by side.
    Returns the list of files written.
    """
    apply_journal_style()
    lines = list(maps)
    columns = min(columns, len(lines))
    rows = int(np.ceil(len(lines) / columns))
    n_rows_px, n_cols_px = maps[lines[0]].shape
    panel_height_in = PANEL_SIZE_IN * n_rows_px / n_cols_px
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(columns * (PANEL_SIZE_IN + 1.3), rows * (panel_height_in + 0.7)))
    colorbar_label = "Net intensity (counts)"
    if smoothing_size_px > 1:
        colorbar_label = f"Net intensity (counts, {smoothing_size_px} x {smoothing_size_px} mean)"

    for ax, line in zip(axes.flat, lines):
        element_map = maps[line]
        values = np.asarray(element_map.data, dtype=float)
        if smoothing_size_px > 1:
            values = ndimage.uniform_filter(values, size=smoothing_size_px, mode="nearest")
        pixel_size, pixel_units = element_map.pixel_size
        width, height = values.shape[1] * pixel_size, values.shape[0] * pixel_size
        finite = values[np.isfinite(values)]
        low, high = np.percentile(finite, [0.5, 99.5]) if finite.size else (0, 1)
        colormap = plt.get_cmap(VALUE_COLORMAP).with_extremes(bad=NO_DATA_GREY)     # NaN pixels light grey
        picture = ax.imshow(values, cmap=colormap, vmin=low, vmax=high, extent=[0, width, height, 0],
                            interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.minorticks_off()
        ax.set_title(_line_label(line))
        add_scale_bar(ax, width, pixel_units)
        colorbar_axes = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.12)
        colorbar = fig.colorbar(picture, cax=colorbar_axes)
        colorbar.set_label(colorbar_label)
        colorbar.ax.tick_params(direction="in", which="both")
    for ax in list(axes.flat)[len(lines):]:            # empty panels of the last row
        ax.set_visible(False)
    fig.subplots_adjust(wspace=0.45, hspace=0.25)
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _line_label(line):
    """Figure label of a line name: "Ni_Ka" -> "Ni Kα", "Mo_Lb2" -> "Mo Lβ2"."""
    element, name = line.split("_")
    shell, rest = name[0], name[1:]
    if rest[:1] in GREEK_LINE_LETTERS:
        rest = GREEK_LINE_LETTERS[rest[0]] + rest[1:]
    return f"{element} {shell}{rest}"


def _energy_values(data):
    """The energy (eV) of every channel, from the TEMData energy axis."""
    axis = data.get_axis("energy")
    if axis.units != "eV":
        raise ValueError(f"The energy axis is in '{axis.units}', not eV; read the file with a reader of this package.")
    return axis.calibrated_values()


def _line_windows(line, energies, detector_resolution_ev, window_width_fwhm, peak_window_ev, background_windows_ev):
    """Energy limits (eV) of the peak window and the two background windows of one line."""
    if line not in XRAY_LINE_ENERGIES_KEV:
        raise KeyError(f"Unknown line '{line}'. Lines of this element: "
                       f"{[name for name in XRAY_LINE_ENERGIES_KEV if element_of_line(name) == element_of_line(line)]}")
    line_energy = XRAY_LINE_ENERGIES_KEV[line] * 1000
    fwhm = _peak_fwhm_ev(line, detector_resolution_ev)
    if peak_window_ev is None:
        half_width = window_width_fwhm * fwhm / 2
        peak_window_ev = (line_energy - half_width, line_energy + half_width)
    if background_windows_ev is None:
        start, end = BACKGROUND_WINDOW_START_FWHM * fwhm, BACKGROUND_WINDOW_END_FWHM * fwhm
        background_windows_ev = ((line_energy - end, line_energy - start), (line_energy + start, line_energy + end))
    windows = {"line_energy_ev": line_energy, "fwhm_ev": fwhm,
               "peak": tuple(float(value) for value in peak_window_ev),
               "background": tuple(tuple(float(value) for value in window) for window in background_windows_ev)}
    for window in (windows["peak"], *windows["background"]):
        if window[0] < energies[0] or window[1] > energies[-1]:
            raise ValueError(f"{line}: the window {window[0]:.0f}-{window[1]:.0f} eV reaches outside the spectrum "
                             f"({energies[0]:.0f}-{energies[-1]:.0f} eV). Set the windows by hand.")
        if _channels_in(energies, window).stop - _channels_in(energies, window).start < 1:
            raise ValueError(f"{line}: the window {window[0]:.1f}-{window[1]:.1f} eV holds no channel.")
    return windows


def _channels_in(energies, window):
    """The channels whose energy lies inside window = (low, high), as a slice (the energy axis is sorted)."""
    first = int(np.searchsorted(energies, window[0], side="left"))
    last = int(np.searchsorted(energies, window[1], side="right"))
    return slice(first, last)


def _window_sums(data, energies, windows):
    """[counts in the peak window, in the left and in the right background window], summed over channels.

    Works for one spectrum (1-D) and for spectrum images (sums every pixel); dask arrays stay lazy.
    """
    left_window, right_window = windows["background"]
    return [data[..., _channels_in(energies, window)].sum(axis=-1, dtype=np.float64)
            for window in (windows["peak"], left_window, right_window)]


def _net_counts(gross, left, right, energies, windows):
    """(gross, background, net counts, error of the net counts) from the three window sums."""
    peak_channels = _channels_in(energies, windows["peak"])
    left_channels, right_channels = (_channels_in(energies, window) for window in windows["background"])
    n_peak = peak_channels.stop - peak_channels.start
    n_left = left_channels.stop - left_channels.start
    n_right = right_channels.stop - right_channels.start

    # straight line through (mean energy, mean counts per channel) of the two background windows,
    # evaluated at the mean energy of the peak window: weight_left x left mean + weight_right x right mean
    energy_peak = energies[peak_channels].mean()
    energy_left, energy_right = energies[left_channels].mean(), energies[right_channels].mean()
    weight_right = (energy_peak - energy_left) / (energy_right - energy_left)
    weight_left = 1.0 - weight_right
    background = n_peak * (weight_left * left / n_left + weight_right * right / n_right)
    net = gross - background

    # Poisson noise: variance of a sum of counts = the sum itself
    background_variance = n_peak ** 2 * (weight_left ** 2 * left / n_left ** 2 + weight_right ** 2 * right / n_right ** 2)
    error = np.sqrt(gross + background_variance)
    return gross, background, net, error


def _compute_now(arrays):
    """Turn dask arrays (keep_on_disk=True) into numpy arrays, reading the file only once for all of them."""
    if any(hasattr(array, "compute") for array in arrays):
        import dask
        arrays = dask.compute(*arrays)
    return [np.asarray(array.todense() if hasattr(array, "todense") else array, dtype=float) for array in arrays]


def _overlapping_lines(line, windows, detector_resolution_ev, elements_in_sample):
    """Lines of other elements closer than their own FWHM to the peak window or a background window, as text."""
    own_element = element_of_line(line)
    candidates = []
    for name in XRAY_LINE_ENERGIES_KEV:
        element = element_of_line(name)
        if element == own_element:
            continue                        # same element: only changes the k-factor (see the top of this file)
        if elements_in_sample is None or element in elements_in_sample:
            candidates.append(name)
    named_windows = [("peak window", windows["peak"]), ("background window", windows["background"][0]),
                     ("background window", windows["background"][1])]
    overlaps = []
    for other in candidates:
        other_energy = XRAY_LINE_ENERGIES_KEV[other] * 1000
        reach = _peak_fwhm_ev(other, detector_resolution_ev)
        for window_name, (low, high) in named_windows:
            if low - reach <= other_energy <= high + reach:
                overlaps.append(f"{other} ({other_energy:.0f} eV, {window_name})")
                break
    return overlaps


def _warn_about_overlaps(line, overlaps, elements_in_sample):
    if not overlaps:
        return
    hint = ""
    if elements_in_sample is None:
        hint = (" (checked against every element in the line table; pass elements_in_sample=[...] "
                "to check only the elements in your sample)")
    warnings.warn(f"{line}: lines of other elements near its windows, the net counts may be biased: "
                  f"{', '.join(overlaps)}{hint}", stacklevel=3)
