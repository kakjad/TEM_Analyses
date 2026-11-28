"""
Maps of the chemical state of an element in an EELS spectrum image: the oxidised
fraction (two-reference least-squares fit of the edge shape), the shift of the L3
peak relative to the metal, and the O-K pre-peak ratio; plus choosing the metal and
oxide reference pixels and a journal-ready figure of the maps.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.chemical_state_maps import (l3_shift_map, oxidised_fraction_map, pre_peak_ratio_map,
                                          reference_pixels_by_percentile, save_chemical_state_maps_figure)
    from tem_analyses.eels.denoising import pca_denoise
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.edges import edge_signal_map
    from tem_analyses.eels.energy_calibration import calibrate_energy_from_white_lines
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\STEM SI- raw.dm4"                                # IN625 LP 350 C wear track
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")
    aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=zero_loss_drift(low_loss)["drift_model_eV"])
    calibrated, _ = calibrate_energy_from_white_lines(aligned, {"Cr-L3": 576.0, "Ni-L3": 855.0})
    denoised, _ = pca_denoise(calibrated, number_of_components=10)

    # edge maps (windows of the IN625 paper, eV): O-K, Cr-L2,3 and Ni-L2,3
    oxygen, _ = edge_signal_map(denoised, background_window_eV=(497, 527), signal_window_eV=(534, 562))
    chromium, _ = edge_signal_map(denoised, background_window_eV=(552, 571), signal_window_eV=(574, 604))
    nickel, _ = edge_signal_map(denoised, background_window_eV=(823, 850), signal_window_eV=(853, 885))

    # reference pixels from the map itself, with the paper's rules (see reference_pixels_by_percentile)
    references = reference_pixels_by_percentile(oxygen, chromium, nickel, valid_element_fraction=0.2,
                                                metal_oxygen_percentile=30, oxide_oxygen_percentile=80,
                                                oxide_element_percentiles=(50, 40, 30, 20, 10, 0))
    metal, oxide, valid = references["metal"], references["oxide"], references["valid"]

    oxidised = oxidised_fraction_map(denoised, "Cr-L2,3", metal, oxide, background_window_eV=(552, 571),
                                     fit_window_eV=(571, 592), valid_pixels=valid)
    shift = l3_shift_map(denoised, "Cr-L2,3", metal, background_window_eV=(552, 571),
                         centroid_window_eV=(573.5, 579), valid_pixels=valid)
    pre_peak = pre_peak_ratio_map(denoised, background_window_eV=(500, 527), pre_peak_window_eV=(529, 531.5),
                                  main_peak_window_eV=(533, 545), valid_pixels=valid & (oxygen > np.median(oxygen)))
    save_chemical_state_maps_figure({"Oxidised Cr fraction": oxidised, "Cr-L3 shift (eV)": shift,
                                     "O-K pre-peak ratio": pre_peak}, denoised, "results/chemical_state_maps",
                                    value_limits={"Oxidised Cr fraction": (0, 1)})

WHAT IT CALCULATES (the chemical-state maps of the IN625 paper, eels_bond_maps.py / mstk.eels)
  reference_pixels_by_percentile
    valid  = pixels whose element edge (e.g. Cr-L2,3) is above valid_element_fraction x its 95th
             percentile: a real edge to fit.
    metal  = valid pixels with oxygen at or below the metal_oxygen_percentile of the valid pixels
             and, when matrix_element_map is given (e.g. Ni-L2,3), the matrix element at or above
             its median: O-poor, matrix-rich.
    oxide  = valid pixels with oxygen at or above the oxide_oxygen_percentile AND the element at or
             above the first of oxide_element_percentiles that still leaves minimum_oxide_pixels
             pixels (thin oxides: the element condition is relaxed step by step). The paper needed
             this because at 700 C the most O-rich pixels are a Cr-poor NiO-type oxide whose weak
             Cr edge is no usable end member.
  oxidised_fraction_map
    In every pixel the element edge minus its own power-law background (tem_analyses.eels.background) inside
    fit_window_eV is divided by its sum (area normalisation: thickness and the amount of the
    element cancel, only the SHAPE remains) and fitted by multiple linear least squares (Leapman &
    Swyt, Ultramicroscopy 26 (1988) 393) as c_m R_metal + c_ox R_oxide, where R_metal and R_oxide
    are the mean normalised edges of the metal and oxide reference pixels. Oxidised fraction
    f = c_ox / (c_m + c_ox): 0 = like the metal pixels, 1 = like the oxide pixels.
  l3_shift_map
    Centroid (intensity-weighted mean energy) of the background-subtracted edge, negative values
    set to 0, inside centroid_window_eV (around L3), minus the median centroid of the metal pixels.
    Positive = L3 at higher energy than in the metal (Cr3+ in Cr2O3 lies ~1-2 eV above Cr metal;
    Daulton & Little, Ultramicroscopy 106 (2006) 561).
  pre_peak_ratio_map
    O-K edge minus its power-law background; summed over pre_peak_window_eV divided by the sum over
    main_peak_window_eV. The O-K pre-peak comes from O 2p states mixed with empty metal 3d states,
    so it changes with the metal cation and its valence (de Groot et al., Phys. Rev. B 40 (1989)
    5715). NaN where the main-peak sum is not positive.
  save_chemical_state_maps_figure
    One panel per map, side by side, each with its colour bar and a scale bar; maps with clearly
    positive AND negative values (shifts) get a blue-white-crimson scale centred on 0.

NOTES
  - The oxidised fraction is RELATIVE to the two reference pixel sets of the same spectrum image,
    not an absolute fraction: if the "oxide" pixels still contain metal, f is an upper bound; values
    a little below 0 or above 1 are normal for noisy pixels. Check the fit with
    tem_analyses.eels.phase_mapping.fit_reference_spectra (its relative residual) if in doubt.
  - All three maps come from the SHAPE of edges, so use a denoised (tem_analyses.eels.denoising.pca_denoise) or
    binned spectrum image: single raw pixels are too noisy. Do not judge the reliability from the
    denoised data itself (tem_analyses.eels.reliability_checks.split_half_correlation uses the raw counts).
  - The L3 shift map gives differences within one spectrum image only; its calibration offset
    cancels. Energies must be drift-corrected first (tem_analyses.eels.drift_check, tem_analyses.eels.zero_loss_peak).
  - Windows: the background window must avoid other edges (Cr-L2,3 in an oxide: start after O-K,
    e.g. 552 eV); the fit window here runs from L3 - 5 eV to L3 + 16 eV (paper: Cr-L3 at 576 eV).
  - Pixels outside valid_pixels are NaN in every map.
  - Checked against the IN625 paper (eels_bond_maps.py, six spectrum images): with the paper's
    reference pixels, the three maps agree with the published ones to within 3e-4 (fraction),
    6e-5 eV (shift) and 2e-5 (pre-peak ratio). The paper computed its O, Cr and Ni edge maps in
    single precision (float32 sums that nearly cancel), which left a 0.5-3 % rounding error in them;
    tem_analyses.eels.edges.edge_signal_map works in double precision, so the percentile rules pick partly
    different reference pixels (LP RT: 58 of 108 metal pixels in common), yet the reference
    medians move by less than 0.01 (fraction; SP RT 0.97 instead of 0.94) and 0.01 eV.
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

from tem_analyses.eels._spectrum_arrays import energy_and_spectra, shape_like_input
from tem_analyses.eels.edges import EDGE_ONSET_ENERGIES_EV
from tem_analyses.eels.fine_structure import _check_edge_name, _net_counts_in_window
from tem_analyses.eels.phase_mapping import _least_squares_coefficients
from tem_analyses.shared_figures.figures import add_scale_bar, save_figure_png_and_tif
from tem_analyses.shared_figures.journal_style import (NO_DATA_GREY, PANEL_SIZE_IN, SIGNED_COLORMAP, VALUE_COLORMAP,
                                          apply_journal_style)


def reference_pixels_by_percentile(oxygen_map, element_map, matrix_element_map=None, *, valid_element_fraction,
                                   metal_oxygen_percentile, oxide_oxygen_percentile, oxide_element_percentiles,
                                   minimum_oxide_pixels=40, minimum_pixels=20):
    """Metal and oxide reference pixels chosen by percentile rules (see WHAT IT CALCULATES), as a dict:

      metal, oxide, valid          (y, x) True/False maps
      oxide_element_percentile     the element percentile that was finally used for the oxide pixels

    oxygen_map, element_map:  edge maps (e.g. O-K and Cr-L2,3 signals from tem_analyses.eels.edges.edge_signal_map).
    matrix_element_map:       optional matrix-element map (e.g. Ni-L2,3); metal pixels must be at or above its median.
    The four rule settings must be given (IN625 paper: 0.2, 30, 80, (50, 40, 30, 20, 10, 0)).
    Stops with a message if fewer than minimum_pixels metal or oxide pixels are found.
    """
    oxygen = np.asarray(oxygen_map, dtype=float)
    element = np.asarray(element_map, dtype=float)
    finite = np.isfinite(oxygen) & np.isfinite(element)
    valid = finite & (element > valid_element_fraction * np.nanpercentile(element[finite], 95))
    if valid.sum() < minimum_pixels:
        raise ValueError(f"Only {valid.sum()} pixels have an element edge above {valid_element_fraction} x its "
                         f"95th percentile.")

    metal = valid & (oxygen <= np.percentile(oxygen[valid], metal_oxygen_percentile))
    if matrix_element_map is not None:
        matrix = np.asarray(matrix_element_map, dtype=float)
        metal &= np.isfinite(matrix) & (matrix >= np.nanmedian(matrix[valid]))

    oxygen_rich = valid & (oxygen >= np.percentile(oxygen[valid], oxide_oxygen_percentile))
    for percentile in oxide_element_percentiles:          # relax the element condition until enough pixels remain
        oxide = oxygen_rich & (element >= np.percentile(element[valid], percentile))
        if oxide.sum() >= minimum_oxide_pixels:
            break
    if metal.sum() < minimum_pixels or oxide.sum() < minimum_pixels:
        raise ValueError(f"Too few reference pixels: {metal.sum()} metal, {oxide.sum()} oxide "
                         f"(at least {minimum_pixels} each are needed). Check the maps or relax the percentiles.")
    return {"metal": metal, "oxide": oxide, "valid": valid, "oxide_element_percentile": percentile}


def oxidised_fraction_map(spectrum_image, edge, metal_pixels, oxide_pixels, background_window_eV, fit_window_eV,
                          valid_pixels=None):
    """(y, x) map of the oxidised fraction f = c_ox / (c_m + c_ox) of the element of `edge` (see WHAT IT CALCULATES).

    edge:                  e.g. "Cr-L2,3"; fit_window_eV must contain its tabulated energy.
    metal_pixels, oxide_pixels, valid_pixels:  (y, x) True/False maps (reference_pixels_by_percentile).
    background_window_eV:  (low, high) eV of the power-law background before the edge; None = the spectrum
                           image is already background-free (e.g. from reliability_checks.fourier_ratio_deconvolution).
    fit_window_eV:         (low, high) eV of the edge shape that is fitted.
    """
    energy, spectra, map_shape = _spectra_of_map(spectrum_image)
    _check_window_holds_edge(edge, fit_window_eV, "fit_window_eV")
    metal, oxide = _flat_mask(metal_pixels, map_shape), _flat_mask(oxide_pixels, map_shape)
    _, net = _net_counts_in_window(energy, spectra, background_window_eV, fit_window_eV)
    totals = net.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        shapes = net / np.where(np.abs(totals) > 0, totals, np.nan)[:, None]   # area-normalised edge of every pixel
    references = np.array([np.nanmean(shapes[metal], axis=0), np.nanmean(shapes[oxide], axis=0)])

    usable = np.isfinite(shapes).all(axis=1)
    fraction = np.full(len(shapes), np.nan)
    coefficients = _least_squares_coefficients(shapes[usable], references)       # (pixels, 2): c_m, c_ox
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction[usable] = coefficients[:, 1] / (coefficients[:, 0] + coefficients[:, 1])
    return _blank_outside(shape_like_input(fraction, map_shape), valid_pixels)


def l3_shift_map(spectrum_image, edge, metal_pixels, background_window_eV, centroid_window_eV, valid_pixels=None):
    """(y, x) map (eV) of the L3 centroid of every pixel minus the median over the metal pixels.

    centroid_window_eV:  (low, high) eV around the L3 peak, e.g. L3 - 2.5 to L3 + 3 eV (paper: 573.5-579 for Cr).
    Other arguments (including background_window_eV=None) as in oxidised_fraction_map.
    """
    energy, spectra, map_shape = _spectra_of_map(spectrum_image)
    _check_window_holds_edge(edge, centroid_window_eV, "centroid_window_eV")
    metal = _flat_mask(metal_pixels, map_shape)
    window_energy, net = _net_counts_in_window(energy, spectra, background_window_eV, centroid_window_eV)
    positive = np.clip(np.nan_to_num(net), 0, None)              # negative net counts (noise) would pull the centroid
    centroids = (positive * window_energy[None, :]).sum(axis=1) / np.maximum(positive.sum(axis=1), 1e-9)
    centroids[~np.isfinite(net).all(axis=1) | (positive.sum(axis=1) <= 0)] = np.nan    # no edge: no centroid
    shift = centroids - np.nanmedian(centroids[metal])
    return _blank_outside(shape_like_input(shift, map_shape), valid_pixels)


def pre_peak_ratio_map(spectrum_image, background_window_eV, pre_peak_window_eV, main_peak_window_eV,
                       valid_pixels=None):
    """(y, x) map of the O-K pre-peak ratio: net counts in pre_peak_window_eV / net counts in main_peak_window_eV.

    IN625 paper: background (500, 527), pre-peak (529, 531.5), main peak (533, 545) eV, shown only where the
    O-K signal is above its median (pass that as valid_pixels).
    """
    energy, spectra, map_shape = _spectra_of_map(spectrum_image)
    whole_window = (min(pre_peak_window_eV[0], main_peak_window_eV[0]),       # one window holding both
                    max(pre_peak_window_eV[1], main_peak_window_eV[1]))
    window_energy, net = _net_counts_in_window(energy, spectra, background_window_eV, whole_window)
    in_pre = (window_energy >= pre_peak_window_eV[0]) & (window_energy <= pre_peak_window_eV[1])
    in_main = (window_energy >= main_peak_window_eV[0]) & (window_energy <= main_peak_window_eV[1])
    pre, main = net[:, in_pre].sum(axis=1), net[:, in_main].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(main > 0, pre / main, np.nan)
    return _blank_outside(shape_like_input(ratio, map_shape), valid_pixels)


def save_chemical_state_maps_figure(maps, spectrum_image, path, value_limits=None):
    """Save the maps side by side as one journal-ready figure (PNG + TIFF, 300 dpi); returns the files written.

    maps:            {colour-bar label: (y, x) map}, e.g. {"Oxidised Cr fraction": f, "Cr-L3 shift (eV)": dE}.
    spectrum_image:  the spectrum image the maps were made from (for the pixel size of the scale bar).
    value_limits:    {label: (low, high)} for some maps; the others use their 0.5 and 99.5 percentiles.
    """
    apply_journal_style()
    value_limits = value_limits or {}
    x_axis = spectrum_image.get_axis("x")
    first = np.asarray(next(iter(maps.values())), dtype=float)
    rows, columns = first.shape
    width = columns * x_axis.scale
    panel_height = PANEL_SIZE_IN * rows / columns
    fig, axes = plt.subplots(1, len(maps), figsize=(len(maps) * (PANEL_SIZE_IN + 1.4), panel_height + 0.3),
                             squeeze=False)
    for ax, (label, values) in zip(axes[0], maps.items()):
        values = np.asarray(values, dtype=float)
        low, high, colormap = _colour_scale(values, value_limits.get(label))
        picture = ax.imshow(values, cmap=plt.get_cmap(colormap).with_extremes(bad=NO_DATA_GREY),
                            norm=Normalize(vmin=low, vmax=high), extent=[0, width, rows * x_axis.scale, 0],
                            interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.minorticks_off()
        add_scale_bar(ax, width, x_axis.units)
        colorbar_axes = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.12)
        colorbar = fig.colorbar(picture, cax=colorbar_axes)
        colorbar.set_label(label)
        colorbar.ax.tick_params(direction="in", which="both")
    fig.tight_layout()
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
def _spectra_of_map(spectrum_image):
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)
    if map_shape is None:
        raise ValueError(f"'{spectrum_image.title}' is a single spectrum; chemical-state MAPS need a spectrum image. "
                         f"For one spectrum use tem_analyses.eels.fine_structure.")
    return energy, spectra, map_shape


def _flat_mask(mask, map_shape):
    mask = np.asarray(mask, bool)
    if mask.shape != tuple(map_shape):
        raise ValueError(f"A pixel mask of shape {mask.shape} does not fit the {tuple(map_shape)} spectrum image.")
    if not mask.any():
        raise ValueError("A reference pixel mask is empty.")
    return mask.reshape(-1)


def _check_window_holds_edge(edge, window_eV, what):
    """The window must contain the edge's tabulated energy (a quick guard against a mistyped window)."""
    _check_edge_name(edge)
    if not window_eV[0] <= EDGE_ONSET_ENERGIES_EV[edge] <= window_eV[1]:
        raise ValueError(f"{what} {window_eV} does not contain the {edge} edge at {EDGE_ONSET_ENERGIES_EV[edge]} eV.")


def _blank_outside(values, valid_pixels):
    """NaN outside valid_pixels (None = keep every pixel)."""
    if valid_pixels is not None:
        values = np.where(np.asarray(valid_pixels, bool), values, np.nan)
    return values


def _colour_scale(values, limits):
    """(low, high, colormap): given limits or the 0.5-99.5 percentiles; signed scale centred on 0 for +/- maps."""
    finite = values[np.isfinite(values)]
    low, high = limits if limits is not None else (np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0))
    if low < 0 < high and min(-low, high) > 0.2 * max(-low, high):     # clearly both signs: centre on 0
        largest = max(-low, high)
        return -largest, largest, SIGNED_COLORMAP
    return low, high, VALUE_COLORMAP
