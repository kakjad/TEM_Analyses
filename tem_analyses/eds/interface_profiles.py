"""
Composition profiles across an oxide / metal interface from an EDS spectrum image: where
the oxide is (from the O fraction), how far every pixel is from the oxide, the Cr (or any
element's) cation fraction in every pixel, its median against that distance, and from the
depleted zone in the metal an apparent diffusion coefficient.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eds folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps
    from tem_analyses.eds.interface_profiles import (apparent_diffusion_coefficient, bin_element_maps, cation_fraction_map,
                                        depletion_summary, distance_from_interface_map, oxide_mask,
                                        oxygen_fraction_map, profile_against_distance, specimen_mask)
    from tem_analyses.shared_figures.figures import save_plot_figure

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    EDS_FILE = DATA_DIR / "EDS map.emd"
    ELEMENTS = ["Ni", "Cr", "Fe", "Mo", "Nb", "O", "Pt"]           # everything in your sample
    METALS = ["Cr_Ka", "Fe_Ka", "Ni_Ka"]
    # YOUR k-factors (relative to one element, measured with the same windows; see cliff_lorimer.py).
    # 1.0 are PLACEHOLDERS: the cation fractions are then only count fractions.
    K_FACTORS = {"Cr_Ka": 1.0, "Fe_Ka": 1.0, "Ni_Ka": 1.0}
    TEST_TIME_S = 7200                                              # time at temperature (here 2 h)

    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, ["O_Ka"] + METALS, elements_in_sample=ELEMENTS)
    maps = bin_element_maps(maps, block_size_px=2)                  # 2 x 2 pixels summed: 4 x the counts
    specimen = specimen_mask(spectrum_image, block_size_px=2)       # leaves out vacuum and holes

    o_fraction = oxygen_fraction_map(maps, metal_lines=METALS)
    oxide, o_threshold = oxide_mask(o_fraction, specimen=specimen)
    distance = distance_from_interface_map(oxide, pixel_size_nm=maps["Ni_Ka"].pixel_size[0])
    cr_fraction = cation_fraction_map(maps, "Cr", K_FACTORS)

    profile = profile_against_distance(cr_fraction, distance, bin_width_nm=50, specimen=specimen)
    summary = depletion_summary(profile)
    print(summary["metal_minimum"], summary["far_field"], summary["half_recovery_from_minimum_nm"])
    if summary["depleted"]:
        print("D =", apparent_diffusion_coefficient(summary["half_recovery_from_minimum_nm"], TEST_TIME_S), "m^2/s")
    save_plot_figure(profile["distance_nm"], [profile["median"]], "results/cr_profile",
                     x_label="Distance from the oxide/metal interface (nm)", y_label="Cr cation fraction")

WHAT IT CALCULATES (the method of the IN625 wear-track paper, analysis/eds_quant/eds_oxidation.py
part B and cr_profile_summary.py, tested as mstk/eds.py cr_profile and profile_summary)
  bin_element_maps: sums block_size_px x block_size_px pixels of every map (window net counts add
    up, so this equals the maps of the binned spectrum image); rows / columns that do not fill a
    whole block at the bottom / right are dropped.
  specimen_mask: total counts of every (binned) pixel, Gaussian-smoothed (sigma 2 px), above the
    lowest_percentile (15 %) of the unsmoothed totals: leaves out vacuum, holes and the thinnest edge.
  oxygen_fraction_map: O counts / (O counts + counts of metal_lines), each map Gaussian-smoothed
    (sigma 2 px) first; negative net counts (noise in pixels without the element) count as 0.
  oxide_mask: pixels whose O fraction exceeds the Otsu threshold of the specimen pixels (N. Otsu,
    IEEE Trans. Syst. Man Cybern. 9 (1979) 62; 128-bin histogram as in the paper), then a
    morphological opening (2 iterations; J. Serra, Image Analysis and Mathematical Morphology,
    Academic Press 1982) that removes isolated oxide pixels and thin spurs.
  distance_from_interface_map: for every pixel the straight-line distance (nm) to the nearest pixel
    on the other side of the oxide edge: positive in the metal, negative inside the oxide (exact
    Euclidean distance transform, C. R. Maurer, R. Qi, V. Raghavan, IEEE Trans. Pattern Anal. Mach.
    Intell. 25 (2003) 265; scipy.ndimage.distance_transform_edt). Pixels next to the edge are
    +-1 pixel.
  cation_fraction_map: in every pixel the Cliff-Lorimer atomic fraction of `element` among the
    elements of k_factors (tem_analyses/eds/cliff_lorimer.py; G. Cliff and G. W. Lorimer, J. Microsc. 103
    (1975) 203), from the maps Gaussian-smoothed with sigma 1 px (negative counts as 0). For
    Cr / (Cr + Fe + Ni) the k-factors of K-alpha lines are needed; O is not a cation, leave it out.
  profile_against_distance: the median of the values in distance bins bin_width_nm wide (edges at
    whole multiples of the bin width, so 0 nm is an edge); the median is not pulled by single noisy
    pixels. Bins with fewer than minimum_pixels_per_bin (16) pixels give NaN.
  depletion_summary (bins with fewer than 150 pixels are ignored):
      interface_peak   largest value within +-interface_window_nm (300 nm) of the interface
      metal_minimum    lowest value in the metal within minimum_search_nm (500 nm) of the interface
      far_field        median of the far_field_bins (6) deepest metal bins
      depleted         far_field - metal_minimum >= minimum_depletion (0.02)
      half_recovery    if depleted: the first bin beyond the minimum at or above half-way
                       (metal_minimum + far_field) / 2, measured from the minimum and from the interface
  apparent_diffusion_coefficient: for a depletion profile of the error-function form,
        C(x) = C_min + (C_far - C_min) erf(x / (2 sqrt(D t)))
    (diffusion in a semi-infinite solid with a fixed concentration at its surface; J. Crank, The
    Mathematics of Diffusion, 2nd ed., Clarendon Press, Oxford 1975, ch. 2; applied to Cr depletion
    under oxide scales by D. P. Whittle, D. J. Evans, D. B. Scully and G. C. Wood, Acta Metall. 15
    (1967) 1421), half recovery erf(z) = 1/2 is at z = erfcinv(1/2) = 0.4769, so
        D = (x_half / (2 erfcinv(0.5)))^2 / t      (m^2/s, from x_half in nm and t in s)
    The paper used this one-point estimate rather than a least-squares erfc fit, which gave
    unphysical results on its noisy profiles.

  Paper values (LP 700 C wear track, 2 x 2 binned, Velox k-factors): interface peak 0.374,
  minimum 0.161 at 175 nm, far field 0.251, x_half 850 nm from the minimum (1025 nm from the
  interface), D = 1.1-1.6e-16 m^2/s for t = 7200 s, about 1600-2400 x the lattice diffusion
  coefficient of Cr in Ni-22Cr near 700 C (6.8e-20 m^2/s; T. Gheno, F. Jomard, C. Desgranges and
  L. Martinelli, Materialia 3 (2018) 145).

NOTES
  - D is "apparent": the erf form assumes a fixed interface, a constant interface concentration
    and diffusion through the lattice only. Fast paths (grain boundaries, dislocations in deformed
    metal), the moving (receding) interface and the EDS resolution (beam spread, pixel size) all
    change the profile; the D only says how fast Cr would have to diffuse to give this width.
  - The far field must be measured beyond the depleted zone: the map has to reach deep enough into
    unaffected metal (several x_half), otherwise far_field is too low and x_half too short.
  - Inside the oxide the distance is to the nearest non-oxide pixel, which may be the cap or vacuum
    rather than the metal; distances in thin oxides are therefore approximate.
  - The O fraction here is a ratio of window counts (not k-factor weighted, not an atomic
    fraction): it only separates oxide from metal. The O-K window also holds Cr-L counts, so metal
    with much Cr has a small "O fraction".
  - specimen_mask leaves out (about) the lowest_percentile of pixels, whatever they are: if more
    of the map than that is vacuum, part of the vacuum is kept; if less, the thinnest specimen
    pixels are left out too. Raise or lower it to the vacuum fraction of your map.
  - k-factors must be yours (see tem_analyses/eds/cliff_lorimer.py); placeholders 1.0 give count fractions.
  - Use the same bins, windows and minimum pixel numbers when you compare profiles of different samples.
  - The windows matter. The LP 700 C numbers above come back exactly only with the paper's own
    channels (its windows applied to its 4 x energy-binned spectra). The same windows typed in eV
    (O 460-590, Cr 5330-5500, Fe 6320-6490, Ni 7370-7590, side bands half the window wide on each
    side, given to element_maps as peak_windows_ev / background_windows_ev) give minimum 0.156, far
    field 0.245, x_half 700 nm, D = 7.5e-17 m^2/s; the toolkit's automatic windows (1.2 FWHM) give
    0.164, 0.258, 650 nm, 6.4e-17 m^2/s. The profile is nearly flat around the half level (0.196-
    0.206 from 525 to 975 nm; the paper's bin at 825 nm misses its half level 0.2059 by 0.0003), so
    a tiny level shift moves the one-point half recovery by several bins: report x_half and D with
    their windows and bins, or as a range (here 650-850 nm, D = 0.6-1.1e-16 m^2/s from the minimum).
"""

import numpy as np
from scipy import ndimage
from scipy.special import erfcinv
from skimage.filters import threshold_otsu

from tem_analyses.eds.cliff_lorimer import cliff_lorimer_composition
from tem_analyses.eds.xray_lines import element_of_line
from tem_analyses.file_readers.tem_data import Axis

OTSU_HISTOGRAM_BINS = 128           # as in the paper's own Otsu (eds_oxidation.py)


def bin_element_maps(maps, block_size_px):
    """Sum block_size_px x block_size_px pixels of every map from element_maps (see the top of this file).

    maps:           {line: TEMData map} from tem_analyses.eds.line_intensities.element_maps.
    block_size_px:  e.g. 2 (2 x 2 pixels become one pixel of twice the size).
    Returns {line: TEMData map} with block_size_px times larger pixels.
    """
    block = int(block_size_px)
    if block < 1:
        raise ValueError("block_size_px must be 1 or more.")
    binned = {}
    for line, element_map in maps.items():
        values = _sum_blocks(_values(element_map), block)
        axes = [_binned_axis(axis, block, size) for axis, size in zip(element_map.axes[:2], values.shape)]
        binned[line] = element_map.copy_with_new_data(values, axes=axes, kind="image",
                                                      title=f"{element_map.title} ({block} x {block} binned)")
    return binned


def specimen_mask(spectrum_image, block_size_px=1, lowest_percentile=15.0, smoothing_sigma_px=2.0):
    """True on the specimen: pixels whose total counts are above the lowest percentile (see the top of this file).

    spectrum_image:      TEMData spectrum image (y, x, energy), e.g. read_emd(..., keep_on_disk=True).
    block_size_px:       the same binning as bin_element_maps, so the mask fits the binned maps.
    lowest_percentile:   this percentage of pixels with the fewest counts is (about) left out.
    smoothing_sigma_px:  Gaussian smoothing of the totals before the comparison (0 = none).
    Returns a 2-D boolean numpy array.
    """
    totals = spectrum_image.data.sum(axis=-1)
    if hasattr(totals, "compute"):                  # dask array (keep_on_disk=True): read the file now
        totals = totals.compute()
    if hasattr(totals, "todense"):                  # sparse array (Velox EDS)
        totals = totals.todense()
    totals = _sum_blocks(np.asarray(totals, dtype=float), int(block_size_px))
    smoothed = ndimage.gaussian_filter(totals, smoothing_sigma_px) if smoothing_sigma_px > 0 else totals
    return smoothed > np.percentile(totals, lowest_percentile)


def oxygen_fraction_map(maps, metal_lines, oxygen_line="O_Ka", smoothing_sigma_px=2.0):
    """O counts / (O + metal counts) in every pixel, from element maps (see the top of this file).

    maps:                {line: TEMData map}, e.g. from element_maps or bin_element_maps.
    metal_lines:         the metal lines to compare with, e.g. ["Cr_Ka", "Fe_Ka", "Ni_Ka"].
    oxygen_line:         "O_Ka".
    smoothing_sigma_px:  Gaussian smoothing of the counts before the ratio (0 = none).
    Returns a TEMData map (values 0-1; NaN where there are no counts at all).
    """
    oxygen = _smoothed_counts(maps[oxygen_line], smoothing_sigma_px)
    metals = sum(_smoothed_counts(maps[line], smoothing_sigma_px) for line in metal_lines)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = oxygen / (oxygen + metals)
    return maps[oxygen_line].copy_with_new_data(fraction, kind="image", title="O fraction of the counts")


def oxide_mask(oxygen_fraction_map, specimen=None, threshold=None, opening_iterations=2):
    """Oxide pixels: O fraction above a threshold (Otsu by default), then cleaned by an opening.

    oxygen_fraction_map:  TEMData map (or 2-D array) from oxygen_fraction_map.
    specimen:             boolean array from specimen_mask; only these pixels can be oxide and only they
                          set the threshold. None = every pixel with a value.
    threshold:            your own O-fraction threshold; None = Otsu threshold of the specimen pixels.
    opening_iterations:   size of the morphological opening (0 = none).
    Returns (mask, threshold): a 2-D boolean array (True = oxide) and the threshold used.
    """
    fraction = _values(oxygen_fraction_map)
    usable = np.isfinite(fraction) if specimen is None else (np.asarray(specimen, dtype=bool) & np.isfinite(fraction))
    if threshold is None:
        threshold = float(threshold_otsu(fraction[usable], nbins=OTSU_HISTOGRAM_BINS))
    with np.errstate(invalid="ignore"):
        mask = (fraction > threshold) & usable
    if opening_iterations > 0:
        mask = ndimage.binary_opening(mask, iterations=opening_iterations)
    return mask, float(threshold)


def distance_from_interface_map(mask, pixel_size_nm):
    """Distance (nm) of every pixel from the edge of mask: negative inside the mask (oxide), positive outside.

    mask:           2-D boolean array, e.g. from oxide_mask.
    pixel_size_nm:  e.g. maps["Ni_Ka"].pixel_size[0].
    """
    mask = np.asarray(mask, dtype=bool)
    inside = ndimage.distance_transform_edt(mask)          # for oxide pixels: distance to the nearest non-oxide pixel
    outside = ndimage.distance_transform_edt(~mask)        # for other pixels: distance to the nearest oxide pixel
    return np.where(mask, -inside, outside) * pixel_size_nm


def cation_fraction_map(maps, element, k_factors, smoothing_sigma_px=1.0):
    """Cliff-Lorimer atomic fraction (0-1) of `element` among the elements of k_factors, in every pixel.

    maps:                {line: TEMData map}; must hold every line of k_factors.
    element:             e.g. "Cr" (or its line, "Cr_Ka").
    k_factors:           YOUR k-factors of the cations to count, e.g. {"Cr_Ka": ..., "Fe_Ka": ..., "Ni_Ka": ...}.
    smoothing_sigma_px:  Gaussian smoothing of each map before the ratio (0 = none).
    Returns a TEMData map (NaN where there are no counts).
    """
    element = element_of_line(element) if "_" in element else element
    lines = list(k_factors)
    if element not in [element_of_line(line) for line in lines]:
        raise KeyError(f"{element} is not among the k-factor lines {lines}.")
    counts = {line: _smoothed_counts(maps[line], smoothing_sigma_px) for line in lines}
    composition = cliff_lorimer_composition(counts, k_factors)
    fraction = composition["atomic_percent"][element] / 100.0
    return maps[lines[0]].copy_with_new_data(fraction, kind="image", title=f"{element} cation fraction")


def profile_against_distance(values, distance, bin_width_nm, specimen=None, distance_range_nm=None,
                             minimum_pixels_per_bin=16):
    """Median of a map in distance bins (see the top of this file).

    values:                  TEMData map or 2-D array, e.g. from cation_fraction_map.
    distance:                2-D array (nm) from distance_from_interface_map, same shape.
    bin_width_nm:            e.g. 50.
    specimen:                boolean array from specimen_mask; None = every pixel with a value.
    distance_range_nm:       (first, last) bin edge, e.g. (-1500, 7000); None = all distances in the map.
    minimum_pixels_per_bin:  bins with fewer pixels give NaN.
    Returns {"distance_nm": bin centres, "median": median per bin, "number_of_pixels": per bin,
             "bin_width_nm": bin_width_nm}.
    """
    values = _values(values)
    distance = np.asarray(distance, dtype=float)
    usable = np.isfinite(values) & np.isfinite(distance)
    if specimen is not None:
        usable &= np.asarray(specimen, dtype=bool)
    edges = _bin_edges(distance[usable], bin_width_nm, distance_range_nm)

    medians, numbers = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = usable & (distance >= low) & (distance < high)
        numbers.append(int(in_bin.sum()))
        medians.append(float(np.median(values[in_bin])) if numbers[-1] >= minimum_pixels_per_bin else np.nan)
    return {"distance_nm": (edges[:-1] + edges[1:]) / 2, "median": np.array(medians),
            "number_of_pixels": np.array(numbers), "bin_width_nm": float(bin_width_nm)}


def depletion_summary(profile, minimum_pixels_per_bin=150, interface_window_nm=300.0, minimum_search_nm=500.0,
                      far_field_bins=6, minimum_depletion=0.02, value_range_window_nm=None):
    """Peak at the interface, minimum and far field in the metal, and the half-recovery distance of a profile.

    profile:  from profile_against_distance (positive distances = metal).
    The settings are explained at the top of this file; value_range_window_nm (e.g. 600) also reports
    the lowest and highest value within +- that distance of the interface.
    Returns a dict (values are None where they could not be found):
      interface_peak, interface_peak_at_nm, metal_minimum, metal_minimum_at_nm, far_field,
      far_field_deepest_bin_nm, depleted, half_level, half_recovery_at_nm,
      half_recovery_from_minimum_nm, half_recovery_from_interface_nm, (values_within_window).
    """
    x = np.asarray(profile["distance_nm"], dtype=float)
    y = np.array(profile["median"], dtype=float)
    y[np.asarray(profile["number_of_pixels"]) < minimum_pixels_per_bin] = np.nan
    usable = np.isfinite(y)
    summary = dict.fromkeys(("interface_peak", "interface_peak_at_nm", "metal_minimum", "metal_minimum_at_nm",
                             "far_field", "far_field_deepest_bin_nm", "half_level", "half_recovery_at_nm",
                             "half_recovery_from_minimum_nm", "half_recovery_from_interface_nm"))
    summary["depleted"] = False

    near_interface = np.flatnonzero(usable & (np.abs(x) <= interface_window_nm))
    if len(near_interface):
        peak = near_interface[np.argmax(y[near_interface])]
        summary.update(interface_peak=float(y[peak]), interface_peak_at_nm=float(x[peak]))
    if value_range_window_nm is not None:
        window = usable & (np.abs(x) <= value_range_window_nm)
        summary["values_within_window"] = [float(np.min(y[window])), float(np.max(y[window]))] if window.any() else None

    near_metal = np.flatnonzero(usable & (x > 0) & (x <= minimum_search_nm))
    deepest = np.flatnonzero(usable & (x > 0))[-far_field_bins:]
    if len(near_metal) == 0 or len(deepest) == 0:
        return summary
    minimum = near_metal[np.argmin(y[near_metal])]
    summary.update(metal_minimum=float(y[minimum]), metal_minimum_at_nm=float(x[minimum]),
                   far_field=float(np.median(y[deepest])), far_field_deepest_bin_nm=float(x[deepest[-1]]))

    if summary["far_field"] - summary["metal_minimum"] >= minimum_depletion:
        summary["depleted"] = True
        half_level = (summary["metal_minimum"] + summary["far_field"]) / 2
        recovered = np.flatnonzero(usable & (x > x[minimum]) & (y >= half_level))
        summary["half_level"] = float(half_level)
        if len(recovered):
            half = recovered[0]
            summary.update(half_recovery_at_nm=float(x[half]),
                           half_recovery_from_minimum_nm=float(x[half] - x[minimum]),
                           half_recovery_from_interface_nm=float(x[half]))
    return summary


def apparent_diffusion_coefficient(half_recovery_nm, time_s):
    """Apparent diffusion coefficient D (m^2/s) from a half-recovery distance (nm) and a time (s).

    D = (x_half / (2 erfcinv(0.5)))^2 / t   (see the top of this file). m^2/s is the unit of diffusion tables;
    1 m^2/s = 1e18 nm^2/s.
    """
    half_recovery_m = half_recovery_nm * 1e-9
    return float((half_recovery_m / (2 * erfcinv(0.5))) ** 2 / time_s)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _values(data):
    """A float numpy array from a TEMData map or an array."""
    values = data.data if hasattr(data, "axes") and hasattr(data, "data") else data
    return np.asarray(values, dtype=float)


def _smoothed_counts(element_map, smoothing_sigma_px):
    """Net counts with negative values (noise) set to 0, then Gaussian-smoothed."""
    counts = np.clip(_values(element_map), 0, None)
    return ndimage.gaussian_filter(counts, smoothing_sigma_px) if smoothing_sigma_px > 0 else counts


def _sum_blocks(values, block):
    """Sum block x block pixels; the rows / columns that do not fill a whole block are dropped."""
    if block == 1:
        return values
    rows, columns = values.shape[0] // block, values.shape[1] // block
    trimmed = values[:rows * block, :columns * block]
    return trimmed.reshape(rows, block, columns, block).sum(axis=(1, 3))


def _binned_axis(axis, block, size):
    """Axis of a binned map: block x larger pixels; the offset is the centre of the first new pixel."""
    return Axis(axis.name, int(size), axis.scale * block, axis.offset + (block - 1) / 2 * axis.scale, axis.units)


def _bin_edges(distances, bin_width_nm, distance_range_nm):
    """Bin edges: whole multiples of the bin width covering the distances, or the given range."""
    if distance_range_nm is not None:
        first, last = distance_range_nm
    else:
        if distances.size == 0:
            raise ValueError("No pixels with a value and a distance.")
        first = np.floor(distances.min() / bin_width_nm) * bin_width_nm
        last = np.floor(distances.max() / bin_width_nm) * bin_width_nm + bin_width_nm   # the largest one inside
    number_of_bins = int(round((last - first) / bin_width_nm))
    return first + bin_width_nm * np.arange(number_of_bins + 1, dtype=float)
