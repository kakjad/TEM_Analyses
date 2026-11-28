"""
Composition (weight % and atomic %) from X-ray line intensities, by the
Cliff-Lorimer ratio method for thin TEM specimens.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eds folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps, line_intensity
    from tem_analyses.eds.cliff_lorimer import cliff_lorimer_composition

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    EDS_FILE = DATA_DIR / "STEM map.emd"
    ELEMENTS = ["Ni", "Cr", "Mo", "Nb", "Fe", "O", "C", "Si", "Pt"]    # everything in your sample
    LINES = ["Ni_Ka", "Cr_Ka", "Fe_Ka", "Mo_Ka", "Nb_Ka"]               # the elements to quantify

    # YOUR k-factors, relative to Ni (k of Ni_Ka = 1), for these lines, your detector and
    # voltage, measured with the same windows (see K-FACTORS below). All 1.0 here are
    # PLACEHOLDERS: with them the result is only the fraction of the counts, not a composition.
    K_FACTORS = {"Ni_Ka": 1.0, "Cr_Ka": 1.0, "Fe_Ka": 1.0, "Mo_Ka": 1.0, "Nb_Ka": 1.0}

    # composition of one spectrum (here the sum over the whole map)
    spectrum = read_emd(EDS_FILE, detector="EDS (spectrum)")
    intensities = {}
    for line in LINES:
        intensities[line] = line_intensity(spectrum, line, elements_in_sample=ELEMENTS)["net_counts"]
    composition = cliff_lorimer_composition(intensities, K_FACTORS)
    print(composition["weight_percent"])           # {'Ni': ..., 'Cr': ..., ...}
    print(composition["atomic_percent"])

    # composition of every pixel: the maps of element_maps work the same way
    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, LINES, elements_in_sample=ELEMENTS)
    composition_maps = cliff_lorimer_composition(maps, K_FACTORS)
    print(composition_maps["atomic_percent"]["Cr"].shape)      # one 2-D map per element

WHAT IT CALCULATES (G. Cliff and G. W. Lorimer, J. Microsc. 103 (1975) 203;
D. B. Williams and C. B. Carter, Transmission Electron Microscopy, 2nd ed.,
Springer 2009, ch. 35)
  In a thin specimen the weight fractions C of two elements A and B are in the
  ratio of their line intensities I, times a constant k_AB, the Cliff-Lorimer k-factor:
        C_A / C_B = k_AB x I_A / I_B
  With every k-factor given relative to one reference element R (k_R = 1, k_A = k_AR),
  each weight fraction is proportional to k x I, and the fractions add up to 100 %:
        weight %_A = 100 x k_A I_A / (sum over all elements of k I)
        atomic %_A = 100 x (weight %_A / M_A) / (sum over all elements of weight % / M)
  with M the atomic weight (tem_analyses/eds/xray_lines.py, IUPAC 2021).

K-FACTORS (you must supply them; this package ships none)
  - k_A = k_AR is defined by C_A / C_R = k_AR x I_A / I_R. Any element can be the
    reference, even one that is not in your sample (classic tables use Si, k_ASi):
    only the ratios between k-factors matter, so multiplying all of them by the
    same number changes nothing. Some tables use the inverse definition
    (I_A / I_R = k x C_A / C_R); then use 1 / k.
  - A k-factor belongs to one line (e.g. Cr K-alpha only, or the whole K family),
    one detector, one voltage and one way of measuring intensities. Use k-factors
    measured with this package's windows (same window_width_fwhm), or the net
    counts here will not match them.
  - Best: measure them on a thin standard of known composition (weight %),
    with the same microscope settings:   k_A = (C_A / C_R) / (I_A / I_R).
  - Vendor software (e.g. Velox) has its own k-factors, computed for its own peak
    model (whole fitted peak areas, often of the whole K or L family). They do not
    strictly apply to window net counts, and this package does not use them.

NOTES
  - Thin-film approximation: no correction for absorption of the X-rays in the
    specimen or for fluorescence. Fine for thin, light-absorbing regions; light
    elements (O, C, N) and low-energy L lines are then too low in thick regions,
    because their X-rays are absorbed on the way out. An absorption correction
    needs the thickness and density (see Williams and Carter ch. 35).
  - Only the elements you list are counted: the result is normalised to 100 % over
    them. Leaving out an element that is present raises all the others.
  - Every element may appear once (e.g. "Mo_Ka" or "Mo_La", not both).
  - Single pixels hold few counts, so per-pixel compositions are very noisy; sum
    pixels over regions (see line_intensities.py NOTES) for numbers you report.
  - Negative intensities (an element below the detection limit, plus noise) give
    meaningless percentages; leave that element out.
"""

import warnings

import numpy as np

from tem_analyses.eds.xray_lines import ATOMIC_WEIGHTS, element_of_line


def cliff_lorimer_composition(intensities, k_factors, atomic_weights=None):
    """Weight % and atomic % from line intensities and k-factors (Cliff and Lorimer 1975).

    intensities:     {line or element: intensity}, e.g. {"Ni_Ka": 51230.0, "Cr_Ka": 20110.0};
                     the intensities may be numbers, numpy arrays (maps) or the TEMData maps
                     from element_maps.
    k_factors:       {the same keys: k-factor}, relative to one reference element (k = 1).
    atomic_weights:  {element: g/mol}; None = tem_analyses/eds/xray_lines.ATOMIC_WEIGHTS (IUPAC 2021).

    Returns {"weight_percent": {element: value}, "atomic_percent": {element: value}}:
    numbers for numbers, 2-D arrays for maps.
    """
    atomic_weights = ATOMIC_WEIGHTS if atomic_weights is None else atomic_weights
    keys = list(intensities)
    if set(keys) != set(k_factors):
        raise ValueError(f"intensities and k_factors must have the same keys. Only in intensities: "
                         f"{sorted(set(keys) - set(k_factors))}; only in k_factors: "
                         f"{sorted(set(k_factors) - set(keys))}")
    elements = [element_of_line(key) for key in keys]
    for element in elements:
        if elements.count(element) > 1:
            raise ValueError(f"{element} appears more than once in {keys}; use one line per element.")
        if element not in atomic_weights:
            raise KeyError(f"No atomic weight for '{element}'; pass atomic_weights={{'{element}': ...}}.")
    for key in keys:
        if not k_factors[key] > 0:
            raise ValueError(f"The k-factor of {key} must be a positive number; got {k_factors[key]!r}.")

    # C_X is proportional to k_X x I_X; normalise to 100 %
    weighted_intensities = {}
    for key, element in zip(keys, elements):
        values = _as_numbers(intensities[key])
        if np.ndim(values) == 0 and values < 0:
            warnings.warn(f"{key}: negative intensity ({values:.4g}); its percentages are meaningless.", stacklevel=2)
        weighted_intensities[element] = k_factors[key] * values
    total = sum(weighted_intensities.values())

    with np.errstate(divide="ignore", invalid="ignore"):      # pixels without counts become NaN
        weight_percent = {element: 100.0 * weighted_intensities[element] / total for element in elements}
        moles = {element: weight_percent[element] / atomic_weights[element] for element in elements}
        total_moles = sum(moles.values())
        atomic_percent = {element: 100.0 * moles[element] / total_moles for element in elements}
    return {"weight_percent": _plain_numbers(weight_percent), "atomic_percent": _plain_numbers(atomic_percent)}


def _as_numbers(intensity):
    """A number or numpy array from a number, an array or a TEMData map."""
    values = intensity.data if hasattr(intensity, "axes") and hasattr(intensity, "data") else intensity
    return np.asarray(values, dtype=float)


def _plain_numbers(values_by_element):
    """0-d arrays -> plain Python floats, so single results print as numbers."""
    return {element: float(value) if np.ndim(value) == 0 else value for element, value in values_by_element.items()}
