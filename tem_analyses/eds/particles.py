"""
Small particles enriched in an element (e.g. Ti- or Nb-rich MX carbides / carbonitrides in
a Ni alloy) in EDS element maps: pixels whose element-to-reference count ratio stands far
above the ratio of the surrounding metal, grouped into connected particles.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eds folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps
    from tem_analyses.eds.interface_profiles import bin_element_maps, oxygen_fraction_map
    from tem_analyses.eds.particles import find_enriched_particles

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    EDS_FILE = DATA_DIR / "EDS map.emd"
    ELEMENTS = ["Ni", "Cr", "Fe", "Mo", "Nb", "Ti", "O", "Pt"]

    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, ["Ti_Ka", "Nb_Ka", "Ni_Ka", "O_Ka", "Cr_Ka", "Fe_Ka"],
                        elements_in_sample=ELEMENTS)
    maps = bin_element_maps(maps, block_size_px=4)
    o_fraction = oxygen_fraction_map(maps, metal_lines=["Cr_Ka", "Fe_Ka", "Ni_Ka"], smoothing_sigma_px=0)

    result = find_enriched_particles(maps, ["Ti", "Nb"], "Ni", oxygen_fraction_map=o_fraction)
    for particle in result["particles"]:
        print(particle["equivalent_diameter_nm"], particle["Ti_per_Ni_counts"], particle["Nb_per_Ni_counts"])
    # result["particle_mask"] (True on particles) can be drawn with tem_analyses.shared_figures.figures.save_map_figure

WHAT IT CALCULATES (the criterion of the IN625 wear-track paper's Supplementary particle figure:
analysis/eds_quant/eds_particles_fig.py -> out/eds_particles_summary.json, the same as
mstk/eds.py find_particles; NOT the first screening script eds_particles.py, see NOTES)
  1. Every map is smoothed by the mean of smoothing_size_px x smoothing_size_px (3 x 3) pixels.
  2. Ratio maps: element counts / reference counts (e.g. Ti-Ka / Ni-Ka) in every pixel.
  3. The metal: pixels with O fraction below metal_oxygen_fraction_below (0.15) whose reference
     counts are above their reference_lowest_percentile (20 %) (so not vacuum, holes or the cap).
  4. Enriched pixels: ratio more than significance_sd (6) standard deviations above its mean over
     the metal, for any of the elements, and themselves in the metal (O fraction below 0.15). The
     standard deviation is measured on the metal, so it holds both the counting noise and the real
     scatter of the matrix: 6 standard deviations is a conservative detection limit (for normal
     noise, one pixel in 10^9 passes by chance; cf. L. A. Currie, Anal. Chem. 40 (1968) 586 on
     detection limits from the spread of blank measurements).
  5. A morphological opening (3 x 3 cross; J. Serra, Image Analysis and Mathematical Morphology,
     Academic Press 1982) removes single pixels and one-pixel lines; connected groups of at least
     minimum_pixels (10) pixels whose mean reference counts exceed minimum_reference_fraction (0.15)
     x the metal mean (so the particle lies inside the lamella, not over a hole) are the particles.
  6. Per particle: number of pixels, equivalent circle diameter 2 sqrt(area / pi), centre, mean
     element / reference count ratios in the particle and in the metal around (metal minus particles),
     and the reference counts relative to the metal (how much matrix the beam still passes through).
  Paper values (LP RT, 4 x 4 binned, 11.8 nm pixels): three particles of 394, 462 and 50 nm with
  Ti/Ni count ratios of 926, 137 and 0.03 against 0.0025 in the metal.

NOTES
  - Count ratios, not compositions: they show enrichment, but turning them into at% needs k-factors
    (tem_analyses/eds/cliff_lorimer.py) and summed spectra of the particle.
  - The paper's first screening script (eds_particles.py) used another criterion: ratio > 3 x the
    metal median AND an excess of 5 Poisson standard deviations, >= 3 pixels, particles in the oxide
    kept. It needs the gross counts of the window, which element_maps does not return, and it found
    10 groups of 3-43 px in the oxide of LP 700 C. The criterion here keeps only particles in the
    metal; on the paper's six maps it finds exactly the particles of the paper's figure (checked).
  - Particles smaller than about 2 x 2 binned pixels cannot pass the opening; bin less for small
    particles (at the cost of noise).
  - A particle over a hole or at the lamella edge has few reference counts and a high ratio from
    noise; minimum_reference_fraction removes most of these. Check every particle in the maps.
  - Check overlaps of the lines you use (element_maps warns about them for the elements you list):
    e.g. Ti-Ka (4.51 keV) overlaps Ba-La (4.47 keV), and Ti-Kb (4.93 keV) overlaps V-Ka (4.95 keV).
"""

import numpy as np
from scipy import ndimage

from tem_analyses.eds.xray_lines import element_of_line


def find_enriched_particles(maps, element, reference_element, oxygen_fraction_map=None, significance_sd=6.0,
                            metal_oxygen_fraction_below=0.15, reference_lowest_percentile=20.0, minimum_pixels=10,
                            minimum_reference_fraction=0.15, smoothing_size_px=3):
    """Particles enriched in `element` relative to `reference_element` (see the top of this file).

    maps:                 {line: TEMData map} from element_maps (or bin_element_maps), holding the lines
                          of element and reference_element.
    element:              e.g. "Ti", or a list such as ["Ti", "Nb"] (enriched in ANY of them).
    reference_element:    the matrix element, e.g. "Ni".
    oxygen_fraction_map:  from tem_analyses.eds.interface_profiles.oxygen_fraction_map (same pixels as maps), to keep
                          oxide out of the metal reference and out of the particles; None = no oxide.
    The other settings are explained at the top of this file (steps 1-5).

    Returns {"particles": [one dict per particle], "particle_mask": boolean array (True on particles),
             "metal_mask": boolean array (the metal of step 3)}.
    Each particle: number_of_pixels, equivalent_diameter_nm, centre_row_px, centre_column_px,
    centre_y_nm, centre_x_nm, <El>_per_<Ref>_counts, <El>_per_<Ref>_counts_in_metal (for each element),
    <Ref>_counts_relative_to_metal.
    """
    elements = [element] if isinstance(element, str) else list(element)
    element_lines = [_line_of(maps, name) for name in elements]
    reference_line = _line_of(maps, reference_element)
    elements = [element_of_line(line) for line in element_lines]
    reference = element_of_line(reference_line)
    pixel_size, pixel_units = maps[reference_line].pixel_size
    if pixel_units != "nm":
        raise ValueError(f"The maps are calibrated in '{pixel_units}', not nm; read the file with a reader of this package.")

    # 1-2. smoothed counts and ratio maps
    reference_counts = _mean_filtered(maps[reference_line], smoothing_size_px)
    safe_reference = np.maximum(reference_counts, 1e-3)          # no division by 0 in empty pixels
    ratios = {name: _mean_filtered(maps[line], smoothing_size_px) / safe_reference
              for name, line in zip(elements, element_lines)}
    oxygen = np.zeros_like(reference_counts) if oxygen_fraction_map is None else _values(oxygen_fraction_map)
    oxygen = np.nan_to_num(oxygen, nan=0.0)
    not_oxide = oxygen < metal_oxygen_fraction_below

    # 3. the metal reference
    metal = not_oxide & (reference_counts > np.percentile(reference_counts, reference_lowest_percentile))
    if metal.sum() < 2:
        raise ValueError("Too few metal pixels to measure the metal's ratio; check the O fraction and the maps.")

    # 4. enriched pixels: ratio far above the metal's
    enriched = np.zeros(reference_counts.shape, dtype=bool)
    for name in elements:
        spread = ratios[name][metal].std() + 1e-12
        enriched |= (ratios[name] - ratios[name][metal].mean()) / spread > significance_sd
    enriched &= not_oxide

    # 5. clean, group, keep large groups inside the lamella
    groups, number_of_groups = ndimage.label(ndimage.binary_opening(enriched))
    metal_reference_mean = reference_counts[metal].mean()
    kept = [number for number in range(1, number_of_groups + 1)
            if (groups == number).sum() >= minimum_pixels
            and reference_counts[groups == number].mean() > minimum_reference_fraction * metal_reference_mean]
    particle_mask = np.isin(groups, kept)

    # 6. describe every particle
    metal_around = metal & ~particle_mask
    particles = []
    particle_groups, number_of_particles = ndimage.label(particle_mask)
    for number in range(1, number_of_particles + 1):
        pixels = particle_groups == number
        centre_row, centre_column = ndimage.center_of_mass(pixels)
        particle = {"number_of_pixels": int(pixels.sum()),
                    "equivalent_diameter_nm": float(2 * np.sqrt(pixels.sum() / np.pi) * pixel_size),
                    "centre_row_px": float(centre_row), "centre_column_px": float(centre_column),
                    "centre_y_nm": float(centre_row * pixel_size), "centre_x_nm": float(centre_column * pixel_size)}
        for name in elements:
            particle[f"{name}_per_{reference}_counts"] = float(ratios[name][pixels].mean())
            particle[f"{name}_per_{reference}_counts_in_metal"] = float(ratios[name][metal_around].mean())
        particle[f"{reference}_counts_relative_to_metal"] = float(reference_counts[pixels].mean()
                                                                  / reference_counts[metal_around].mean())
        particles.append(particle)
    return {"particles": particles, "particle_mask": particle_mask, "metal_mask": metal}


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _values(data):
    """A float numpy array from a TEMData map or an array."""
    values = data.data if hasattr(data, "axes") and hasattr(data, "data") else data
    return np.asarray(values, dtype=float)


def _mean_filtered(element_map, size):
    """Mean of size x size pixels around every pixel (net counts, negative values kept, as in the paper)."""
    values = _values(element_map)
    return ndimage.uniform_filter(values, size) if size > 1 else values


def _line_of(maps, name):
    """The key of maps for an element ("Ti") or a line ("Ti_Ka")."""
    if name in maps:
        return name
    lines = [line for line in maps if element_of_line(line) == name]
    if len(lines) != 1:
        raise KeyError(f"Need exactly one map of {name}; maps hold {list(maps)}. Give the line, e.g. '{name}_Ka'.")
    return lines[0]
