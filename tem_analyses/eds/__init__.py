"""
eds: energy-dispersive X-ray spectroscopy (EDS) in the TEM / STEM: where the
X-ray lines are, how many counts each line has (in one spectrum or in every
pixel of a spectrum image), and the composition from those counts.

    from tem_analyses.eds.xray_lines import (
        XRAY_LINE_ENERGIES_KEV,       # energy of every K, L, M line ("Ni_Ka": 7.4724 keV), Bearden 1967
        K_ALPHA_1_AND_2_EV,           # K-alpha1 and K-alpha2 energies (eV), which make up each Ka peak
        ATOMIC_WEIGHTS,               # g/mol of every element in the table, IUPAC 2021
        element_of_line,              # "Ni_Ka" -> "Ni"
    )
    from tem_analyses.eds.line_intensities import (
        line_intensity,               # net counts of one line in one spectrum (window method)
        element_maps,                 # one map of net counts per line, from a spectrum image
        save_element_maps_figure,     # all maps in one journal-ready figure (PNG + TIFF)
        detector_fwhm_ev,             # detector resolution (FWHM) at any energy
    )
    from tem_analyses.eds.cliff_lorimer import cliff_lorimer_composition   # weight % and atomic %, your k-factors
    from tem_analyses.eds.interface_profiles import (
        bin_element_maps,             # sum n x n pixels of every element map (less noise, larger pixels)
        specimen_mask,                # True on the specimen: pixels with more than the fewest total counts
        oxygen_fraction_map,          # O counts / (O + metal counts) in every pixel
        oxide_mask,                   # oxide pixels: O fraction above the Otsu threshold, cleaned
        distance_from_interface_map,  # distance (nm) of every pixel from the oxide edge (- in the oxide)
        cation_fraction_map,          # Cliff-Lorimer atomic fraction of one element among the cations
        profile_against_distance,     # median of a map in distance bins (e.g. Cr fraction vs depth)
        depletion_summary,            # interface peak, metal minimum, far field, half-recovery distance
        apparent_diffusion_coefficient,   # D (m^2/s) from the half-recovery distance and the time
    )
    from tem_analyses.eds.particles import find_enriched_particles   # particles rich in an element (e.g. Ti, Nb) in the metal
    from tem_analyses.eds.element_partitioning import (
        composition_clusters,         # k-means clusters of the pixels by composition (matrix, oxide, ...)
        element_enrichment,           # each cluster's composition and enrichment of every element vs the matrix
    )

Spectra and spectrum images come from the readers, e.g.
tem_analyses.file_readers.emd.read_emd(path, detector="EDS (spectrum_image)", keep_on_disk=True).
"""
