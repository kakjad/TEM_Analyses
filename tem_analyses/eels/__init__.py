"""
eels: electron energy-loss spectroscopy. Works on the TEMData that file_readers return:
a spectrum (kind "spectrum") or a spectrum image (kind "spectrum_image", axes y, x, energy),
energy in eV. Every module starts with a HOW TO USE example.

    from tem_analyses.eels.zero_loss_peak import (
        find_zero_loss_peak,          # energy of the zero-loss peak (one number, or a map)
        align_zero_loss_peaks,        # shift every pixel's spectrum so its zero-loss peak is at 0 eV
        zero_loss_peak_width,         # full width at half maximum of the zero-loss peak (energy resolution)
    )
    from tem_analyses.eels.thickness import (
        relative_thickness_log_ratio, # t/lambda of one spectrum, log-ratio method
        thickness_map,                # t/lambda (or t in nm) for every pixel of a spectrum image
        mean_free_path_malis,         # inelastic mean free path from beam energy, beta and composition
        mean_free_path_iakoubovskii,  # inelastic mean free path from beam energy, alpha, beta and density
        effective_atomic_number,      # Z_eff of an alloy or compound (used by mean_free_path_malis)
        thickness_nm,                 # t = (t/lambda) * lambda
        save_thickness_map_figure,    # journal-ready thickness map with scale bar
    )
    from tem_analyses.eels.background import (
        fit_power_law_background,     # A and r of the background A * E^-r before an edge
        subtract_power_law_background,# spectrum minus that background
    )
    from tem_analyses.eels.edges import (
        edge_signal,                  # background-subtracted counts of one edge, with uncertainty
        edge_signal_map,              # the same for every pixel of a spectrum image
        edge_signal_ratio,            # ratio of two edge signals, with uncertainty
        EDGE_ONSET_ENERGIES_EV,       # tabulated edge energies, e.g. EDGE_ONSET_ENERGIES_EV["Ni-L2,3"] = 855
    )
    from tem_analyses.eels.drift_check import (
        zero_loss_drift,              # energy drift during the scan: ZLP map, smooth drift model, pixel scatter
    )
    from tem_analyses.eels.energy_calibration import (
        calibrate_energy_from_white_lines,  # energy axis fitted to white lines of known energy (e.g. Cr-L3, Ni-L3)
    )
    from tem_analyses.eels.denoising import (
        bin_spectrum_image,           # add up (or average) factor x factor blocks of pixels
        pca_denoise,                  # Poisson-weighted PCA: rebuild from the first few components
    )
    from tem_analyses.eels.fine_structure import (
        white_line_ratio,             # L3/L2 white-line ratio of one spectrum (two Gaussians on a line)
        l3_peak_energy,               # energy and width of the L3 white line of one spectrum
        chemical_shift,               # L3 energy of one spectrum minus that of a reference spectrum
        edge_jump_ratio,              # edge signal / background under it (e.g. O-K), with uncertainty
    )
    from tem_analyses.eels.chemical_state_maps import (
        reference_pixels_by_percentile,   # metal and oxide reference pixels from percentile rules
        oxidised_fraction_map,        # per-pixel oxidised fraction from the edge shape (two-reference fit)
        l3_shift_map,                 # per-pixel L3 centroid minus that of the metal pixels (eV)
        pre_peak_ratio_map,           # per-pixel O-K pre-peak / main-peak ratio
        save_chemical_state_maps_figure,  # the maps side by side, journal-ready, with scale bars
    )
    from tem_analyses.eels.phase_mapping import (
        fit_reference_spectra,        # per-pixel amounts of given reference spectra (MLLS) + fit residual
        phase_clusters,               # k-means groups of pixels from feature maps (e.g. O share, Cr/(Cr+Ni))
        phase_spectra,                # summed spectrum of every group
    )
    from tem_analyses.eels.reliability_checks import (
        detector_gain_from_noise,     # counts recorded per electron, from the noise of the raw data
        split_half_correlation,       # r of a map made from two independent halves of the counts
        fourier_ratio_deconvolution,  # remove plural scattering from core-loss edges (Fourier ratio)
    )
"""
