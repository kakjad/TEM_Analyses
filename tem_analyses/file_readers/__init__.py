"""
file_readers: open TEM files from different microscopes and programs.

    from tem_analyses.file_readers.dm import read_dm            # Gatan DigitalMicrograph .dm3 / .dm4
    from tem_analyses.file_readers.emd import read_emd          # Thermo Fisher Velox .emd and Berkeley .emd
    from tem_analyses.file_readers.ser import read_ser          # FEI / Thermo TIA .ser (+ .emi)
    from tem_analyses.file_readers.tif import read_tif          # .tif / .tiff
    from tem_analyses.file_readers.mrc import read_mrc          # .mrc
    from tem_analyses.file_readers.blo import read_blo          # NanoMegas ASTAR .blo (raw PED patterns)
    from tem_analyses.file_readers.empad import read_empad      # EMPAD 4D-STEM (.xml + .raw)
    from tem_analyses.file_readers.ang import read_ang          # NanoMegas ASTAR .ang (PED orientation map)
    from tem_analyses.file_readers.res import read_res          # NanoMegas ASTAR .res (PED orientation map, ASTAR's result file)
    from tem_analyses.file_readers.oim import read_oim          # EDAX OIM project .oim (PED orientation map)

IMAGES, PATTERNS, SPECTRA, 4D-STEM SCANS -> TEMData
Every reader except ang/res/oim returns a TEMData (tem_analyses/file_readers/tem_data.py):
    .data               the numbers (numpy array; a dask array with keep_on_disk=True)
    .axes               one Axis per array dimension: name, size, scale, offset, units
    .kind               what the data is, decided from the axis units:
                          "image"              (y, x)                  nm
                          "diffraction"        (ky, kx)                1/nm
                          "spectrum"           (energy,)               eV
                          "spectrum_image"     (y, x, energy)          nm, nm, eV
                          "image_stack"        (frame, y, x)
                          "diffraction_stack"  (frame, ky, kx)
                          "4d_stem"            (scan_y, scan_x, ky, kx)
                          "unknown"            anything else (axes keep the vendor's names)
    .metadata           the CORE settings, same keys in every reader (None = not recorded):
                          voltage_kV, tem_or_stem, signal_type, detector, exposure_time_s,
                          number_of_frames, dwell_time_s, magnification, camera_length_mm,
                          convergence_semiangle_mrad, collection_semiangle_mrad,
                          detector_collection_angles_mrad, stage_alpha_tilt_deg,
                          stage_beta_tilt_deg, acquisition_date_time, microscope
    .original_metadata  VENDOR EXTRAS: everything the file stores, unchanged, with the
                        vendor's names and units (see the top of each reader's file)
    .title, .source_file

UNITS (converted in the readers, never in analysis code)
    length nm | reciprocal space 1/nm (= 1/d, not 2 pi/d) | energy eV | time s |
    small angles mrad | tilts degrees | uncalibrated axes px

ORIENTATION MAPS (ang, res, oim) -> the EBSD_Analyses table
read_ang, read_res and read_oim return the same pandas table as the EBSD_Analyses toolkit, so its
packages (IPF, KAM, grains, boundaries) work on PED maps unchanged:
    phi1, PHI, phi2   Bunge Euler angles, radians
    x, y              position in µm
    phase             1 = first phase, 2 = second, ...; 0 = none
    indexed           True / False, each reader's own rule
plus ASTAR's own quality values (index, reliability) and scan details in table.attrs.

CRITICAL
1. Conversions happen in the readers. Analysis code reads .axes and .metadata only.
2. The core metadata is what the vendor recorded; some values (e.g. EELS angles in GMS)
   are typed in by the operator. Check them.
3. Reference frames differ between vendors (e.g. ASTAR's orientation frame is mirrored
   relative to the map); direction-dependent analyses need care.
"""
