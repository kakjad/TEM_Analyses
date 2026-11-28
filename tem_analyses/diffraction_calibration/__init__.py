"""
diffraction_calibration: correct the pixel size (1/nm per pixel) of diffraction
patterns with a pattern of a known standard. See calibrate_from_standard.py.

    from tem_analyses.diffraction_calibration.calibrate_from_standard import (
        calibration_factor_from_rings,    # from a ring pattern of a polycrystalline standard (e.g. Au)
        calibration_factor_from_spots,    # from a spot pattern of a single-crystal standard (e.g. Si [110])
        apply_calibration_factor,         # a corrected copy of any pattern taken at the same settings
    )
"""
