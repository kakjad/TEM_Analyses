"""
virtual_imaging: images and average patterns from 4D-STEM and PED scans
(read with tem_analyses.file_readers.blo.read_blo or tem_analyses.file_readers.empad.read_empad).
Files of many GB are read a few scan rows at a time, never loaded whole.

    from tem_analyses.virtual_imaging.average_patterns import (
        mean_diffraction_pattern,          # the mean pattern of the whole scan
        region_mean_diffraction_pattern,   # the mean pattern of a rectangle of scan positions (e.g. one grain)
    )
    from tem_analyses.virtual_imaging.virtual_detectors import (
        disk_detector,                     # True/False mask: a disk on the detector (radius in 1/nm)
        ring_detector,                     # True/False mask: a ring on the detector (radii in 1/nm)
    )
    from tem_analyses.virtual_imaging.virtual_images import (
        virtual_bright_field,              # sum over a disk around the direct beam
        virtual_annular_dark_field,        # sum over a ring around the direct beam
        virtual_dark_field,                # sum over a disk around one diffraction spot
        virtual_image_from_detector,       # sum over any mask you made yourself
        save_virtual_image_figure,         # the image (+ the detector drawn on a pattern) as PNG + TIFF
    )
"""
