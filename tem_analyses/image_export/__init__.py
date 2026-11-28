"""
image_export: save TEM images and diffraction patterns for other programs.

    from tem_analyses.image_export.tif_export import (
        save_tif_with_pixel_size,   # one image -> calibrated TIFF for Fiji / ImageJ (+ .json settings)
        convert_folder_to_tif,      # every .emd / .dm3 / .dm4 in a folder -> calibrated TIFFs
    )
    from tem_analyses.image_export.png_export import (
        save_png_with_scale_bar,    # one image -> PNG with a burned-in scale bar
        convert_folder_to_png,      # every image in a folder -> PNGs with scale bars
    )

Built on the user's own converter (emd_to_tiff.py): the same two TIFF modes, "view"
(8-bit, stretched, for any viewer) and "lossless" (the original numbers, for analysis).
"""
