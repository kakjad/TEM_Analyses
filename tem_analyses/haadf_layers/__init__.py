"""
haadf_layers: layers in HAADF-STEM cross-sections (e.g. protective cap / oxide / TTS / matrix
of a wear track): where the interfaces are, and how thick the layers between them are.
Works on TEMData images in nm from file_readers (e.g. read_emd(path, detector="HAADF")).
Every module starts with a HOW TO USE example.

    from tem_analyses.haadf_layers.registration import register_image      # where a small image (EDS HAADF) lies in a large one
    from tem_analyses.haadf_layers.interfaces import (
        trace_interface,              # interface at the strongest brightness change near a guide line
        cap_interface,                # top of the layer under a bright protective cap (half-way brightness)
        interfaces_from_element_map,  # interfaces where an EDS map (e.g. O fraction) falls below given levels
    )
    from tem_analyses.haadf_layers.layer_thickness import (
        layer_thicknesses,            # mean and spread of each layer's thickness (nm) between interfaces
        save_layer_figure,            # the image with the interfaces drawn on it (PNG + TIFF)
    )

An "interface" is a dict: column_px, row_px, x_nm, y_nm (depth from the image top), defined
(False where only continued from neighbours), pixel_size_nm, found_by (tem_analyses/haadf_layers/_image_values.py).
"""
