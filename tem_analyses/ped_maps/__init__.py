"""
ped_maps: journal-ready maps of PED orientation maps (NanoMegas ASTAR), read with
tem_analyses/file_readers/ang.py (read_ang) or tem_analyses/file_readers/oim.py (read_oim), and the grain
refinement beneath a surface (grain size against depth).

    from tem_analyses.ped_maps.ped_maps import (
        save_reliability_map_figure,   # ASTAR reliability (how unambiguous each solution is)
        save_index_map_figure,         # correlation index (how well the best template matches)
        save_phase_map_figure,         # phase of each reliably indexed point
        save_ipf_z_map_figure,         # IPF-Z: crystal direction along the beam, TSL colours
        save_ipf_color_key_figure,     # the IPF colour triangle
        ipf_z_colors,                  # the IPF-Z colours themselves, (rows, cols, 3)
        laue_group,                    # the crystal symmetry used for colouring
    )
    from tem_analyses.ped_maps.grain_refinement_depth import (
        intercept_length_vs_depth,     # mean linear intercept between >15 deg boundaries, per depth bin
        refined_layer_depth,           # depth (um) where the refined surface layer ends
        save_intercept_profile_figure, # intercept against depth, one curve per profile
    )
"""
