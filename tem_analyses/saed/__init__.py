"""
saed: selected-area electron diffraction. Find the pattern centre, measure
rings and spots, fit the spot lattice, identify the zone axis and index the spots.

    from tem_analyses.saed.pattern_center import find_pattern_center          # centre of the pattern (pixels)
    from tem_analyses.saed.radial_profile import (
        radial_profile,                # mean intensity against k (1/nm)
        save_radial_profile_figure,    # plot of it, with expected ring positions
    )
    from tem_analyses.saed.ring_d_spacings import ring_d_spacings              # rings: d-spacings and hkl families
    from tem_analyses.saed.diffraction_spots import find_diffraction_spots    # spot positions and intensities
    from tem_analyses.saed.spot_lattice import fit_spot_lattice                # 2-D lattice through the spots
    from tem_analyses.saed.zone_axis import (
        identify_zone_axis,            # zone axis [uvw] and the hkl of every spot
        save_indexed_pattern_figure,   # the pattern with hkl labels
    )

A typical spot-pattern analysis is just:
    match = identify_zone_axis(pattern, crystal)
because it finds the spots, the centre and the lattice itself.

Checks of what the spots off the matrix net (and the spot shapes) mean, each against
random-rotation controls (ported from the Wrought IN625 paper's code):
    from tem_analyses.saed.holz_check import (
        check_holz_spots,              # spots on higher-order Laue zones: order, hkl, excitation error, best tilt
        save_holz_check_figure,        # the pattern with the HOLZ spots and rings
    )
    from tem_analyses.saed.streak_check import (
        streak_origin_test,            # streaks along their own tangents (lattice rotation) or one direction (instrument)?
        save_streak_check_figure,      # the pattern with the measured spot shapes
    )
    from tem_analyses.saed.twin_check import off_zone_twin_test        # leftover spots from a slightly tilted twin or matrix?
    from tem_analyses.saed.second_phase_search import (
        second_phase_test,             # best zone-axis net of each candidate phase, fitted lattice parameter, P
        random_rotation_null_test,     # full-search null test of any count a search returns
        zone_net_table,                # the zero-layer net (|a|, |b|, angle, hkl) of every zone of a crystal
    )
e.g.  holz = check_holz_spots(pattern, match, crystal);  print(holz.summary())
"""
