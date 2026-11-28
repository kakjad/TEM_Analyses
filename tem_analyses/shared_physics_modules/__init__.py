"""
shared_physics_modules: physics and crystallography used by several packages
(the readers and the analyses), written once here.

Nothing here reads files or draws figures. Students normally do not call these
directly; the readers and the analysis packages use them.

    from tem_analyses.shared_physics_modules.electron_wavelength import electron_wavelength_nm   # relativistic wavelength
    from tem_analyses.shared_physics_modules.crystal_lattice import (
        make_crystal,                 # describe a crystal: lattice, symmetry, atoms
        read_crystal_cif,             # the same, from a .cif file
        d_spacing_nm,                 # spacing of the (hkl) planes
        angle_between_planes_deg,     # angle between two plane normals
        allowed_reflections,          # every reflection that is not extinct
    )
"""
