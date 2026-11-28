"""
Dislocation density from TEM measurements: from the dislocation-cell size (Holt's
relation) or from a line-intercept count of dislocations in a foil of known
thickness (Ham's method).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.dislocation_cells.cell_walls import find_cell_walls
    from tem_analyses.dislocation_cells.cell_size import cell_size_by_line_intercept
    from tem_analyses.dislocation_cells.wall_profiles import interior_line_density
    from tem_analyses.dislocation_cells.dislocation_density import density_from_cell_size, density_from_line_density

    image = read_dm(r"C:\\path\\to\\bright_field_15kx.dm4")
    walls = find_cell_walls(image)
    cells = cell_size_by_line_intercept(walls)
    for k in (10, 20):                                   # Holt's constant: choose and report it
        print(k, density_from_cell_size(cells["mean_intercept_length_nm"], holt_constant=k), "m^-2")

    interior = interior_line_density(image, walls["cell_interiors"])
    rho = density_from_line_density(interior["number_of_crossings"], interior["test_line_length_nm"],
                                    foil_thickness_nm=100.0)   # measure t (e.g. EELS log-ratio), do not guess
    print(rho, "m^-2")

WHAT IT CALCULATES
  density_from_cell_size(cell_size_nm, holt_constant): Holt's relation between the
    dislocation-cell size d and the dislocation density rho, d = K / sqrt(rho), i.e.
        rho = (K / d)^2
    (D. L. Holt, "Dislocation cell formation in metals", J. Appl. Phys. 41 (1970) 3197).
    K is dimensionless and of order 10-20 in fcc metals (measured for copper by Staker
    & Holt, Acta Metall. 20 (1972) 569); it is not universal, so it has no default here:
    choose it from the literature for your material and report it with the result.
  density_from_line_density(number_of_crossings, test_line_length_nm, foil_thickness_nm):
    Ham's line-intercept method: test lines of total length L are drawn on the
    micrograph and the N intersections with dislocation images are counted; for
    dislocation lines oriented at random in a foil of thickness t,
        rho = 2 N / (L t)
    (R. K. Ham, "The determination of dislocation densities in thin films",
    Phil. Mag. 6 (1961) 1183; see also Hirsch, Howie, Nicholson, Pashley & Whelan,
    Electron Microscopy of Thin Crystals, Butterworths, London, 1965).
  Both return the density in m^-2 (lines per square metre, the unit used in papers);
  arrays work too (one value per element).

NOTES
  - Holt's relation is an empirical scaling for cell structures formed by plastic
    deformation; for solidification cells of additively manufactured alloys it is at
    best an order-of-magnitude estimate.
  - L from cell_size_by_line_intercept is a projected 2-D intercept (it underestimates
    the 3-D cell size), and it depends on the wall-detector settings.
  - Ham's count misses dislocations that are out of contrast (g.b = 0) and those that
    leave the foil during preparation, so it is a lower bound; the result scales as
    1 / t, so the foil thickness must be measured, not assumed.
"""

import numpy as np

NM_PER_M = 1e9


def density_from_cell_size(cell_size_nm, holt_constant):
    """Dislocation density (m^-2) from the cell size d (nm) by Holt's relation rho = (K / d)^2."""
    cell_size_m = np.asarray(cell_size_nm, dtype=float) / NM_PER_M
    if np.any(cell_size_m <= 0):
        raise ValueError("cell_size_nm must be positive.")
    return (holt_constant / cell_size_m) ** 2


def density_from_line_density(number_of_crossings, test_line_length_nm, foil_thickness_nm):
    """Dislocation density (m^-2) from N crossings on test lines of length L (nm) in a foil of
    thickness t (nm), by Ham's line-intercept method rho = 2 N / (L t)."""
    crossings = np.asarray(number_of_crossings, dtype=float)
    length_m = np.asarray(test_line_length_nm, dtype=float) / NM_PER_M
    thickness_m = np.asarray(foil_thickness_nm, dtype=float) / NM_PER_M
    if np.any(length_m <= 0) or np.any(thickness_m <= 0):
        raise ValueError("test_line_length_nm and foil_thickness_nm must be positive.")
    return 2 * crossings / (length_m * thickness_m)
