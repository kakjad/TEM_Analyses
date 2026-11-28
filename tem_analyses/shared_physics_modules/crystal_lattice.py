"""
Crystal lattices: describe a crystal, and compute d-spacings, angles between
planes and which reflections are allowed. Used by the SAED and calibration
packages; works for every crystal system (cubic, hexagonal, ..., triclinic).

HOW TO USE

    from tem_analyses.shared_physics_modules.crystal_lattice import (make_crystal, read_crystal_cif, d_spacing_nm,
                                                        angle_between_planes_deg, allowed_reflections)

    copper = make_crystal("Cu", a_nm=0.3615, space_group=225, atoms=[("Cu", (0, 0, 0))])
    print(d_spacing_nm(copper, (1, 1, 1)))                 # 0.2087 nm
    print(angle_between_planes_deg(copper, (1, 1, 1), (2, 0, 0)))   # 54.74 deg
    table = allowed_reflections(copper, min_d_spacing_nm=0.08)    # one row per (hkl)
    print(table.head())

    titanium = make_crystal("Ti", a_nm=0.2951, c_nm=0.4684, gamma_deg=120,
                            space_group=194, atoms=[("Ti", (1/3, 2/3, 1/4))])
    crystal = read_crystal_cif(r"C:\\path\\to\\structure.cif")      # or from a .cif file

WHAT IT CALCULATES
  - The metric tensor G of the lattice and its inverse G* (the reciprocal metric).
    d(hkl) = 1 / sqrt(h G* h);  the angle between plane normals g1, g2 follows from
    cos = g1 G* g2 / (|g1| |g2|)  (De Graef, Introduction to Conventional TEM, 2003, ch. 1;
    Williams & Carter, Transmission Electron Microscopy, 2nd ed. 2009, ch. 18).
  - Atom positions: the atoms you give (one per symmetry-distinct site) are copied to
    every equivalent position with the space group's symmetry operations
    (International Tables for Crystallography Vol. A), using diffpy.structure.
  - Allowed reflections: the kinematic structure factor F(hkl) = sum_j f_j exp(2 pi i (h x_j + k y_j + l z_j)).
    Reflections with F = 0 (systematic absences, e.g. mixed h, k, l in fcc) are extinct.
    The scattering factor f_j is approximated by the atomic number Z. That is enough to
    decide which reflections exist (also weak superlattice reflections of ordered alloys,
    where F = f_A - f_B), but `relative_strength` is only a rough guide, not an intensity.

NOTES
  - Lengths in nm (a CIF gives Å; read_crystal_cif converts). Angles in degrees.
  - Hexagonal crystals use three Miller indices (h k l), not four (h k i l); i = -(h + k).
  - Space groups with two origin choices use diffpy's default, origin choice 1 (e.g. diamond
    Fd-3m, 227: Si at (0, 0, 0), not (1/8, 1/8, 1/8)). A .cif file avoids this question.
  - Dynamical diffraction (double diffraction) can make kinematically forbidden spots
    appear in real patterns, e.g. (0001) in hcp. allowed_reflections is kinematic.
"""

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from diffpy.structure import load_structure
from diffpy.structure.spacegroups import GetSpaceGroup

ATOMIC_NUMBERS = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "Na": 11, "Mg": 12,
    "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23,
    "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33,
    "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53,
    "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63,
    "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73,
    "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83,
    "Th": 90, "U": 92,
}


@dataclass
class Crystal:
    """A crystal: lattice parameters (nm, degrees), space group, and every atom in the unit cell."""
    name: str
    a_nm: float
    b_nm: float
    c_nm: float
    alpha_deg: float
    beta_deg: float
    gamma_deg: float
    space_group: int
    atom_elements: list = field(default_factory=list)       # one element symbol per atom in the cell
    atom_positions: np.ndarray = None                       # (n_atoms, 3) fractional coordinates


def make_crystal(name, a_nm, b_nm=None, c_nm=None, alpha_deg=90.0, beta_deg=90.0, gamma_deg=90.0,
                 space_group=1, atoms=(("X", (0.0, 0.0, 0.0)),)):
    """Describe a crystal.

    a_nm, b_nm, c_nm:   lattice parameters in nm (b and c default to a).
    alpha/beta/gamma:   lattice angles in degrees.
    space_group:        International Tables number (225 = fcc Fm-3m, 229 = bcc Im-3m, 194 = hcp P6_3/mmc,
                        227 = diamond Fd-3m, 221 = Pm-3m e.g. B2 ordered).
    atoms:              one entry per symmetry-distinct site: (element, (x, y, z) fractional).
                        The space group fills in all equivalent positions.
    """
    b_nm = a_nm if b_nm is None else b_nm
    c_nm = a_nm if c_nm is None else c_nm
    elements, positions = _expand_atoms(atoms, space_group)
    return Crystal(name, float(a_nm), float(b_nm), float(c_nm), float(alpha_deg), float(beta_deg),
                   float(gamma_deg), int(space_group), elements, positions)


def read_crystal_cif(path, name=None):
    """A Crystal from a .cif file (lattice converted from Å to nm; all atoms of the unit cell)."""
    structure = load_structure(str(path))
    lattice = structure.lattice
    space_group = 1
    try:
        from diffpy.structure.parsers import get_parser
        parser = get_parser("cif")
        parser.parse_file(str(path))
        space_group = int(parser.spacegroup.number)
    except Exception:
        pass       # the atoms are already the full cell, so symmetry is not needed for F(hkl)
    elements = [_element_symbol(atom.element) for atom in structure]
    positions = np.array([atom.xyz for atom in structure], dtype=float) % 1.0
    return Crystal(name or str(path).split("\\")[-1].split("/")[-1].rsplit(".", 1)[0],
                   lattice.a / 10, lattice.b / 10, lattice.c / 10, lattice.alpha, lattice.beta, lattice.gamma,
                   space_group, elements, positions)


def d_spacing_nm(crystal, hkl):
    """Spacing (nm) of the (hkl) planes. hkl may be one (h, k, l) or an (n, 3) array."""
    g = reciprocal_length_per_nm(crystal, hkl)
    return 1.0 / g


def reciprocal_length_per_nm(crystal, hkl):
    """|g(hkl)| = 1/d in 1/nm."""
    hkl = np.atleast_2d(np.asarray(hkl, dtype=float))
    lengths = np.sqrt(np.einsum("ni,ij,nj->n", hkl, reciprocal_metric_tensor(crystal), hkl))
    return lengths[0] if lengths.size == 1 else lengths


def angle_between_planes_deg(crystal, hkl1, hkl2):
    """Angle (degrees) between the normals of planes (hkl1) and (hkl2)."""
    g_star = reciprocal_metric_tensor(crystal)
    h1, h2 = np.asarray(hkl1, float), np.asarray(hkl2, float)
    cosine = h1 @ g_star @ h2 / np.sqrt((h1 @ g_star @ h1) * (h2 @ g_star @ h2))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def zone_axis_of(hkl1, hkl2):
    """The zone axis [uvw] containing two reflections (Weiss zone law: uvw = hkl1 x hkl2), made as small as possible."""
    uvw = np.cross(np.asarray(hkl1, int), np.asarray(hkl2, int))
    divisor = np.gcd.reduce(np.abs(uvw[uvw != 0])) if np.any(uvw) else 1
    return tuple(int(v) for v in uvw // divisor)


def allowed_reflections(crystal, min_d_spacing_nm, include_extinct=False):
    """Table of reflections (h, k, l) with d >= min_d_spacing_nm, excluding (000).

    Columns: h, k, l, d_nm, g_per_nm (= 1/d), structure_factor (|F| with f = Z),
    relative_strength (|F|^2 / largest |F|^2), allowed (False = systematically absent).
    Extinct reflections are left out unless include_extinct=True.
    """
    g_max = 1.0 / min_d_spacing_nm
    # largest index needed along each axis: |h| <= g_max * a (and the same for k, l)
    limits = [int(np.ceil(g_max * length)) for length in (crystal.a_nm, crystal.b_nm, crystal.c_nm)]
    hkl = np.array([index for index in product(*(range(-n, n + 1) for n in limits)) if any(index)], dtype=float)
    g = reciprocal_length_per_nm(crystal, hkl)
    hkl, g = hkl[g <= g_max + 1e-12], g[g <= g_max + 1e-12]

    scattering = np.array([ATOMIC_NUMBERS.get(element, 1) for element in crystal.atom_elements], dtype=float)
    phases = 2j * np.pi * hkl @ crystal.atom_positions.T                    # (n_reflections, n_atoms)
    amplitude = np.abs(np.exp(phases) @ scattering)
    allowed = amplitude > 1e-6 * scattering.sum()
    table = pd.DataFrame({"h": hkl[:, 0].astype(int), "k": hkl[:, 1].astype(int), "l": hkl[:, 2].astype(int),
                          "d_nm": 1.0 / g, "g_per_nm": g, "structure_factor": amplitude,
                          "relative_strength": amplitude ** 2 / (amplitude ** 2).max(), "allowed": allowed})
    if not include_extinct:
        table = table[table.allowed]
    return table.sort_values(["g_per_nm", "h", "k", "l"], ascending=[True, False, False, False]).reset_index(drop=True)


# ------------------------------------------------------------------------------
# lattice geometry
# ------------------------------------------------------------------------------
def metric_tensor(crystal):
    """Direct metric tensor G (nm^2): G_ij = a_i . a_j."""
    a, b, c = crystal.a_nm, crystal.b_nm, crystal.c_nm
    alpha, beta, gamma = np.radians([crystal.alpha_deg, crystal.beta_deg, crystal.gamma_deg])
    return np.array([[a * a, a * b * np.cos(gamma), a * c * np.cos(beta)],
                     [a * b * np.cos(gamma), b * b, b * c * np.cos(alpha)],
                     [a * c * np.cos(beta), b * c * np.cos(alpha), c * c]])


def reciprocal_metric_tensor(crystal):
    """Reciprocal metric tensor G* = inverse of G (1/nm^2)."""
    return np.linalg.inv(metric_tensor(crystal))


def _expand_atoms(atoms, space_group):
    """Copy each atom to all positions equivalent under the space group; remove duplicates."""
    operations = list(GetSpaceGroup(int(space_group)).iter_symops())
    elements, positions = [], []
    for element, xyz in atoms:
        site = []
        for operation in operations:
            new = np.asarray(operation(np.asarray(xyz, dtype=float)), dtype=float) % 1.0
            if not any(np.allclose(_wrapped_difference(new, old), 0, atol=1e-4) for old in site):
                site.append(new)
        elements += [_element_symbol(element)] * len(site)
        positions += site
    return elements, np.array(positions)


def _wrapped_difference(p, q):
    d = (np.asarray(p) - np.asarray(q)) % 1.0
    return np.minimum(d, 1.0 - d)


def _element_symbol(text):
    """'Cu', 'Cu2+', 'CU' -> 'Cu'."""
    letters = "".join(ch for ch in str(text) if ch.isalpha())
    return letters[:2].capitalize() if letters[:2].capitalize() in ATOMIC_NUMBERS else letters[:1].upper()
