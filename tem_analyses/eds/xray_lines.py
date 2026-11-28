"""
X-ray line energies and atomic weights for EDS: where each element's peaks sit
in a spectrum, and the atomic weights that turn weight % into atomic %.

HOW TO USE

    from tem_analyses.eds.xray_lines import ATOMIC_WEIGHTS, K_ALPHA_1_AND_2_EV, XRAY_LINE_ENERGIES_KEV, element_of_line

    print(XRAY_LINE_ENERGIES_KEV["Ni_Ka"])     # 7.472397 (keV)
    print(XRAY_LINE_ENERGIES_KEV["Pt_Ma"])     # 2.0505
    print(K_ALPHA_1_AND_2_EV["Mo"])            # (17479.34, 17374.3)  K-alpha1, K-alpha2 (eV)
    print(ATOMIC_WEIGHTS["Ni"])                # 58.6934 (g/mol)
    print(element_of_line("Mo_La"))            # Mo

    # every line of one element:
    print({name: energy for name, energy in XRAY_LINE_ENERGIES_KEV.items() if name.startswith("Mo_")})

LINE NAMES  "<element>_<line>", Siegbahn notation without Greek letters:
    Ka   K-alpha (K-alpha1 and K-alpha2 together, see below)    Kb   K-beta1
    La   L-alpha1      Lb   L-beta1      Lb2   L-beta2      Lg   L-gamma1      Ll   L-l (L3-M1)
    Ma   M-alpha1      Mb   M-beta
  Elements: C, N, O, Na to Zn, Ga (from FIB milling), Zr, Nb, Mo, Ag, Sn, W, Pt, Au.
  K lines above 30 keV (W, Pt, Au) are left out: TEM EDS spectra usually end at 20 or 40 keV.

WHERE THE NUMBERS COME FROM
  Line energies (keV; the X-ray tables use keV, the spectra in this package use eV,
  so line_intensities.py multiplies by 1000):
    - Ka, Kb, La, Lb, Lb2, Lg, Ma: J. A. Bearden, "X-ray wavelengths", Rev. Mod. Phys.
      39 (1967) 78, as printed in Table 1-2 of the X-ray Data Booklet (A. C. Thompson
      et al., Lawrence Berkeley National Laboratory, 3rd ed. 2009). The numbers in
      K_ALPHA_1_AND_2_EV and _BOOKLET_LINES_EV below are typed exactly as printed
      there (eV).
    - Ll: NIST X-ray Transition Energies database, SRD 128 (R. D. Deslattes et al.,
      Rev. Mod. Phys. 75 (2003) 35), "direct experimental" L3-M1 values; the booklet
      does not list Ll.
    - Mb (W, Pt, Au): Bearden (1967); not in the booklet, checked against Elam et al.
  Every energy was checked against a second, independent table (W. T. Elam,
  B. D. Ravel, J. R. Sieber, Radiat. Phys. Chem. 63 (2002) 121, via the xraydb
  package) and against the peak positions of a calibrated Super-X spectrum of IN625.

  Ka is the weighted mean of K-alpha1 and K-alpha2: (2 x Ka1 + Ka2) / 3. An EDS
  detector cannot separate these two lines (they are 1-230 eV apart, the detector
  resolution is 50-200 eV), so the measured K-alpha peak sits at their mean. The
  weights 2 : 1 are the number of electrons in the two levels they come from
  (2p3/2 holds 4, 2p1/2 holds 2). For light elements the booklet lists one value.
  K_ALPHA_1_AND_2_EV keeps both energies: for Nb, Mo, Ag and Sn the two lines are
  so far apart (95-230 eV) that the K-alpha peak is wider than one line, and
  line_intensities.py widens its windows accordingly.

  Atomic weights (g/mol): IUPAC standard atomic weights 2021 (T. Prohaska et al.,
  Pure Appl. Chem. 94 (2022) 573). For elements whose standard weight is an
  interval (C, N, O, Mg, Si, S, Cl, Ar) the IUPAC "conventional" value is used.

NOTES
  - Peak positions in a real spectrum can differ by a few eV from the table: the
    energy calibration of the spectrometer, overlapping weak lines, and (for the
    L lines of Ti to Zn and the K lines of C, N, O) the chemical state all shift
    the peak a little.
  - Zr is included because a Zr K-alpha peak (15.74 keV) shows in the IN625 wear-track
    spectrum; Zr L-alpha (2.042) sits under Pt M-alpha, Zr K-beta (17.67) next to Mo K-alpha.
  - Two lines closer than about one detector resolution (FWHM) cannot be told apart
    by EDS: e.g. Pt Ma (2.050) / Nb La (2.166) / Mo La (2.293) / P Ka (2.013), or
    O Ka (0.525) / Cr La (0.573) / Cr Ll (0.500) / V La (0.511). line_intensities.py
    warns about such overlaps.
"""

# ------------------------------------------------------------------------------
# K-alpha1 and K-alpha2 (eV), X-ray Data Booklet Table 1-2 (Bearden 1967).
# The Ka energy used for EDS is their weighted mean (see the top of this file).
# ------------------------------------------------------------------------------
K_ALPHA_1_AND_2_EV = {
    "Na": (1040.98, 1040.98), "Mg": (1253.60, 1253.60), "Al": (1486.70, 1486.27),
    "Si": (1739.98, 1739.38), "P": (2013.7, 2012.7), "S": (2307.84, 2306.64),
    "Cl": (2622.39, 2620.78), "Ar": (2957.70, 2955.63), "K": (3313.8, 3311.1),
    "Ca": (3691.68, 3688.09), "Sc": (4090.6, 4086.1), "Ti": (4510.84, 4504.86),
    "V": (4952.20, 4944.64), "Cr": (5414.72, 5405.509), "Mn": (5898.75, 5887.65),
    "Fe": (6403.84, 6390.84), "Co": (6930.32, 6915.30), "Ni": (7478.15, 7460.89),
    "Cu": (8047.78, 8027.83), "Zn": (8638.86, 8615.78), "Ga": (9251.74, 9224.82),
    "Zr": (15775.1, 15690.9), "Nb": (16615.1, 16521.0), "Mo": (17479.34, 17374.3),
    "Ag": (22162.92, 21990.3), "Sn": (25271.3, 25044.0),
}

# ------------------------------------------------------------------------------
# All other lines (eV), as printed in the X-ray Data Booklet Table 1-2 (Bearden 1967),
# except Ll (NIST SRD 128) and Mb (Bearden 1967); see the top of this file.
# ------------------------------------------------------------------------------
_BOOKLET_LINES_EV = {
    # light elements: one K-alpha value (K-alpha1 and K-alpha2 not separated)
    "C_Ka": 277.0, "N_Ka": 392.4, "O_Ka": 524.9,
    # K-beta1
    "Na_Kb": 1071.1, "Mg_Kb": 1302.2, "Al_Kb": 1557.45, "Si_Kb": 1835.94, "P_Kb": 2139.1,
    "S_Kb": 2464.04, "Cl_Kb": 2815.6, "Ar_Kb": 3190.5, "K_Kb": 3589.6, "Ca_Kb": 4012.7,
    "Sc_Kb": 4460.5, "Ti_Kb": 4931.81, "V_Kb": 5427.29, "Cr_Kb": 5946.71, "Mn_Kb": 6490.45,
    "Fe_Kb": 7057.98, "Co_Kb": 7649.43, "Ni_Kb": 8264.66, "Cu_Kb": 8905.29, "Zn_Kb": 9572.0,
    "Ga_Kb": 10264.2, "Zr_Kb": 17667.8, "Nb_Kb": 18622.5, "Mo_Kb": 19608.3, "Ag_Kb": 24942.4,
    "Sn_Kb": 28486.0,
    # L-alpha1 and L-beta1 of Ti to Ga
    "Ti_La": 452.2, "Ti_Lb": 458.4, "V_La": 511.3, "V_Lb": 519.2, "Cr_La": 572.8, "Cr_Lb": 582.8,
    "Mn_La": 637.4, "Mn_Lb": 648.8, "Fe_La": 705.0, "Fe_Lb": 718.5, "Co_La": 776.2, "Co_Lb": 791.4,
    "Ni_La": 851.5, "Ni_Lb": 868.8, "Cu_La": 929.7, "Cu_Lb": 949.8, "Zn_La": 1011.7, "Zn_Lb": 1034.7,
    "Ga_La": 1097.92, "Ga_Lb": 1124.8,
    # L lines of Zr, Nb, Mo, Ag, Sn, W, Pt, Au: L-alpha1, L-beta1, L-beta2, L-gamma1
    "Zr_La": 2042.36, "Zr_Lb": 2124.4, "Zr_Lb2": 2219.4, "Zr_Lg": 2302.7,
    "Nb_La": 2165.89, "Nb_Lb": 2257.4, "Nb_Lb2": 2367.0, "Nb_Lg": 2461.8,
    "Mo_La": 2293.16, "Mo_Lb": 2394.81, "Mo_Lb2": 2518.3, "Mo_Lg": 2623.5,
    "Ag_La": 2984.31, "Ag_Lb": 3150.94, "Ag_Lb2": 3347.81, "Ag_Lg": 3519.59,
    "Sn_La": 3443.98, "Sn_Lb": 3662.80, "Sn_Lb2": 3904.86, "Sn_Lg": 4131.12,
    "W_La": 8397.6, "W_Lb": 9672.35, "W_Lb2": 9961.5, "W_Lg": 11285.9,
    "Pt_La": 9442.3, "Pt_Lb": 11070.7, "Pt_Lb2": 11250.5, "Pt_Lg": 12942.0,
    "Au_La": 9713.3, "Au_Lb": 11442.3, "Au_Lb2": 11584.7, "Au_Lg": 13381.7,
    # M-alpha1
    "W_Ma": 1775.4, "Pt_Ma": 2050.5, "Au_Ma": 2122.9,
    # M-beta: Bearden (1967), not in the booklet
    "W_Mb": 1835.0, "Pt_Mb": 2127.0, "Au_Mb": 2204.0,
    # L-l (L3-M1): NIST SRD 128, direct experimental values
    "Ti_Ll": 395.35, "V_Ll": 446.46, "Cr_Ll": 500.33, "Mn_Ll": 556.22, "Fe_Ll": 615.30,
    "Co_Ll": 677.80, "Ni_Ll": 742.72, "Cu_Ll": 811.08, "Zn_Ll": 884.3, "Ga_Ll": 957.17,
    "Zr_Ll": 1792.11, "Nb_Ll": 1902.27, "Mo_Ll": 2015.71, "Ag_Ll": 2633.66, "Sn_Ll": 3045.014,
    "W_Ll": 7387.82, "Pt_Ll": 8268.2, "Au_Ll": 8494.03,
}


def _build_line_table():
    """All lines in keV, sorted by element (in the order of the periodic table) and energy."""
    energies_ev = dict(_BOOKLET_LINES_EV)
    for element, (k_alpha_1, k_alpha_2) in K_ALPHA_1_AND_2_EV.items():
        energies_ev[f"{element}_Ka"] = (2 * k_alpha_1 + k_alpha_2) / 3
    element_order = list(ATOMIC_WEIGHTS)
    names = sorted(energies_ev, key=lambda name: (element_order.index(element_of_line(name)), energies_ev[name]))
    return {name: round(energies_ev[name] / 1000, 6) for name in names}


def element_of_line(line):
    """The element of a line name: "Ni_Ka" -> "Ni". A plain element ("Ni") is returned unchanged."""
    return str(line).split("_")[0]


# ------------------------------------------------------------------------------
# IUPAC 2021 standard atomic weights (g/mol); conventional values for C, N, O, Mg, Si, S, Cl, Ar
# ------------------------------------------------------------------------------
ATOMIC_WEIGHTS = {
    "C": 12.011, "N": 14.007, "O": 15.999,
    "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815384, "Si": 28.085, "P": 30.973761998,
    "S": 32.06, "Cl": 35.45, "Ar": 39.95, "K": 39.0983, "Ca": 40.078, "Sc": 44.955907,
    "Ti": 47.867, "V": 50.9415, "Cr": 51.9961, "Mn": 54.938043, "Fe": 55.845, "Co": 58.933194,
    "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38, "Ga": 69.723,
    "Zr": 91.224, "Nb": 92.90637, "Mo": 95.95, "Ag": 107.8682, "Sn": 118.710,
    "W": 183.84, "Pt": 195.084, "Au": 196.966570,
}

XRAY_LINE_ENERGIES_KEV = _build_line_table()
