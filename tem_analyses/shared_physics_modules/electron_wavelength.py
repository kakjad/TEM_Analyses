"""
The relativistic electron wavelength. Used by the readers (to turn scattering
angles into 1/nm) and by the SAED and EELS packages.

HOW TO USE

    from tem_analyses.shared_physics_modules.electron_wavelength import electron_wavelength_nm

    wavelength = electron_wavelength_nm(300)      # 0.0019687 nm at 300 kV

WHAT IT CALCULATES
  The wavelength of an electron accelerated through a voltage V, including the
  relativistic mass increase:

      wavelength = h / sqrt( 2 m0 e V (1 + e V / (2 m0 c^2)) )

  (e.g. Williams & Carter, Transmission Electron Microscopy, 2nd ed. 2009, eq. 1.6).
  The constants are the exact / CODATA 2018 SI values.
"""

import numpy as np

PLANCK_CONSTANT_J_S = 6.62607015e-34       # h
ELECTRON_REST_MASS_KG = 9.1093837015e-31   # m0
ELECTRON_CHARGE_C = 1.602176634e-19        # e
SPEED_OF_LIGHT_M_S = 299792458.0           # c


def electron_wavelength_nm(voltage_kv):
    """Relativistic electron wavelength in nm for an accelerating voltage in kV."""
    volts = np.asarray(voltage_kv, dtype=float) * 1e3
    kinetic_energy_j = ELECTRON_CHARGE_C * volts
    rest_energy_j = ELECTRON_REST_MASS_KG * SPEED_OF_LIGHT_M_S ** 2
    momentum = np.sqrt(2 * ELECTRON_REST_MASS_KG * kinetic_energy_j * (1 + kinetic_energy_j / (2 * rest_energy_j)))
    return PLANCK_CONSTANT_J_S / momentum * 1e9
