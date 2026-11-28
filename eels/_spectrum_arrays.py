"""
Internal helpers shared by the eels modules: turning a TEMData spectrum or
spectrum image into plain numpy arrays and back. Students do not call these.

Every eels function works the same way inside:
  1. take the energy axis (eV) and the counts out of the TEMData,
  2. treat the counts as a 2-D array with one spectrum per row
     (a single spectrum is one row; a spectrum image of y x x pixels is y*x rows),
  3. compute one number per row,
  4. give the result back as one number (spectrum) or as a (y, x) map (spectrum image).
"""

import numpy as np

SPECTRUM_KINDS = ("spectrum", "spectrum_image")


def energy_and_spectra(spectrum):
    """(energy in eV, counts with one spectrum per row, map shape (y, x) or None for a single spectrum)."""
    if spectrum.kind not in SPECTRUM_KINDS:
        raise ValueError(f"Needs an EELS spectrum or spectrum image; got kind '{spectrum.kind}' "
                         f"('{spectrum.title}'). Pick the EELS dataset with read_dm(path, dataset=...).")
    energy_axis = spectrum.get_axis("energy")
    if energy_axis.units != "eV":
        raise ValueError(f"The energy axis of '{spectrum.title}' is in '{energy_axis.units}', not eV.")
    energy = energy_axis.calibrated_values()
    counts = np.asarray(spectrum.data)              # reads the numbers now if they were kept on disk
    if not np.issubdtype(counts.dtype, np.floating):
        counts = counts.astype(float)               # integer counts -> decimals, so sums and fits work
    if spectrum.kind == "spectrum":
        return energy, counts.reshape(1, -1), None
    # One copy with each spectrum stored in one piece of memory: DM files store spectrum images
    # energy-first, so without this every spectrum would be scattered and each step ~10x slower.
    spectra = np.ascontiguousarray(counts.reshape(-1, counts.shape[-1]))
    return energy, spectra, counts.shape[:-1]


def shape_like_input(values, map_shape):
    """One value per spectrum -> a single float (map_shape None) or a (y, x) map."""
    values = np.asarray(values, dtype=float)
    if map_shape is None:
        return float(values[0])
    return values.reshape(map_shape)


def channels_inside(energy, energy_range_eV, what):
    """True for every channel whose energy lies inside energy_range_eV = (low, high); checks the range."""
    low, high = energy_range_eV
    if low >= high:
        raise ValueError(f"{what} {energy_range_eV}: the first energy must be below the second.")
    inside = (energy >= low) & (energy <= high)
    if inside.sum() < 3:
        raise ValueError(f"{what} {energy_range_eV} holds fewer than 3 channels of this spectrum, "
                         f"which runs from {energy[0]:.2f} to {energy[-1]:.2f} eV.")
    return inside
