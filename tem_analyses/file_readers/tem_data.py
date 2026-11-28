"""
TEMData: the container that every image / diffraction / spectrum reader returns.
It plays the role of the common table in EBSD_Analyses. What each field means
is explained in tem_analyses/file_readers/__init__.py.

HOW TO USE (you normally get a TEMData from a reader, e.g. read_dm)

    from tem_analyses.file_readers.dm import read_dm

    pattern = read_dm(r"C:\\path\\to\\saed.dm4")
    print(pattern)                          # short summary: kind, shape, axes, key settings
    pattern.data                            # the numbers (numpy array)
    pattern.get_axis("kx").scale            # size of one pixel along kx (1/nm)
    pattern.metadata["voltage_kV"]          # 300.0
    pattern.pixel_size                      # (0.0585, '1/nm') when both axes are equal

UNITS (every reader converts to these; analysis code never converts units)
    real-space length   nm
    reciprocal space    1/nm   (1/d, NOT 2*pi/d)
    energy              eV
    time                s
    small angles        mrad
    no calibration      px
"""

from dataclasses import dataclass, field, replace

import numpy as np

from tem_analyses.shared_physics_modules.electron_wavelength import electron_wavelength_nm

# ------------------------------------------------------------------------------
# unit conversion (used only by the readers)
# ------------------------------------------------------------------------------
LENGTH_TO_NM = {"m": 1e9, "cm": 1e7, "mm": 1e6, "µm": 1e3, "um": 1e3, "nm": 1.0,
                "Å": 0.1, "A": 0.1, "Angstrom": 0.1, "angstrom": 0.1, "pm": 1e-3}
ENERGY_TO_EV = {"eV": 1.0, "keV": 1e3}
TIME_TO_S = {"s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}
ANGLE_TO_MRAD = {"rad": 1e3, "mrad": 1.0, "µrad": 1e-3, "urad": 1e-3}
NO_UNITS = {"", "px", "pixel", "pixels", "<undefined>", "undefined", "Undefined", "None"}


def _standardise_unit_text(units):
    """'1 / nm' -> '1/nm', Greek mu -> micro sign, 'nm^-1' -> '1/nm', EMD style '[n_m]' -> 'nm'."""
    text = "" if units is None else str(units).strip().replace("μ", "µ")
    for character in (" ", "[", "]", "_"):
        text = text.replace(character, "")
    for suffix in ("^-1", "-1"):
        if text.endswith(suffix) and text[: -len(suffix)] in LENGTH_TO_NM:
            text = "1/" + text[: -len(suffix)]
    return text


def convert_to_package_units(scale, offset, units):
    """Convert one axis calibration (scale, offset, units) to the package units.

    Returns (scale, offset, units, quantity), where quantity is one of
    'length', 'reciprocal', 'energy', 'time', 'angle', 'none' (no calibration)
    or 'unknown' (a unit this package does not know; kept unchanged).
    """
    unit = _standardise_unit_text(units)
    if unit in LENGTH_TO_NM:
        factor = LENGTH_TO_NM[unit]
        return scale * factor, offset * factor, "nm", "length"
    if unit.startswith("1/") and unit[2:] in LENGTH_TO_NM:
        factor = 1.0 / LENGTH_TO_NM[unit[2:]]
        return scale * factor, offset * factor, "1/nm", "reciprocal"
    if unit in ENERGY_TO_EV:
        factor = ENERGY_TO_EV[unit]
        return scale * factor, offset * factor, "eV", "energy"
    if unit in TIME_TO_S:
        factor = TIME_TO_S[unit]
        return scale * factor, offset * factor, "s", "time"
    if unit in ANGLE_TO_MRAD:
        factor = ANGLE_TO_MRAD[unit]
        return scale * factor, offset * factor, "mrad", "angle"
    if unit in NO_UNITS:
        return scale, offset, "px", "none"
    return scale, offset, str(units), "unknown"


def angle_mrad_to_reciprocal_nm(angle_mrad, voltage_kv):
    """Scattering angle (mrad) -> reciprocal-space distance (1/nm): k = angle / wavelength.

    Small-angle form (sin(angle) ~ angle), accurate to better than 0.01 % below 30 mrad.
    """
    return angle_mrad * 1e-3 / electron_wavelength_nm(voltage_kv)


# ------------------------------------------------------------------------------
# the containers
# ------------------------------------------------------------------------------
CORE_METADATA_KEYS = (
    "voltage_kV",                        # accelerating voltage
    "tem_or_stem",                       # "TEM" or "STEM"
    "signal_type",                       # "image", "diffraction", "EELS", "EDS", ...
    "detector",                          # camera / detector name as the vendor writes it
    "exposure_time_s",                   # total exposure of the stored data (all frames together)
    "number_of_frames",                  # frames summed into (or stacked in) the data
    "dwell_time_s",                      # STEM: time spent at each scan position
    "magnification",                     # indicated (nominal) magnification
    "camera_length_mm",                  # nominal camera length as recorded (NOT a calibration)
    "convergence_semiangle_mrad",        # alpha
    "collection_semiangle_mrad",         # beta (EELS spectrometer)
    "detector_collection_angles_mrad",   # (inner, outer) collection angles of a STEM detector
    "stage_alpha_tilt_deg",
    "stage_beta_tilt_deg",
    "acquisition_date_time",             # as text
    "microscope",
)


def blank_core_metadata():
    """A metadata dict with every core key set to None (= not recorded)."""
    return {key: None for key in CORE_METADATA_KEYS}


@dataclass
class Axis:
    """One axis of a TEMData array: its name, number of points and calibration."""
    name: str
    size: int
    scale: float = 1.0       # step between neighbouring pixels / channels, in `units`
    offset: float = 0.0      # value at index 0, in `units`
    units: str = "px"

    def calibrated_values(self):
        """The calibrated coordinate of every point along this axis (e.g. energy in eV)."""
        return self.offset + self.scale * np.arange(self.size)


@dataclass
class TEMData:
    """Data from one TEM acquisition, in the package units (see the top of this file)."""
    data: object                         # numpy array (a dask array when read with keep_on_disk=True)
    axes: list                           # one Axis per array dimension, in array order
    kind: str                            # "image", "diffraction", "spectrum", ... (tem_analyses/file_readers/__init__.py)
    metadata: dict                       # the core keys (CORE_METADATA_KEYS); None = not recorded
    original_metadata: dict = field(default_factory=dict, repr=False)   # the vendor's full record
    title: str = ""
    source_file: str = ""

    def get_axis(self, name):
        """The Axis called `name` (e.g. 'x', 'kx', 'energy')."""
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(f"No axis '{name}'. Axes: {[axis.name for axis in self.axes]}")

    @property
    def shape(self):
        return tuple(self.data.shape)

    @property
    def pixel_size(self):
        """(size, units) of one pixel of an image or pattern (the last two axes)."""
        a, b = self.axes[-2], self.axes[-1]
        if a.units != b.units or not np.isclose(a.scale, b.scale, rtol=1e-6):
            raise ValueError(f"Pixels are not square: {a.name} {a.scale} {a.units}, "
                             f"{b.name} {b.scale} {b.units}")
        return b.scale, b.units

    def copy_with_new_data(self, data, axes=None, kind=None, title=None):
        """A copy holding new data (e.g. after summing frames); the metadata is copied too."""
        return replace(self, data=data, axes=list(axes if axes is not None else self.axes),
                       kind=kind or self.kind, metadata=dict(self.metadata),
                       title=self.title if title is None else title)

    def __repr__(self):
        axes = ", ".join(f"{axis.name}: {axis.size} x {axis.scale:.6g} {axis.units}" for axis in self.axes)
        keys = ("voltage_kV", "tem_or_stem", "signal_type", "detector", "exposure_time_s", "camera_length_mm")
        known = ", ".join(f"{key}={self.metadata.get(key)!r}" for key in keys if self.metadata.get(key) is not None)
        return f"TEMData('{self.title}', {self.kind}, shape {self.shape}\n  axes: {axes}\n  {known})"


# ------------------------------------------------------------------------------
# naming the axes and the kind of data
# ------------------------------------------------------------------------------
_KIND_AND_AXIS_NAMES = {
    ("length", "length"): ("image", ["y", "x"]),
    ("reciprocal", "reciprocal"): ("diffraction", ["ky", "kx"]),
    ("none", "none"): ("image", ["y", "x"]),
    ("energy",): ("spectrum", ["energy"]),
    ("length", "length", "energy"): ("spectrum_image", ["y", "x", "energy"]),
    ("none", "none", "energy"): ("spectrum_image", ["y", "x", "energy"]),
    ("time", "length", "length"): ("image_stack", ["frame", "y", "x"]),
    ("none", "length", "length"): ("image_stack", ["frame", "y", "x"]),
    ("time", "reciprocal", "reciprocal"): ("diffraction_stack", ["frame", "ky", "kx"]),
    ("none", "reciprocal", "reciprocal"): ("diffraction_stack", ["frame", "ky", "kx"]),
    ("length", "length", "reciprocal", "reciprocal"): ("4d_stem", ["scan_y", "scan_x", "ky", "kx"]),
    ("length", "length", "none", "none"): ("4d_stem", ["scan_y", "scan_x", "ky", "kx"]),
}


def kind_and_axis_names(quantities):
    """(kind, axis names) for axes holding these quantities, in array order.

    Returns ('unknown', None) for combinations this package does not handle yet.
    """
    return _KIND_AND_AXIS_NAMES.get(tuple(quantities), ("unknown", None))
