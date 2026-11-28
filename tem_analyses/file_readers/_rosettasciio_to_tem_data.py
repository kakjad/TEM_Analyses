"""
Turns what rosettasciio returns into a TEMData. Internal: used by the readers
that are built on rosettasciio (dm, emd, ser, mrc, tif, blo, empad).

rosettasciio returns, for every dataset in a file, a dict with "data" (array),
"axes" (one dict per array dimension: name, size, scale, offset, units,
navigate) and "original_metadata" (the vendor's full record). It does NOT
fill in the microscope settings (voltage, camera length, ...); each reader
does that itself from original_metadata.
"""

import numpy as np

from tem_analyses.file_readers.tem_data import (Axis, TEMData, angle_mrad_to_reciprocal_nm, convert_to_package_units,
                                   kind_and_axis_names)


def rosettasciio_signal_to_tem_data(signal, core_metadata, source_file, title=""):
    """One rosettasciio signal dict -> TEMData in the package units.

    - axes of size 1 are dropped (as HyperSpy does),
    - spectrum images are put in (y, x, energy) order,
    - diffraction axes stored in mrad are converted to 1/nm (needs core_metadata["voltage_kV"]).
    """
    data = signal["data"]
    raw_axes = list(signal["axes"])
    if all("index_in_array" in axis for axis in raw_axes):
        raw_axes.sort(key=lambda axis: axis["index_in_array"])
    if tuple(axis["size"] for axis in raw_axes) != tuple(data.shape):
        raise ValueError(f"{source_file}: axis sizes {[axis['size'] for axis in raw_axes]} "
                         f"do not match the data shape {data.shape}")

    converted = []   # (original name, size, scale, offset, units, quantity) per axis
    for axis in raw_axes:
        scale, offset, units, quantity = convert_to_package_units(
            float(axis.get("scale", 1.0)), float(axis.get("offset", 0.0)), axis.get("units"))
        if quantity == "angle" and core_metadata.get("voltage_kV"):
            scale = angle_mrad_to_reciprocal_nm(scale, core_metadata["voltage_kV"])
            offset = angle_mrad_to_reciprocal_nm(offset, core_metadata["voltage_kV"])
            units, quantity = "1/nm", "reciprocal"
        converted.append((axis.get("name"), axis["size"], scale, offset, units, quantity))

    # drop axes of size 1
    keep = [i for i, axis in enumerate(converted) if axis[1] > 1]
    if len(keep) < len(converted):
        data = data.reshape([converted[i][1] for i in keep])
        converted = [converted[i] for i in keep]

    # spectrum images: energy axis last
    quantities = [axis[5] for axis in converted]
    if "energy" in quantities and len(quantities) == 3 and quantities[-1] != "energy":
        i = quantities.index("energy")
        data = np.moveaxis(data, i, -1)
        converted = converted[:i] + converted[i + 1:] + [converted[i]]
        quantities = [axis[5] for axis in converted]

    kind, names = kind_and_axis_names(quantities)
    if names is None:
        names = [axis[0] or f"axis{i}" for i, axis in enumerate(converted)]
    axes = [Axis(name, size, scale, offset, units)
            for name, (_, size, scale, offset, units, _) in zip(names, converted)]
    return TEMData(data=data, axes=axes, kind=kind, metadata=core_metadata,
                   original_metadata=signal.get("original_metadata", {}), title=title, source_file=str(source_file))


def get_nested_value(tree, path, default=None):
    """tree['a']['b']['c'] for path 'a.b.c', or `default` if any part is missing."""
    node = tree
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def to_float_or_none(value):
    """float(value), or None for missing / empty / non-numeric values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
