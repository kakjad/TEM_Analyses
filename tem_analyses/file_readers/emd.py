"""
Reader for .emd files: Thermo Fisher Velox (images, diffraction patterns,
STEM detectors, EDS spectra and spectrum images) and Berkeley / NCEM EMD.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.emd import list_emd_datasets, read_emd

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    print(list_emd_datasets(DATA_DIR / "STEM map.emd"))           # what the file holds
    haadf = read_emd(DATA_DIR / "STEM map.emd", detector="HAADF")
    eds = read_emd(DATA_DIR / "STEM map.emd", detector="EDS (spectrum_image)")
    print(haadf)                                                 # kind, shape, axes, key settings

WHAT YOU GET
  A TEMData (see tem_analyses/file_readers/__init__.py) in the package units: nm, 1/nm, eV, s.
  `detector` is the dataset's name as list_emd_datasets shows it: a detector
  ("HAADF", "BM-Ceta", "DF4"), an element map made by Velox ("Fe", "Cr"), or
  "EDS (spectrum)" / "EDS (spectrum_image)". When two datasets share a name,
  the kind is added in brackets so every name is unique. A number (0, 1, ...)
  from the listing also works.

  Camera files with several frames: sum_frames=True (default) adds the frames
  into one image (exposure_time_s is then the total); sum_frames=False keeps
  the stack (kind "image_stack" / "diffraction_stack"). EDS spectrum images are
  always summed over frames.

  Core metadata, from Velox's own record (Velox stores SI units; converted here):
    voltage_kV                     Optics.AccelerationVoltage (V)
    tem_or_stem                    Optics.OperatingMode: 1 = TEM, 2 = STEM (as seen in Velox 3.x files)
    signal_type                    "EDS" for EDS data, otherwise "image" / "diffraction"
    detector                       BinaryResult.Detector
    exposure_time_s                camera frame exposure (Detectors...ExposureTime) x number of frames
    number_of_frames               frames in the file
    dwell_time_s                   Scan.DwellTime (STEM)
    magnification                  Optics.NominalMagnification (when Velox stores it)
    camera_length_mm               Optics.CameraLength (m)
    convergence_semiangle_mrad     Optics.BeamConvergence (rad), STEM only
    detector_collection_angles_mrad   the detector's CollectionAngleRange (rad), STEM detectors only
    stage_alpha_tilt_deg, stage_beta_tilt_deg   Stage.AlphaTilt / BetaTilt (rad)
    acquisition_date_time          date and time of acquisition
    microscope                     Instrument.InstrumentModel
  Everything else is in .original_metadata, exactly as Velox stores it.
  Berkeley EMD files carry few settings; most core keys are then None.

  Berkeley EMD files are read directly (not with rosettasciio) following NCEM's
  convention that the first dimension vector (dim1) belongs to the first array
  axis, as NCEM's own ncempy does. Files written by HyperSpy use the opposite
  convention; such an image comes out mirrored across its diagonal (x and y swapped).

NOTES
  - Velox EDS spectrum images need the package `sparse` (see requirements.txt).
  - EDS spectrum images are large (e.g. 390 x 401 x 4096 values = 1.3 GB);
    keep_on_disk=True reads them only when used.
  - Element maps are Velox's own processing; the eds package makes its own.
"""

import logging
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rsciio.emd import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import get_nested_value, rosettasciio_signal_to_tem_data, to_float_or_none
from tem_analyses.file_readers.tem_data import blank_core_metadata

VELOX_OPERATING_MODES = {"1": "TEM", "2": "STEM"}
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"      # the first 8 bytes of every HDF5 (and so every .emd) file


def read_emd_all_datasets(path, sum_frames=True, keep_on_disk=False):
    """Every dataset in a .emd file, as a list of TEMData (names made unique)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "rb") as file:
        if file.read(8) != HDF5_SIGNATURE:
            raise ValueError(f"{path.name} is not a readable .emd file: it does not start with the HDF5 "
                             "signature that every .emd file has. The file is probably damaged or was not "
                             "copied completely; copy it again from the original.")
    if _is_berkeley_emd(path):
        signals = _read_berkeley_signals(path)
    else:
        rsciio_logger = logging.getLogger("rsciio")
        previous_level = rsciio_logger.level
        rsciio_logger.setLevel(logging.ERROR)          # hide rosettasciio's routine notes
        try:
            # load_SI_image_stack=True: the HAADF etc. images recorded with an EDS map come with all frames
            # (rosettasciio otherwise returns only the first frame); they are summed below like any stack
            signals = file_reader(str(path), lazy=keep_on_disk, sum_frames=True, load_SI_image_stack=True)
        finally:
            rsciio_logger.setLevel(previous_level)

    datasets = []
    for signal in signals:
        title = get_nested_value(signal, "metadata.General.title", "") or path.stem
        metadata = _core_metadata_from_velox(signal)
        dataset = rosettasciio_signal_to_tem_data(signal, metadata, path, title)
        if "EDS" in str(get_nested_value(signal, "metadata.Signal.signal_type", "")):
            dataset.metadata["signal_type"] = "EDS"
        elif dataset.metadata["signal_type"] is None:
            dataset.metadata["signal_type"] = "diffraction" if "diffraction" in dataset.kind else "image"
        if sum_frames and dataset.kind in ("image_stack", "diffraction_stack"):
            dataset = _sum_frames(dataset)
        datasets.append(dataset)

    # make names unique: "EDS" twice -> "EDS (spectrum)" and "EDS (spectrum_image)"
    titles = [d.title for d in datasets]
    for d in datasets:
        if titles.count(d.title) > 1:
            d.title = f"{d.title} ({d.kind})"
    return datasets


def list_emd_datasets(path):
    """A table of the datasets in a .emd file: number, name, kind, shape, pixel size.

    The numbers themselves are not loaded, so this is quick even for large files.
    """
    rows = []
    for number, d in enumerate(read_emd_all_datasets(path, keep_on_disk=True)):
        last = d.axes[-2] if d.kind in ("spectrum_image",) else d.axes[-1]
        rows.append({"number": number, "name": d.title, "kind": d.kind, "shape": d.shape,
                     "pixel_size": f"{last.scale:.4g} {last.units}", "detector": d.metadata["detector"]})
    return pd.DataFrame(rows)


def read_emd(path, detector=None, sum_frames=True, keep_on_disk=False):
    """One dataset from a .emd file, as TEMData.

    detector:      the dataset's name as list_emd_datasets shows it (e.g. "HAADF"), or its number.
                   None works when the file holds exactly one dataset.
    sum_frames:    True adds camera frames into one image; False keeps the stack.
    keep_on_disk:  True to read the numbers only when they are used (very large files).
    """
    datasets = read_emd_all_datasets(path, sum_frames=sum_frames, keep_on_disk=keep_on_disk)
    names = [d.title for d in datasets]
    if detector is None:
        if len(datasets) == 1:
            return datasets[0]
        raise ValueError(f"{Path(path).name} holds {len(datasets)} datasets: {names}. "
                         "Choose one with detector=... (see list_emd_datasets).")
    if isinstance(detector, int):
        return datasets[detector]
    for d in datasets:
        if d.title.lower() == str(detector).lower():
            return d
    # also accept the detector's own name (e.g. "BM-Ceta" for the dataset "Ceta") when only one dataset has it
    same_detector = [d for d in datasets if str(d.metadata["detector"]).lower() == str(detector).lower()]
    if len(same_detector) == 1:
        return same_detector[0]
    if len(same_detector) > 1:
        raise ValueError(f"{len(same_detector)} datasets come from detector '{detector}': "
                         f"{[d.title for d in same_detector]}. Choose one of these names.")
    raise ValueError(f"No dataset called '{detector}' in {Path(path).name}. Names: {names}")


def _is_berkeley_emd(path):
    """True for Berkeley / NCEM EMD files (they carry 'version_major' at the top level)."""
    with h5py.File(path, "r") as file:
        return "version_major" in file.attrs and "Data" not in file


def _read_berkeley_signals(path):
    """Berkeley EMD datasets in the same form rosettasciio uses (data, axes, original_metadata).

    Read directly with h5py, following NCEM's convention (as ncempy does): dimension
    vector dim1 belongs to the FIRST array axis (dim0 in newer EMD 1.0 files).
    rosettasciio instead transposes these files (HyperSpy's convention), which
    would mirror images written by NCEM software across their diagonal.
    """
    signals = []
    with h5py.File(path, "r") as file:
        groups = []
        file.visititems(lambda name, item: groups.append(name) if isinstance(item, h5py.Group)
                        and item.attrs.get("emd_group_type") == 1 else None)
        for name in groups:
            group = file[name]
            data = group["data"][()]
            first = 0 if "dim0" in group else 1
            axes = []
            for index in range(data.ndim):
                dim = group[f"dim{index + first}"]
                values = dim[()]
                numeric = values.ndim == 1 and np.issubdtype(values.dtype, np.number) and values.size > 1
                axes.append({"name": _text(dim.attrs.get("name", "")), "size": data.shape[index],
                             "scale": float(values[1] - values[0]) if numeric else 1.0,
                             "offset": float(values[0]) if numeric else 0.0,
                             "units": _text(dim.attrs.get("units", "")) if numeric else ""})
            record = {key: _text(value) for key, value in file.attrs.items()}
            for extra in ("microscope", "user", "sample", "comments"):
                if extra in file:
                    record[extra] = {key: _text(value) for key, value in file[extra].attrs.items()}
            signals.append({"data": data, "axes": axes, "original_metadata": record,
                            "metadata": {"General": {"title": name.split("/")[-1]}}})
    return signals


def _text(value):
    """HDF5 attributes may be bytes; turn them into normal text."""
    return value.decode("utf-8", "ignore") if isinstance(value, bytes) else value


def _sum_frames(dataset):
    """Add the frames of an image / diffraction stack into one image (float64, so nothing overflows)."""
    n_frames = dataset.shape[0]
    summed = dataset.data.sum(axis=0, dtype=np.float64)
    kind = "image" if dataset.kind == "image_stack" else "diffraction"
    result = dataset.copy_with_new_data(summed, axes=dataset.axes[1:], kind=kind)
    result.metadata["number_of_frames"] = n_frames
    if result.metadata["exposure_time_s"] is not None:
        result.metadata["exposure_time_s"] *= n_frames
    return result


def _core_metadata_from_velox(signal):
    """The core metadata keys from one Velox dataset's original_metadata."""
    record = signal.get("original_metadata", {})

    def get(key):
        return get_nested_value(record, key)

    metadata = blank_core_metadata()
    volts = to_float_or_none(get("Optics.AccelerationVoltage"))
    metadata["voltage_kV"] = volts / 1000 if volts else None
    metadata["tem_or_stem"] = VELOX_OPERATING_MODES.get(str(get("Optics.OperatingMode")))
    detector = get("BinaryResult.Detector")
    metadata["detector"] = detector if isinstance(detector, str) and detector else None
    metadata["magnification"] = to_float_or_none(get("Optics.NominalMagnification"))
    camera_length_m = to_float_or_none(get("Optics.CameraLength"))
    metadata["camera_length_mm"] = camera_length_m * 1000 if camera_length_m else None
    metadata["dwell_time_s"] = to_float_or_none(get("Scan.DwellTime")) if metadata["tem_or_stem"] == "STEM" else None
    if metadata["tem_or_stem"] == "STEM":
        convergence_rad = to_float_or_none(get("Optics.BeamConvergence"))
        metadata["convergence_semiangle_mrad"] = convergence_rad * 1000 if convergence_rad else None
    for tilt in ("Alpha", "Beta"):
        radians = to_float_or_none(get(f"Stage.{tilt}Tilt"))
        metadata[f"stage_{tilt.lower()}_tilt_deg"] = math.degrees(radians) if radians is not None else None

    # the entry for this dataset's detector in the Detectors list
    for entry in (get("Detectors") or {}).values():
        if isinstance(entry, dict) and entry.get("DetectorName") == metadata["detector"]:
            metadata["exposure_time_s"] = to_float_or_none(entry.get("ExposureTime"))
            angles = entry.get("CollectionAngleRange") or {}
            inner, outer = to_float_or_none(angles.get("begin")), to_float_or_none(angles.get("end"))
            if entry.get("DetectorType") == "ScanningDetector" and outer:
                metadata["detector_collection_angles_mrad"] = (inner * 1000, outer * 1000)
            break

    date = get_nested_value(signal, "metadata.General.date")
    time = get_nested_value(signal, "metadata.General.time")
    if date:
        metadata["acquisition_date_time"] = f"{date} {time}" if time else str(date)
    model = get("Instrument.InstrumentModel")
    metadata["microscope"] = model if isinstance(model, str) and model else None
    return metadata
