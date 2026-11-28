"""
Reader for Gatan DigitalMicrograph .dm3 and .dm4 files: images, diffraction
patterns, EELS spectra and EELS / EDS spectrum images.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder)

    from pathlib import Path

    from tem_analyses.file_readers.dm import read_dm

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    spectrum = read_dm(DATA_DIR / "EELS_0341.dm4")
    print(spectrum)                                          # kind, shape, axes, key settings
    energy_eV = spectrum.get_axis("energy").calibrated_values()   # energy-loss axis
    counts = spectrum.data
    print(spectrum.metadata["collection_semiangle_mrad"])

WHAT YOU GET
  A TEMData (see tem_analyses/file_readers/__init__.py) in the package units: nm, 1/nm, eV, s.
  The kind is decided from the axis units: "image", "diffraction", "spectrum",
  "spectrum_image" (y, x, energy), "image_stack", ...

  Core metadata, taken from DigitalMicrograph's ImageTags:
    voltage_kV                    Microscope Info.Voltage (stored in V)
    tem_or_stem                   Microscope Info.Illumination Mode
    signal_type                   Meta Data.Signal (e.g. "EELS"); otherwise "image" / "diffraction"
    detector                      Acquisition.Device.Name (e.g. "EF-CCD")
    exposure_time_s               EELS: Integration time (= number of frames x exposure per frame;
                                  for spectrum images this is per pixel, and also given as dwell_time_s);
                                  others: DataBar.Exposure Time (s)
    number_of_frames              EELS.Acquisition.Number of frames
    magnification                 Microscope Info.Indicated Magnification
    camera_length_mm              Microscope Info.STEM Camera Length (STEM only)
    convergence_semiangle_mrad    EELS.Experimental Conditions (typed in by the operator in GMS)
    collection_semiangle_mrad     EELS.Experimental Conditions (typed in by the operator in GMS)
    stage_alpha_tilt_deg, stage_beta_tilt_deg    Microscope Info.Stage Position
    acquisition_date_time         DataBar.Acquisition Date + Time
    microscope                    Microscope Info.Type.Model
  Everything else is in .original_metadata, exactly as DigitalMicrograph stores it
  (this dataset's own tags are under original_metadata["ImageList"]["TagGroup0"]).

NOTES
  - The angles alpha and beta are what the operator entered in GMS; check them.
  - In TEM diffraction mode DigitalMicrograph records no camera-length tag, so
    camera_length_mm is None. The analyses use the pixel calibration (1/nm), not
    the camera length.
  - A file with several datasets: read_dm stops with a message that lists them;
    pick one with dataset=..., or read them all with read_dm_all_datasets.
  - keep_on_disk=True reads the numbers only when they are used (for files
    larger than your computer's memory); .data is then a dask array.
"""

from pathlib import Path

from rsciio.digitalmicrograph import file_reader

from tem_analyses.file_readers._rosettasciio_to_tem_data import get_nested_value, rosettasciio_signal_to_tem_data, to_float_or_none
from tem_analyses.file_readers.tem_data import blank_core_metadata


def read_dm_all_datasets(path, keep_on_disk=False):
    """Every dataset in a .dm3/.dm4 file, as a list of TEMData."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    datasets = []
    for signal in file_reader(str(path), lazy=keep_on_disk):
        tags = get_nested_value(signal["original_metadata"], "ImageList.TagGroup0.ImageTags", {})
        if "source" in tags and "Tags at creation" in tags["source"]:   # stacks made with the stack builder
            tags = tags["source"]["Tags at creation"]
        title = get_nested_value(signal, "metadata.General.title", "") or path.stem
        dataset = rosettasciio_signal_to_tem_data(signal, _core_metadata_from_dm_tags(tags), path, title)
        if dataset.metadata["signal_type"] is None:
            dataset.metadata["signal_type"] = "diffraction" if "diffraction" in dataset.kind else dataset.kind
        if dataset.kind == "spectrum_image":          # spectrum images: the exposure is per pixel
            dataset.metadata["dwell_time_s"] = dataset.metadata["exposure_time_s"]
        datasets.append(dataset)
    return datasets


def read_dm(path, dataset=None, keep_on_disk=False):
    """One dataset from a .dm3/.dm4 file, as TEMData.

    dataset:       None (the file must hold exactly one), its number (0, 1, ...) or its title.
    keep_on_disk:  True to read the numbers only when they are used (very large files).
    """
    datasets = read_dm_all_datasets(path, keep_on_disk=keep_on_disk)
    if dataset is None:
        if len(datasets) == 1:
            return datasets[0]
        raise ValueError(f"{Path(path).name} holds {len(datasets)} datasets: "
                         f"{[d.title for d in datasets]}. Choose one with dataset=...")
    if isinstance(dataset, int):
        return datasets[dataset]
    for d in datasets:
        if d.title == dataset:
            return d
    raise ValueError(f"No dataset titled '{dataset}'. Titles: {[d.title for d in datasets]}")


def _core_metadata_from_dm_tags(tags):
    """The core metadata keys, from DigitalMicrograph ImageTags."""
    def get(key):
        return get_nested_value(tags, key)

    def text(key):
        value = get(key)
        return value if isinstance(value, str) and value else None

    metadata = blank_core_metadata()
    volts = to_float_or_none(get("Microscope Info.Voltage"))
    metadata["voltage_kV"] = volts / 1000 if volts else None
    illumination = text("Microscope Info.Illumination Mode")
    if illumination:
        metadata["tem_or_stem"] = "STEM" if "STEM" in illumination.upper() else "TEM"
    metadata["signal_type"] = text("Meta Data.Signal")
    metadata["detector"] = text("Acquisition.Device.Name")

    if get("EELS.Acquisition.Integration time (s)") is not None:
        metadata["exposure_time_s"] = to_float_or_none(get("EELS.Acquisition.Integration time (s)"))
        metadata["number_of_frames"] = to_float_or_none(get("EELS.Acquisition.Number of frames"))
    else:
        metadata["exposure_time_s"] = to_float_or_none(get("DataBar.Exposure Time (s)"))

    metadata["magnification"] = to_float_or_none(get("Microscope Info.Indicated Magnification"))
    if metadata["tem_or_stem"] == "STEM":
        metadata["camera_length_mm"] = to_float_or_none(get("Microscope Info.STEM Camera Length"))
    metadata["convergence_semiangle_mrad"] = to_float_or_none(
        get("EELS.Experimental Conditions.Convergence semi-angle (mrad)"))
    metadata["collection_semiangle_mrad"] = to_float_or_none(
        get("EELS.Experimental Conditions.Collection semi-angle (mrad)"))
    metadata["stage_alpha_tilt_deg"] = to_float_or_none(get("Microscope Info.Stage Position.Stage Alpha"))
    metadata["stage_beta_tilt_deg"] = to_float_or_none(get("Microscope Info.Stage Position.Stage Beta"))
    date, time = text("DataBar.Acquisition Date"), text("DataBar.Acquisition Time")
    if date:
        metadata["acquisition_date_time"] = f"{date} {time}" if time else date
    metadata["microscope"] = text("Microscope Info.Type.Model")
    return metadata
