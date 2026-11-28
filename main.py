"""
TEM_Analyses: example pipeline. Each analysis reads its own file (SAED pattern,
EELS spectrum, EDS map, 4D-STEM scan, PED map, or a folder of images), runs,
and saves journal-ready figures, CSV tables and summary.txt.

HOW TO USE
  1. In SETTINGS, set the file for each analysis you want to run, and the settings
     under it (your crystal, sample density, X-ray lines, ...). Files of analyses you
     switch off can stay as they are.
  2. In WHICH ANALYSES TO RUN, set each switch to True or False.
  3. Run this file (in PyCharm: right-click in the editor -> Run 'main').
  Results go to results/<file name>/ : figures (PNG and TIFF, 300 dpi), CSV tables,
  and summary.txt (key numbers plus every setting used, so the run can be repeated).

You normally only edit the two sections at the top. To use one analysis in your
own script instead, see the HOW TO USE block at the top of its module
(e.g. tem_analyses/saed/zone_axis.py or tem_analyses/eels/thickness.py).
"""

from pathlib import Path

# ==============================================================================
# SETTINGS
# ==============================================================================
OUTPUT_DIR = Path("results")             # a subfolder named after each data file is made inside

# --- SAED: one diffraction pattern (.dm3/.dm4, .emd, .ser, .tif, .mrc) ---------------
SAED_FILE = Path(r"C:\path\to\your\saed_pattern.dm4")
SAED_DATASET = None                      # .emd: which dataset, e.g. "Ceta"; None if the file holds one
SAED_PATTERN_TYPE = "spots"              # "spots" (single crystal: zone axis + hkl) or "rings" (polycrystal)
CALIBRATION_FACTOR = 1.0                 # from a standard (diffraction_calibration); 1.0 = the file's calibration
# the crystal (also used for rings); a .cif file, if given, replaces the lines below it
CRYSTAL_CIF_FILE = None                  # e.g. Path(r"C:\path\to\structure.cif")
CRYSTAL_NAME = "Cu"
LATTICE_A_NM = 0.3615                    # lattice parameters in nm (b and c: None = same as a)
LATTICE_B_NM = None
LATTICE_C_NM = None
LATTICE_ANGLES_DEG = (90.0, 90.0, 90.0)  # alpha, beta, gamma
SPACE_GROUP = 225                        # 225 fcc, 229 bcc, 194 hcp, 227 diamond, 221 B2
ATOMS = [("Cu", (0.0, 0.0, 0.0))]        # one entry per symmetry-distinct site: (element, (x, y, z))

# --- EELS: a low-loss spectrum or spectrum image (.dm3/.dm4) ------------------------
EELS_FILE = Path(r"C:\path\to\your\eels.dm4")
EELS_DATASET = None                      # e.g. "EELS Spectrum Image" or "EELS LL SI"; None if the file holds one
MEAN_FREE_PATH_METHOD = "iakoubovskii"   # "iakoubovskii" (needs the density) or "malis" (needs the composition)
SAMPLE_DENSITY_G_CM3 = 8.49              # for Iakoubovskii
ATOMIC_FRACTIONS = {"Cu": 0.70, "Zn": 0.30}   # for Malis
CONVERGENCE_SEMIANGLE_MRAD = None        # None = as recorded in the file (check it!)
COLLECTION_SEMIANGLE_MRAD = None         # None = as recorded in the file (check it!)
# EELS edges: a core-loss spectrum image in the same file (DualEELS); windows in eV
EELS_CORE_LOSS_DATASET = "EELS HL SI"
EELS_EDGES = {                           # edge: (background window, signal window)
    "Ni-L2,3": ((800, 845), (850, 900)),
    "Cr-L2,3": ((550, 568), (570, 620)),
}

# --- EDS: a Velox .emd with an EDS spectrum image -------------------------------------
EDS_FILE = Path(r"C:\path\to\your\eds_map.emd")
EDS_ELEMENTS = ["Ni", "Cr", "Mo", "Nb", "Fe", "O"]          # every element in the sample (for overlap warnings)
EDS_LINES = ["Ni_Ka", "Cr_Ka", "Mo_Ka", "Nb_Ka", "Fe_Ka", "O_Ka"]
EDS_K_FACTORS = None                     # e.g. {"Ni_Ka": 1.0, "Cr_Ka": 0.9, ...} from a standard; None = maps only

# --- 4D-STEM / PED raw patterns: ASTAR .blo or EMPAD .xml ------------------------------
SCAN_4D_FILE = Path(r"C:\path\to\your\scan.blo")
BRIGHT_FIELD_RADIUS = 1.0                # in the detector's units (1/nm, or px when uncalibrated)
ANNULAR_DARK_FIELD_RADII = (3.0, 20.0)   # inner, outer
DARK_FIELD_SPOT = None                   # (row, column) of a spot in the detector, e.g. (63.0, 86.0); None = skip
DARK_FIELD_RADIUS = 0.8

# --- PED orientation map: ASTAR .ang or .res, or EDAX OIM .oim -------------------------
PED_FILE = Path(r"C:\path\to\your\map.ang")    # .res: use the "_Edited.res" if there is one
PED_DATASET = None                       # .oim: which map (see tem_analyses.file_readers.oim.list_oim_datasets)
PED_PHASE_SYMMETRY = None                # .oim HDF5 files only: e.g. 43 (cubic); None = from the file
MIN_RELIABILITY = 0.15                   # points below this are "not indexed"
PED_SURFACE_ROW = 0                      # map row where the metal (worn / peened surface) starts, for the depth profile

# --- dislocation cells: one bright-field image (.dm3/.dm4), e.g. at 15 kx --------------
BRIGHT_FIELD_FILE = Path(r"C:\path\to\your\bright_field.dm4")
WALL_WIDTH_RANGE_NM = (10.0, 30.0)       # expected cell-wall widths
HOLT_CONSTANT = 10.0                     # K in rho = (K / L)^2 (Holt 1970); values of 10-20 are used in the literature

# --- image export: every .emd / .dm3 / .dm4 in a folder ---------------------------------
IMAGE_FOLDER = Path(r"C:\path\to\your\image_folder")
TIF_EXPORT_MODE = "view"                 # "view" (8-bit, any viewer) or "lossless" (original numbers)

# ==============================================================================
# WHICH ANALYSES TO RUN (True = run, False = skip)
# ==============================================================================
RUN_SAED = True                          # zone axis and hkl of every spot, or ring d-spacings
RUN_SAED_CHECKS = False                  # spot patterns: higher-order Laue zone spots and streak origin
RUN_EELS_THICKNESS = True                # t/lambda and t in nm (one value, or a map)
RUN_EELS_EDGES = False                   # edge signal maps and their ratio (DualEELS spectrum image)
RUN_EELS_DRIFT_CHECK = False             # zero-loss peak drift over a spectrum image
RUN_EDS_MAPS = True                      # element maps; composition if EDS_K_FACTORS is set
RUN_VIRTUAL_IMAGING = True               # virtual bright / dark field, mean pattern
RUN_PED_MAPS = True                      # reliability, index, phase and IPF-Z maps
RUN_PED_DEPTH_PROFILE = False            # grain size (linear intercept) against depth below PED_SURFACE_ROW
RUN_DISLOCATION_CELLS = False            # cell walls, cell size, wall width / contrast, Holt density
RUN_TIF_EXPORT = False                   # calibrated TIFFs of every image in IMAGE_FOLDER
RUN_PNG_EXPORT = False                   # PNGs with scale bars of every image in IMAGE_FOLDER

# ==============================================================================
# The pipeline (no need to edit below this line)
# ==============================================================================
import numpy as np
import pandas as pd

from tem_analyses.file_readers.dm import read_dm
from tem_analyses.file_readers.emd import read_emd
from tem_analyses.file_readers.ser import read_ser
from tem_analyses.file_readers.tif import read_tif
from tem_analyses.file_readers.mrc import read_mrc
from tem_analyses.shared_figures.figures import save_image_figure

ANALYSIS_FILES = {"RUN_SAED": "SAED_FILE", "RUN_SAED_CHECKS": "SAED_FILE", "RUN_EELS_THICKNESS": "EELS_FILE",
                  "RUN_EELS_EDGES": "EELS_FILE", "RUN_EELS_DRIFT_CHECK": "EELS_FILE", "RUN_EDS_MAPS": "EDS_FILE",
                  "RUN_VIRTUAL_IMAGING": "SCAN_4D_FILE", "RUN_PED_MAPS": "PED_FILE", "RUN_PED_DEPTH_PROFILE": "PED_FILE",
                  "RUN_DISLOCATION_CELLS": "BRIGHT_FIELD_FILE", "RUN_TIF_EXPORT": "IMAGE_FOLDER",
                  "RUN_PNG_EXPORT": "IMAGE_FOLDER"}


def check_files_are_set():
    """Stop with a clear message if a switched-on analysis has no file."""
    problems = [f"  {switch} = True, but {name} = {globals()[name]} does not exist."
                for switch, name in ANALYSIS_FILES.items() if globals()[switch] and not Path(globals()[name]).exists()]
    if problems:
        raise SystemExit("Some switched-on analyses have no data file:\n" + "\n".join(problems) +
                         "\nSet these files in the SETTINGS section at the top of main.py, "
                         "or switch the analyses off (False).")


def read_any(path, dataset=None, **options):
    """Read an image, pattern or spectrum with the reader that matches the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix in (".dm3", ".dm4"):
        return read_dm(path, dataset=dataset, **options)
    if suffix == ".emd":
        return read_emd(path, detector=dataset, **options)
    if suffix == ".ser":
        return read_ser(path)
    if suffix in (".tif", ".tiff"):
        return read_tif(path)
    if suffix == ".mrc":
        return read_mrc(path)
    raise ValueError(f"Don't know how to read '{suffix}' files here. Supported: .dm3 .dm4 .emd .ser .tif .mrc")


def output_folder(path):
    folder = OUTPUT_DIR / Path(path).stem
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def saved(paths):
    for path in paths if isinstance(paths, (list, tuple)) else [paths]:
        print(f"  saved {path}")


def write_summary(folder, lines):
    """summary.txt: the key numbers, then every setting, so the run can be repeated exactly."""
    settings = {k: v for k, v in globals().items() if k.isupper() and k != "ANALYSIS_FILES"}
    text = "\n".join(lines) + "\n\nSETTINGS\n" + "\n".join(f"{k} = {v!r}" for k, v in settings.items()) + "\n"
    (folder / "summary.txt").write_text(text, encoding="utf-8")
    print("\n".join(lines))
    print(f"  saved {folder / 'summary.txt'}\n")


def make_crystal_from_settings():
    from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal, read_crystal_cif
    if CRYSTAL_CIF_FILE:
        return read_crystal_cif(CRYSTAL_CIF_FILE)
    alpha, beta, gamma = LATTICE_ANGLES_DEG
    return make_crystal(CRYSTAL_NAME, LATTICE_A_NM, LATTICE_B_NM, LATTICE_C_NM, alpha, beta, gamma,
                        space_group=SPACE_GROUP, atoms=ATOMS)


def run_saed():
    from tem_analyses.diffraction_calibration.calibrate_from_standard import apply_calibration_factor
    from tem_analyses.saed.radial_profile import radial_profile, save_radial_profile_figure
    from tem_analyses.saed.ring_d_spacings import ring_d_spacings
    from tem_analyses.saed.zone_axis import identify_zone_axis, save_indexed_pattern_figure

    pattern = read_any(SAED_FILE, SAED_DATASET)
    if CALIBRATION_FACTOR != 1.0:
        pattern = apply_calibration_factor(pattern, CALIBRATION_FACTOR)
    crystal = make_crystal_from_settings()
    out = output_folder(SAED_FILE)
    summary = [f"SAED: {SAED_FILE}", f"pattern: {pattern.kind} {pattern.shape}, pixel {pattern.pixel_size}",
               f"crystal: {crystal.name}, a = {crystal.a_nm} nm, space group {crystal.space_group}",
               f"calibration factor applied: {CALIBRATION_FACTOR}"]
    saved(save_image_figure(pattern, out / "pattern"))
    if SAED_PATTERN_TYPE == "spots":
        match = identify_zone_axis(pattern, crystal)
        match.indexed_spots.to_csv(out / "indexed_spots.csv", index=False)
        saved(out / "indexed_spots.csv")
        saved(save_indexed_pattern_figure(pattern, match, out / "indexed_pattern"))
        summary += [f"zone axis: {list(match.zone_axis)} (sign and symmetry-equivalent axes cannot be told apart)",
                    f"spots indexed: {len(match.indexed_spots)}",
                    f"length-ratio error: {match.length_ratio_error_percent:.2f} %, angle error: {match.angle_error_deg:.2f} deg",
                    f"calibration factor that would match {crystal.name} exactly: {match.calibration_factor:.4f}",
                    f"next-best zone axes: {match.other_candidates.zone_axis.head(3).tolist()}"]
    else:
        rings = ring_d_spacings(pattern, crystal)
        rings.to_csv(out / "rings.csv", index=False)
        saved(out / "rings.csv")
        profile = radial_profile(pattern, rings.attrs["center_row_col"])
        profile.to_csv(out / "radial_profile.csv", index=False)
        saved(save_radial_profile_figure(profile, out / "radial_profile", expected_rings=rings))
        summary += [f"rings found: {len(rings)}, matched to {crystal.name}: {int(rings.hkl_family.notna().sum())}",
                    f"centre (row, col): {np.round(rings.attrs['center_row_col'], 2).tolist()}"]
    write_summary(out, summary)


def mean_free_path_from_settings(data):
    from tem_analyses.eels.thickness import mean_free_path_iakoubovskii, mean_free_path_malis
    kv = data.metadata["voltage_kV"]
    alpha = CONVERGENCE_SEMIANGLE_MRAD or data.metadata["convergence_semiangle_mrad"]
    beta = COLLECTION_SEMIANGLE_MRAD or data.metadata["collection_semiangle_mrad"]
    if MEAN_FREE_PATH_METHOD == "iakoubovskii":
        return mean_free_path_iakoubovskii(kv, alpha, beta, SAMPLE_DENSITY_G_CM3), (kv, alpha, beta)
    return mean_free_path_malis(kv, beta, ATOMIC_FRACTIONS), (kv, alpha, beta)


def run_eels_thickness():
    from tem_analyses.eels.thickness import relative_thickness_log_ratio, save_thickness_map_figure, thickness_map, thickness_nm
    data = read_any(EELS_FILE, EELS_DATASET)
    out = output_folder(EELS_FILE)
    mean_free_path, (kv, alpha, beta) = mean_free_path_from_settings(data)
    summary = [f"EELS thickness: {EELS_FILE} ({data.title}, {data.kind})",
               f"conditions: {kv} kV, convergence {alpha} mrad, collection {beta} mrad",
               f"mean free path ({MEAN_FREE_PATH_METHOD}): {mean_free_path:.1f} nm"]
    if data.kind == "spectrum":
        t_over_lambda = relative_thickness_log_ratio(data)
        summary += [f"t/lambda: {t_over_lambda:.4f}", f"thickness: {thickness_nm(t_over_lambda, mean_free_path):.1f} nm"]
    else:
        relative = thickness_map(data)
        absolute = thickness_map(data, mean_free_path_nm=mean_free_path)
        pd.DataFrame(relative).to_csv(out / "t_over_lambda_map.csv", index=False, header=False)
        saved(out / "t_over_lambda_map.csv")
        saved(save_thickness_map_figure(relative, data, out / "t_over_lambda_map"))
        saved(save_thickness_map_figure(absolute, data, out / "thickness_nm_map", units="nm"))
        summary += [f"t/lambda: median {np.nanmedian(relative):.4f} (5-95 %: {np.nanpercentile(relative, 5):.3f}"
                    f"-{np.nanpercentile(relative, 95):.3f}), pixels without a value: {np.isnan(relative).mean():.1%}",
                    f"thickness: median {np.nanmedian(absolute):.1f} nm"]
    write_summary(out, summary)


def run_eels_edges():
    from tem_analyses.eels.edges import edge_signal_map, edge_signal_ratio
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks, find_zero_loss_peak
    from tem_analyses.shared_figures.figures import save_map_figure
    core_loss = read_any(EELS_FILE, EELS_CORE_LOSS_DATASET)
    if EELS_DATASET:                     # DualEELS: put the core loss on the true energy scale with the low-loss ZLPs
        core_loss = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=find_zero_loss_peak(read_any(EELS_FILE, EELS_DATASET)))
    out = output_folder(EELS_FILE)
    pixel = core_loss.get_axis("x")
    summary = [f"EELS edges: {EELS_FILE} ({core_loss.title})"]
    maps = {}
    for edge, (background_window, signal_window) in EELS_EDGES.items():
        signal, uncertainty = edge_signal_map(core_loss, background_window_eV=background_window, signal_window_eV=signal_window)
        maps[edge] = (signal, uncertainty)
        name = edge.replace(",", "").replace(" ", "_")
        saved(save_map_figure(signal, out / f"edge_{name}", pixel.scale, pixel.units, colorbar_label=f"{edge} signal (counts)"))
        summary.append(f"{edge}: background {background_window} eV, signal {signal_window} eV, median signal {np.nanmedian(signal):.4g} counts")
    if len(maps) >= 2:
        (first, second) = list(maps)[:2]
        ratio, _ = edge_signal_ratio(maps[first], maps[second])
        saved(save_map_figure(ratio, out / "edge_ratio", pixel.scale, pixel.units, colorbar_label=f"{first} / {second}"))
        summary.append(f"ratio {first} / {second}: median {np.nanmedian(ratio):.4g}")
    write_summary(out, summary)


def run_eds_maps():
    from tem_analyses.eds.cliff_lorimer import cliff_lorimer_composition
    from tem_analyses.eds.line_intensities import element_maps, line_intensity, save_element_maps_figure
    out = output_folder(EDS_FILE)
    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, EDS_LINES, elements_in_sample=EDS_ELEMENTS)
    saved(save_element_maps_figure(maps, out / "element_maps", smoothing_size_px=3))
    spectrum = read_emd(EDS_FILE, detector="EDS (spectrum)")
    rows = []
    for line in EDS_LINES:
        result = line_intensity(spectrum, line, elements_in_sample=EDS_ELEMENTS)
        rows.append({"line": line, "net_counts": result["net_counts"], "net_counts_error": result["net_counts_error"],
                     "overlapping_lines": ", ".join(result["overlapping_lines"])})
    table = pd.DataFrame(rows)
    summary = [f"EDS: {EDS_FILE}", f"spectrum image: {spectrum_image.shape}, pixel {spectrum_image.get_axis('x').scale:.4g} nm",
               "net counts of the whole map:"] + [f"  {r.line}: {r.net_counts:.0f} +- {r.net_counts_error:.0f}"
                                                 + (f"  (overlaps: {r.overlapping_lines})" if r.overlapping_lines else "")
                                                 for r in table.itertuples()]
    if EDS_K_FACTORS:
        composition = cliff_lorimer_composition(dict(zip(table.line, table.net_counts)), EDS_K_FACTORS)
        for unit in ("weight_percent", "atomic_percent"):
            table[unit] = table.line.map(lambda line: composition[unit].get(line.split("_")[0]))
        summary.append("composition (Cliff-Lorimer, your k-factors): " + ", ".join(
            f"{element} {value:.2f} wt %" for element, value in composition["weight_percent"].items()))
    else:
        summary.append("composition: not calculated (set EDS_K_FACTORS from a standard)")
    table.to_csv(out / "line_intensities.csv", index=False)
    saved(out / "line_intensities.csv")
    write_summary(out, summary)


def run_virtual_imaging():
    from tem_analyses.virtual_imaging.average_patterns import mean_diffraction_pattern
    from tem_analyses.virtual_imaging.virtual_images import (save_virtual_image_figure, virtual_annular_dark_field,
                                                virtual_bright_field, virtual_dark_field)
    if SCAN_4D_FILE.suffix.lower() == ".blo":
        from tem_analyses.file_readers.blo import read_blo, read_blo_stored_bright_field
        scan = read_blo(SCAN_4D_FILE)
    else:
        from tem_analyses.file_readers.empad import read_empad
        scan = read_empad(SCAN_4D_FILE)
    out = output_folder(SCAN_4D_FILE)
    mean_pattern = mean_diffraction_pattern(scan)
    saved(save_image_figure(mean_pattern, out / "mean_pattern"))
    bright_field = virtual_bright_field(scan, BRIGHT_FIELD_RADIUS)
    saved(save_virtual_image_figure(bright_field, out / "virtual_bright_field", pattern=mean_pattern))
    inner, outer = ANNULAR_DARK_FIELD_RADII
    dark_field = virtual_annular_dark_field(scan, inner, outer)
    saved(save_virtual_image_figure(dark_field, out / "virtual_annular_dark_field", pattern=mean_pattern))
    summary = [f"4D scan: {SCAN_4D_FILE}", f"scan {scan.shape[:2]} positions, step {scan.axes[0].scale:.4g} {scan.axes[0].units}; "
               f"patterns {scan.shape[2:]}, pixel {scan.axes[-1].scale:.4g} {scan.axes[-1].units}",
               f"{bright_field.metadata.get('virtual_detector')}",
               f"{dark_field.metadata.get('virtual_detector')}"]
    if DARK_FIELD_SPOT is not None:
        spot_image = virtual_dark_field(scan, DARK_FIELD_SPOT, DARK_FIELD_RADIUS)
        saved(save_virtual_image_figure(spot_image, out / "virtual_dark_field_spot", pattern=mean_pattern))
        summary.append(f"{spot_image.metadata.get('virtual_detector')}")
    if SCAN_4D_FILE.suffix.lower() == ".blo":
        saved(save_image_figure(read_blo_stored_bright_field(SCAN_4D_FILE), out / "stored_bright_field"))
        summary.append("stored_bright_field: the bright-field image ASTAR recorded (use this one for ASTAR bright field)")
    write_summary(out, summary)


def run_ped_maps():
    from tem_analyses.ped_maps.ped_maps import (save_index_map_figure, save_ipf_color_key_figure, save_ipf_z_map_figure,
                                   save_phase_map_figure, save_reliability_map_figure)
    if PED_FILE.suffix.lower() == ".oim":
        from tem_analyses.file_readers.oim import read_oim
        table = read_oim(PED_FILE, dataset=PED_DATASET, min_reliability=MIN_RELIABILITY, phase_symmetry=PED_PHASE_SYMMETRY)
    elif PED_FILE.suffix.lower() == ".res":
        from tem_analyses.file_readers.res import read_res
        table = read_res(PED_FILE, min_reliability=MIN_RELIABILITY)
    else:
        from tem_analyses.file_readers.ang import read_ang
        table = read_ang(PED_FILE, min_reliability=MIN_RELIABILITY)
    out = output_folder(PED_FILE)
    saved(save_reliability_map_figure(table, out / "reliability"))
    saved(save_index_map_figure(table, out / "index"))
    saved(save_phase_map_figure(table, out / "phase"))
    saved(save_ipf_z_map_figure(table, out / "IPF-Z"))
    saved(save_ipf_color_key_figure(table, out / "IPF_key"))
    write_summary(out, [f"PED map: {PED_FILE}", f"points: {len(table)} ({table.attrs.get('n_rows')} x {table.attrs.get('n_cols')}), "
                        f"step {table.attrs.get('x_step')} um", f"indexed fraction (reliability >= {MIN_RELIABILITY}): {table.indexed.mean():.3f}",
                        f"phases: {table.attrs.get('phases')}"])


def run_saed_checks():
    from tem_analyses.diffraction_calibration.calibrate_from_standard import apply_calibration_factor
    from tem_analyses.saed.holz_check import check_holz_spots, save_holz_check_figure
    from tem_analyses.saed.streak_check import save_streak_check_figure, streak_origin_test
    from tem_analyses.saed.zone_axis import identify_zone_axis
    pattern = read_any(SAED_FILE, SAED_DATASET)
    if CALIBRATION_FACTOR != 1.0:
        pattern = apply_calibration_factor(pattern, CALIBRATION_FACTOR)
    crystal = make_crystal_from_settings()
    match = identify_zone_axis(pattern, crystal)
    out = output_folder(SAED_FILE)
    holz = check_holz_spots(pattern, match, crystal)
    holz.holz_spots.to_csv(out / "holz_spots.csv", index=False)
    saved(out / "holz_spots.csv")
    saved(save_holz_check_figure(pattern, holz, out / "holz_check"))
    streaks = streak_origin_test(pattern, match)
    streaks.spot_shapes.to_csv(out / "spot_shapes.csv", index=False)
    saved(out / "spot_shapes.csv")
    saved(save_streak_check_figure(pattern, streaks, out / "streak_check"))
    write_summary(out, [f"SAED checks: {SAED_FILE}", "HOLZ spots:", holz.summary(), "streaks:", streaks.summary()])


def run_eels_drift_check():
    from tem_analyses.eels.drift_check import zero_loss_drift
    low_loss = read_any(EELS_FILE, EELS_DATASET)
    out = output_folder(EELS_FILE)
    drift = zero_loss_drift(low_loss)
    write_summary(out, [f"EELS zero-loss drift: {EELS_FILE} ({low_loss.title})",
                        f"slow scan axis: {drift['slow_scan_axis']}",
                        f"drift range over the scan: {drift['drift_range_eV']:.3f} eV",
                        f"95 % of the pixels lie within: {drift['spread_95_percent_eV']:.3f} eV",
                        f"single-pixel scatter around the drift model (robust s.d.): {drift['residual_robust_sd_eV']:.3f} eV"])


def run_ped_depth_profile():
    from tem_analyses.ped_maps.grain_refinement_depth import intercept_length_vs_depth, refined_layer_depth, save_intercept_profile_figure
    if PED_FILE.suffix.lower() == ".oim":
        from tem_analyses.file_readers.oim import read_oim
        table = read_oim(PED_FILE, dataset=PED_DATASET, min_reliability=MIN_RELIABILITY, phase_symmetry=PED_PHASE_SYMMETRY)
    elif PED_FILE.suffix.lower() == ".res":
        from tem_analyses.file_readers.res import read_res
        table = read_res(PED_FILE, min_reliability=MIN_RELIABILITY)
    else:
        from tem_analyses.file_readers.ang import read_ang
        table = read_ang(PED_FILE, min_reliability=MIN_RELIABILITY)
    out = output_folder(PED_FILE)
    profile = intercept_length_vs_depth(table, PED_SURFACE_ROW, min_reliability=MIN_RELIABILITY)
    profile.to_csv(out / "intercept_vs_depth.csv", index=False)
    saved(out / "intercept_vs_depth.csv")
    saved(save_intercept_profile_figure(profile, out / "intercept_vs_depth"))
    near_surface = profile[profile["depth_um"] < 1.0]["intercept_length_um"]
    write_summary(out, [f"PED depth profile: {PED_FILE}", f"surface row: {PED_SURFACE_ROW}, reliability >= {MIN_RELIABILITY}",
                        f"refined layer depth: {refined_layer_depth(profile)} um (nan = coarse grains not reached in the map)",
                        f"median intercept length in the outer 1 um: {near_surface.median() * 1000:.0f} nm"])


def run_dislocation_cells():
    from tem_analyses.dislocation_cells.cell_size import cell_size_by_line_intercept, random_phase_check
    from tem_analyses.dislocation_cells.cell_walls import find_cell_walls, save_cell_walls_figure
    from tem_analyses.dislocation_cells.dislocation_density import density_from_cell_size
    from tem_analyses.dislocation_cells.wall_profiles import wall_width_and_contrast
    image = read_dm(BRIGHT_FIELD_FILE)
    out = output_folder(BRIGHT_FIELD_FILE)
    walls = find_cell_walls(image, wall_width_range_nm=WALL_WIDTH_RANGE_NM)
    saved(save_cell_walls_figure(walls, out / "cell_walls"))
    cells = cell_size_by_line_intercept(walls)
    check = random_phase_check(image, walls)
    profiles = wall_width_and_contrast(image, walls)
    profiles["profiles"].to_csv(out / "wall_profiles.csv", index=False)
    saved(out / "wall_profiles.csv")
    length = cells["mean_intercept_length_nm"]
    write_summary(out, [f"dislocation cells: {BRIGHT_FIELD_FILE}",
                        f"cell size (mean linear intercept): {length:.0f} nm from {cells['number_of_crossings']} crossings, "
                        f"anisotropy {cells['anisotropy']:.2f}",
                        f"random-phase check: {check['fraction']:.3f} of the real crossings (looks like texture: {check['looks_like_texture']})",
                        f"walls: FWHM {profiles['median_fwhm_nm']:.1f} nm, contrast {profiles['median_contrast']:.3f}, "
                        f"integrated darkness {profiles['median_integrated_darkness_nm']:.2f} nm ({profiles['number_accepted']} profiles)",
                        f"Holt density (K = {HOLT_CONSTANT}): {density_from_cell_size(length, HOLT_CONSTANT):.3g} m^-2"])


def run_image_export(kind):
    out = OUTPUT_DIR / f"{IMAGE_FOLDER.name}_{kind}"
    if kind == "tif":
        from tem_analyses.image_export.tif_export import convert_folder_to_tif
        table = convert_folder_to_tif(IMAGE_FOLDER, out, mode=TIF_EXPORT_MODE, overwrite=True)
    else:
        from tem_analyses.image_export.png_export import convert_folder_to_png
        table = convert_folder_to_png(IMAGE_FOLDER, out, overwrite=True)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "export_log.csv", index=False)
    written = table.result.str.startswith("written").sum()
    write_summary(out, [f"image export ({kind}): {IMAGE_FOLDER}", f"written: {written}, skipped or unreadable: {len(table) - written}",
                        f"details: {out / 'export_log.csv'}"])


def main():
    check_files_are_set()
    steps = [(RUN_SAED, run_saed), (RUN_SAED_CHECKS, run_saed_checks), (RUN_EELS_THICKNESS, run_eels_thickness),
             (RUN_EELS_EDGES, run_eels_edges), (RUN_EELS_DRIFT_CHECK, run_eels_drift_check), (RUN_EDS_MAPS, run_eds_maps),
             (RUN_VIRTUAL_IMAGING, run_virtual_imaging), (RUN_PED_MAPS, run_ped_maps),
             (RUN_PED_DEPTH_PROFILE, run_ped_depth_profile), (RUN_DISLOCATION_CELLS, run_dislocation_cells),
             (RUN_TIF_EXPORT, lambda: run_image_export("tif")), (RUN_PNG_EXPORT, lambda: run_image_export("png"))]
    for switched_on, run in steps:
        if switched_on:
            run()
    print(f"All results in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
