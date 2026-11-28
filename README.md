# TEM_Analyses

Python tools for transmission electron microscopy data: reading every common TEM
file format, SAED indexing and calibration, EELS thickness and edges, EDS maps and
quantification, virtual imaging of 4D-STEM / PED scans, PED orientation maps, and
calibrated image export, built on published methods. Each analysis is its own
small package, so you can run all of them with one script or use just the one you
need. Every figure is journal-ready (300 dpi PNG + TIFF, one consistent style).

## What it does

| Package | Output |
|---|---|
| `saed` | pattern centre, spot finding, 2-D lattice fit, zone-axis identification and hkl of every spot; ring d-spacings with hkl families; radial profiles; checks: higher-order Laue zone (HOLZ) spots, origin of streaks, off-zone twins, second-phase search with a random-rotation null test |
| `diffraction_calibration` | correction of the 1/nm-per-pixel calibration from a ring or spot pattern of a known standard |
| `eels` | zero-loss peak position, width, drift and alignment; thickness t/λ by the log-ratio method and t in nm (Malis or Iakoubovskii mean free path); thickness maps; power-law background; edge signals, ratios and maps; energy calibration from white lines; fine structure (L3/L2 ratio, L3 position, chemical shift, jump ratio); chemical-state maps (oxidised fraction, L3 shift, O-K pre-peak); phase maps (MLLS, k-means); PCA denoising; reliability checks (split-half maps, detector gain, Fourier-ratio deconvolution) |
| `eds` | X-ray line energies, net line intensities (window method), element maps, Cliff–Lorimer composition with your k-factors; profiles across an oxide/metal interface (e.g. Cr depletion, apparent diffusion coefficient); enriched particles; composition clusters and element enrichment |
| `virtual_imaging` | virtual bright-field, annular dark-field and dark-field images, mean and region-mean diffraction patterns of 4D-STEM / PED scans |
| `ped_maps` | reliability, index, phase and IPF-Z maps of PED (ASTAR) orientation maps; grain size (linear intercept) against depth below a surface, refined-layer depth |
| `haadf_layers` | interface tracing in HAADF images, protective-cap interface, interfaces from an EDS map, image registration, layer thicknesses |
| `dislocation_cells` | dislocation cell walls in bright-field images, cell size by line intercepts (with a random-phase check), wall width and contrast, line density inside cells, dislocation density (Holt; 2N/(Lt)) |
| `image_export` | calibrated TIFFs that open in Fiji with the right scale (a whole folder at once), and PNGs with a scale bar |

The analyses of the IN625 wear and peening papers (EELS fine structure, HAADF layers,
EDS interface profiles, SAED checks, dislocation cells, PED refinement depth) were ported
from the code behind those papers and reproduce their published numbers from the same data.

## Supported file formats

| Format | Reader |
|---|---|
| Gatan DigitalMicrograph `.dm3` / `.dm4` | `tem_analyses/file_readers/dm.py` |
| Thermo Fisher Velox `.emd` (incl. EDS) and Berkeley `.emd` | `tem_analyses/file_readers/emd.py` |
| FEI / Thermo TIA `.ser` (+ `.emi`) | `tem_analyses/file_readers/ser.py` |
| `.tif` / `.tiff` (ImageJ, Velox exports, DigitalMicrograph exports) | `tem_analyses/file_readers/tif.py` |
| `.mrc` | `tem_analyses/file_readers/mrc.py` |
| NanoMegas ASTAR `.blo` (raw PED patterns) | `tem_analyses/file_readers/blo.py` |
| EMPAD 4D-STEM (`.xml` + `.raw`) | `tem_analyses/file_readers/empad.py` |
| NanoMegas ASTAR `.ang` (PED orientation map) | `tem_analyses/file_readers/ang.py` |
| NanoMegas ASTAR `.res` (PED orientation map, ASTAR's own result file; also two-phase indexings) | `tem_analyses/file_readers/res.py` |
| EDAX OIM project `.oim` (PED orientation map; HDF5 and older OLE2 files) | `tem_analyses/file_readers/oim.py` |

Each reader was checked against an independent reader or the vendor's own export
on real data (see the top of each reader's file).

## Installation

You need Python (tested with 3.12). Install this toolkit into your Python
environment as a package, so that its analyses can be used from any folder,
for example from a repository for one paper:

```
pip install -e "C:\path\to\TEM_Analyses"
```

`-e` ("editable") links the installed package to this folder: changes made
here, or pulled from GitHub, are used straight away without reinstalling. pip
also installs the packages this toolkit needs (listed in `pyproject.toml`, the
same as `requirements.txt`). In PyCharm, run the command in the **Terminal**
tab at the bottom of the window; it uses the project's interpreter.

To install straight from GitHub instead (e.g. on another computer):

```
pip install "git+https://github.com/kakjad/TEM_Analyses"
```

After installing, any script can use it, e.g.
`from tem_analyses.file_readers.dm import read_dm`.
`main.py` also runs without installing, from this folder.

## Quick start: run analyses with `main.py`

1. Open `main.py`.
2. Under **SETTINGS**, set the file for each analysis you want
   (`SAED_FILE`, `EELS_FILE`, `EDS_FILE`, `SCAN_4D_FILE`, `PED_FILE`, `BRIGHT_FIELD_FILE`,
   `IMAGE_FOLDER`) and the settings below it (your crystal, sample density, X-ray lines, ...).
   Analyses that need choices made by eye (HAADF interface guide lines, EELS reference
   regions, EDS profiles with your k-factors) are run from their HOW TO USE examples instead.
3. Under **WHICH ANALYSES TO RUN**, set each switch to `True` or `False`.
4. Run `main.py` (in PyCharm: right-click in the editor → **Run 'main'**).

Each analysis saves to `results/<file name>/`: figures (PNG and TIFF, 300 dpi),
CSV tables, and `summary.txt` with the key numbers **and every setting used**, so a
run can be repeated exactly. If a switched-on analysis has no file set, `main.py`
stops and tells you which one.

## Using one analysis in your own script

Every module starts with a short **HOW TO USE** example. For instance:

```python
from tem_analyses.file_readers.emd import read_emd
from tem_analyses.shared_physics_modules.crystal_lattice import make_crystal
from tem_analyses.saed.zone_axis import identify_zone_axis, save_indexed_pattern_figure

pattern = read_emd(r"C:\path\to\saed.emd", detector="Ceta")
copper = make_crystal("Cu", a_nm=0.3615, space_group=225, atoms=[("Cu", (0, 0, 0))])
match = identify_zone_axis(pattern, copper)
print(match.zone_axis)
save_indexed_pattern_figure(pattern, match, "results/indexed_pattern")
```

## Repository layout

```
main.py                    example pipeline with settings and on/off switches
requirements.txt           packages to install
pyproject.toml             makes this folder installable (see Installation)
tem_analyses/              the package itself:
  file_readers/            one reader per file format -> one common container (TEMData)
  shared_physics_modules/  electron wavelength and crystal lattices (used by several packages)
  shared_figures/          the journal figure style and figure saving (used by every package)
  saed/ diffraction_calibration/ eels/ eds/ virtual_imaging/ ped_maps/
  haadf_layers/ dislocation_cells/ image_export/
                           one package per analysis
```

## The common data container

Every image, pattern, spectrum and 4D-STEM reader returns a `TEMData`
(`tem_analyses/file_readers/tem_data.py`): `.data` (the numbers), `.axes` (calibration of each
direction), `.kind` (`image`, `diffraction`, `spectrum`, `spectrum_image`,
`4d_stem`, ...), `.metadata` (the same core settings in every reader:
`voltage_kV`, `tem_or_stem`, `exposure_time_s`, `camera_length_mm`,
`stage_alpha_tilt_deg`, ...) and `.original_metadata` (everything the vendor
stored, unchanged). Units are converted in the readers: nm, 1/nm (= 1/d), eV, s,
mrad. The PED readers (`.ang`, `.res`, `.oim`) return the same table as the
[EBSD_Analyses](https://github.com/kakjad/EBSD_Analyses) toolkit, so its IPF,
KAM, grain and boundary analyses run on PED maps unchanged. The full description
is in `tem_analyses/file_readers/__init__.py`.

## Important notes

- **Diffraction calibration.** The 1/nm-per-pixel stored in the files is nominal and
  often off by a few % (3 % on the test data). Calibrate with a standard taken at the
  same camera length (`diffraction_calibration`) before measuring lattice parameters.
  Indexing a pattern with your crystal's own lattice parameter only *checks* the
  calibration; it cannot then measure that lattice parameter.
- **EELS angles and densities.** The mean free path, and so the thickness in nm, depends
  on the convergence and collection angles (as typed into GMS by the operator) and on the
  density or composition you give. t/λ does not.
- **EDS k-factors** are never guessed: give your own, ideally measured on a thin
  standard with the same detector and windows. Without them you get element maps only.
- **ASTAR / PED.** Raw `.blo` patterns are 8-bit with a saturated direct beam, so a
  virtual bright field from them is not a true bright field; use the bright-field image
  ASTAR stores in the `.blo` instead. ASTAR's orientations are in a mirrored in-plane
  frame, so only IPF-Z (along the beam) is drawn; direction-dependent analyses are
  deliberately not included. Results edited in ASTAR's software are saved as
  `<name>_Edited.res` with changed orientations (in this dataset phi1 turned by 90° or
  270° and 2-19 % of the points re-oriented), and `.ang` exports are made from that edited file:
  read the `_Edited.res` when there is one.
- **HOLZ check.** Spots that sit where higher-order Laue zone spots would be are only
  candidates; the summary says whether one small crystal tilt can also excite them.
- **Dislocation cells.** The wall detector also counts single dislocations and particle or
  hole outlines as walls; on synthetic networks the cell size came out about 10 % low.
  Compare conditions measured the same way rather than absolute values.
- **Exported TIFFs** from Velox or DigitalMicrograph are 8-bit display images; use the
  original `.emd` / `.dm4` for anything quantitative. `image_export`'s `lossless` mode
  keeps the original numbers.

## Data

No measurement data is included in this repository. `.gitignore` blocks raw
data files (`.dm4`, `.emd`, `.ser`, `.tif`, `.blo`, `.ang`, ...) and the `results/`
folder, so they cannot be committed by accident.

## License

The code is released under the GNU General Public License v3.0; see `LICENSE`.
