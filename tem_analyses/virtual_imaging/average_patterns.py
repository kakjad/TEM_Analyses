"""
Average diffraction patterns of a 4D-STEM / PED scan: the mean pattern of the
whole scan, or of a rectangular region of it (e.g. one grain).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    from tem_analyses.file_readers.blo import read_blo
    from tem_analyses.shared_figures.figures import save_image_figure
    from tem_analyses.virtual_imaging.average_patterns import mean_diffraction_pattern, region_mean_diffraction_pattern

    scan = read_blo(r"C:\\path\\to\\scan.blo")
    mean_pattern = mean_diffraction_pattern(scan)             # reads the whole file once
    save_image_figure(mean_pattern, r"C:\\path\\to\\results\\mean_pattern")

    grain = region_mean_diffraction_pattern(scan, rows=(100, 150), cols=(200, 260))
    save_image_figure(grain, r"C:\\path\\to\\results\\grain_pattern")

WHAT IT CALCULATES
  The pixel-by-pixel average of the diffraction patterns over all scan positions
  (or over scan rows rows[0] ... rows[1]-1 and columns cols[0] ... cols[1]-1,
  Python's usual "stop is not included" rule). The mean pattern is the first
  thing to look at in any 4D-STEM data set: it shows where the direct beam is
  and which reflections occur, and it is where virtual detectors are placed
  (Ophus, Microsc. Microanal. 25 (2019) 563, section "Virtual imaging").
  The result is a TEMData of kind "diffraction" (axes ky, kx, same calibration
  as the scan), so save_image_figure shows it on a log scale.

NOTES
  - Large files are never loaded whole: the scan is read a few complete scan
    rows at a time (about 64 MB), and the sum is kept in float64, so 8-bit data
    cannot overflow. A 3.3 GB .blo takes 30-70 s from the G: backup disk.
  - A region mean of a strongly bent or multi-grain area mixes several
    orientations; choose the region on a virtual image first.
"""

import numpy as np

BLOCK_MEGABYTES = 64                 # rows read at a time when the data are a numpy array
NUMBER_OF_SAMPLE_ROWS = 8            # scan rows averaged when only a quick mean pattern is needed


def mean_diffraction_pattern(scan):
    """The mean of all diffraction patterns of a 4D scan, as TEMData (kind 'diffraction')."""
    n_rows, n_columns = scan.shape[:2]
    return region_mean_diffraction_pattern(scan, rows=(0, n_rows), cols=(0, n_columns))


def region_mean_diffraction_pattern(scan, rows, cols):
    """The mean diffraction pattern of the scan positions in rows (start, stop) and cols (start, stop).

    Example: rows=(100, 150), cols=(200, 260) averages scan rows 100-149 and
    columns 200-259 (3000 patterns). The stop value is not included.
    """
    _check_is_scan(scan)
    first_row, stop_row = _checked_range(rows, scan.shape[0], "rows")
    first_column, stop_column = _checked_range(cols, scan.shape[1], "cols")

    total = np.zeros(scan.shape[2:], dtype=np.float64)
    for _, block in _blocks_of_scan_rows(scan, first_row, stop_row):
        total += block[:, first_column:stop_column].sum(axis=(0, 1), dtype=np.float64)
    n_patterns = (stop_row - first_row) * (stop_column - first_column)

    if (first_row, stop_row, first_column, stop_column) == (0, scan.shape[0], 0, scan.shape[1]):
        title = f"{scan.title} mean pattern"
    else:
        title = f"{scan.title} mean pattern, rows {first_row}-{stop_row - 1}, columns {first_column}-{stop_column - 1}"
    pattern = scan.copy_with_new_data(total / n_patterns, axes=scan.axes[2:], kind="diffraction", title=title)
    pattern.metadata["number_of_frames"] = n_patterns       # patterns averaged
    return pattern


# ------------------------------------------------------------------------------
# internal helpers, also used by virtual_detectors.py and virtual_images.py
# ------------------------------------------------------------------------------
def _check_is_scan(scan):
    if scan.kind != "4d_stem" or len(scan.shape) != 4:
        raise ValueError(f"Needs a 4D scan (kind '4d_stem', axes scan_y, scan_x, ky, kx); "
                         f"got kind '{scan.kind}' with shape {scan.shape}. Read it with read_blo or read_empad.")


def _checked_range(start_stop, size, name):
    """(start, stop) as two ints inside 0 ... size, with start < stop."""
    if len(start_stop) != 2:
        raise ValueError(f"{name} must be (start, stop), e.g. (100, 150); got {start_stop!r}")
    start, stop = int(start_stop[0]), int(start_stop[1])
    if not 0 <= start < stop <= size:
        raise ValueError(f"{name}=({start}, {stop}) is outside the scan: it has {size} {name}, "
                         f"numbered 0 to {size - 1}, and start must be smaller than stop.")
    return start, stop


def _blocks_of_scan_rows(scan, first_row=0, stop_row=None):
    """Yield (row number, block): the scan a few complete scan rows at a time, as numpy arrays.

    block has shape (rows in block, scan columns, ky, kx). Only rows first_row ...
    stop_row-1 are read. For data kept on disk (dask arrays) the blocks follow the
    way the reader split the file into pieces ("chunks"), so every piece is read
    from disk only once.
    """
    data = scan.data
    stop_row = data.shape[0] if stop_row is None else stop_row
    for block_start, block_stop in _row_block_limits(data):
        start, stop = max(block_start, first_row), min(block_stop, stop_row)
        if start < stop:
            yield start, np.asarray(data[start:stop])


def _row_block_limits(data):
    """(start, stop) scan rows of every block: dask's own pieces, or about BLOCK_MEGABYTES of a numpy array."""
    chunks = getattr(data, "chunks", None)            # dask arrays have .chunks; numpy arrays do not
    if chunks is not None:
        rows_in_each_block = chunks[0]
    else:
        bytes_per_scan_row = int(np.prod(data.shape[1:])) * data.dtype.itemsize
        rows_per_block = max(1, int(BLOCK_MEGABYTES * 1e6 // bytes_per_scan_row))
        n_rows = data.shape[0]
        rows_in_each_block = [min(rows_per_block, n_rows - start) for start in range(0, n_rows, rows_per_block)]
    limits = []
    start = 0
    for n in rows_in_each_block:
        limits.append((start, start + n))
        start += n
    return limits


def _quick_mean_pattern(scan):
    """Mean pattern of NUMBER_OF_SAMPLE_ROWS evenly spaced scan rows (a numpy array; seconds, not minutes).

    Good enough to find the direct beam; use mean_diffraction_pattern for the real mean.
    """
    n_rows = scan.shape[0]
    sample_rows = np.unique(np.linspace(0, n_rows - 1, NUMBER_OF_SAMPLE_ROWS).round().astype(int))
    total = np.zeros(scan.shape[2:], dtype=np.float64)
    for row in sample_rows:
        total += np.asarray(scan.data[row]).sum(axis=0, dtype=np.float64)
    return total / (len(sample_rows) * scan.shape[1])
