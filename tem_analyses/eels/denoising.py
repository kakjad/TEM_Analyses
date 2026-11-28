"""
Less noisy EELS spectrum images: adding neighbouring pixels together (binning) and
principal component analysis (PCA) with Poisson weighting.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.denoising import bin_spectrum_image, pca_denoise

    core_loss = read_dm(r"C:\\path\\to\\STEM SI- raw.dm4", dataset="EELS HL SI")    # (156, 136, 2048)
    binned = bin_spectrum_image(core_loss, 2)          # (78, 68, 2048): each pixel = sum of 2 x 2 pixels
    print(binned.get_axis("x").scale)                  # 79.4 nm: the pixel is twice as large

    denoised, eigenvalues = pca_denoise(core_loss, number_of_components=10)
    print(eigenvalues[:12] / eigenvalues.sum())        # 0.86 0.04 0.02 0.005 0.001 ...: a few components
                                                       # carry the signal, the long flat tail is noise
    # use `denoised` exactly like `core_loss` (e.g. tem_analyses.eels.edges.edge_signal_map), but see NOTES

WHAT IT CALCULATES
  bin_spectrum_image   Every block of factor x factor pixels becomes one pixel whose spectrum is the
                       SUM of the block's spectra (average=True: their mean). Rows and columns left
                       over at the bottom and right edge are dropped. Summing keeps counts as counts,
                       so the Poisson uncertainties of tem_analyses.eels.edges stay correct; ratios (white-line
                       ratio, oxidised fraction, ...) are the same for sum and mean.
  pca_denoise          Principal component analysis of the spectrum image (one spectrum per row),
                       weighted for Poisson noise as in Keenan & Kotula, Surface and Interface
                       Analysis 36 (2004) 203: every channel is divided by the square root of the
                       mean spectrum and every pixel by the square root of its mean count, so that
                       the noise is (nearly) the same everywhere; the weighted spectra are centred on
                       their mean spectrum; the eigenvectors of the channel-by-channel covariance
                       matrix are the principal components. The data are rebuilt from the first
                       number_of_components components only, then the weights are undone. This is
                       the step of the IN625 paper pipeline (10 components, mstk.eels.pca_denoise).

NOTES
  - Choosing number_of_components: plot `eigenvalues` (a "scree plot"). The signal sits in the first
    few components; after them the eigenvalues fall onto a slowly decreasing line (noise). Keep the
    components before that line. Too few components remove real chemistry (a rare phase may be
    lost entirely); too many keep noise. The IN625 paper used 10 for every spectrum image.
  - A PCA-denoised spectrum image is no longer Poisson data: neighbouring pixels share noise, so do
    NOT use the counting uncertainties of tem_analyses.eels.edges on it, and never compute split-half
    correlations from it (tem_analyses.eels.reliability_checks uses the raw counts for that reason).
  - NaN (for example the two ends of a spectrum image shifted by tem_analyses.eels.zero_loss_peak.
    align_zero_loss_peaks): channels that are NaN in more than 1 % of the pixels are left out of
    the PCA and stay NaN; the few pixels that are NaN in one of the remaining channels (no
    zero-loss peak, or one shifted much further than the rest) are left out and stay NaN. Without
    this rule a single pixel whose ZLP was found 43 eV off (IN625 LP 350 C) would blank the O-K
    region of every pixel.
  - Memory: pca_denoise works on one float32 copy of the whole spectrum image (156 x 136 x 2048
    channels = 170 MB) plus a channels x channels matrix.
"""

import numpy as np

from tem_analyses.eels._spectrum_arrays import energy_and_spectra
from tem_analyses.file_readers.tem_data import Axis


def bin_spectrum_image(spectrum_image, factor, average=False):
    """A new spectrum image in which each factor x factor block of pixels is one pixel.

    factor:   2 = 2 x 2 blocks (pixel twice as large), 3 = 3 x 3, ... (1 returns an unchanged copy).
    average:  False = sum of the block's spectra (counts stay counts); True = their mean.
    """
    if spectrum_image.kind != "spectrum_image":
        raise ValueError(f"'{spectrum_image.title}' is a '{spectrum_image.kind}', not a spectrum image.")
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"factor must be 1 or more, not {factor}.")
    counts = np.asarray(spectrum_image.data)
    if not np.issubdtype(counts.dtype, np.floating):
        counts = counts.astype(np.float32)                 # integer counts -> decimals (sums can be large)
    rows, columns = counts.shape[0] // factor, counts.shape[1] // factor
    if rows == 0 or columns == 0:
        raise ValueError(f"A {counts.shape[0]} x {counts.shape[1]} spectrum image is smaller than one "
                         f"{factor} x {factor} block.")
    # cut off the left-over rows/columns, then give each block its own two array axes and add them up:
    # (rows*factor, columns*factor, E) -> (rows, factor, columns, factor, E) -> sum over axes 1 and 3
    blocks = counts[:rows * factor, :columns * factor].reshape(rows, factor, columns, factor, -1)
    binned = blocks.mean(axis=(1, 3)) if average else blocks.sum(axis=(1, 3))

    y_axis, x_axis, energy_axis = spectrum_image.axes
    new_axes = [_larger_pixels(y_axis, rows, factor), _larger_pixels(x_axis, columns, factor), energy_axis]
    how = "mean" if average else "sum"
    return spectrum_image.copy_with_new_data(binned.astype(counts.dtype, copy=False), axes=new_axes,
                                             title=f"{spectrum_image.title} ({factor}x{factor} binned, {how})")


def pca_denoise(spectrum_image, number_of_components):
    """(denoised spectrum image, eigenvalues): rebuilt from the first number_of_components principal components.

    eigenvalues: all eigenvalues of the weighted covariance matrix, largest first (for a scree plot).
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)
    if map_shape is None:
        raise ValueError(f"'{spectrum_image.title}' is a single spectrum; PCA needs a spectrum image.")
    number_of_components = int(number_of_components)
    if number_of_components < 1:
        raise ValueError("number_of_components must be 1 or more.")

    # Channels with numbers in at least 99 % of the pixels take part; pixels with a NaN in one of those
    # channels are left out (stay NaN), so a few badly shifted pixels cannot remove channels everywhere.
    finite = np.isfinite(spectra)
    channel_used = finite.mean(axis=0) >= 0.99
    pixel_used = finite[:, channel_used].all(axis=1)
    del finite
    if channel_used.sum() <= number_of_components or pixel_used.sum() <= number_of_components:
        raise ValueError("Too few channels or pixels without NaN for this many components.")
    data = spectra[np.ix_(pixel_used, channel_used)].astype(np.float32)    # (pixels, channels), our only big copy

    # Poisson weighting (Keenan & Kotula 2004): divide by sqrt(mean spectrum) and sqrt(mean of each pixel).
    # A tiny floor (1e-3) keeps channels or pixels with zero mean from dividing by zero.
    channel_weight = 1.0 / np.sqrt(np.clip(data.mean(axis=0), 1e-3, None))
    pixel_weight = 1.0 / np.sqrt(np.clip(data.mean(axis=1), 1e-3, None))
    data *= channel_weight[None, :]
    data *= pixel_weight[:, None]
    mean_spectrum = data.mean(axis=0, keepdims=True)
    data -= mean_spectrum                                   # centre: PCA describes the variation around the mean

    # Principal components = eigenvectors of the channels x channels covariance matrix, largest eigenvalue first.
    covariance = (data.T @ data).astype(np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # eigh returns them smallest first
    order = np.argsort(eigenvalues)[::-1]
    components = eigenvectors[:, order[:number_of_components]].astype(np.float32)   # (channels, components)

    # Rebuild: project every weighted spectrum onto the kept components ("scores") and back, then undo the
    # centring and the weights. Done in blocks of pixels, so no second full-size copy is needed.
    scores = data @ components                              # (pixels, components): small
    del data
    denoised = np.full(spectra.shape, np.nan, dtype=np.float32)
    used_rows, used_channels = np.flatnonzero(pixel_used), np.flatnonzero(channel_used)
    for start in range(0, used_rows.size, 4096):
        block = slice(start, start + 4096)
        rebuilt = scores[block] @ components.T + mean_spectrum
        rebuilt /= channel_weight[None, :]
        rebuilt /= pixel_weight[block, None]
        denoised[np.ix_(used_rows[block], used_channels)] = rebuilt
    denoised = denoised.reshape(*map_shape, energy.size)
    return (spectrum_image.copy_with_new_data(denoised, title=f"{spectrum_image.title} "
                                              f"(PCA, {number_of_components} components)"),
            eigenvalues[order])


def _larger_pixels(axis, new_size, factor):
    """The same spatial axis with `factor` times larger pixels (the first pixel's centre moves accordingly)."""
    new_offset = axis.offset + axis.scale * (factor - 1) / 2       # centre of the first block
    return Axis(axis.name, new_size, axis.scale * factor, new_offset, axis.units)
