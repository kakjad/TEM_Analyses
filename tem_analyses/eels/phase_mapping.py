"""
Phases in an EELS spectrum image: how much of each reference spectrum every pixel
contains (multiple linear least squares), grouping pixels into phases by their
map values (k-means), and the summed spectrum of each phase.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo)

    import numpy as np
    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.denoising import bin_spectrum_image
    from tem_analyses.eels.drift_check import zero_loss_drift
    from tem_analyses.eels.edges import edge_signal_map
    from tem_analyses.eels.energy_calibration import calibrate_energy_from_white_lines
    from tem_analyses.eels.phase_mapping import fit_reference_spectra, phase_clusters, phase_spectra
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks

    path = r"C:\\path\\to\\Raw_Data.dm4"                                  # IN625, SP 700 C wear track
    low_loss = read_dm(path, dataset="EELS LL SI")
    core_loss = read_dm(path, dataset="EELS HL SI")
    aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=zero_loss_drift(low_loss)["drift_model_eV"])
    calibrated, _ = calibrate_energy_from_white_lines(aligned, {"Cr-L3": 576.0, "Ni-L3": 855.0})
    binned = bin_spectrum_image(calibrated, 2)

    # edge maps with the windows of the IN625 phase analysis (eels_phases.py), then two features per pixel
    oxygen, _ = edge_signal_map(binned, background_window_eV=(505, 528), signal_window_eV=(531, 561))
    chromium, _ = edge_signal_map(binned, background_window_eV=(556, 572), signal_window_eV=(574, 600))
    nickel, _ = edge_signal_map(binned, background_window_eV=(815, 850), signal_window_eV=(852, 882))
    o, cr, ni = (np.clip(m, 0, None) for m in (oxygen, chromium, nickel))
    total = o + cr + ni
    features = {"O share": o / total, "Cr/(Cr+Ni)": cr / (cr + ni)}
    labels, centres = phase_clusters(features, number_of_phases=4, valid_pixels=total > np.percentile(total, 10))
    print(centres)          # phase 0 has the lowest O share (the metal), phase 3 the highest
    spectra = phase_spectra(binned, labels)          # {0: summed spectrum of phase 0, 1: ..., ...}
    # each is a one-spectrum TEMData for tem_analyses.eels.fine_structure, e.g. chemical_shift(spectra[3], spectra[0], ...)

    # how much of each reference spectrum (here: two phase spectra) every pixel holds
    coefficients, residual = fit_reference_spectra(binned, {"metal": spectra[0], "oxide": spectra[3]},
                                                   fit_window_eV=(560, 600))

WHAT IT CALCULATES
  fit_reference_spectra   Multiple linear least squares (MLLS): every pixel's spectrum s (inside
                          fit_window_eV) is written as s = c_1 R_1 + c_2 R_2 + ... with the reference
                          spectra R_k, and the coefficients c_k that minimise the squared difference
                          are found from the normal equations (Leapman & Swyt, Ultramicroscopy 26
                          (1988) 393; Egerton 2011, §4.5). relative residual = root-mean-square of
                          (s - fit) / root-mean-square of s: near 0 when the references describe the
                          pixel, large when something is missing (another phase, thickness effects).
  phase_clusters          k-means clustering (Lloyd, IEEE Trans. Inf. Theory 28 (1982) 129): each map
                          is first standardised (minus its mean, divided by its standard deviation over
                          the valid pixels) so every feature counts equally; number_of_phases centres
                          start at randomly chosen pixels; every pixel joins its nearest centre, every
                          centre moves to the mean of its pixels, until nothing changes (at most 80
                          rounds). This is the clustering of the IN625 paper's eels_phases.py (one
                          start, seed 1). k-means can stop in a poorer grouping depending on where it
                          starts, so it is run `restarts` times (seeds seed, seed + 1, ...) and the
                          grouping with the smallest sum of squared distances to the centres is kept
                          (the usual remedy). The phases are then numbered by their centre value in
                          the FIRST map, lowest first (e.g. O share: phase 0 = metal).
  phase_spectra           The sum of the spectra of all pixels of each phase (counts stay counts).

NOTES
  - k-means always returns number_of_phases groups, whether or not the specimen has that many
    phases. Try neighbouring numbers and look at the label map and the phase spectra before naming
    a phase. On the IN625 SP 700 C map, 3 of 10 single starts ended in a poorer 4-phase grouping
    (sum of squares 1356 instead of 1228); with restarts=10 the result is the paper's grouping
    (7 of 3678 pixels differ), whatever the seed. restarts=1 reproduces the paper's single start exactly.
  - The features should be ratios (O share, Cr/(Cr+Ni)) rather than raw counts: raw edge maps also
    follow the specimen thickness, which k-means would happily cluster instead of chemistry.
  - MLLS needs references on the same energy axis and with the same background treatment as the
    spectra: subtract the background from both first (tem_analyses.eels.background.subtract_power_law_background)
    or fit an edge region where it is small. Reference spectra given as TEMData on another energy
    axis are interpolated onto this one.
  - Channels that are NaN in any pixel or reference inside fit_window_eV are left out of the fit;
    pixels without any number get NaN coefficients. Phase -1 = pixel not used for clustering.
"""

import numpy as np

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra, shape_like_input

_MAXIMUM_ROUNDS = 80                # k-means rounds (the paper's limit)


def fit_reference_spectra(spectrum_image, reference_spectra, fit_window_eV=None):
    """(coefficient maps, relative residual map): every pixel fitted as a sum of the reference spectra.

    reference_spectra:  {name: spectrum}, each a one-spectrum TEMData or a numpy array with one value per channel.
    fit_window_eV:      (low, high) eV used in the fit; None = the whole spectrum.
    coefficient maps:   {name: (y, x) map of that reference's coefficient}.
    """
    if not reference_spectra:
        raise ValueError("Give at least one reference spectrum.")
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)
    inside = np.ones(energy.size, bool) if fit_window_eV is None else channels_inside(energy, fit_window_eV,
                                                                                      "fit_window_eV")
    references = np.array([_on_this_axis(reference, energy, name) for name, reference in reference_spectra.items()])

    # use only channels that are finite in every reference and in every pixel that has numbers
    pixel_used = np.isfinite(spectra).any(axis=1)
    channel_used = inside & np.isfinite(references).all(axis=0) & np.isfinite(spectra[pixel_used]).all(axis=0)
    if channel_used.sum() <= len(references):
        raise ValueError("Fewer usable channels than references inside fit_window_eV.")
    coefficients = np.full((spectra.shape[0], len(references)), np.nan)
    coefficients[pixel_used] = _least_squares_coefficients(spectra[np.ix_(pixel_used, channel_used)],
                                                           references[:, channel_used])
    residual = np.full(spectra.shape[0], np.nan)
    data = spectra[np.ix_(pixel_used, channel_used)].astype(float)
    fitted = coefficients[pixel_used] @ references[:, channel_used]
    with np.errstate(invalid="ignore", divide="ignore"):
        residual[pixel_used] = _root_mean_square(data - fitted) / _root_mean_square(data)

    maps = {name: shape_like_input(coefficients[:, k], map_shape) for k, name in enumerate(reference_spectra)}
    return maps, shape_like_input(residual, map_shape)


def phase_clusters(maps, number_of_phases, valid_pixels=None, seed=1, restarts=10):
    """(phase map, centres): k-means grouping of the pixels by the values of `maps`.

    maps:              {feature name: (y, x) map}, e.g. {"O share": ..., "Cr/(Cr+Ni)": ...}.
    number_of_phases:  how many groups to make.
    valid_pixels:      True where a pixel takes part; None = every pixel with finite values.
    seed, restarts:    k-means is started `restarts` times (seeds seed, seed + 1, ...); the tightest grouping is kept.
    phase map:         (y, x) integers 0 .. number_of_phases - 1, ordered by the first map; -1 = not used.
    centres:           {feature name: array of the phase centres in the map's own units, phase 0 first},
                       plus "number_of_pixels".
    """
    names = list(maps)
    stacked = np.stack([np.asarray(maps[name], dtype=float) for name in names], axis=-1)     # (y, x, features)
    used = np.isfinite(stacked).all(axis=-1)
    if valid_pixels is not None:
        used &= np.asarray(valid_pixels, bool)
    points = stacked[used]                                          # (pixels, features)
    if len(points) < number_of_phases:
        raise ValueError(f"Only {len(points)} usable pixels for {number_of_phases} phases.")
    mean, spread = points.mean(axis=0), points.std(axis=0) + 1e-9   # standardise: every feature counts equally
    standardised = (points - mean) / spread
    best_scatter = np.inf
    for start in range(max(int(restarts), 1)):
        trial_labels, trial_centres = _k_means(standardised, number_of_phases, seed + start)
        scatter = ((standardised - trial_centres[trial_labels]) ** 2).sum()   # sum of squared distances
        if scatter < best_scatter:
            best_scatter, labels, centres = scatter, trial_labels, trial_centres
    centres = centres * spread + mean                               # back to the maps' own units

    order = np.argsort(centres[:, 0])                               # renumber: lowest first-map value = phase 0
    new_number = np.empty(number_of_phases, int)
    new_number[order] = np.arange(number_of_phases)
    phase_map = np.full(used.shape, -1, int)
    phase_map[used] = new_number[labels]
    centre_table = {name: centres[order, k] for k, name in enumerate(names)}
    centre_table["number_of_pixels"] = np.array([(phase_map == p).sum() for p in range(number_of_phases)])
    return phase_map, centre_table


def phase_spectra(spectrum_image, clusters):
    """{phase number: one-spectrum TEMData}: the summed spectrum of every phase in `clusters` (from phase_clusters).

    Pixels without any number (all channels NaN) are skipped; a channel that is NaN in any other pixel of
    the phase (the ends of an aligned spectrum image) is NaN in the sum.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)
    clusters = np.asarray(clusters)
    if map_shape is None or clusters.shape != tuple(map_shape):
        raise ValueError(f"clusters must be a map of the spectrum image's {map_shape} pixels, not {clusters.shape}.")
    labels = clusters.reshape(-1)
    has_numbers = np.isfinite(spectra).any(axis=1)
    result = {}
    for phase in sorted(int(p) for p in np.unique(labels) if p >= 0):
        members = (labels == phase) & has_numbers
        summed = spectra[members].sum(axis=0, dtype=float)
        result[phase] = spectrum_image.copy_with_new_data(summed, axes=[spectrum_image.get_axis("energy")],
                                                          kind="spectrum",
                                                          title=f"{spectrum_image.title} phase {phase} "
                                                                f"({int(members.sum())} pixels)")
    return result


# ------------------------------------------------------------------------------
# helpers (_least_squares_coefficients is also used by tem_analyses.eels.chemical_state_maps)
# ------------------------------------------------------------------------------
def _on_this_axis(reference, energy, name):
    """A reference spectrum as one value per channel of `energy` (interpolated if it has its own axis)."""
    if hasattr(reference, "kind"):                                  # a TEMData
        reference_energy, values, map_shape = energy_and_spectra(reference)
        if map_shape is not None:
            raise ValueError(f"Reference '{name}' is a spectrum image; give one spectrum.")
        values = values[0]
        if reference_energy.size == energy.size and np.allclose(reference_energy, energy):
            return values.astype(float)
        return np.interp(energy, reference_energy, values, left=np.nan, right=np.nan)
    values = np.asarray(reference, dtype=float).reshape(-1)
    if values.size != energy.size:
        raise ValueError(f"Reference '{name}' has {values.size} values; the spectrum image has {energy.size} channels.")
    return values


def _least_squares_coefficients(spectra, references):
    """Coefficients c (pixels, references) minimising |s - c @ R|^2 for every row s of `spectra`.

    Normal equations: (R R^T) c = R s, one small k x k system solved for all pixels at once.
    """
    references = np.asarray(references, dtype=float)
    gram = references @ references.T                                # k x k
    projections = np.asarray(spectra, dtype=float) @ references.T   # (pixels, k) = R s for every pixel
    return np.linalg.solve(gram, projections.T).T


def _root_mean_square(values):
    return np.sqrt(np.mean(values ** 2, axis=-1))


def _k_means(points, number_of_groups, seed):
    """Lloyd's k-means as in the paper's eels_phases.py: (label of each point, centres)."""
    rng = np.random.default_rng(seed)
    centres = points[rng.choice(len(points), number_of_groups, replace=False)]   # start at random pixels
    labels = np.zeros(len(points), int)
    for _ in range(_MAXIMUM_ROUNDS):
        squared_distances = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
        labels = squared_distances.argmin(axis=1)                   # every point joins its nearest centre
        new_centres = np.array([points[labels == k].mean(axis=0) if (labels == k).any() else centres[k]
                                for k in range(number_of_groups)])  # every centre moves to its points' mean
        if np.allclose(new_centres, centres):
            break
        centres = new_centres
    return labels, centres
