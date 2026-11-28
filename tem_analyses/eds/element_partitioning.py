"""
Which elements go into the oxide and which stay in the alloy: the pixels of an EDS map are
grouped by composition into a few clusters (e.g. matrix, oxide, mixed layer), each cluster is
quantified, and each element's share of the cations is compared with that in the matrix.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eds folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.eds.line_intensities import element_maps
    from tem_analyses.eds.interface_profiles import bin_element_maps, specimen_mask
    from tem_analyses.eds.element_partitioning import composition_clusters, element_enrichment

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    EDS_FILE = DATA_DIR / "EDS map.emd"
    ELEMENTS = ["Ni", "Cr", "Fe", "Mo", "Nb", "Si", "O", "Pt"]
    LINES = ["O_Ka", "Cr_Ka", "Fe_Ka", "Ni_Ka", "Nb_Ka", "Mo_Ka", "Si_Ka"]
    # YOUR k-factors for these lines (see tem_analyses/eds/cliff_lorimer.py). 1.0 are PLACEHOLDERS.
    K_FACTORS = {line: 1.0 for line in LINES}

    spectrum_image = read_emd(EDS_FILE, detector="EDS (spectrum_image)", keep_on_disk=True)
    maps = element_maps(spectrum_image, LINES, elements_in_sample=ELEMENTS)
    maps = bin_element_maps(maps, block_size_px=4)
    specimen = specimen_mask(spectrum_image, block_size_px=4, lowest_percentile=20, smoothing_sigma_px=0)

    labels = composition_clusters(maps, 4, metal_lines=["Cr_Ka", "Fe_Ka", "Ni_Ka"], specimen=specimen)
    result = element_enrichment(maps, labels, K_FACTORS, reference_cluster=0)   # 0 = least O: check it is the matrix
    for cluster, values in result["clusters"].items():
        print(cluster, round(values["atomic_percent"]["O"], 1), values["enrichment"])
    # labels can be drawn with tem_analyses.shared_figures.figures.save_map_figure(labels, ..., colorbar_label="Cluster")

WHAT IT CALCULATES (the method of the IN625 wear-track paper: analysis/eds_quant/eds_quant.py
(clusters) and eds_oxidation.py part A (partitioning), tested as mstk/eds.py cluster_map and partition)
  composition_clusters:
    1. Every map is averaged over smoothing_size_px x smoothing_size_px (3 x 3) pixels, negative
       net counts set to 0. With M = the sum of the metal_lines counts, every pixel gets the
       features  anion / (anion + M)  and  metal / M  for each metal line (e.g. O/(O+M), Cr/M, Fe/M, Ni/M).
    2. Each feature is standardised (minus its mean, divided by its standard deviation over the
       specimen pixels), so all features weigh the same.
    3. k-means (Lloyd's algorithm: S. P. Lloyd, IEEE Trans. Inf. Theory 28 (1982) 129; J. MacQueen,
       Proc. 5th Berkeley Symp. Math. Stat. Prob. 1 (1967) 281): start from number_of_clusters
       pixels picked at random (seed fixed, so the result repeats), assign every pixel to the nearest
       cluster centre, move each centre to the mean of its pixels, repeat until nothing changes.
    4. Clusters are numbered by their mean anion fraction: cluster 0 has the least O (usually the
       matrix). Pixels outside `specimen` get -1.
  element_enrichment:
    1. The net counts of every line are summed over the pixels of each cluster (window counts add up,
       so this is the window method applied to the cluster's summed spectrum) and quantified with your
       k-factors by Cliff-Lorimer (tem_analyses/eds/cliff_lorimer.py): atomic % of every element.
    2. Cation fraction of each element: its at% / the sum of the at% of all elements except the anion.
    3. Enrichment E = cation fraction in the cluster / cation fraction in the reference cluster (the
       matrix; see NOTES on choosing it):  E > 1 enriched, E < 1 depleted.
  Paper values (LP 700 C, Velox k-factors, Gaussian-fitted peaks): the most O-rich cluster (58 at% O)
  has E(Cr) = 2.84, E(Ni) = 0.30 (a Cr-rich oxide).

NOTES
  - k-means always returns number_of_clusters clusters, whether or not the sample has that many
    phases: look at the label map and at the compositions, and try one cluster more and less.
  - The clusters split by composition only, not by position: one cluster can be scattered.
  - Window counts of O-K hold Cr-L counts (and Ni-L, Fe-L in their windows): the O at% of the
    metal is then not 0 and the O at% of the oxide too high or too low. The paper fitted the peaks
    for this reason; the cation enrichment (which leaves out O) is hardly affected.
  - Because of that, two O-poor clusters can come out with almost the same O at%, and the automatic
    reference (reference_cluster=None: least O at%, the paper's rule) may not be the matrix: with
    window counts it picked another cluster in the paper's LP RT and LP 700 C maps. Cluster 0 of
    composition_clusters (least mean O fraction) was the paper's matrix cluster in all six maps, so
    the HOW TO USE passes reference_cluster=0. Either way, look at the compositions: the reference
    must have the alloy's cation composition. With the same reference, the enrichments here agree with the
    paper's fitted ones within 0.06 for Cr, Ni, Mo and Nb in all four clusters of LP 700 C,
    SP 350 C and SP 700 C.
  - Small clusters and weak lines (Si, Nb, Fe at a few at%) are unreliable with window counts,
    especially next to strong lines (e.g. Si-Ka near the Pt-M lines of the cap): a negative summed
    intensity gives a warning and a meaningless percentage. In the paper's small (about 1 % of the
    map) Si- or Fe-rich clusters of LP RT and SP RT, Fe and Nb enrichments differ from the fitted
    ones by 1 to 20.
  - Thin-film Cliff-Lorimer: no absorption correction, so O is too low in thick regions.
  - The paper's partitioning added Si-Ka to show material from the Si3N4 counter-ball; include
    "Si_Ka" in the lines and k-factors to do the same.
"""

import numpy as np
from scipy import ndimage

from tem_analyses.eds.cliff_lorimer import cliff_lorimer_composition


def composition_clusters(maps, number_of_clusters, metal_lines, anion_line="O_Ka", specimen=None,
                         smoothing_size_px=3, seed=0, maximum_iterations=60):
    """k-means clusters of the pixels by composition (see the top of this file).

    maps:                {line: TEMData map} from element_maps (or bin_element_maps).
    number_of_clusters:  e.g. 4.
    metal_lines:         e.g. ["Cr_Ka", "Fe_Ka", "Ni_Ka"] (their counts make up M).
    anion_line:          "O_Ka".
    specimen:            boolean array (e.g. from tem_analyses.eds.interface_profiles.specimen_mask); only these pixels
                         are clustered. None = all pixels.
    smoothing_size_px:   pixels averaged (n x n) before the features are made.
    seed:                start of the random choice of the first centres (same seed, same clusters).

    Returns a 2-D integer array of cluster numbers (0 = least anion; -1 = not clustered).
    """
    anion = _averaged_counts(maps[anion_line], smoothing_size_px)
    metals = [_averaged_counts(maps[line], smoothing_size_px) for line in metal_lines]
    metal_sum = sum(metals) + 1e-9                           # 1e-9: no division by 0 in empty pixels
    features = np.stack([anion / (metal_sum + anion)] + [metal / metal_sum for metal in metals], axis=-1)
    use = np.ones(anion.shape, dtype=bool) if specimen is None else np.asarray(specimen, dtype=bool)
    if use.sum() < number_of_clusters:
        raise ValueError("Fewer specimen pixels than clusters.")

    points = features[use]
    points = (points - points.mean(axis=0)) / (points.std(axis=0) + 1e-9)
    point_labels = _k_means(points, number_of_clusters, seed, maximum_iterations)

    # number the clusters by their mean anion fraction (0 = least anion)
    anion_fraction = features[use][:, 0]
    order = np.argsort([anion_fraction[point_labels == cluster].mean() if np.any(point_labels == cluster) else np.inf
                        for cluster in range(number_of_clusters)])
    new_number = np.empty(number_of_clusters, dtype=int)
    new_number[order] = np.arange(number_of_clusters)
    labels = np.full(anion.shape, -1, dtype=int)
    labels[use] = new_number[point_labels]
    return labels


def element_enrichment(maps, labels, k_factors, anion_element="O", reference_cluster=None, minimum_pixels=20):
    """Composition of every cluster and each element's enrichment relative to the reference cluster.

    maps:               {line: TEMData map} holding every line of k_factors (the same pixels as labels).
    labels:             from composition_clusters.
    k_factors:          YOUR k-factors, e.g. {"O_Ka": ..., "Cr_Ka": ..., "Ni_Ka": ...}.
    anion_element:      "O"; left out of the cation fractions and the enrichment.
    reference_cluster:  the cluster to compare with (the matrix), e.g. 0 for composition_clusters;
                        None = the cluster with the least anion at% (the paper's rule; see NOTES).
    minimum_pixels:     smaller clusters are left out.

    Returns {"reference_cluster": number, "clusters": {number: {"number_of_pixels", "area_fraction",
             "atomic_percent", "cation_fraction", "enrichment"}}}; percentages and fractions per element.
    """
    labels = np.asarray(labels)
    clusters = {}
    for cluster in sorted(set(np.unique(labels).tolist()) - {-1}):
        pixels = labels == cluster
        if pixels.sum() < minimum_pixels:
            continue
        summed_counts = {line: float(_values(maps[line])[pixels].sum()) for line in k_factors}
        atomic_percent = cliff_lorimer_composition(summed_counts, k_factors)["atomic_percent"]
        cations = {element: value for element, value in atomic_percent.items() if element != anion_element}
        cation_total = sum(cations.values())
        clusters[int(cluster)] = {"number_of_pixels": int(pixels.sum()), "area_fraction": float(pixels.mean()),
                                  "atomic_percent": atomic_percent,
                                  "cation_fraction": {element: value / cation_total for element, value in cations.items()}}
    if not clusters:
        raise ValueError(f"No cluster has {minimum_pixels} or more pixels.")
    if reference_cluster is None:
        reference_cluster = min(clusters, key=lambda number: clusters[number]["atomic_percent"].get(anion_element, 0.0))
    reference = clusters[reference_cluster]["cation_fraction"]
    for values in clusters.values():
        values["enrichment"] = {element: (fraction / reference[element] if reference[element] > 0 else float("nan"))
                                for element, fraction in values["cation_fraction"].items()}
    return {"reference_cluster": int(reference_cluster), "clusters": clusters}


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _values(data):
    """A float numpy array from a TEMData map or an array."""
    values = data.data if hasattr(data, "axes") and hasattr(data, "data") else data
    return np.asarray(values, dtype=float)


def _averaged_counts(element_map, size):
    """Mean of size x size pixels, then negative net counts set to 0 (as in the paper)."""
    values = _values(element_map)
    if size > 1:
        values = ndimage.uniform_filter(values, size)
    return np.clip(values, 0, None)


def _k_means(points, number_of_clusters, seed, maximum_iterations):
    """Lloyd's k-means on the rows of points (n, features): cluster number (0 ... k-1) of every row."""
    random = np.random.default_rng(seed)
    centres = points[random.choice(len(points), number_of_clusters, replace=False)]
    for _ in range(maximum_iterations):
        # squared distance of every point to every centre -> the nearest centre
        squared_distances = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
        point_labels = np.argmin(squared_distances, axis=1)
        new_centres = np.array([points[point_labels == cluster].mean(axis=0) if np.any(point_labels == cluster)
                                else centres[cluster] for cluster in range(number_of_clusters)])
        if np.allclose(new_centres, centres):
            break
        centres = new_centres
    return point_labels
