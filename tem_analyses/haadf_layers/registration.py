"""
Find where a small image lies inside a larger image of the same area, e.g. where the
HAADF image recorded together with an EDS map sits inside a sharper HAADF image of
the cross-section, so that the EDS map can be laid onto that image.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and haadf_layers folders)

    from pathlib import Path

    from tem_analyses.file_readers.emd import read_emd
    from tem_analyses.haadf_layers.registration import register_image

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")
    haadf = read_emd(DATA_DIR / "HAADF image.emd", detector="HAADF")       # e.g. 2048 x 2048 px of 5.9 nm
    eds_haadf = read_emd(DATA_DIR / "EDS map.emd", detector="HAADF")      # recorded with the EDS map, 23.6 nm px

    registration = register_image(eds_haadf, haadf)
    print(registration["top_left_px"])      # (row, column) of the EDS field's top-left corner in haadf
    print(registration["top_left_nm"])      # the same in nm from the top-left pixel of haadf
    print(registration["correlation"])      # 1 = perfect match; below about 0.8, check by eye

WHAT IT CALCULATES
  1. The small image is resampled to the pixel size of the large one (bilinear interpolation;
     both pixel sizes come from the TEMData axes, in nm).
  2. Both images are smoothed with a Gaussian (sigma = smoothing_sigma_px, 2 px by default) so
     that pixel noise does not decide the match.
  3. Normalised cross-correlation: for every position of the small image inside the large one,
     the Pearson correlation coefficient r between the two (J. P. Lewis, "Fast normalized
     cross-correlation", Vision Interface 1995, p. 120; computed with skimage.feature.match_template,
     which implements Lewis's method). r does not depend on the brightness and contrast of either
     image, so images recorded with different detector gains still match.
  4. The position with the highest r is the result, in whole pixels of the large image.
  This is the registration of the IN625 wear-track paper (analysis/fig6_haadf/eds_interfaces.py,
  mstk/haadf.py register); there the EDS field of LP 700 C matched with r = 0.976.

NOTES
  - Only a shift is found, no rotation or change of scale: both images must have the same scan
    rotation and correct pixel sizes. A wrong pixel size (e.g. an uncalibrated TIFF) gives a poor
    match; give read_tif the pixel size.
  - The small image must lie inside the large one. If it is larger than the large image in a
    direction, its bottom rows / right columns are cut off before matching (the shift is then
    found from the part that fits).
  - Result in whole pixels of the large image (+-0.5 px). Drift during a long EDS scan stretches
    the EDS field a little; the match is then best on average, not everywhere.
  - Resampling the small image up (coarser pixels to finer, the usual case) gives the same numbers
    as Pillow's bilinear resize used in the paper (checked: differences below 1e-7).
  - The HAADF image of a Velox EDS file is a stack of frames, one per pass of the EDS scan, and the
    EDS map is the sum over all passes. The image to register is then the SUM of the frames (as in
    the paper). read_emd(..., detector="HAADF") currently returns only the FIRST frame of such a
    stack (rosettasciio's default). For the paper's LP 700 C map (245 frames) the first frame
    registers at the same place; for SP 350 C (2943 frames, drift) it lands 22 px (130 nm) away
    and changes the oxide thickness from 0.62 to 0.73 um. Use the summed frames when the map took
    long.
"""

import numpy as np
from scipy import ndimage
from skimage.feature import match_template
from skimage.transform import resize

from tem_analyses.haadf_layers._image_values import image_values, pixel_size_nm


def register_image(small_image, large_image, smoothing_sigma_px=2.0):
    """Where small_image lies inside large_image (normalised cross-correlation; see the top of this file).

    small_image, large_image:  TEMData images in nm (e.g. from read_emd); any pixel sizes.
    smoothing_sigma_px:        Gaussian smoothing of both images before matching (pixels of the large image).

    Returns a dict:
      top_left_px     (row, column) in large_image of the small image's top-left corner
      top_left_nm     the same in nm (row x pixel size, column x pixel size)
      correlation     Pearson r of the best match (1 = identical up to brightness and contrast)
      small_image_pixel_size_nm, large_image_pixel_size_nm
      resampled_shape_px   size of the small image after resampling to the large image's pixels
    """
    small_pixel = pixel_size_nm(small_image)
    large_pixel = pixel_size_nm(large_image)
    small = image_values(small_image)
    large = image_values(large_image)

    # 1. the small image on the pixel grid of the large one
    scale = small_pixel / large_pixel
    if not np.isclose(scale, 1.0, rtol=1e-6):
        new_shape = (max(1, round(small.shape[0] * scale)), max(1, round(small.shape[1] * scale)))
        # order=1: bilinear; mode="edge": the edge pixels are repeated outside the image, as Pillow does
        small = resize(small, new_shape, order=1, mode="edge", anti_aliasing=False)
    resampled_shape = small.shape

    # 2. smooth both
    small = ndimage.gaussian_filter(small, smoothing_sigma_px)
    large = ndimage.gaussian_filter(large, smoothing_sigma_px)
    small = small[:large.shape[0], :large.shape[1]]             # cut what does not fit (see NOTES)

    # 3. Pearson r at every position where the small image lies fully inside the large one
    correlation_map = match_template(large, small)
    row, column = np.unravel_index(np.argmax(correlation_map), correlation_map.shape)
    return {"top_left_px": (int(row), int(column)),
            "top_left_nm": (float(row * large_pixel), float(column * large_pixel)),
            "correlation": float(correlation_map[row, column]),
            "small_image_pixel_size_nm": small_pixel,
            "large_image_pixel_size_nm": large_pixel,
            "resampled_shape_px": tuple(int(n) for n in resampled_shape)}
