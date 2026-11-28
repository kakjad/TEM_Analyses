"""
The zero-loss peak (ZLP) of EELS spectra: where it is, how wide it is, and
lining up the spectra of a spectrum image so that every zero-loss peak sits at 0 eV.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers and eels folders)

    from tem_analyses.file_readers.dm import read_dm
    from tem_analyses.eels.zero_loss_peak import align_zero_loss_peaks, find_zero_loss_peak, zero_loss_peak_width

    spectrum = read_dm(r"C:\\path\\to\\EELS_0341-center-point.dm4")      # one low-loss spectrum
    print(find_zero_loss_peak(spectrum))       # 3.68 eV: this energy axis is 3.7 eV off (should be 0)
    print(zero_loss_peak_width(spectrum))      # 1.20 eV: full width at half maximum = energy resolution

    spectrum_image = read_dm(r"C:\\path\\to\\STEM SI.dm4", dataset="EELS Spectrum Image")
    peak_map = find_zero_loss_peak(spectrum_image)      # (y, x) map of ZLP energies: shows the energy drift
    aligned = align_zero_loss_peaks(spectrum_image)     # new TEMData; every pixel's ZLP is now at 0 eV
    print(aligned)

    # DualEELS (low-loss and core-loss recorded together): move the core-loss spectra
    # by the ZLP energies measured in the low-loss half, so the edges sit at the right energy
    low_loss = read_dm(r"C:\\path\\to\\STEM SI- raw.dm4", dataset="EELS LL SI")
    core_loss = read_dm(r"C:\\path\\to\\STEM SI- raw.dm4", dataset="EELS HL SI")
    core_loss_aligned = align_zero_loss_peaks(core_loss, zero_loss_peak_energies_eV=find_zero_loss_peak(low_loss))

WHAT IT CALCULATES
  find_zero_loss_peak     1. A cleaned copy of the spectrum is made: one-channel spikes (X-rays
                             hitting the detector) are removed by replacing each channel with the
                             median of itself and its two neighbours, then the noise is reduced by
                             averaging over 3 channels.
                          2. The highest channel of the cleaned copy is the candidate peak; it is
                             checked (see NOTES).
                          3. In the measured counts, a parabola is drawn through the highest channel
                             near the candidate and its two neighbours; the top of the parabola
                             gives the peak energy to a fraction of a channel (the usual three-point
                             peak interpolation).
  zero_loss_peak_width    Full width at half maximum (FWHM) of the zero-loss peak, the usual
                          measure of the energy resolution (Egerton, Electron Energy-Loss
                          Spectroscopy in the Electron Microscope, 3rd ed., Springer 2011, ch. 2).
                          Half maximum = half the height of the parabola top; the two energies where
                          the spectrum crosses it are found by straight-line interpolation between
                          channels.
  align_zero_loss_peaks   Every spectrum is moved along the energy axis by its own ZLP energy
                          (straight-line interpolation between channels), so its ZLP lands at 0 eV.
                          The new energy axis has the same number and width of channels, is moved
                          by the median shift, and has a channel exactly at 0 eV. With
                          zero_loss_peak_energies_eV you give the shifts yourself, e.g. those of
                          the low-loss half of a DualEELS spectrum image, to align the core-loss
                          half recorded at the same moment (Scott et al., Ultramicroscopy 108
                          (2008) 1567).

NOTES
  - NaN = "no zero-loss peak here". The candidate peak (in the cleaned copy) is rejected when
      (a) it is not at least minimum_signal_to_noise (default 10) times the channel-to-channel
          noise of that spectrum (noise = typical difference between neighbouring channels,
          via their median, so peaks hardly count): no beam (grid bar, beam blanked);
      (b) something at lower energy already reaches half its height: the ZLP is always the
          FIRST peak of a low-loss spectrum, so the candidate is a maximum of the plasmon
          region of a very thick area (or a detector spike sitting on it);
      (c) it is wider than MAXIMUM_ZERO_LOSS_WIDTH_EV = 5 eV at half height: the broad plasmon
          region of an area so thick that the ZLP is lost (a real ZLP is at most about 3 eV
          wide, the energy spread of a tungsten filament; Williams & Carter, Transmission
          Electron Microscopy, 2nd ed., Springer 2009, ch. 5);
      (d) it sits at the very edge of the searched energy range.
    In the brass spectrum images (FC-111 of the HOW TO USE example, and FC-110) NaN appears
    only where there was no beam, or where Gatan's own t/lambda is above 4.0 or 0 (failed).
  - Spikes two or more channels wide survive the cleaning. In very low-dose spectrum
    images (a ZLP of only a few hundred counts) such a spike can still be taken for the ZLP:
    look at the map, and narrow search_range_eV if needed.
  - If something else is still found instead of the ZLP, restrict the search with
    search_range_eV, e.g. (-40, 10). Look at find_zero_loss_peak(spectrum_image) as a map first.
  - align_zero_loss_peaks fills with NaN (a) every channel of a pixel without a ZLP and
    (b) the channels at the two ends of the energy range that a shifted pixel did not record.
    Use numpy's nansum / nanmean when adding spectra up, and remember that near the two ends
    fewer pixels are added (stay inside the ends by the spread of the ZLP map).
  - A pixel whose ZLP was found at a wrong energy is shifted wrongly (only that pixel).
    The IN625 DualEELS file of the HOW TO USE example has 2 such pixels out of 21216
    (a second, ZLP-like peak 43 eV below the real one): always look at the map.
  - Interpolating between channels lowers and widens a sharp ZLP by up to several % (its
    area is kept): measure the ZLP width before aligning. The noise is smoothed slightly too.
"""

import numpy as np
from scipy.signal import medfilt

from tem_analyses.eels._spectrum_arrays import channels_inside, energy_and_spectra, shape_like_input
from tem_analyses.file_readers.tem_data import Axis

MINIMUM_SIGNAL_TO_NOISE = 10        # the ZLP must be this many times above the channel noise
MAXIMUM_ZERO_LOSS_WIDTH_EV = 5.0    # a wider "peak" is not a zero-loss peak


def find_zero_loss_peak(spectrum, search_range_eV=None, minimum_signal_to_noise=MINIMUM_SIGNAL_TO_NOISE):
    """Energy (eV) of the zero-loss-peak maximum, to a fraction of a channel.

    spectrum:                 TEMData "spectrum" (returns one number) or "spectrum_image" (returns a (y, x) map).
    search_range_eV:          (low, high): look for the peak only between these energies; None = everywhere.
    minimum_signal_to_noise:  how far the peak must stand above the noise; NaN where it does not.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum)
    first, last = _search_channels(energy, search_range_eV)
    channel_width = energy[1] - energy[0]
    peak_energies = []
    for counts in spectra:
        _, position = _peak_position_in_channels(counts, first, last, channel_width, minimum_signal_to_noise)
        peak_energies.append(energy[0] + position * channel_width)
    return shape_like_input(peak_energies, map_shape)


def zero_loss_peak_width(spectrum, search_range_eV=None, minimum_signal_to_noise=MINIMUM_SIGNAL_TO_NOISE):
    """Full width at half maximum (eV) of the zero-loss peak: one number, or a (y, x) map for a spectrum image."""
    energy, spectra, map_shape = energy_and_spectra(spectrum)
    first, last = _search_channels(energy, search_range_eV)
    channel_width = energy[1] - energy[0]
    widths = []
    for counts in spectra:
        top, position = _peak_position_in_channels(counts, first, last, channel_width, minimum_signal_to_noise)
        if np.isfinite(position):
            counts = np.nan_to_num(counts)
            height = _parabola_top_height(counts, top, position - top)
            widths.append(_full_width_at_half_maximum_in_channels(counts, top, height) * channel_width)
        else:
            widths.append(np.nan)
    return shape_like_input(widths, map_shape)


def align_zero_loss_peaks(spectrum_image, zero_loss_peak_energies_eV=None, search_range_eV=None):
    """A new TEMData in which every spectrum is shifted so that its zero-loss peak is at 0 eV.

    zero_loss_peak_energies_eV:  the shifts to apply (one per pixel, e.g. find_zero_loss_peak of the
                                 low-loss half of a DualEELS pair); None = find them in this data.
    search_range_eV:             passed to find_zero_loss_peak when the shifts are found here.
    """
    energy, spectra, map_shape = energy_and_spectra(spectrum_image)
    if zero_loss_peak_energies_eV is None:
        zero_loss_peak_energies_eV = find_zero_loss_peak(spectrum_image, search_range_eV)
    shifts = np.asarray(zero_loss_peak_energies_eV, dtype=float).reshape(-1)
    if shifts.size != len(spectra):
        raise ValueError(f"Got {shifts.size} zero-loss-peak energies for {len(spectra)} spectra.")
    found = np.isfinite(shifts)
    if not found.any():
        raise ValueError("No zero-loss peak was found in any spectrum, so nothing can be aligned.")

    # New energy axis: as many channels as before, same channel width, moved by the typical (median)
    # shift and placed so that one channel sits exactly at 0 eV.
    channel_width = energy[1] - energy[0]
    first_channel = int(round((energy[0] - np.median(shifts[found])) / channel_width))   # counted from 0 eV
    new_energy = channel_width * (first_channel + np.arange(energy.size))

    output_type = np.result_type(spectra.dtype, np.float32)               # float32 data stays float32 (memory)
    aligned = np.full((len(spectra), new_energy.size), np.nan, dtype=output_type)
    for i, counts in enumerate(spectra):
        if found[i]:
            # this spectrum's channels sit at (energy - shift) once its ZLP is moved to 0 eV;
            # read its counts at the new channel energies (NaN where this pixel recorded nothing)
            aligned[i] = np.interp(new_energy, energy - shifts[i], counts, left=np.nan, right=np.nan)

    new_shape = (new_energy.size,) if map_shape is None else (*map_shape, new_energy.size)
    energy_axis = Axis("energy", new_energy.size, channel_width, new_energy[0], "eV")
    return spectrum_image.copy_with_new_data(aligned.reshape(new_shape), axes=[*spectrum_image.axes[:-1], energy_axis],
                                             title=f"{spectrum_image.title} (zero-loss peaks aligned)")


# ------------------------------------------------------------------------------
# helpers (_search_channels and _peak_position_in_channels are also used by tem_analyses.eels.thickness)
# ------------------------------------------------------------------------------
def _search_channels(energy, search_range_eV):
    """First and last channel (both included) in which to look for the zero-loss peak."""
    if search_range_eV is None:
        return 0, len(energy) - 1
    inside = np.flatnonzero(channels_inside(energy, search_range_eV, "search_range_eV"))
    return inside[0], inside[-1]


def _peak_position_in_channels(counts, first, last, channel_width_eV, minimum_signal_to_noise=MINIMUM_SIGNAL_TO_NOISE):
    """(highest channel, sub-channel peak position) of the zero-loss peak; (-1, NaN) if there is none."""
    no_peak = (-1, np.nan)
    counts = np.nan_to_num(counts)                    # NaN channels (e.g. ends of an aligned spectrum) count as 0
    clean = _without_spikes_and_smoothed(counts)
    candidate = first + int(np.argmax(clean[first:last + 1]))
    if candidate == first or candidate == last:       # highest point at the edge of the range: peak is outside it
        return no_peak
    if not clean[candidate] >= minimum_signal_to_noise * _channel_noise(counts):
        return no_peak                                # not clearly above the noise (no beam, or ZLP lost)
    if not _is_first_peak(clean, first, candidate):
        return no_peak                                # sits on top of earlier intensity: not the zero-loss peak
    width = _full_width_at_half_maximum_in_channels(clean, candidate, clean[candidate]) * channel_width_eV
    if not width <= MAXIMUM_ZERO_LOSS_WIDTH_EV:
        return no_peak                                # a broad hump (plasmon region), not a zero-loss peak

    # back to the measured counts: the highest channel near the candidate, then the parabola
    low, high = max(candidate - 2, 1), min(candidate + 2, len(counts) - 2)    # the parabola needs both neighbours
    top = low + int(np.argmax(counts[low:high + 1]))
    return top, top + _parabola_top_offset(counts, top)


def _without_spikes_and_smoothed(counts):
    """The spectrum without one-channel detector spikes (median of 3 channels), then averaged over 3 channels.

    Only used to FIND the zero-loss peak and to judge whether it is one; positions and widths
    are then measured on the real counts.
    """
    spike_free = medfilt(np.asarray(counts, dtype=float), 3)
    return np.convolve(spike_free, np.ones(3) / 3, mode="same")


def _is_first_peak(clean, first, candidate):
    """True if nothing at lower energy than the candidate's own rising side reaches half of its height.

    In a low-loss spectrum the zero-loss peak is the FIRST peak: below it there is (almost) nothing.
    A maximum in the broad plasmon region of a very thick area fails this test whenever the
    zero-loss peak in front of it is still higher than half of it.
    """
    half = clean[candidate] / 2
    foot = candidate                              # walk down the rising side of the candidate to half height
    while foot > first and clean[foot - 1] > half:
        foot -= 1
    return not np.any(clean[first:foot] > half)


def _channel_noise(counts):
    """Typical random scatter (one standard deviation) of a single channel.

    Two neighbouring channels with noise sigma differ by sigma * sqrt(2) on average (standard
    deviation); for normally distributed noise the median of |difference| is 0.6745 times that.
    Using the median means the few steep channels of real peaks hardly count.
    """
    differences = np.abs(np.diff(counts))
    return np.median(differences) / 0.6745 / np.sqrt(2)


def _parabola_top_offset(counts, top):
    """Where the parabola through channels top-1, top, top+1 has its maximum, relative to `top` (-0.5 .. 0.5)."""
    left, centre, right = float(counts[top - 1]), float(counts[top]), float(counts[top + 1])
    curvature = left - 2 * centre + right            # negative (or 0) when `top` is the highest of the three
    if curvature >= 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))     # stay between the neighbours


def _parabola_top_height(counts, top, offset):
    """Height of the top of the parabola through channels top-1, top, top+1 (offset from _parabola_top_offset)."""
    left, centre, right = float(counts[top - 1]), float(counts[top]), float(counts[top + 1])
    return centre - (left - right) * offset / 4


def _full_width_at_half_maximum_in_channels(counts, top, height):
    """Width in channels where the peak at channel `top` stays above height / 2; NaN if a side never drops below."""
    half = height / 2

    channel = top                                    # walk down the left side until at or below half maximum
    while channel > 0 and counts[channel] > half:
        channel -= 1
    if counts[channel] > half:
        return np.nan
    left_crossing = channel + (half - counts[channel]) / (counts[channel + 1] - counts[channel])

    channel = top                                    # walk down the right side
    while channel < len(counts) - 1 and counts[channel] > half:
        channel += 1
    if counts[channel] > half:
        return np.nan
    right_crossing = channel - (half - counts[channel]) / (counts[channel - 1] - counts[channel])
    return right_crossing - left_crossing
