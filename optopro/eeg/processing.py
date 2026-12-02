"""EEG processing steps, built on MNE alone.

The EEG counterpart of fnirs/processing.py: every step takes data and returns data,
on a copy. Everything else EEGPro does is a direct call to MNE; what is here goes
beyond a single MNE call. Nothing here needs cedalion.
"""

import warnings

import mne
import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter1d
from ..constants import EOG_PROXIES


def find_bad_channels(
    raw: mne.io.BaseRaw, flat_uv: float = 0.5, lof_threshold: float = 1.5
) -> dict[str, str]:
    """Bad EEG channels, each with why.

    outlier  by its local outlier factor among its neighbours (Kumaravel et al. 2023,
             mne.preprocessing.find_bad_channels_lof). Best on filtered data: on raw
             data it flags the frontal channels for their blinks.
    flat     standard deviation below `flat_uv` µV: a dead or disconnected channel,
             which the outlier factor misses. Not MNE's annotate_amplitude, which
             compares neighbouring samples and so calls every channel flat at high
             sampling rates.
    """
    eeg = raw.copy().pick("data")
    sd = eeg.get_data().std(axis=1) * 1e6
    bads = {name: f"flat (SD {s:.2f} µV)" for name, s in zip(eeg.ch_names, sd) if s < flat_uv}
    lof = mne.preprocessing.find_bad_channels_lof(
        eeg.drop_channels(list(bads)), threshold=lof_threshold, verbose="error"
    )
    return bads | {name: "outlier (LOF)" for name in lof}


def ica_clean(raw: mne.io.BaseRaw, n_components: float = 0.99, seed: int = 0):
    """raw with its eye, muscle and heart components removed by ICA.

    The ICA (extended Infomax, MNE's own) is fitted on a 1 Hz high-passed copy, since
    slow drift makes components unstable, and applied to raw as it is. Components are
    marked by MNE's detectors, which record them in ica.labels_:
      eog     correlation with the EOG channels, or with the frontal electrodes in
              EOG_PROXIES where there are none (find_bads_eog)
      muscle  a flat, high-frequency spectrum on peripheral, focal channels
              (find_bads_muscle; needs electrode positions and 90 Hz sampling)
      ecg     correlation with an ECG channel, if there is one (find_bads_ecg)

    Returns (cleaned raw, the fitted ICA).
    """
    fit_on = raw.copy().filter(1.0, None, picks="data", verbose="error")
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method="infomax",
        fit_params=dict(extended=True),
        random_state=seed,
        max_iter="auto",
        verbose="error",
    )
    ica.fit(fit_on, picks="data", verbose="error")

    eog = fit_on.copy().pick("eog").ch_names if "eog" in fit_on else []
    eog = eog or [c for c in EOG_PROXIES if c in raw.ch_names]
    if eog:
        ica.find_bads_eog(fit_on, ch_name=eog, verbose="error")
    if raw.get_montage() is not None and raw.info["sfreq"] > 90:
        ica.find_bads_muscle(fit_on, verbose="error")
    if "ecg" in fit_on:
        ica.find_bads_ecg(fit_on, method="correlation", verbose="error")

    ica.exclude = sorted(
        {int(i) for kind in ("eog", "muscle", "ecg") for i in ica.labels_.get(kind, [])}
    )
    return ica.apply(raw.copy(), verbose="error"), ica


def reject_segments(epochs: mne.Epochs, k: float = 5.0):
    """epochs without segments whose peak-to-peak amplitude is an outlier.

    Each channel gets its own threshold, learnt from the data: the median of its
    log peak-to-peak over all segments, plus `k` robust standard deviations
    (1.4826 x median absolute deviation). A segment is dropped when any channel
    exceeds its threshold (Epochs.drop).

    Per channel, since channels differ in amplitude (frontal ones carry more), and
    on a log scale, since a stronger rhythm only doubles or triples the amplitude
    while an artifact multiplies it. MNE's own drop_bad takes one threshold for all
    channels, which dropped nearly every eyes-closed segment of a test recording,
    for its strong alpha.

    Returns (the kept epochs, each channel's threshold in V).
    """
    log_ptp = np.log(np.ptp(epochs.get_data(), axis=2))  # (segment, channel)
    median = np.median(log_ptp, axis=0)
    threshold = np.exp(median + k * 1.4826 * np.median(np.abs(log_ptp - median), axis=0))
    bad = np.flatnonzero((np.exp(log_ptp) > threshold).any(axis=1))
    return epochs.copy().drop(bad, reason="peak-to-peak outlier", verbose="error"), threshold


def band_course(
    raw: mne.io.BaseRaw,
    blocks,
    task: str,
    band: tuple[float, float],
    baseline: list[str],
    before_s: float = 5.0,
    after_s: float = 5.0,
    smooth_s: float = 1.0,
    step_s: float = 0.25,
):
    """The band's power over time around each `task` block, per channel, in dB
    against the baseline condition(s): the EEG counterpart of a block-averaged
    haemodynamic response.

    Power is the squared amplitude envelope of the band-passed signal (Hilbert),
    smoothed over `smooth_s` and sampled every `step_s`. It is referred to its mean
    over the baseline blocks, the reference relative_power uses. The window runs from
    `before_s` before each onset to `after_s` after the median block's end. It is
    left empty beyond the recording, and within `smooth_s` of its ends and of data
    annotated as bad (e.g. where two recordings were joined), where the filter's
    edge effects would show as steep, false dips.

    The band around the curve is ±1 SD across the `task` blocks. With a single
    block there is no such spread, so it is ±1 SD of the baseline's own fluctuation
    instead: how far the smoothed power wanders, moment to moment, during the
    baseline blocks, in the same dB. A curve outside it changes more than the signal
    does on its own.

    blocks: the stim table (onset, duration, trial_type).
    Returns (mean, sd, what the band is), mean and sd (trial_type, channel, reltime).
    """
    sfreq = raw.info["sfreq"]
    eeg = raw.copy().pick("data").filter(*band, verbose="error")
    power = eeg.apply_hilbert(envelope=True, verbose="error").get_data() ** 2
    power = uniform_filter1d(power, max(1, int(smooth_s * sfreq)), axis=1)

    pad = max(1, int(smooth_s * sfreq))
    unusable = np.zeros(power.shape[1], bool)
    unusable[:pad] = unusable[-pad:] = True
    for ann in raw.annotations:
        if ann["description"].lower().startswith(("bad", "edge")):
            start = raw.time_as_index(ann["onset"] - raw.first_time, use_rounding=True)[0]
            stop = start + int(round(ann["duration"] * sfreq))
            unusable[max(0, start - pad) : stop + pad] = True
    power[:, unusable] = np.nan

    def samples(onset, duration):
        return slice(int(round(onset * sfreq)), int(round((onset + duration) * sfreq)))

    base = blocks[blocks["trial_type"].isin(baseline)]
    base_power = np.concatenate(
        [power[:, samples(b.onset, b.duration)] for b in base.itertuples()], axis=1
    )
    reference = np.nanmean(base_power, axis=1)

    rows = blocks[blocks["trial_type"] == task]
    block_s = float(rows["duration"].median())
    reltime = np.arange(-before_s, block_s + after_s + step_s / 2, step_s)
    courses = []
    for onset in rows["onset"]:
        index = np.round((onset + reltime) * sfreq).astype(int)
        inside = (index >= 0) & (index < power.shape[1])
        course = np.full((power.shape[0], reltime.size), np.nan)
        course[:, inside] = 10 * np.log10(power[:, index[inside]] / reference[:, None])
        courses.append(course)
    courses = np.array(courses)  # (block, channel, reltime)

    coords = {"trial_type": [task], "channel": eeg.ch_names, "reltime": reltime}
    with warnings.catch_warnings():  # times past the recording's end: all NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(courses, axis=0)[None]
        if len(courses) > 1:
            sd, what = np.nanstd(courses, axis=0, ddof=1)[None], "±1 SD across blocks"
        else:
            fluctuation = np.nanstd(10 * np.log10(base_power / reference[:, None]), axis=1)
            sd = np.repeat(fluctuation[:, None], reltime.size, axis=1)[None]
            what = f"±1 SD of {', '.join(baseline)}'s own fluctuation (one block)"
    dims = ("trial_type", "channel", "reltime")
    return (
        xr.DataArray(mean, dims=dims, coords=coords),
        xr.DataArray(sd, dims=dims, coords=coords),
        what,
    )


def relative_power(
    spectrum, band: tuple[float, float], task: str, baseline: str | list[str]
) -> xr.DataArray:
    """Each channel's band power during `task` against `baseline`, in dB.

    10 log10(mean power in task segments / mean power in baseline segments):
    positive where the band is stronger during the task (e.g. alpha with eyes
    closed), negative where weaker (e.g. alpha during focused attention).
    """

    def power(condition):
        return (
            spectrum[condition].get_data(fmin=band[0], fmax=band[1], exclude=()).mean(axis=(0, 2))
        )

    return xr.DataArray(
        10 * np.log10(power(task) / power(baseline)),
        dims="channel",
        coords={"channel": spectrum.ch_names},
        attrs={"units": "dB"},
    )
