"""The EEG counterpart of fNIRSPro, built on MNE, with the shared plots."""

import mne
import numpy as np
import pandas as pd
import xarray as xr

from ..base import Pipeline, filter_name, step
from ..io import annotation_onsets, check_stim, from_first_sample
from ..plots import eeg as figures
from ..plots.brain import electrode_geometry
from ..constants import HEAD_VIEWS, REGIONS
from ..plots.figures import plot_activation_compare, plot_compare, plot_spectrum, plot_stage
from ..regions import activation_by_region, assign, by_region, plot_layout
from ..numerics import check_band
from ..statistics import channel_tests, distinct
from .events import name_events
from .params import EEGParams
from .processing import band_course, find_bad_channels, ica_clean, reject_segments, relative_power
from ..plots.scheme import themed


class EEGPro(Pipeline):
    """EEG Processing

    One stage: raw, the continuous EEG (an MNE Raw), which every step changes. epochs
    (raw's blocks cut into segments) and spectrum (their power spectra) are computed from
    raw when first used, and anew whenever raw changes. Blocks (annotations with a
    duration) give band power per segment; events (without one) give the voltage around
    each event (trials, plot_erp). A method given the other kind says which to use.

    raw: any MNE Raw, e.g. from read_eeg. Loaded into memory, the original left alone;
        without electrode positions it gets params.montage's.
    stim: the blocks, as MNE Annotations or a table in rec.stim's form (see check_stim).
        They replace raw's own annotations, except those marking bad data; if unset,
        raw's own annotations are the blocks.
    params: see EEGParams. Frozen, because what is already computed cannot pick up a
        changed value.
    """

    STAGES = ("raw",)  # one stage, MNE's Raw, that every step works on

    def __init__(
        self,
        raw: mne.io.BaseRaw,
        stim: pd.DataFrame | mne.Annotations | None = None,
        params: EEGParams = EEGParams(),
    ):
        assert isinstance(raw, mne.io.BaseRaw), "raw must be an MNE Raw -> raw = read_eeg(path)"
        super().__init__()
        self.params = params
        raw = from_first_sample(raw.copy().load_data(verbose="error"))
        if raw.get_montage() is None and params.montage:
            raw.set_montage(params.montage, match_case=False, on_missing="ignore", verbose="error")
        if stim is not None:
            if isinstance(stim, pd.DataFrame):
                check_stim(
                    stim, raw.times[-1], columns=("onset", "duration", "trial_type"), name="stim"
                )
                stim = mne.Annotations(
                    stim["onset"], stim["duration"], stim["trial_type"].astype(str)
                )
            bad = raw.annotations[
                [d.lower().startswith(("bad", "edge")) for d in raw.annotations.description]
            ]
            raw.set_annotations(stim)
            raw.set_annotations(raw.annotations + bad)
        name_events(raw)
        self.raw = raw
        self.ica_fit = None  # the fitted MNE ICA, after ica()
        self._reject_k = None  # rejection()'s rule, applied whenever epochs is built

    @property
    def raw(self) -> mne.io.BaseRaw:
        """The continuous EEG."""
        return self._raw

    @raw.setter
    def raw(self, value: mne.io.BaseRaw):
        self._raw = value
        self._epochs = self._spectrum = self._trials = None  # from raw, so out of date

    @property
    def epochs(self) -> mne.Epochs:
        """raw's blocks cut into segments of params.segment_s, each labelled with its
        block's condition (mne.events_from_annotations with chunk_duration).

        Blocks here last 20-60 s: as segments, an artifact costs one segment rather
        than its whole block, and band power is averaged over many of them. Segments
        overlapping data annotated as bad are left out, and so are the outlying ones
        once rejection() has been called.
        """
        if self._epochs is None:
            seg = self.params.segment_s
            names = sorted(set(self.blocks["trial_type"]))
            if not names:
                raise ValueError(
                    f"this recording has no blocks (annotations with a duration): its "
                    f"design is event-related (events: {self._event_list()}); use "
                    f"plot_erp and statistics(event, window=(start, end))"
                )
            events, event_id = mne.events_from_annotations(
                self.raw,
                event_id={n: k + 1 for k, n in enumerate(names)},
                chunk_duration=seg,
                verbose="error",
            )
            self._epochs = mne.Epochs(
                self.raw,
                events,
                event_id,
                tmin=0,
                tmax=seg - 1 / self.raw.info["sfreq"],
                baseline=None,
                picks="data",
                reject_by_annotation=True,
                preload=True,
                verbose="error",
            )
            if self._reject_k is not None:
                n = len(self._epochs)
                self._epochs, threshold = reject_segments(self._epochs, self._reject_k)
                unit, factor = self._unit
                print(
                    f"rejection: dropped {n - len(self._epochs)} of {n} segments "
                    f"(median threshold {np.median(threshold) * factor:.0f} {unit})"
                )
        return self._epochs

    @property
    def spectrum(self) -> mne.time_frequency.EpochsSpectrum:
        """Every segment's power spectrum (Welch, one window per segment);
        spectrum["focus"] selects a condition."""
        if self._spectrum is None:
            self._spectrum = self.epochs.compute_psd(
                method="welch",
                fmin=self.params.fmin,
                fmax=self.params.fmax,
                n_fft=len(self.epochs.times),
                verbose="error",
            )
        return self._spectrum

    @property
    def tasks(self) -> list[str]:
        """The conditions with at least one segment, in a stable order."""
        return sorted(self.epochs.event_id)

    @property
    def trials(self) -> mne.Epochs:
        """The event-related counterpart of epochs: params.trial_s around each event
        (annotation without a duration), each against its own time before the event
        (baseline), labelled with the event's name (and label, see label_events):
        trials["TIMER_ONSET"], trials["long"]. All of MNE works on it, e.g.
        trials["long"].average().plot_joint().

        Trials overlapping data annotated as bad, or reaching beyond the recording,
        are left out, and so are the outlying ones once rejection() has been called.
        """
        if self._trials is None:
            names = sorted(set(self.events["event"]))
            if not names:
                raise ValueError(
                    f"this recording has no events (annotations without a duration): "
                    f"its design is a block design (blocks: "
                    f"{sorted(set(self.blocks['trial_type']))}); use plot_response and "
                    f"statistics(task) without window"
                )
            events, event_id = mne.events_from_annotations(
                self.raw, event_id={n: k + 1 for k, n in enumerate(names)}, verbose="error"
            )
            tmin, tmax = self.params.trial_s
            self._trials = mne.Epochs(
                self.raw,
                events,
                event_id,
                tmin=tmin,
                tmax=tmax,
                baseline=(tmin, 0),
                picks="data",
                reject_by_annotation=True,
                preload=True,
                event_repeated="drop",
                verbose="error",
            )
            if self._reject_k is not None:
                n = len(self._trials)
                self._trials, threshold = reject_segments(self._trials, self._reject_k)
                unit, factor = self._unit
                print(
                    f"rejection: dropped {n - len(self._trials)} of {n} trials "
                    f"(median threshold {np.median(threshold) * factor:.0f} {unit})"
                )
        return self._trials

    @property
    def events(self) -> pd.DataFrame:
        """raw's events (annotations without a duration) as a table: onset (s from the
        first sample) and event."""
        ann = self.raw.annotations
        onset = annotation_onsets(self.raw)
        table = pd.DataFrame({"onset": onset, "duration": ann.duration, "event": ann.description})
        bad = table["event"].str.lower().str.startswith(("bad", "edge"))
        return table[(table["duration"] == 0) & ~bad][["onset", "event"]].reset_index(drop=True)

    def label_events(self, event: str, labels) -> "EEGPro":
        """Give each occurrence of `event`, in time order, its label, e.g. its
        condition from the task's behavioural log:

            e.label_events("TIMER_ONSET", beh["delay_type"])   # short or long
            e.plot_erp("Cz", "long", compare="short")

        Each becomes "TIMER_ONSET/long", which trials["long"] and trials["TIMER_ONSET"]
        both select. labels: one per occurrence (a list, Series, ...)."""
        labels = [str(label) for label in labels]
        ann = self.raw.annotations
        at = [
            k
            for k, (d, length) in enumerate(zip(ann.description, ann.duration))
            if length == 0 and d == event
        ]
        if not at:
            raise ValueError(f"no event {event!r}; events: {self._event_list()}")
        if len(labels) != len(at):
            raise ValueError(
                f"{event!r} occurs {len(at)} times, but {len(labels)} labels "
                f"were given: one per occurrence, in time order"
            )
        names = list(ann.description)
        for k, label in zip(at, labels):
            names[k] = f"{event}/{label}"
        raw = self.raw.copy()
        raw.set_annotations(
            mne.Annotations(
                ann.onset, ann.duration, names, orig_time=ann.orig_time, ch_names=ann.ch_names
            )
        )
        self.raw = raw
        counts = pd.Series(labels).value_counts(sort=False)
        print(f"{event}: " + ", ".join(f"{n} × {label}" for label, n in counts.items()))
        return self

    def _event_list(self) -> list[str]:
        return sorted(set(self.events["event"]))

    def _require(self, name: str, design: str):
        """Stop unless `name` is a block (design "block") or an event or event label
        ("event") of this recording, saying which methods fit what it is."""
        blocks = sorted(set(self.blocks["trial_type"]))
        events = self._event_list()
        tags = set(events) | {t for e in events for t in e.split("/")}
        if design == "block" and name in blocks or design == "event" and name in tags:
            return
        if design == "block" and name in tags:
            raise ValueError(
                f"{name!r} is an event (no duration), not a block: the design is "
                f"event-related. Use plot_erp(channel, {name!r}) and "
                f"statistics({name!r}, window=(start, end)), in s after the event"
            )
        if design == "event" and name in blocks:
            length = self.blocks.loc[self.blocks["trial_type"] == name, "duration"].median()
            raise ValueError(
                f"{name!r} is a block ({length:.0f} s), not an event: a block design. Use "
                f"plot_response(channel, {name!r}) and statistics({name!r}) without window"
            )
        raise ValueError(
            f"{name!r} is neither a block nor an event of this recording. "
            f"Blocks: {blocks or 'none'}; events: {events or 'none'}"
        )

    # --- steps --------------------------------------------------------------------

    @step("raw", "mne.io.Raw.filter (FIR, zero-phase)", "mne", name=filter_name)
    def filter(self, band: tuple[float, float]) -> "EEGPro":
        """Zero-phase FIR filter (MNE's default), with fNIRSPro's band convention.

        band: (fmin, fmax) in Hz; a 0 means no bound on that side:
            (fmin, 0)     high-pass: keeps everything above fmin
            (0, fmax)     low-pass: keeps everything below fmax
            (fmin, fmax)  band-pass
        (1, 45) is a common choice: below 1 Hz lie drift and sweat, above 45 Hz
        mostly muscle and mains.
        """
        fmin, fmax = check_band(band, self.raw.info["sfreq"])
        return self.raw.copy().filter(fmin or None, fmax or None, picks="data", verbose="error")

    @step(
        "raw",
        "optopro.find_bad_channels (flat + mne.preprocessing."
        "find_bad_channels_lof), then mne interpolate_bads",
        ["optopro", "mne", "scikit-learn"],
    )
    def bad_channels(self, flat_uv: float = 0.5, lof_threshold: float = 1.5) -> "EEGPro":
        """Find flat and outlying channels (see find_bad_channels) and interpolate
        them from their neighbours. Apply it after filter()."""
        bads = find_bad_channels(self.raw, flat_uv, lof_threshold)
        for name, why in bads.items():
            print(f"bad channel {name}: {why}")
        if not bads:
            print("no bad channels")
        raw = self.raw.copy()
        raw.info["bads"] = list(bads)
        return raw.interpolate_bads(reset_bads=True, verbose="error")

    @step("raw", "mne.io.Raw.notch_filter", "mne")
    def notch(self, method: str = "spectrum_fit") -> "EEGPro":
        """Remove mains interference at params.line_freq and its harmonics.

        method: how (MNE's notch_filter):
            "spectrum_fit"  estimates the hum as a sine wave at exactly each frequency
                            (amplitude and phase, in sliding windows) and subtracts
                            only that, so the rest of the spectrum stays: on the test
                            data, power at 60 Hz falls to about two thirds of its
                            neighbours' level
            "fir"           a filter cutting a band about 1 Hz wide around each
                            frequency: simpler, but it takes the brain signal and
                            background there too, leaving a dip below the neighbours
                            (on the test data 0.1 against about 1 µV²/Hz)
        Either way, it matters only near the mains frequency, far above the bands up
        to 45 Hz.
        """
        freqs = np.arange(self.params.line_freq, self.raw.info["sfreq"] / 2, self.params.line_freq)
        self._note(line_freq_hz=self.params.line_freq)
        return self.raw.copy().notch_filter(freqs, picks="data", method=method, verbose="error")

    @step("raw", "mne.preprocessing.compute_current_source_density", "mne")
    def csd(self, stiffness: float = 4, lambda2: float = 1e-5) -> "EEGPro":
        """Sharpen the EEG spatially: current source density, the surface Laplacian
        (MNE's compute_current_source_density, spherical splines; Perrin et al. 1989).

        Each electrode becomes, roughly, itself minus the average of its neighbours:
        fields spread over many electrodes by the skull (volume conduction, distant
        sources, the reference) largely cancel, what lies right under an electrode
        stays. The maps get sharper and the result no longer depends on the reference.
        The data change from voltage (µV) to current density (mV/m²); band power
        against a baseline, in dB, is unaffected by the unit.

        The cost: deep or widespread sources (e.g. a broad alpha rhythm, frontal
        midline theta) come out weaker, and single-electrode noise is amplified. So
        apply it last on raw, after bad_channels() and ica(); it needs
        electrode positions. It is a fixed linear transform, computed once from the
        positions: no randomness.

        stiffness, lambda2: the splines' flexibility and smoothing (MNE's defaults).
        """
        if self.raw.get_montage() is None:
            raise ValueError(
                "csd() needs electrode positions: give them with "
                'EEGParams(montage="standard_1020") or another montage'
            )
        return mne.preprocessing.compute_current_source_density(
            self.raw, stiffness=stiffness, lambda2=lambda2, verbose="error"
        )

    @step("raw", "mne.io.Raw.set_eeg_reference", "mne")
    def reference(self, ref: str | list[str] = "average") -> "EEGPro":
        """Re-reference: to the average of all electrodes by default, or to the
        named electrodes (e.g. ["M1", "M2"], the mastoids)."""
        return self.raw.copy().set_eeg_reference(ref, verbose="error")

    @step(
        "raw",
        "optopro.ica_clean (mne.preprocessing.ICA, infomax; find_bads_eog, "
        "find_bads_muscle, find_bads_ecg)",
        ["optopro", "mne"],
    )
    def ica(self, n_components: float = 0.99, seed: int = 0) -> "EEGPro":
        """Remove eye, muscle and heart components (see ica_clean); the fitted ICA
        is e.ica_fit, with MNE's plots: e.ica_fit.plot_components(),
        e.ica_fit.plot_sources(e.raw).

        The slowest step: seconds for a few minutes of 64-channel data, growing with
        the recording's length and number of channels. Its random start is fixed by
        `seed`, so every run gives the same result.
        """
        cleaned, self.ica_fit = ica_clean(self.raw, n_components, seed)
        fit = self.ica_fit
        kinds = {k: len(v) for k, v in fit.labels_.items() if "/" not in k and v}
        print(
            f"ICA: {len(fit.exclude)} of {fit.n_components_} components "
            f"removed {kinds if kinds else ''}"
        )
        return cleaned

    @step("raw", "optopro.reject_segments (peak-to-peak outliers)", ["optopro", "numpy"])
    def rejection(self, k: float = 5.0) -> "EEGPro":
        """Drop segments whose peak-to-peak amplitude is an outlier (see
        reject_segments).

        A rule rather than a change to raw: it is applied to epochs whenever they
        are built, so steps applied afterwards keep it.
        """
        self._reject_k = k
        self._epochs = self._spectrum = self._trials = None

    # --- results ------------------------------------------------------------------

    def _baseline(self, task: str, baseline: str | list[str] | None) -> list[str]:
        if baseline is None:
            return [t for t in self.tasks if t != task]
        return [baseline] if isinstance(baseline, str) else list(baseline)

    def activation(
        self,
        task: str,
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        regions: dict | None = None,
    ) -> xr.DataArray:
        """Each channel's band power during `task` against `baseline`, in dB: one
        number per channel, like fNIRSPro.activation.

        baseline: the condition(s) to compare with, e.g. "rest_med"; every other
            condition if unset.
        regions: averaged per region instead (see channel_regions).
        """
        self._require(task, "block")
        for name in self._baseline(task, baseline):
            self._require(name, "block")
        values = relative_power(
            self.spectrum, self.params.band(band), task, self._baseline(task, baseline)
        )
        return values if regions is None else activation_by_region(self, values, regions)

    def channel_regions(self, regions: dict = REGIONS, max_mm: float = 30.0) -> pd.DataFrame:
        """Which region each electrode belongs to: the region listing it (see
        regions.assign).

            from optopro import REGIONS
            e.channel_regions(REGIONS)
        """
        return assign(self, self.electrodes, regions, max_mm)

    @themed
    def plot_montage(
        self, head: list[str] = HEAD_VIEWS, regions: dict | None = None, labels: bool = True
    ):
        """The electrodes on the standard head; with regions, the cortex under each
        region's electrodes in its colour, outlined, and which electrodes each holds.

            e.plot_montage(regions=REGIONS)
        """
        plot_layout(self, self.electrodes, regions, head, "EEG: montage", labels=labels)

    def segments(self) -> pd.Series:
        """How many segments each condition has."""
        return pd.Series({t: len(self.epochs[t]) for t in self.tasks}, name="segments")

    @property
    def electrodes(self) -> list[str]:
        """The EEG electrodes, in the recording's order."""
        picks = mne.pick_types(self.raw.info, eeg=True, csd=True, exclude=[])
        return [self.raw.ch_names[i] for i in picks]

    def statistics(
        self,
        task: str,
        compare: "str | EEGPro | None" = None,
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        window: tuple[float, float] | None = None,
        regions: dict | None = None,
    ) -> pd.DataFrame:
        """Per electrode, whether `band`'s power differs during `task`, across its 2 s
        segments; or, with `window`, whether an event's potential does, across its
        trials:

            e.statistics("2-back", band="theta")                    # against the others
            e.statistics("2-back", compare="0-back", band="theta")  # against 0-back
            e.statistics("focus", compare=before, band="alpha")     # against a pipeline

        Each segment gives one value per electrode: its band power in dB against the
        mean over the reference's segments (as activation). The reference is
        `compare` where that names a task, otherwise `baseline` (every other
        condition if unset).

        Which test runs (segments are never paired: two segments share nothing):

            call                              test                       scipy.stats
            statistics(task)                  unpaired, Welch: the       ttest_ind(...,
                                              task's segments against     equal_var=False)
                                              the baseline's
            statistics(task, compare="b")     unpaired, Welch: against   ttest_ind(...,
                                              b's segments                equal_var=False)
            statistics(task, compare=other)   unpaired, Welch: against   ttest_ind(...,
                                              the other pipeline's        equal_var=False)
                                              task segments

        Event-related (window=(start, end), in s after the event; task an event or a
        label, see label_events): each trial gives its mean amplitude in the window, per
        electrode, against its own time before the event (trials). The same tests, on
        trials instead of segments:

            statistics("long", window=(0.15, 0.25))              ttest_1samp: against 0
            statistics("long", compare="short", window=...)      ttest_ind (Welch)
            statistics("long", compare=other, window=...)        ttest_ind (Welch)

        regions: per region instead of per electrode: each segment's (trial's) mean over
            the region's electrodes (see channel_regions); q then corrects across regions.
        q: p corrected across electrodes for the false-discovery rate (Benjamini-
        Hochberg, statsmodels.stats.multitest.multipletests, method="fdr_bh").
        Neighbouring segments are not independent, so p tends to be optimistic; for a
        study, test across subjects (GroupPro).
        """
        if compare is not None and not isinstance(compare, (str, EEGPro)):
            raise TypeError(f"compare: a task name or another EEGPro, not {type(compare).__name__}")
        if window is not None:
            return self._event_statistics(task, compare, baseline, window, regions)
        self._require(task, "block")
        if isinstance(compare, str):
            self._require(compare, "block")
        if isinstance(compare, EEGPro):
            compare._require(task, "block")
        for name in [] if isinstance(compare, str) else self._baseline(task, baseline):
            self._require(name, "block")
        reference = [compare] if isinstance(compare, str) else self._baseline(task, baseline)
        per = (lambda o, t: t) if regions is None else (lambda o, t: by_region(o, t, regions))
        mine = per(self, self._segment_table(task, band, reference))
        if isinstance(compare, EEGPro):
            theirs = per(
                compare, compare._segment_table(task, band, compare._baseline(task, baseline))
            )
            return channel_tests(mine, theirs, names=self._labels(compare))
        theirs = per(self, self._segment_table(reference, band, reference))
        return channel_tests(mine, theirs, names=(task, ", ".join(reference)))

    def _event_statistics(self, event, compare, baseline, window, regions=None) -> pd.DataFrame:
        if baseline is not None:
            raise ValueError(
                "baseline: for block designs; in an event-related one each "
                "trial is taken against its own time before the event"
            )
        self._require(event, "event")

        def table(o, name):
            values = o._trial_table(name, window)
            return values if regions is None else by_region(o, values, regions)

        mine = table(self, event)
        if isinstance(compare, EEGPro):
            compare._require(event, "event")
            return channel_tests(mine, table(compare, event), names=self._labels(compare))
        if isinstance(compare, str):
            self._require(compare, "event")
            return channel_tests(mine, table(self, compare), names=(event, compare))
        return channel_tests(mine, names=(event, "before the event"))

    def _trial_table(self, event: str, window: tuple[float, float]) -> pd.DataFrame:
        """Each trial of `event` as a row: its mean amplitude per electrode in
        `window` (s after the event), in the display unit."""
        self._require(event, "event")
        trials = self.trials[event]
        start, end = window
        if not trials.tmin <= start < end <= trials.tmax:
            raise ValueError(
                f"window: (start, end) within the trials, {trials.tmin:g} to "
                f"{trials.tmax:g} s (EEGParams.trial_s); not {window}"
            )
        unit, factor = self._unit
        data = trials.get_data(tmin=start, tmax=end).mean(axis=2) * factor
        return pd.DataFrame(data, columns=trials.ch_names)

    def _window_mean(self, event: str, window: tuple[float, float]) -> pd.Series:
        """`event`'s mean amplitude per electrode in `window`, over its trials."""
        return self._trial_table(event, window).mean()

    def _erp_note(self) -> str:
        return (
            f"mean over trials, ±1 SE;  each trial against its own "
            f"{-self.params.trial_s[0]:g} s before the event"
        )

    def _erp(self, event: str) -> tuple[xr.DataArray, xr.DataArray, int]:
        """`event`'s potential: the mean over its trials and its standard error, as
        (channel, reltime) in the display unit, and the number of trials."""
        self._require(event, "event")
        trials = self.trials[event]
        data = trials.get_data() * self._unit[1]
        n = len(data)
        coords = {"channel": trials.ch_names, "reltime": trials.times}
        se = data.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(data.shape[1:], np.nan)
        return (
            xr.DataArray(data.mean(axis=0), dims=("channel", "reltime"), coords=coords),
            xr.DataArray(se, dims=("channel", "reltime"), coords=coords),
            n,
        )

    def _segment_table(self, conditions, band, reference) -> pd.DataFrame:
        """Each segment of `conditions` as a row, its band power per electrode in dB
        against the mean of the `reference` segments' power."""

        def power(condition):
            spectrum = self.spectrum[condition]
            return pd.DataFrame(
                spectrum.get_data(
                    fmin=self.params.band(band)[0], fmax=self.params.band(band)[1], exclude=()
                ).mean(axis=2),
                columns=spectrum.ch_names,
            )

        reference_mean = power(reference).mean()
        return 10 * np.log10(power(conditions) / reference_mean)

    # --- plots: the shared ones in plots/figures.py, as fNIRSPro's ----------------

    @property
    def blocks(self) -> pd.DataFrame:
        """raw's blocks as a table (onset, duration, trial_type) in seconds from the
        first sample, the format of fNIRSPro's rec.stim; bad-data markers left out."""
        ann = self.raw.annotations
        onset = annotation_onsets(self.raw)
        blocks = pd.DataFrame(
            {"onset": onset, "duration": ann.duration, "trial_type": ann.description}
        )
        bad = blocks["trial_type"].str.lower().str.startswith(("bad", "edge"))
        return blocks[~bad & (blocks["duration"] > 0)].reset_index(drop=True)

    @property
    def _unit(self) -> tuple[str, float]:
        """The data's display unit and its factor from SI: µV for EEG, mV/m² after
        csd() (MNE's convention for current source density)."""
        return ("mV/m²", 1e3) if "csd" in self.raw else ("µV", 1e6)

    def _traces(self) -> xr.DataArray:
        """raw's EEG channels as (channel, time), in their display unit, for the shared
        plots."""
        unit, factor = self._unit
        picks = mne.pick_types(self.raw.info, eeg=True, csd=True, exclude=[])
        return xr.DataArray(
            self.raw.get_data(picks=picks) * factor,
            dims=("channel", "time"),
            coords={"channel": [self.raw.ch_names[i] for i in picks], "time": self.raw.times},
            attrs={"units": unit},
        )

    def _label(self) -> str:
        return ", ".join(self.steps) or "raw"

    def _labels(self, compare: "EEGPro | None") -> tuple[str, str]:
        """Labels for self and compare: what differs between them, since the steps
        they share say nothing about the difference."""
        if compare is None:
            return self._label(), ""
        if not compare.steps and len(self.steps) > 2:  # a long list says less
            return "processed", "unprocessed"
        if not self.steps and len(compare.steps) > 2:
            return "unprocessed", "processed"
        extra = [s for s in self.steps if s not in compare.steps]
        missing = [s for s in compare.steps if s not in self.steps]
        if extra and not missing:
            return f"with {', '.join(extra)}", f"without {', '.join(extra)}"
        if missing and not extra:
            return f"without {', '.join(missing)}", f"with {', '.join(missing)}"
        return distinct(self._label(), compare._label())

    @themed
    def plot_stage(
        self, channels: list[str] | None = None, n_channels: int = 4, shade: list[str] | None = None
    ):
        """A few channels of raw as it is now (plot_stage); the `shade` blocks grey."""
        plot_stage(
            self._traces(),
            "EEG",
            stim=self.blocks if shade else None,
            shade=shade,
            n_channels=n_channels,
            channels=channels,
            lines=[f"steps: {', '.join(self.steps)}" if self.steps else "raw: no step applied yet"],
        )

    @themed
    def plot_compare(
        self,
        before: "EEGPro",
        channel: str | None = None,
        time: tuple | None = None,
        shade: list[str] | None = None,
    ) -> str:
        """One channel before and after the steps applied since `before = e.copy()`
        (plot_compare); by default the channel they changed most. Returns it.

        time: (start, end) in seconds, to zoom in.
        shade: the conditions to shade grey, e.g. ["eyes_closed"].
        """
        labels = self._labels(before)
        title = (
            f"EEG before and after {labels[0][5:]}"
            if labels[0].startswith("with ")
            else f"EEG, {labels[0]} against {labels[1]}"
        )
        return plot_compare(
            before._traces(),
            self._traces(),
            title,
            channel=channel,
            stim=self.blocks if shade else None,
            shade=shade,
            time=time,
            labels=(labels[1], labels[0]),
        )

    def _power(self) -> xr.DataArray:
        """The spectrum per condition, averaged over segments and channels, in the
        display unit squared per Hz."""
        factor = self._unit[1] ** 2
        rows = [
            self.spectrum[t].get_data(exclude=()).mean(axis=(0, 1)) * factor for t in self.tasks
        ]
        return xr.DataArray(
            rows,
            dims=("trial_type", "freq"),
            coords={"trial_type": self.tasks, "freq": self.spectrum.freqs},
        )

    @themed
    def plot_spectrum(self, compare: "EEGPro | None" = None):
        """The spectrum per condition (plot_spectrum); `compare` dashed, e.g. the
        pipeline before a step."""
        labels = self._labels(compare)
        title = "Power spectrum per condition"
        lines = ["the mean over all channels and segments; alpha shaded"]
        if compare is not None:
            lines.insert(0, f"solid: {labels[0]};  dashed: {labels[1]}")
        unit = self._unit[0]
        if compare is not None and compare._unit[0] != unit:
            raise ValueError(
                f"cannot overlay spectra in {unit} and {compare._unit[0]}; "
                "compare activations instead (plot_response), which are in dB"
            )
        plot_spectrum(
            self._power(),
            title,
            compare=None if compare is None else compare._power(),
            labels=labels,
            bands=self.params.bands,
            lines=lines,
            unit=f"{unit}²/Hz" if unit == "µV" else f"({unit})²/Hz",
        )

    @property
    def head(self):
        """A standard head (ICBM152) with the electrodes at its 10-10 positions, and
        each electrode's position: (geometry, {electrode: (xyz, xyz)}).

        Slow, so built once and shared with every copy, before or after it is built.
        """
        if "head" not in self._shared:
            self._shared["head"] = electrode_geometry(self._traces().channel.values)
        return self._shared["head"]

    def _course(self, task, band, baseline, before_s, after_s):
        return band_course(
            self.raw,
            self.blocks,
            task,
            self.params.band(band),
            self._baseline(task, baseline),
            before_s,
            after_s,
        )

    @themed
    def plot_response(
        self,
        channel: str,
        task: str,
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        compare: "str | EEGPro | None" = None,
        before_s: float = 5.0,
        after_s: float = 5.0,
        scale: float | None = None,
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
    ):
        """One electrode's band power around `task` beside where it sits on the head,
        as fNIRSPro.plot_response shows a haemodynamic response.

            e.plot_response("O1", "focus", band="alpha", baseline="rest_med")
            e.plot_response("O1", "focus", compare="rest_med")       # another task
            e.plot_response("O1", "focus", compare=unprocessed)      # another analysis

        Left, the band's power at the electrode around the task's blocks, in dB against
        `baseline`, averaged over blocks with ±1 SD across them; with a single block,
        ±1 SD of the baseline's own fluctuation (see band_course). Right, every
        electrode's activation (band power during the task against `baseline`) spread
        over the cortex, the electrode in green.

        compare: another task of this pipeline (its name), or another pipeline for the
            same recording, e.g. before a step (same task). Its curve is drawn in a
            contrasting colour, its map below this one, both on one colour scale.
        scale: the maps' colour range, ±scale dB; by default the 95th percentile of
            what they show.
        head: the views of the head each map shows, side by side, from "front",
            "top", "back", "left" and "right"; e.g. head=["front", "top", "back"].
            The figure widens with them, so each view keeps its size.

        regions: `channel` names a region instead (see channel_regions): its electrodes'
            courses averaged; the maps paint each region, the region outlined in green.

        The first plot builds the head model, which takes a few seconds.
        """
        if compare is not None and not isinstance(compare, (str, EEGPro)):
            raise TypeError(f"compare: a task name or another EEGPro, not {type(compare).__name__}")
        self._require(task, "block")
        if isinstance(compare, str):
            self._require(compare, "block")
        figures.response(
            self, channel, task, band, baseline, compare, before_s, after_s, scale, head, regions
        )

    @themed
    def plot_erp(
        self,
        channel: str,
        event: str,
        compare: "str | EEGPro | None" = None,
        window: tuple[float, float] | None = None,
        scale: float | None = None,
        head: list[str] = HEAD_VIEWS,
    ):
        """An event's potential at one electrode beside the map of every electrode, the
        event-related counterpart of plot_response:

            e.plot_erp("Cz", "TIMER_ONSET")
            e.plot_erp("Cz", "long", compare="short")            # two labels
            e.plot_erp("Cz", "long", compare="short", window=(0.15, 0.25))

        Left, the potential at the electrode: the mean over the event's trials, ±1
        standard error, each trial against its own time before the event (trials).
        Right, every electrode's mean amplitude in `window`, shaded on the left; by
        default 100 ms around the curve's largest deflection after the event.

        compare: another event or label (its name), or another pipeline for the same
            recording; its curve in a contrasting colour, its map below.
        """
        if compare is not None and not isinstance(compare, (str, EEGPro)):
            raise TypeError(
                f"compare: an event name or another EEGPro, not {type(compare).__name__}"
            )
        self._require(event, "event")
        if isinstance(compare, str):
            self._require(compare, "event")
        figures.erp(self, channel, event, compare, window, scale, head)

    @themed
    def plot_activation(
        self,
        task: str,
        compare: "EEGPro",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
    ) -> float:
        """This pipeline's activation against `compare`'s, channel by channel
        (plot_activation_compare). Returns the correlation between the two."""
        labels = self._labels(compare)
        base = ", ".join(self._baseline(task, baseline))
        return plot_activation_compare(
            compare.activation(task, band, baseline),
            self.activation(task, band, baseline),
            labels=(labels[1], labels[0]),
            unit="dB",
            title=f"{task} — {band} power against {base}, per channel",
        )
