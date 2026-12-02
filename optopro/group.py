"""Group studies: one analysis applied alike to many recordings, one per subject, and
its results taken across subjects; fNIRS or EEG."""

import dataclasses
import math

import numpy as np
import pandas as pd
import xarray as xr

from .eeg.pipeline import EEGPro
from .fnirs.pipeline import fNIRSPro
from .fnirs.processing import split_channels
from .plots import eeg as eeg_figures, fnirs as fnirs_figures
from .plots.brain import channel_endpoints
from .constants import HEAD_VIEWS, REGIONS
from .regions import assign, by_region, curves_by_region, membership, plot_layout
from .statistics import channel_tests, distinct
from .plots.scheme import themed


class GroupPro:  # group processing
    """A group of subjects, one pipeline each: all fNIRSPro or all EEGPro.

        subjects = {sub: fNIRSPro(rec, PARAMS, name=sub).interpolate().snr().cv().cardiac().sci().psp()
                         .copy().filter("conc", (0.01, 0.5)).scr()
                    for sub, rec in recordings.items()}
        controls = GroupPro(subjects, name="controls")
        controls.activation("2-back")                       # subject x channel, µM
        controls.statistics("2-back", compare="0-back")     # per channel: paired t-test, FDR
        controls.plot_response("SL13DL17", "2-back", compare="0-back")
        controls.statistics("2-back", compare=patients)     # two groups: Welch's t-test

        eeg = GroupPro({sub: EEGPro(raw, stim).run(recipe) for ...}, name="controls")
        eeg.statistics("2-back", compare="0-back", band="theta")   # per electrode

    Two levels, as is usual: each subject's pipeline reduces a task to one value per
    channel or electrode (its activation: fNIRS, the block value of its response in
    µM; EEG, the band power against a reference in dB); the statistics then run
    across subjects, each counting once whatever its number of blocks.

    Caps: subjects may wear different fNIRS caps (other optodes, or the same names at
    other places: two OptoHive caps both have an SL1, 10 cm apart). Channels are then
    matched by name only within one cap, so the per-channel analyses need one cap, and
    stop otherwise; regions work across caps, since each subject's channels are
    assigned with its own cap's positions (see caps, channel_regions).

    The pipelines must have been built with the same steps and parameters (their
    o.recipe), so that differences between subjects are not differences in how they
    were cleaned; otherwise the group is refused, naming who differs. fNIRS subjects
    may keep different channels: a channel is matched by name (the same cap on every
    head), counts the subjects that kept it, and is analysed where at least
    `min_subjects` did.

    regions: statistics, activation and plot_response take regions=REGIONS (or your
    own {region: [10-10 electrodes or channels]}): each subject's channels averaged
    per region, then tested per region; see channel_regions for which channel went
    where.

    Event-related EEG (EEGPro.plot_erp): statistics and activation take
    window=(start, end) in s after the event; each subject's value is its mean
    amplitude there, over its trials. plot_erp draws the group's potential.

    The options name what each modality measures, and the other's are ignored:
    chromo, block_s (fNIRS: see fNIRSPro.activation); band, baseline (EEG: see
    EEGPro.activation).

    subjects: {subject: fNIRSPro or EEGPro}; fNIRS pipelines with SCR or GLM applied.
    name: what to call the group in figures and tables, e.g. "controls".
    min_subjects: how many subjects a channel needs to be analysed; half the group,
        at least 2, by default.
    """

    def __init__(self, subjects: dict, name: str | None = None, min_subjects: int | None = None):
        if not subjects:
            raise ValueError(
                "subjects: a dict {subject: fNIRSPro or EEGPro}, e.g. "
                "{'sub-001': o1, 'sub-002': o2}; this one is empty"
            )
        kinds = {type(o) for o in subjects.values()}
        if not kinds <= {fNIRSPro, EEGPro} or len(kinds) > 1:
            raise TypeError(
                f"subjects: all fNIRSPro or all EEGPro pipelines, not "
                f"{sorted(k.__name__ for k in kinds)}; for both, build one "
                f"group each"
            )
        _same_recipe(subjects)
        self.subjects = dict(subjects)
        self.name = name
        self.eeg = kinds == {EEGPro}
        self.min_subjects = (
            max(2, math.ceil(len(subjects) / 2)) if min_subjects is None else min_subjects
        )
        # which fNIRS cap each subject wears, 1, 2, ...: the same optodes at the same
        # places (within 1 mm). EEG electrodes are named by their place, so one "cap".
        self.caps = {s: 1 for s in self.subjects} if self.eeg else _caps(self.subjects)

    def __repr__(self):
        what = "electrodes" if self.eeg else "long channels"
        caps = len(set(self.caps.values()))
        return (
            f"GroupPro({self._name}: {len(self.subjects)} subjects, "
            f"{len(self.channels)} {what}, min_subjects={self.min_subjects}"
            + (f", {caps} caps" if caps > 1 else "")
            + ")"
        )

    @property
    def one_cap(self) -> bool:
        """Whether every subject wears the same cap, so channels match by name."""
        return len(set(self.caps.values())) == 1

    def _need_one_cap(self, what: str):
        if not self.one_cap:
            listed = "; ".join(
                f"cap {k}: {', '.join(s for s, c in self.caps.items() if c == k)}"
                for k in sorted(set(self.caps.values()))
            )
            raise ValueError(
                f"{what}: the subjects wear {len(set(self.caps.values()))} different caps "
                f"({listed}). A channel name does not mean the same place on them, so "
                f"channels cannot be matched across subjects. Compare regions instead "
                f"(regions=REGIONS), or build one group per cap."
            )

    @property
    def _first(self):
        return next(iter(self.subjects.values()))

    @property
    def _name(self) -> str:
        """The group as figures name it, e.g. "controls, SCR" or "controls, EEG"."""
        method = "EEG" if self.eeg else self._first._method_label or "uncorrected"
        return f"{self.name}, {method}" if self.name else method

    def _kept(self, o) -> list[str]:
        return o.electrodes if self.eeg else list(map(str, o.long_channels))

    @property
    def channels(self) -> list[str]:
        """Every long channel (or electrode) any subject kept, in the recording's
        order."""
        seen = {}
        for o in self.subjects.values():
            seen.update(dict.fromkeys(self._kept(o)))
        return list(seen)

    def coverage(self) -> pd.DataFrame:
        """Which subject kept which channel, subject x channel (True: kept). .sum()
        counts the subjects per channel, .sum(axis=1) the channels per subject."""
        table = pd.DataFrame(
            {s: pd.Series(True, index=self._kept(o)) for s, o in self.subjects.items()}
        ).T
        return table.reindex(columns=self.channels).fillna(False).astype(bool)

    def activation(
        self,
        task: str,
        chromo: str = "HbO",
        block_s: float | dict | None = None,
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        window: tuple[float, float] | None = None,
        regions: dict | None = None,
        block_means: bool = False,
    ) -> pd.DataFrame:
        """Each subject's activation for `task`, per channel, as subject x channel;
        NaN where a subject did not keep the channel. fNIRS: the mean response over
        the block, in µM (fNIRSPro.activation); EEG: the band's power against
        `baseline`, in dB (EEGPro.activation). The values statistics() tests and the
        maps show the mean of.

        window: an EEG event's mean amplitude there instead, in s after the event,
            over the subject's trials (event-related; see EEGPro.statistics).
        regions: averaged per region, subject x region (see channel_regions).
        block_means: fNIRS, for subjects with a block-design GLM, the mean of their block
            means instead of the GLM's modelled response (see statistics)."""

        def fnirs(o, regions=None):
            return (
                o._block_activation(task, chromo, block_s, regions)
                if block_means
                else o.activation(task, chromo, block_s, regions=regions).to_series()
            )

        if regions is not None:  # each subject with its own cap
            if window is not None:
                self._events_only(task)
            table = pd.DataFrame(
                {
                    s: (
                        by_region(o, o._window_mean(task, window).to_frame().T, regions).iloc[0]
                        if window is not None
                        else o.activation(task, band, baseline, regions=regions).to_series()
                        if self.eeg
                        else fnirs(o, regions)
                    )
                    for s, o in self.subjects.items()
                }
            ).T
            table = table[[r for r in regions if r in table]]
            table.index.name, table.columns.name = "subject", "region"
            return table
        if not self.eeg:
            self._need_one_cap("per channel")
        if window is not None:
            self._events_only(task)
            table = pd.DataFrame(
                {s: e._window_mean(task, window) for s, e in self.subjects.items()}
            ).T
        else:
            table = pd.DataFrame(
                {
                    s: o.activation(task, band, baseline).to_series() if self.eeg else fnirs(o)
                    for s, o in self.subjects.items()
                }
            ).T
        table = table.reindex(columns=self.channels)
        table.index.name, table.columns.name = "subject", "channel"
        return table

    def channel_regions(self, regions: dict = REGIONS, max_mm: float = 30.0) -> pd.DataFrame:
        """Which region each channel (or electrode) belongs to: channel x (region,
        electrode, distance in mm); see regions.assign. With several caps, per cap:
        (cap, channel) x ..., each cap's channels at its own positions.

            from optopro import REGIONS
            g.channel_regions(REGIONS)["region"].value_counts()
        """
        if self.one_cap:
            return assign(self._first, self.channels, regions, max_mm)
        return pd.concat(
            {
                k: assign(self._wearing(k)[0], self._channels_of(k), regions, max_mm)
                for k in sorted(set(self.caps.values()))
            },
            names=["cap", "channel"],
        )

    def _wearing(self, cap: int) -> list:
        """The pipelines of the subjects wearing `cap`."""
        return [o for s, o in self.subjects.items() if self.caps[s] == cap]

    def _channels_of(self, cap: int) -> list[str]:
        seen = {}
        for o in self._wearing(cap):
            seen.update(dict.fromkeys(self._kept(o)))
        return list(seen)

    def _display(self, regions: dict, max_mm: float = 30.0) -> pd.DataFrame:
        """The regions as the maps show them, on the first subject's head and cap."""
        return assign(
            self._first, self._channels_of(self.caps[next(iter(self.subjects))]), regions, max_mm
        )

    @themed
    def plot_montage(
        self,
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
        max_mm: float = 30.0,
        labels: bool = True,
    ):
        """The group's montage, as fNIRSPro.plot_montage draws a recording's, one figure
        per cap: every channel of the cap, in use (grey), kept by too few subjects
        (thin, light grey), dropped by every subject (red), outside the distance band
        (blue); the channels listed by name; with regions, the cortex coloured by
        region and the channels in use listed per region.

        In use: with one cap, the channels at least min_subjects subjects kept (those
        the per-channel analyses test); with several caps, which are compared by
        region, those any subject kept. EEG groups: the electrodes (EEGPro's).

            g.plot_montage(regions=REGIONS)
        """
        if self.eeg:
            plot_layout(
                self._first, self.channels, regions, head, f"{self._name}: montage", labels=labels
            )
            return
        caps = sorted(set(self.caps.values()))
        for k in caps:
            wearing = [s for s, c in self.caps.items() if self.caps[s] == k]
            pipelines = [self.subjects[s] for s in wearing]
            counts = {}
            for o in pipelines:  # long and short channels kept
                for c in map(str, o.amp.channel.values):
                    counts[c] = counts.get(c, 0) + 1
            need = self.min_subjects if len(caps) == 1 else 1
            kept = [c for c, n in counts.items() if n >= need]
            few = [c for c, n in counts.items() if 0 < n < need]
            people = f"{len(wearing)} subject{'s' if len(wearing) != 1 else ''}"
            title = (
                f"{self._name}: montage"
                if len(caps) == 1
                else f"{self._name}: montage, cap {k} of {len(caps)}"
            )
            notes = [
                f"{people}: {', '.join(wearing)};  "
                + (
                    f"in use: kept by at least {need} of them (min_subjects)"
                    if len(caps) == 1
                    else "in use: kept by any of them (several caps: compared by region)"
                )
            ]
            fnirs_figures.montage(
                pipelines[0],
                head,
                labels,
                regions,
                max_mm,
                kept=kept,
                few=few,
                title=title,
                notes=notes,
                few_label=f"kept by fewer than {need} subjects",
            )

    def _events_only(self, *names):
        if not self.eeg:
            raise ValueError("window: for EEG events (event-related designs); fNIRS takes block_s")
        for name in names:
            for e in self.subjects.values():
                e._require(name, "event")

    def statistics(
        self,
        task: str,
        compare: "str | GroupPro | None" = None,
        chromo: str = "HbO",
        block_s: float | dict | None = None,
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        window: tuple[float, float] | None = None,
        regions: dict | None = None,
        beta: bool | None = None,
    ) -> pd.DataFrame:
        """Per channel, whether the group responds to `task`, across subjects:

            g.statistics("2-back")                    # against the baseline (0)
            g.statistics("2-back", compare="0-back")  # against another task, within subjects
            g.statistics("2-back", compare=patients)  # against another group
            g.statistics("2-back", compare=patients, baseline="0-back")   # the groups'
                                                      # 2-back - 0-back differences

        One value per subject (its activation). Which test runs:

            call                              test                       scipy.stats
            statistics(task)                  one-sample, the subjects'  ttest_1samp
                                              values against 0
            statistics(task, compare="b")     fNIRS: paired, each        ttest_rel
                                              subject's task value
                                              against its own b value
                                              (subjects with both)
                                              EEG: one-sample, each      ttest_1samp
                                              subject's dB of task
                                              against b (the pairing is
                                              already in the value)
            statistics(task, compare=group)   unpaired, Welch: this      ttest_ind(...,
                                              group's subjects against    equal_var=False)
                                              the other group's
            statistics(task, baseline="b")    one-sample, of each        ttest_1samp
                                              subject's task − b
                                              (the same t as paired)
            statistics(task, compare=group,   unpaired, Welch, of the    ttest_ind(...,
                       baseline="b")          subjects' task − b          equal_var=False)

        baseline: another task each subject's value is taken against first, e.g.
            "0-back": fNIRS, the task's response minus the baseline task's (µM); EEG,
            the task's band power against the baseline task's (dB). With compare a
            group, the groups' contrasts are compared: whether the working-memory
            effect differs, not only the response to one task.
        Event-related EEG, window=(start, end): each subject's mean amplitude in the
        window; the same tests, with compare another event or label (paired within
        subjects, ttest_rel) or another group (Welch), and baseline a label to take
        each subject's value against first (e.g. long - short).

        regions: per region instead of per channel (see activation); q then corrects
            across regions.
        q: p corrected across channels for the false-discovery rate (Benjamini-
        Hochberg, statsmodels.stats.multitest.multipletests, method="fdr_bh").
        Channels with fewer than min_subjects subjects (in either group) are listed
        without a test. Sorted by p, smallest first.
        beta: for fNIRS subjects with a block-design GLM, which value each subject gives.
            True: its GLM contrast, the fitted response's block value, as its own
            statistics() tests it by default; it refuses subjects without such a GLM. False:
            the mean of its block values. None, the default: True where every subject has
            such a GLM, False otherwise.
        """
        if compare is not None and not isinstance(compare, (str, GroupPro)):
            raise TypeError(
                f"compare: a task name or another GroupPro, not {type(compare).__name__}"
            )
        if beta is None:
            everyone = [
                *self.subjects.values(),
                *(compare.subjects.values() if isinstance(compare, GroupPro) else ()),
            ]
            beta = window is None and all(getattr(o, "_block_glm", False) for o in everyone)
        if beta:
            if self.eeg or window is not None:
                raise ValueError("beta: only for fNIRS blocks fitted with a GLM; EEG has no betas")
            for o in [
                *self.subjects.values(),
                *(compare.subjects.values() if isinstance(compare, GroupPro) else ()),
            ]:
                o._require_betas()
        if window is not None:
            return self._event_statistics(task, compare, baseline, window, regions)
        if isinstance(compare, GroupPro):
            if compare.eeg != self.eeg:
                raise ValueError("compare: a group of the same modality")
            self._comparable(compare, regions)
            options = dict(
                chromo=chromo,
                block_s=block_s,
                band=band,
                baseline=baseline,
                regions=regions,
                block_means=not beta,
            )
            return channel_tests(
                self._contrast(task, **options),
                compare._contrast(task, **options),
                names=(self.name or "this group", compare.name or "other group"),
                min_n=(self.min_subjects, compare.min_subjects),
            )
        if self.eeg:
            reference = compare if compare is not None else baseline
            return channel_tests(
                self.activation(task, band=band, baseline=reference, regions=regions),
                min_n=self.min_subjects,
            )
        if compare is None:
            return channel_tests(
                self._contrast(
                    task, chromo, block_s, band, baseline, regions, block_means=not beta
                ),
                min_n=self.min_subjects,
            )
        if baseline is not None:
            raise ValueError(
                f"compare={compare!r} and baseline={baseline!r}: one task to "
                f"compare with, either the paired test (compare) or the "
                f"difference tested against 0 (baseline)"
            )
        return channel_tests(
            self.activation(task, chromo, block_s, regions=regions, block_means=not beta),
            self.activation(compare, chromo, block_s, regions=regions, block_means=not beta),
            paired=True,
            names=(task, compare),
            min_n=self.min_subjects,
        )

    def _comparable(self, other: "GroupPro", regions):
        """Refuse a comparison with a group processed differently or, per channel, wearing
        another cap: each group has checked its own subjects only."""
        mine, theirs = distinct(self.name or "this group", other.name or "other group")
        _same_recipe(
            {
                f"{mine} ({next(iter(self.subjects))})": self._first,
                f"{theirs} ({next(iter(other.subjects))})": other._first,
            }
        )
        if (
            regions is None
            and not self.eeg
            and len(set(_caps({mine: self._first, theirs: other._first}).values())) > 1
        ):
            raise ValueError(
                f"{mine} and {theirs} wear different caps. A channel name does not mean the "
                f"same place on them, so channels cannot be matched across the groups. "
                f"Compare regions instead (regions=REGIONS)."
            )

    def _event_statistics(self, event, compare, baseline, window, regions) -> pd.DataFrame:
        """statistics() for EEG events: one mean amplitude per subject (see activation)."""

        def value(group, name):
            values = group.activation(name, window=window, regions=regions)
            if baseline is None:
                return values
            if not isinstance(baseline, str):
                raise ValueError(f"baseline: one event or label, e.g. 'short', not {baseline!r}")
            return values - group.activation(baseline, window=window, regions=regions)

        if isinstance(compare, GroupPro):
            if not compare.eeg:
                raise ValueError("compare: a group of the same modality")
            self._comparable(compare, regions)
            return channel_tests(
                value(self, event),
                value(compare, event),
                names=(self.name or "this group", compare.name or "other group"),
                min_n=(self.min_subjects, compare.min_subjects),
            )
        if isinstance(compare, str):
            if baseline is not None:
                raise ValueError(
                    f"compare={compare!r} and baseline={baseline!r}: one to "
                    f"compare with, either the paired test (compare) or the "
                    f"difference tested against 0 (baseline)"
                )
            self._events_only(compare)
            return channel_tests(
                value(self, event),
                value(self, compare),
                paired=True,
                names=(event, compare),
                min_n=self.min_subjects,
            )
        return channel_tests(value(self, event), min_n=self.min_subjects)

    def _contrast(
        self,
        task,
        chromo="HbO",
        block_s=None,
        band="alpha",
        baseline=None,
        regions=None,
        block_means=False,
    ) -> pd.DataFrame:
        """Each subject's value for `task` (subject x channel), taken against the
        `baseline` task if one is named: fNIRS the difference of the two activations
        (µM), EEG the band power against the baseline's (dB)."""
        if self.eeg:
            return self.activation(task, band=band, baseline=baseline, regions=regions)
        values = self.activation(task, chromo, block_s, regions=regions, block_means=block_means)
        if baseline is None:
            return values
        if not isinstance(baseline, str):
            raise ValueError(f"baseline: one task for fNIRS, e.g. '0-back', not {baseline!r}")
        return values - self.activation(
            baseline, chromo, block_s, regions=regions, block_means=block_means
        )

    @themed
    def plot_response(
        self,
        channel: str,
        task: str,
        compare: "str | GroupPro | None" = None,
        block_s: float | dict | None = None,
        before_s: float | None = None,
        scale: float | None = None,
        chromo: str = "HbO",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        after_s: float = 5.0,
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
    ):
        """One channel's group response to `task` beside the map of the group's mean
        activation, as fNIRSPro.plot_response (EEGPro.plot_response) draws a
        subject's.

            g.plot_response("left frontal", "2-back", compare="0-back", regions=REGIONS)

        regions: `channel` names a region instead (see channel_regions): each subject's
            channels in it averaged into one curve first, then the subjects averaged,
            ±1 standard error across them; the maps paint each region in the group's
            mean activation there, the region outlined in green.

        The curve is the mean of the subjects' block averages (EEG: band-power
        courses), its band ±1 standard error across subjects; the map the mean of
        their activation, on the channels at least min_subjects subjects kept.

        compare: another task (its name), or another group, for the same task.
        before_s: the time shown before the block: 2 s for fNIRS, 5 s for EEG by
            default; after_s the time after it, for EEG (fNIRS: as its pipelines).
        """
        if compare is not None and not isinstance(compare, (str, GroupPro)):
            raise TypeError(
                f"compare: a task name or another GroupPro, not {type(compare).__name__}"
            )
        groups = [(self, task)] + (
            [(self, compare)]
            if isinstance(compare, str)
            else [(compare, task)]
            if compare is not None
            else []
        )
        labels = (
            (task, compare)
            if isinstance(compare, str)
            else (self._name, compare._name)
            if compare is not None
            else (self._name,)
        )
        if self.eeg:
            before_s = 5.0 if before_s is None else before_s
            drawn = [g._eeg_side(t, band, baseline, before_s, after_s, regions) for g, t in groups]
            for side, label in zip(drawn, labels):
                side["label"] = label
            geom, ends = self._first.head
            base = ", ".join(self._first._baseline(task, baseline))
            what = task[:1].upper() + task[1:]
            title = (
                f"{what} — {band} power, {self._name}"
                if compare is None
                else f"{what} against {compare} — {band} power, {self._name}"
                if isinstance(compare, str)
                else f"{what} — {band} power, {labels[0]} against {labels[1]}"
            )
            eeg_figures.draw(
                drawn,
                geom,
                ends,
                channel,
                band,
                base,
                title,
                [
                    f"{drawn[0]['block_s']:.0f} s blocks, shaded;  bands ±1 standard error "
                    f"across subjects",
                    f"subjects at this {'region' if regions else 'electrode'}: "
                    + ",  ".join(f"{d['label']} {d['n'].get(channel, 0)}" for d in drawn),
                ]
                + _missing(drawn, [g for g, _ in groups], channel),
                scale,
                head,
            )
            return
        before_s = 2.0 if before_s is None else before_s
        drawn = [g._fnirs_side(t, block_s, before_s, chromo, regions) for g, t in groups]
        for side, label in zip(drawn, labels):
            side["label"] = label
        fnirs_figures.response(
            drawn,
            channel,
            scale,
            chromo,
            head,
            notes=[
                f"subjects at this {'region' if regions else 'channel'}: "
                + ",  ".join(f"{s['label']} {s['n'].get(channel, 0)}" for s in drawn)
            ]
            + _missing(drawn, [g for g, _ in groups], channel),
        )

    @themed
    def plot_erp(
        self,
        channel: str,
        event: str,
        compare: "str | GroupPro | None" = None,
        window: tuple[float, float] | None = None,
        scale: float | None = None,
        head: list[str] = HEAD_VIEWS,
    ):
        """The group's event-related potential at one electrode, beside the map of the
        group's mean amplitude in `window`: as EEGPro.plot_erp, with each subject's
        potential (the mean of its trials) averaged over the subjects, ±1 standard
        error across them.

            g.plot_erp("Cz", "long", compare="short")       # two events or labels
            hc.plot_erp("Cz", "long", compare=adhd)         # two groups
        """
        if compare is not None and not isinstance(compare, (str, GroupPro)):
            raise TypeError(
                f"compare: an event name or another GroupPro, not {type(compare).__name__}"
            )
        self._events_only(event, *([compare] if isinstance(compare, str) else []))
        if isinstance(compare, GroupPro):
            compare._events_only(event)
        eeg_figures.erp(self, channel, event, compare, window, scale, head)

    # what plots.eeg.erp asks of the group, as it asks an EEGPro
    @property
    def head(self):
        return self._first.head

    @property
    def _unit(self):
        return self._first._unit

    def _label(self) -> str:
        return self._first._label()

    def _labels(self, other: "GroupPro") -> tuple[str, str]:
        return distinct(self._name, other._name)

    def _erp_note(self) -> str:
        return (
            f"mean over {len(self.subjects)} subjects (each the mean of its trials), "
            f"±1 SE across subjects"
        )

    def _erp(self, event: str):
        curves = {s: e._erp(event)[0] for s, e in self.subjects.items()}
        mean, se, _ = self._mean_curves(curves, self.channels)
        return mean, se, len(curves)

    def _window_mean(self, event: str, window: tuple[float, float]) -> pd.Series:
        return self.activation(event, window=window).mean()

    def _mean_curves(self, curves: dict, channels) -> tuple:
        """The subjects' curves {subject: (channel, ..., reltime)} averaged, within the
        time every subject covers (on the first's time axis): (mean, standard error,
        subjects per channel)."""
        grid = next(iter(curves.values())).reltime.values
        start = max(float(c.reltime.min()) for c in curves.values())
        end = min(float(c.reltime.max()) for c in curves.values())
        grid = grid[(grid >= start) & (grid <= end)]
        stack = xr.concat(
            [c.interp(reltime=grid).reindex(channel=channels) for c in curves.values()],
            dim=pd.Index(list(curves), name="subject"),
        )
        present = stack.notnull()
        count = present.any("reltime")
        if "chromo" in count.dims:
            count = count.any("chromo")
        n = {str(c): int(count.sum("subject").sel(channel=c)) for c in channels}
        se = stack.std("subject", ddof=1) / np.sqrt(present.sum("subject"))
        return stack.mean("subject"), se, n

    def _fnirs_side(self, task, block_s, before_s, chromo, regions=None) -> dict:
        """What an fNIRS response figure draws for this group: the mean of the
        subjects' block averages with its standard error, and the mean activation per
        channel, on the first subject's head; with regions, per region (each subject's
        channels in a region averaged first)."""
        if regions is None:
            self._need_one_cap("plot_response per channel")
        curves, lengths = {}, []
        for subject, o in self.subjects.items():
            _, _, hrf, _, blocks, resolved = o._responses(task, block_s, before_s, o._after_s)
            curve = hrf.sel(trial_type=resolved).pint.dequantify()
            curve = curve.drop_vars([c for c in curve.coords if c not in curve.dims])
            if regions is not None:  # each subject with its own cap
                curve = curves_by_region(curve, *membership(o, self._kept(o), regions))
            curves[subject] = curve
            lengths.append(blocks[resolved])
        if regions is not None:
            names = [r for r in regions if any(r in c.channel.values for c in curves.values())]
            mean, se, n = self._mean_curves(curves, names)
            valid = [r for r in names if n[r] >= self.min_subjects]
            means = self.activation(task, chromo, block_s, regions=regions).mean()
            member = {
                c: r for c, r in self._display(regions)["region"].dropna().items() if r in valid
            }
            first = self._first
            recorded = first.rec["amp"]
            on_head = [c for c in member if c in set(map(str, recorded.channel.values))]
            return dict(
                hrf=mean.expand_dims(trial_type=[task]).sel(channel=valid),
                sd=se.expand_dims(trial_type=[task]).sel(channel=valid),
                task=task,
                block_s=float(np.median(lengths)),
                name=self._name,
                note=self._first._scalp_note,
                band="±1 standard error across subjects",
                head=first.head,
                ends=channel_endpoints(first.head, recorded.sel(channel=on_head)),
                dropped={},
                values={c: float(means[r]) for c, r in member.items()},
                member=member,
                n=n,
            )
        mean, se, n = self._mean_curves(curves, self.channels)
        valid = [c for c in self.channels if n[c] >= self.min_subjects]
        values = self.activation(task, chromo, block_s).mean()
        first = self._first
        recorded = first.rec["amp"]
        _, all_long = split_channels(
            recorded, first.geo3d, first.params.short_range, first.params.long_range
        )
        on_head = [c for c in valid if c in set(map(str, recorded.channel.values))]
        gone = [c for c in map(str, all_long) if c not in set(valid)]
        return dict(
            hrf=mean.expand_dims(trial_type=[task]).sel(channel=valid),
            sd=se.expand_dims(trial_type=[task]).sel(channel=valid),
            task=task,
            block_s=float(np.median(lengths)),
            name=self._name,
            note=self._first._scalp_note,
            band="±1 standard error across subjects",
            head=first.head,
            ends=channel_endpoints(first.head, recorded.sel(channel=on_head)),
            dropped=channel_endpoints(first.head, recorded.sel(channel=gone)),
            values={c: float(values[c]) for c in valid},
            n=n,
        )

    def _eeg_side(self, task, band, baseline, before_s, after_s, regions=None) -> dict:
        """What an EEG response figure draws for this group: the mean of the subjects'
        band-power courses with its standard error, and the mean activation per
        electrode; with regions, per region (each subject's electrodes averaged
        first)."""
        member = names = None
        if regions is not None:
            member, names = membership(self._first, self.channels, regions)
        curves, lengths = {}, []
        for subject, e in self.subjects.items():
            course, _, _ = e._course(task, band, baseline, before_s, after_s)
            curve = course.sel(trial_type=task)
            curve = curve.drop_vars([c for c in curve.coords if c not in curve.dims])
            curves[subject] = (
                curve
                if member is None
                else curves_by_region(curve, *membership(e, e.electrodes, regions))
            )
            lengths.append(eeg_figures.block_length(e.blocks, task))
        mean, se, n = self._mean_curves(curves, names or self.channels)
        _, ends = self._first.head
        side = dict(
            curve=mean.expand_dims(trial_type=[task]),
            sd=se.expand_dims(trial_type=[task]),
            task=task,
            block_s=float(np.median(lengths)),
            n=n,
        )
        if member is not None:
            means = self.activation(task, band=band, baseline=baseline, regions=regions).mean()
            side.update(
                values={c: float(means[r]) for c, r in member.items() if c in ends and r in means},
                member=member,
            )
            return side
        values = self.activation(task, band=band, baseline=baseline).mean()
        side.update(values={c: float(values[c]) for c in ends if c in values})
        return side


def _missing(drawn, groups, channel) -> list[str]:
    """A line for each group without a curve at `channel`: too few of its subjects kept
    it (fewer than its min_subjects)."""
    return [
        f"no curve for {d['label']}: {d['n'].get(channel, 0)} of its subjects kept "
        f"{channel}, it needs {g.min_subjects} (min_subjects)"
        for d, g in zip(drawn, groups)
        if d["n"].get(channel, 0) < g.min_subjects
    ]


def _same_recipe(subjects: dict):
    """Refuse pipelines built differently: name the subjects whose o.recipe or params
    differ from the first subject's, and the first step where they do. The age and the
    mains frequency may differ: they are the subject's and the site's own."""

    def key(o):
        params = o.params
        for own in ("subject_age", "line_freq"):
            if hasattr(params, own):
                params = dataclasses.replace(params, **{own: 0})
        return [
            (step, {k: repr(v) for k, v in arguments.items()}) for step, arguments in o.recipe
        ] + [("params", repr(params))]

    (first_subject, first), *rest = subjects.items()
    reference = key(first)
    differing = {}
    for subject, o in rest:
        steps = key(o)
        if steps != reference:
            where = next(
                (
                    f"{a[1]} vs {b[1]}"
                    if a[0] == b[0] == "params"
                    else f"step {i + 1}: {a[0]}{a[1] or ''} vs {b[0]}{b[1] or ''}"
                    for i, (a, b) in enumerate(zip(reference, steps))
                    if a != b
                ),
                f"{len(reference) - 1} steps vs {len(steps) - 1}",
            )
            differing[subject] = where
    if differing:
        raise ValueError(
            f"the subjects' pipelines differ from {first_subject}'s, so their differences "
            f"would partly be differences in processing. Build them all with the same "
            f"steps and parameters, e.g. .run(first.recipe) and the same fork. Differing: "
            + "; ".join(f"{s} ({w})" for s, w in differing.items())
        )


def _caps(subjects: dict, tolerance_mm: float = 1.0) -> dict:
    """{subject: cap number}: subjects whose optodes have the same names at the same
    places (within tolerance_mm) wear the same cap, numbered in order of appearance."""
    caps, layouts = {}, []
    for subject, o in subjects.items():
        geo = o.geo3d.pint.to("mm").pint.dequantify()
        layout = dict(zip(map(str, geo.label.values), np.asarray(geo.values, float)))
        for k, known in enumerate(layouts, start=1):
            if known.keys() == layout.keys() and all(
                np.linalg.norm(known[n] - layout[n]) <= tolerance_mm for n in layout
            ):
                caps[subject] = k
                break
        else:
            layouts.append(layout)
            caps[subject] = len(layouts)
    return caps
