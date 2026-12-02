"""fNIRS and EEG of the same subjects, together: both statistics side by side, and
whether the two modalities' responses go together across subjects."""

import numpy as np
import pandas as pd

from .group import GroupPro
from .plots import fnirs as fnirs_figures
from .plots.brain import channel_endpoints
from .constants import HEAD_VIEWS
from .plots.figures import plot_scatter
from .regions import for_map
from .statistics import StatisticsTable, correlation_tests
from .plots.scheme import themed


class Multimodal:
    """One group's fNIRS and EEG: a GroupPro of each, for the same subjects.

        both = Multimodal(fnirs=controls_fnirs, eeg=controls_eeg)
        both.statistics("2-back", compare="0-back", band="theta")        # both tables
        both.correlation("2-back", compare="0-back", band="theta")       # per channel
        both.plot_correlation("2-back", compare="0-back", band="theta")  # r on the brain
        both.plot_scatter("SL2DL1", "2-back", compare="0-back", band="theta")
        both.statistics("2-back", compare=others, baseline="0-back", band="theta")

    t is the common currency: µM and dB cannot be compared, t can, so the two tables'
    t compare directly. For a contrast, both are tested within subjects: fNIRS the
    paired difference of the two tasks' responses, EEG the task's band power against
    compare's in dB (see GroupPro.statistics).

    The correlation asks whether a subject with a stronger fNIRS response also shows a
    stronger EEG change: per fNIRS channel, across the subjects in both groups, with
    the electrode nearest to it on the standard head (or one electrode for all).
    Each subject's values are their contrast: fNIRS the task's response minus
    compare's (µM), EEG the task's band power against compare's (dB); without
    compare, the task against its own baseline.

    regions: every method takes regions=REGIONS (or your own {region: [10-10
    electrodes]}): both modalities averaged over the same regions, so the statistics
    run per region, and the correlation pairs each fNIRS region with the same EEG
    region instead of each channel with its nearest electrode.

    fnirs, eeg: GroupPro of fNIRSPro and of EEGPro pipelines; the subjects both have
        are compared (the same names as keys).
    """

    def __init__(self, fnirs: GroupPro, eeg: GroupPro):
        if fnirs.eeg or not eeg.eeg:
            raise TypeError("Multimodal(fnirs=a GroupPro of fNIRSPro, eeg=a GroupPro of EEGPro)")
        self.fnirs, self.eeg = fnirs, eeg
        self.subjects = [s for s in fnirs.subjects if s in eeg.subjects]
        only = sorted(set(fnirs.subjects) ^ set(eeg.subjects))
        if only:
            print(f"in one modality only, left out of the correlation: {', '.join(only)}")

    def __repr__(self):
        return f"Multimodal({len(self.subjects)} subjects: {self.fnirs._name}, {self.eeg._name})"

    @property
    def name(self) -> str:
        return self.fnirs.name or self.eeg.name or "group"

    def statistics(
        self,
        task: str,
        compare: "str | Multimodal | None" = None,
        chromo: str = "HbO",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        regions: dict | None = None,
        beta: bool = False,
    ) -> "BothTables":
        """Both modalities' statistics() for the same contrast: {"fNIRS": table, "EEG":
        table}, per channel and per electrode (see GroupPro.statistics). In Jupyter it
        shows both, one below the other, each with its first rows (smallest p first, q <
        0.05 in bold); result["fNIRS"] and result["EEG"] are the full tables.

            both.statistics("2-back", compare="0-back")                # within the group
            both.statistics("2-back", compare=others, baseline="0-back")   # group against group,
                                                    # on the 2-back - 0-back effect

        Each modality runs its GroupPro.statistics, so the tests are:

            call                              fNIRS                      EEG
            statistics(task)                  ttest_1samp                ttest_1samp
            statistics(task, compare="b")     ttest_rel (paired)         ttest_1samp of the
                                                                         dB contrast
            statistics(task, compare=other,   ttest_ind(equal_var=False) ttest_ind(equal_var=False)
                       baseline="b")          (unpaired, Welch) of each subject's task − b

        (all scipy.stats), and q within each modality (Benjamini-Hochberg).

        compare: another task, or another Multimodal (another group, e.g. patients).
        baseline: the task each subject's value is taken against first, e.g. "0-back".
        regions: per region in both modalities (see GroupPro.statistics).
        beta: for the fNIRS subjects with a GLM, test their betas' mean response instead of
            their block means (see GroupPro.statistics); EEG is not affected.
        """
        if isinstance(compare, Multimodal):
            fnirs = self.fnirs.statistics(
                task, compare.fnirs, chromo=chromo, baseline=baseline, regions=regions, beta=beta
            )
            eeg = self.eeg.statistics(
                task, compare.eeg, band=band, baseline=baseline, regions=regions
            )
        else:
            fnirs = self.fnirs.statistics(
                task,
                compare,
                chromo=chromo,
                baseline=None if compare else baseline,
                regions=regions,
                beta=beta,
            )
            eeg = self.eeg.statistics(task, compare, band=band, baseline=baseline, regions=regions)
        units = ("regions", "regions") if regions is not None else ("channels", "electrodes")
        return BothTables(
            {"fNIRS": fnirs, "EEG": eeg},
            {"fNIRS": (f"Δ{chromo}", units[0]), "EEG": (f"{band} power", units[1])},
        )

    @themed
    def plot_montage(
        self,
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
        max_mm: float = 30.0,
        labels: bool = True,
    ):
        """Both groups' montages, fNIRS then EEG (GroupPro.plot_montage); with regions,
        the same definition, so the same colours, on each modality's channels."""
        self.fnirs.plot_montage(head, regions, max_mm, labels)
        self.eeg.plot_montage(head, regions, labels)

    def nearest(self) -> pd.DataFrame:
        """Each fNIRS channel's nearest EEG electrode on the standard head, and how far
        apart they are (mm): the channel's midpoint against the electrode's position."""
        first = self.fnirs._first
        recorded = first.rec["amp"]
        present = [c for c in self.fnirs.channels if c in set(map(str, recorded.channel.values))]
        ends = channel_endpoints(first.head, recorded.sel(channel=present))
        _, electrodes = self.eeg._first.head
        names = list(electrodes)
        xyz = np.array([electrodes[n][0] for n in names])
        rows = {}
        for channel, (a, b) in ends.items():
            distance = np.linalg.norm(xyz - (np.asarray(a) + np.asarray(b)) / 2, axis=1)
            rows[channel] = {
                "electrode": names[int(np.argmin(distance))],
                "distance (mm)": round(float(distance.min()), 1),
            }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "channel"
        return table

    def _values(self, task, compare, chromo, band, baseline, regions=None) -> tuple:
        """Each shared subject's contrast: fNIRS (subject x channel, µM) and EEG
        (subject x electrode, dB); with regions, subject x region in both."""
        if len(self.subjects) < 3:
            raise ValueError(
                f"the two modalities share {len(self.subjects)} subject(s) "
                f"({self.subjects}); a correlation needs at least 3. The "
                f"subjects are matched by their keys, e.g. 'sub-001'"
            )
        fnirs = self.fnirs.activation(task, chromo, regions=regions)
        if compare is not None:
            fnirs = fnirs - self.fnirs.activation(compare, chromo, regions=regions)
        eeg = self.eeg.activation(
            task, band=band, regions=regions, baseline=compare if compare is not None else baseline
        )
        return fnirs.loc[self.subjects], eeg.loc[self.subjects]

    def correlation(
        self,
        task: str,
        compare: str | None = None,
        chromo: str = "HbO",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        electrode: str | None = None,
        method: str = "spearman",
        regions: dict | None = None,
        pairs: dict | None = None,
    ) -> pd.DataFrame:
        """Per fNIRS channel, the correlation across subjects between its contrast and
        the EEG's at its nearest electrode (or at `electrode`, for every channel):
        Spearman's r by default (scipy.stats.spearmanr: Pearson's r of the ranks), or
        Pearson's r of the values (method="pearson", scipy.stats.pearsonr). One value
        per subject in each modality, paired by subject: only subjects with both count.
        p from the t-distribution with n − 2 degrees of freedom; q, the FDR correction
        across channels (Benjamini-Hochberg). Tested on the channels at least the
        fNIRS group's min_subjects (and 5) subjects kept. Sorted by p.

            both.correlation("2-back", compare="0-back", band="theta")
            both.correlation("2-back", compare="0-back", band="theta", electrode="Fz")
            both.correlation("2-back", compare="0-back", band="theta", regions=REGIONS)

        regions: per region instead: each fNIRS region's contrast with the same EEG
            region's, the regions both modalities cover; q across them.
        pairs: with regions, {fNIRS region: EEG region} to pair differently, e.g. where
            the EEG has no electrode over an fNIRS region:

                both.correlation("2-back", compare="0-back", band="theta", regions=REGIONS,
                                 pairs={"left frontal": "midline frontal",
                                        "right frontal": "midline frontal"})

            The other regions keep their own EEG region. Each row is one pair: the fNIRS
            region (the row's name) and the EEG region it was correlated with.
        """
        if pairs is not None and regions is None:
            raise ValueError(
                "pairs: for regions (regions=REGIONS); per channel, "
                "electrode= pairs every channel with one electrode"
            )
        fnirs, eeg = self._values(task, compare, chromo, band, baseline, regions)
        if regions is not None:
            if electrode is not None:
                raise ValueError(
                    "electrode or regions: with regions, each fNIRS region "
                    "is paired with an EEG region (pairs= for another one)"
                )
            pairing = self._pairing(fnirs, eeg, pairs)
            if not pairing:
                raise ValueError(
                    "the modalities share no region: fNIRS covers "
                    f"{list(fnirs)}, EEG {list(eeg)}; pair them with pairs="
                )
            shared = list(pairing)
            matched = pd.DataFrame({r: eeg[pairing[r]] for r in shared})
            table = correlation_tests(
                fnirs[shared], matched, method, min_n=max(5, self.fnirs.min_subjects)
            )
            table.index.name = "fNIRS region"
            table.insert(0, "EEG region", [pairing[r] for r in table.index])
            return StatisticsTable(table[["EEG region", "n", "r", "p", "q (FDR)"]])
        pairs = self.nearest()
        if electrode is not None:
            if electrode not in eeg:
                raise ValueError(f"electrode: one of {list(eeg.columns)}, not {electrode!r}")
            pairs["electrode"] = electrode
        channels = [c for c in fnirs if c in pairs.index]
        matched = pd.DataFrame({c: eeg[pairs.loc[c, "electrode"]] for c in channels})
        table = correlation_tests(
            fnirs[channels], matched, method, min_n=max(5, self.fnirs.min_subjects)
        )
        return StatisticsTable(
            pairs.loc[table.index].join(table)[
                ["electrode", "distance (mm)", "n", "r", "p", "q (FDR)"]
            ]
        )

    @themed
    def plot_correlation(
        self,
        task: str,
        compare: str | None = None,
        chromo: str = "HbO",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        electrode: str | None = None,
        method: str = "spearman",
        alpha: float = 0.05,
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
        pairs: dict | None = None,
    ):
        """correlation() on the brain: each fNIRS channel's r with its nearest electrode
        (or `electrode`), orange where the two go up together across subjects, purple
        where one goes up as the other goes down; cyan, q < alpha. With regions, every
        channel shows its region's r."""
        table = self.correlation(
            task, compare, chromo, band, baseline, electrode, method, regions, pairs
        )
        shown = dict(table=table)
        if regions is not None:
            shown = for_map(table, self.fnirs._display(regions), alpha)
        name = task[:1].upper() + task[1:]
        against = f"against {compare}" if compare else "against its baseline"
        with_ = (
            f"electrode {electrode}"
            if electrode
            else "the same EEG region, or the one pairs names"
            if pairs
            else "the same EEG region"
            if regions is not None
            else "the nearest electrode"
        )
        per = "region" if regions is not None else "channel"
        fnirs_figures.statistic_map(
            shown.pop("table"),
            "r",
            alpha,
            1.0,
            head,
            self.fnirs._first,
            f"{name} {against} — fNIRS Δ{chromo} with EEG {band} power",
            f"{method.capitalize()}'s r per {per}, with {with_}, across "
            f"{len(self.subjects)} subjects",
            note=self.fnirs._first._scalp_note,
            **shown,
        )

    @staticmethod
    def _pairing(fnirs: pd.DataFrame, eeg: pd.DataFrame, pairs: dict | None) -> dict:
        """{fNIRS region: EEG region}: each region the EEG also covers with itself, then
        `pairs`, checked against the regions each modality has."""
        pairing = {r: r for r in fnirs if r in eeg}
        for f, e in (pairs or {}).items():
            if f not in fnirs:
                raise ValueError(
                    f"pairs: {f!r} is not an fNIRS region with channels; "
                    f"fNIRS regions: {list(fnirs)}"
                )
            if e not in eeg:
                raise ValueError(
                    f"pairs: {e!r} is not an EEG region with electrodes; EEG regions: {list(eeg)}"
                )
            pairing[f] = e
        return {r: pairing[r] for r in fnirs if r in pairing}

    @themed
    def plot_scatter(
        self,
        channel: str,
        task: str,
        compare: str | None = None,
        chromo: str = "HbO",
        band: str = "alpha",
        baseline: str | list[str] | None = None,
        electrode: str | None = None,
        method: str = "spearman",
        regions: dict | None = None,
        pairs: dict | None = None,
    ):
        """One fNIRS channel against its nearest electrode (or `electrode`): a point
        per subject, its fNIRS contrast across, its EEG contrast up. With regions,
        `channel` names an fNIRS region, plotted against the same EEG region (or the
        one `pairs` names for it, as in correlation)."""
        fnirs, eeg = self._values(task, compare, chromo, band, baseline, regions)
        if channel not in fnirs:
            raise ValueError(
                f"channel: one of {'the regions' if regions else 'the fNIRS channels'}"
                f" {list(fnirs)[:12]}, not {channel!r}"
            )
        if regions is not None:
            pairing = self._pairing(fnirs, eeg, pairs)
            if channel not in pairing:
                raise ValueError(
                    f"{channel!r} has no EEG region to pair with; EEG regions: "
                    f"{list(eeg)} (pairs= names one)"
                )
            electrode = pairing[channel]
        electrode = electrode or self.nearest().loc[channel, "electrode"]
        both = pd.concat([fnirs[channel], eeg[electrode]], axis=1, keys=["x", "y"]).dropna()
        result = correlation_tests(
            both[["x"]].rename(columns={"x": channel}),
            both[["y"]].rename(columns={"y": channel}),
            method,
            min_n=3,
        )
        r, p = result.loc[channel, "r"], result.loc[channel, "p"]
        name = task[:1].upper() + task[1:]
        against = f" against {compare}" if compare else ""
        plot_scatter(
            both["x"].values,
            both["y"].values,
            list(both.index),
            f"{name}{against}: {channel} and {electrode}",
            [
                f"one point per subject ({len(both)});  {method.capitalize()}'s "
                f"r = {r:+.2f}, p = {p:.3f} (uncorrected)"
            ],
            f"fNIRS Δ{chromo} at {channel} (µM)",
            f"EEG {band} power at {electrode} (dB)",
        )


class BothTables(dict):
    """Multimodal.statistics()'s result: {"fNIRS": table, "EEG": table}, a dict, shown in
    Jupyter as both tables one below the other, each under a heading and cut to its
    first `ROWS` rows (smallest p first); the full tables are result["fNIRS"] and
    result["EEG"]."""

    ROWS = 10

    def __init__(self, tables: dict, what: dict):
        super().__init__(tables)
        self._what = what  # {modality: (measure, unit)}, for the headings

    def _heading(self, modality) -> str:
        table, (measure, unit) = self[modality], self._what[modality]
        tested = int(table["p"].notna().sum())
        significant = int((table["q (FDR)"] < StatisticsTable.ALPHA).sum())
        return (
            f"{modality}, {measure} · {tested} {unit} tested, {significant} with "
            f"q < {StatisticsTable.ALPHA:g}"
        )

    def _repr_html_(self):
        parts = []
        for modality, table in self.items():
            shown = StatisticsTable(table.head(self.ROWS))
            more = len(table) - len(shown)
            parts.append(
                f"<h4 style='margin:14px 0 4px'>{self._heading(modality)}</h4>"
                + shown._repr_html_()
                + (
                    f"<p style='color:#59636e;margin:4px 0'>… {more} more rows: "
                    f'result["{modality}"]</p>'
                    if more > 0
                    else ""
                )
            )
        return "".join(parts)

    def __repr__(self):
        return "\n\n".join(
            f"{self._heading(m)}\n{t.head(self.ROWS).to_string()}" for m, t in self.items()
        )
