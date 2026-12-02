"""Name the anonymous trigger markers of an EEG recording from the named triggers of the
session's fNIRS files.

The EEG (BrainVision) marks every trigger the same way (`s0`) and may hold a whole
session, in several segments. Each fNIRS (SNIRF) file holds one task's triggers, named.
Both receive the same trigger pulses, so a task's triggers, shifted by the right offset,
land on its EEG markers to within a few ms. The algorithm finds that offset from the
trigger timing alone, without using trigger counts, segment order or clock times:

1. offset    every difference (EEG marker - fNIRS trigger) is a vote for an offset. The
             few windows of width 2 * tol with the most votes are the candidate offsets.
2. pairing   at each candidate, each trigger is paired with the nearest free marker within
             tol, closest pairs first. A line fitted through the pairs' offsets absorbs the
             drift between the two clocks, and the pairing is repeated around that line.
             The candidate with the most pairs wins; its `margin` is how many pairs it has
             more than the next one (e.g. the same task shifted by one trial).
3. tasks     every task is aligned with every segment. The alignment with the most pairs
             is accepted first (if at least `min_frac` of the task's triggers are paired),
             its markers are taken out, and the rest are aligned again. An alignment that
             ties with another (in another segment, or at another offset) is not accepted:
             the task is `ambiguous`.
4. leftovers markers no task claimed stay `unmatched`. The summary lists the tasks whose
             timing they come closest to, but does not label them: a short run of regular
             trials (e.g. an aborted run that has no file of its own) fits any task with
             the same trial interval about equally well.

    markers, segments = read_markers(vhdr)
    events, summary = map_events(markers, segments, {"Nback": rec.stim, ...})
    events.to_csv(events_tsv, sep="\t", index=False, na_rep="n/a")

and, from the EEG and its saved events, one task's input to EEGPro:

    raw, stim = read_task(vhdr, events_tsv, "Nback", {"N0_BLOCK_START": ("N0", 60.0),
                                                      "N2_BLOCK_START": ("N2", 60.0)})
    e = EEGPro(raw, stim=stim)
"""

import re
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from ..constants import MAX_DRIFT, N_OFFSETS, TOL


def name_events(raw: mne.io.BaseRaw):
    """Name raw's events (annotations without a duration) by the event alone, in
    place: ANT Neuro's "0/TIMER_ONSET###Sustained Attention Triggers" becomes
    "TIMER_ONSET" (the stream is the task, which a cut task holds alone)."""
    ann = raw.annotations
    names = [
        re.match(r"^(?:\d+/)?(.*?)(?:###.*)?$", d).group(1)
        if length == 0 and not d.lower().startswith(("bad", "edge"))
        else d
        for d, length in zip(ann.description, ann.duration)
    ]
    raw.set_annotations(
        mne.Annotations(
            ann.onset, ann.duration, names, orig_time=ann.orig_time, ch_names=ann.ch_names
        )
    )


def read_markers(
    vhdr: Path | str, description: str = "Stimulus/s0"
) -> tuple[np.ndarray, pd.DataFrame]:
    """The EEG's trigger markers (s), and its segments: start and end (s) and the
    wall-clock start.

    A BrainVision recording is three files: the .vhdr header names the .eeg (the
    signal, DataFile=) and the .vmrk (the markers, MarkerFile=). MNE reads the markers
    from the .vmrk through the header; the segments' clock times are read from it here."""
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="error")
    markers = np.array(
        [t for t, d in zip(raw.annotations.onset, raw.annotations.description) if d == description]
    )

    # the .vmrk the header names, then its "Mk<n>=New Segment,,<sample>,1,0,<yyyymmddhhmmssuuuuuu>"
    header = Path(vhdr).read_text(errors="replace").splitlines()
    name = next(
        (line.split("=", 1)[1].strip() for line in header if line.startswith("MarkerFile=")), None
    )
    vmrk = (
        (Path(vhdr).parent / name if name else Path(vhdr).with_suffix(".vmrk"))
        .read_text(errors="replace")
        .splitlines()
    )
    fields = [line.split(",") for line in vmrk if "=New Segment," in line] or [["", "", "1"]]
    start = np.array([(int(f[2]) - 1) / raw.info["sfreq"] for f in fields])
    clock = [
        pd.to_datetime(f[5][:14], format="%Y%m%d%H%M%S") if len(f) > 5 and f[5].strip() else pd.NaT
        for f in fields
    ]
    segments = pd.DataFrame(
        {"start": start, "end": np.r_[start[1:], raw.times[-1]], "clock": clock},
        index=pd.RangeIndex(1, len(start) + 1, name="segment"),
    )
    return markers, segments


@dataclass
class Alignment:
    """Trigger i_trigger[k] lands on marker i_marker[k], at offset + drift * t."""

    offset: float
    drift: float
    i_trigger: np.ndarray
    i_marker: np.ndarray
    residual: np.ndarray  # s, each pair's distance from the fitted line
    margin: int = 0  # pairs ahead of the best alignment at any other offset

    def __len__(self):
        return len(self.i_trigger)


def _offsets(triggers: np.ndarray, markers: np.ndarray, tol: float, n: int) -> list[float]:
    """The n offsets, at least 2 * tol apart, with the most (marker - trigger) differences
    within a 2 * tol window."""
    d = np.sort((markers[:, None] - triggers[None, :]).ravel())
    count = np.searchsorted(d, d + 2 * tol, side="right") - np.arange(len(d))
    offsets = []
    for i in np.argsort(-count, kind="stable"):
        center = float(np.median(d[i : i + count[i]]))
        if all(abs(center - o) > 2 * tol for o in offsets):
            offsets.append(center)
            if len(offsets) == n:
                break
    return offsets


def _pair(
    triggers: np.ndarray, markers: np.ndarray, offset: float, drift: float, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs within tol of the line offset + drift * t, closest pairs first,
    then put in time order. `markers` must be sorted."""
    predicted = triggers + offset + drift * triggers
    lo = np.searchsorted(markers, predicted - tol, side="left")
    hi = np.searchsorted(markers, predicted + tol, side="right")
    i = np.repeat(np.arange(len(triggers)), hi - lo)
    j = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(i) else np.array([], int)
    trigger_used, marker_used = np.zeros(len(triggers), bool), np.zeros(len(markers), bool)
    keep = []
    for k in np.argsort(np.abs(markers[j] - predicted[i]), kind="stable"):
        if not trigger_used[i[k]] and not marker_used[j[k]]:
            trigger_used[i[k]] = marker_used[j[k]] = True
            keep.append(k)
    # both sides are in time order, so are their pairs: two triggers a few ms apart (closer
    # than the jitter) are paired in their order, not by whichever is closer
    keep = np.array(keep, int)
    return np.sort(i[keep]), np.sort(j[keep])


def _refine(
    triggers: np.ndarray, markers: np.ndarray, offset: float, tol: float, max_drift: float
) -> Alignment:
    """Pair at one offset, then fit the drift and pair again, until the pairs are stable."""
    drift = 0.0
    i, j = _pair(triggers, markers, offset, drift, tol)
    for _ in range(5):
        if len(i) < 3:
            break
        new_drift, new_offset = np.polyfit(triggers[i], markers[j] - triggers[i], 1)
        if abs(new_drift) > max_drift:
            new_drift, new_offset = 0.0, float(np.median(markers[j] - triggers[i]))
        i_new, j_new = _pair(triggers, markers, new_offset, new_drift, tol)
        if len(i_new) < len(i):
            break
        stable = np.array_equal(i_new, i) and np.array_equal(j_new, j)
        offset, drift, i, j = new_offset, new_drift, i_new, j_new
        if stable:
            break
    return Alignment(offset, drift, i, j, markers[j] - triggers[i] * (1 + drift) - offset)


def align(
    triggers: np.ndarray,
    markers: np.ndarray,
    tol: float = TOL,
    max_drift: float = MAX_DRIFT,
    n_offsets: int = N_OFFSETS,
) -> Alignment | None:
    """Align one task's trigger times (fNIRS, s) with a set of sorted EEG marker times."""
    if len(triggers) == 0 or len(markers) == 0:
        return None
    fits = sorted(
        (
            _refine(triggers, markers, o, tol, max_drift)
            for o in _offsets(triggers, markers, tol, n_offsets)
        ),
        key=lambda a: (len(a), -np.abs(a.residual).max(initial=0)),
        reverse=True,
    )
    best = fits[0]
    others = [len(a) for a in fits[1:] if abs(a.offset - best.offset) > 2 * tol]
    best.margin = len(best) - max(others, default=0)
    return best


def map_events(
    markers: np.ndarray,
    segments: pd.DataFrame,
    tasks: dict[str, pd.DataFrame],
    tol: float = TOL,
    min_frac: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give every EEG marker its task and event.

    tasks:    {task name: its fNIRS stim table (onset, trial_type)}
    min_frac: share of a task's triggers that must land on markers (at least 2)
    returns:  events, one row per marker (onset in the EEG, trial_type, task, segment,
              fnirs_onset, residual_ms, status: matched or unmatched), and a summary, one
              row per match, per segment with unmatched markers, and per task not found.
    """
    markers = np.sort(np.asarray(markers, float))
    seg_of = segments.index.values[
        np.clip(
            np.searchsorted(segments["start"].values, markers, side="right") - 1,
            0,
            len(segments) - 1,
        )
    ]
    stim = {
        task: s.sort_values("onset", kind="stable").reset_index(drop=True)
        for task, s in tasks.items()
    }
    free = np.ones(len(markers), bool)

    events = pd.DataFrame(
        {
            "onset": markers,
            "duration": 0.0,
            "trial_type": "unknown",
            "task": None,
            "segment": seg_of,
            "fnirs_onset": np.nan,
            "residual_ms": np.nan,
            "status": "unmatched",
        }
    )
    summary = []

    cache = {}  # (task, segment) -> (marker indices, alignment), until the segment changes

    def fit(task, k):
        if (task, k) not in cache:
            idx = np.flatnonzero(free & (seg_of == k))
            cache[task, k] = idx, align(stim[task]["onset"].to_numpy(), markers[idx], tol)
        return cache[task, k]

    # 3 · tasks, the best-supported alignment first
    remaining = list(stim)
    while remaining:
        fits = [(task, k, *fit(task, k)) for task in remaining for k in segments.index]
        fits = [
            f for f in fits if f[3] is not None and len(f[3]) >= max(2, min_frac * len(stim[f[0]]))
        ]
        if not fits:
            break
        task, k, idx, a = max(fits, key=lambda f: (len(f[3]), -np.abs(f[3].residual).max()))
        remaining.remove(task)
        rivals = [f[1] for f in fits if f[0] == task and f[1] != k and len(f[3]) == len(a)]
        if a.margin == 0 or rivals:
            where = f"segments {sorted([k] + rivals)}" if rivals else f"two offsets in segment {k}"
            summary.append(
                {
                    "task": task,
                    "status": "ambiguous",
                    "paired": len(a),
                    "triggers": len(stim[task]),
                    "closest": f"{len(a)} pairs at {where}",
                }
            )
            continue
        rows = idx[a.i_marker]
        s = stim[task].iloc[a.i_trigger]
        events.loc[rows, "trial_type"] = s["trial_type"].values
        events.loc[rows, "task"] = task
        events.loc[rows, "status"] = "matched"
        events.loc[rows, "fnirs_onset"] = s["onset"].values
        events.loc[rows, "residual_ms"] = a.residual * 1e3
        free[rows] = False
        cache = {key: v for key, v in cache.items() if key[1] != k}
        summary.append(
            {
                "segment": k,
                "task": task,
                "status": "matched",
                "paired": len(a),
                "triggers": len(stim[task]),
                "offset (s)": a.offset,
                "drift (ms/min)": a.drift * 60e3,
                "max dev (ms)": np.abs(a.residual).max() * 1e3,
                "margin": a.margin,
            }
        )

    # 4 · leftovers: reported with the tasks they come closest to, not labelled
    for k in segments.index:
        idx = np.flatnonzero(free & (seg_of == k))
        if len(idx) == 0:
            continue
        closest = sorted(
            (
                (len(a), task)
                for task in stim
                if (a := align(stim[task]["onset"].to_numpy(), markers[idx], tol)) is not None
            ),
            reverse=True,
        )
        summary.append(
            {
                "segment": k,
                "status": "unmatched",
                "paired": 0,
                "triggers": len(idx),
                "closest": ", ".join(f"{task} {n}/{len(idx)}" for n, task in closest[:3]),
            }
        )

    for task in remaining:
        summary.append({"task": task, "status": "not found", "triggers": len(stim[task])})

    columns = [
        "segment",
        "task",
        "status",
        "paired",
        "triggers",
        "offset (s)",
        "drift (ms/min)",
        "max dev (ms)",
        "margin",
        "closest",
    ]
    summary = pd.DataFrame(summary).reindex(columns=columns)
    summary = (
        segments.assign(
            markers=events.groupby("segment").size().reindex(segments.index, fill_value=0)
        )
        .reset_index()
        .merge(summary, on="segment", how="outer")
        .sort_values(["segment", "paired"], ascending=[True, False], na_position="last")
        .reset_index(drop=True)
    )
    return events, summary


def read_task(
    vhdr: Path | str,
    events: pd.DataFrame | Path | str,
    task: str,
    blocks: dict,
    sfreq: float | None = None,
) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """One task's EEG and its blocks, the input EEGPro takes: EEGPro(raw, stim=stim).

    The EEG is cut to the task's segment (the data jumps where a segment starts), loaded,
    and cleared of its markers. The block onsets count from the cut's first sample.

    events: the events map_events returns, or their saved .tsv
    blocks: {start event: (block name, duration in s, or the event that ends the block)},
            e.g. {"N0_BLOCK_START": ("N0", 60.0)} or {"RS_START": ("rest", "RS_END")}
    sfreq:  resample to this rate (e.g. 250 Hz), if given
    """
    if not isinstance(events, pd.DataFrame):
        events = pd.read_csv(events, sep="\t")
    ev = events[(events["task"] == task) & (events["status"] == "matched")].sort_values("onset")
    if ev.empty:
        raise ValueError(
            f"no matched events for task {task!r}; "
            f"tasks: {sorted(events['task'].dropna().unique())}"
        )
    if ev["segment"].nunique() > 1:
        raise ValueError(f"task {task!r} spans segments {sorted(ev['segment'].unique())}")

    _, segments = read_markers(vhdr)
    seg = segments.loc[int(ev["segment"].iloc[0])]
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="error")
    raw = raw.crop(seg["start"], seg["end"], include_tmax=False).load_data(verbose="error")
    raw.set_annotations(None)
    if sfreq:
        raw.resample(sfreq, verbose="error")

    rows = []
    for start_event, (name, end) in blocks.items():
        for onset in ev.loc[ev["trial_type"] == start_event, "onset"]:
            if isinstance(end, str):
                after = ev.loc[(ev["trial_type"] == end) & (ev["onset"] > onset), "onset"]
                if after.empty:
                    raise ValueError(f"{start_event} at {onset:.1f} s has no {end} after it")
                duration = after.iloc[0] - onset
            else:
                duration = float(end)
            rows.append({"onset": onset - seg["start"], "duration": duration, "trial_type": name})
    if not rows:
        raise ValueError(
            f"none of {list(blocks)} in task {task!r}; its events: "
            f"{sorted(ev['trial_type'].unique())}"
        )
    stim = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    return raw, stim
