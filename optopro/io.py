"""Reading recordings, and their stimulus/event annotations, from the formats they
arrive in."""

import shutil
import tempfile
from pathlib import Path

import mne
import contextlib

import numpy as np
import pandas as pd

import optopro._cedalion.io  # noqa: F401  (makes cedalion.io reachable)
from optopro import _cedalion as cedalion
from optopro._cedalion.dataclasses.recording import Recording
from .constants import STIM_COLUMNS, STIM_EXAMPLE, STIM_FROM_MARKERS


def _no_snirf_log():
    """The snirf package logs every read to a file pysnirf2.log, in the working folder
    where it cannot write next to itself: stop that, and remove the file if it is empty."""
    import logging
    import os

    logger = logging.getLogger("pysnirf2")
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
            with contextlib.suppress(OSError):
                if (
                    os.path.getsize(handler.baseFilename) == 0
                    or os.path.dirname(handler.baseFilename) == os.getcwd()
                ):
                    os.remove(handler.baseFilename)


_no_snirf_log()


def read_snirf(path, **options) -> list[Recording]:
    """The recordings in a SNIRF file (cedalion.io.read_snirf), also where the file
    lacks the .snirf extension, which the SNIRF reader would otherwise add to the
    name it opens: such a file is read through a temporary link that has it. The aux
    signals' columns are named after the optode each sits on where the file says so
    (positionLabels: OptoHive's IMUs, one per optode, e.g. "L12"), numbered otherwise."""
    path = Path(path)
    if path.suffix.lower() == ".snirf":
        return _aux_labelled(cedalion.io.read_snirf(path, **options), path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    with tempfile.TemporaryDirectory() as folder:
        link = Path(folder) / f"{path.name}.snirf"
        try:
            link.symlink_to(path.resolve())
        except OSError:  # Windows, without the right to make links
            shutil.copy(path, link)
        return _aux_labelled(cedalion.io.read_snirf(link, **options), path)


def _aux_labelled(recordings: list[Recording], path: Path) -> list[Recording]:
    """The recordings with each aux signal's columns named by the file's positionLabels."""
    import h5py

    def text(value) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    with h5py.File(path, "r") as f:
        # shortcut: the recordings in the order of their nirs groups' names, as cedalion
        # reads them; a file with several recordings is not tested
        groups = sorted(k for k in f if k.startswith("nirs"))
        for rec, group in zip(recordings, groups):
            for block in f[group].values():
                if "positionLabels" not in block or "name" not in block:
                    continue
                aux = rec.aux_ts.get(text(block["name"][()]))
                labels = [text(x) for x in block["positionLabels"][()]]
                if aux is not None and aux.sizes.get("aux_channel") == len(labels):
                    rec.aux_ts[text(block["name"][()])] = aux.assign_coords(aux_channel=labels)
    return recordings


def read_eeg(path, report: bool = True, **options) -> mne.io.BaseRaw:
    """An EEG recording, in any format MNE reads, as an MNE Raw for EEGPro:

        raw = read_eeg("session.cnt")               # ANT Neuro (eego)
        raw = read_eeg("session.vhdr")              # BrainVision; also .edf, .bdf, .fif, ...
        e = EEGPro(raw, stim=blocks)

    mne.io.read_raw picks the reader by the extension, but takes every .cnt for
    Neuroscan's format; ANT Neuro writes .cnt files too (a RIFF file), which are read
    with mne.io.read_raw_ant instead. ANT files need the package antio.

    Some formats are several files, of which only one is named here; the reader finds
    the others beside it, by the same name:
      ANT Neuro:   .cnt the signal, .evt the triggers' names, .seg the pauses (without
                   it, every trigger after the first pause is placed too late)
      BrainVision: .vhdr the header, .eeg the signal, .vmrk the markers
    report: print what was read, these files included, and which of them are missing.
    options: passed on to the reader, e.g. preload=True; by default only the header is
        read, the data once it is used (EEGPro loads it).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    options.setdefault("verbose", "error")
    ant = path.suffix.lower() == ".cnt" and path.open("rb").read(4) in (b"RIFF", b"RF64")
    if ant:
        try:
            raw = mne.io.read_raw_ant(path, **options)
        except ImportError as error:
            raise ImportError(
                "ANT Neuro files need the package antio: pip install antio"
            ) from error
    else:
        raw = mne.io.read_raw(path, **options)
    if report:
        _report(path, raw, "ANT Neuro" if ant else type(raw).__name__.removeprefix("Raw"))
    return raw


def _companions(path: Path, kind: str) -> list[tuple[Path, str, str]]:
    """The files read along with `path`: (file, what it holds, what is lost without it)."""
    if kind == "ANT Neuro":
        return [
            (path.with_suffix(".evt"), "the triggers' names", "the triggers are unnamed (0000)"),
            (
                path.with_suffix(".seg"),
                "the pauses",
                "the triggers after the first pause are placed too late, those beyond the end lost",
            ),
        ]
    if path.suffix.lower() == ".vhdr":
        header = dict(
            line.split("=", 1)
            for line in path.read_text(errors="replace").splitlines()
            if "=" in line and not line.startswith(";")
        )
        return [
            (
                path.parent / header.get("DataFile", path.stem + ".eeg").strip(),
                "the signal",
                "no data",
            ),
            (
                path.parent / header.get("MarkerFile", path.stem + ".vmrk").strip(),
                "the markers",
                "no markers",
            ),
        ]
    return []


def _report(path: Path, raw: mne.io.BaseRaw, kind: str):
    """What read_eeg read: the file, the ones read along with it, the recording."""
    print(
        f"{path.name}  ({kind}): {len(raw.ch_names)} channels, "
        f"{raw.info['sfreq']:g} Hz, {raw.times[-1] / 60:.1f} min, "
        f"{len(raw.annotations)} annotations"
    )
    for companion, holds, lost in _companions(path, kind):
        if companion.is_file():
            detail = ""
            if companion.suffix.lower() == ".seg":
                count = companion.read_text(errors="replace").split("=", 1)[-1].split()[0]
                detail = f", {count} segments"
            print(f"  + {companion.name}  {holds}{detail}")
        else:
            print(f"  - {companion.name}  missing: {lost}")


def inspect_eeg(path) -> "EEGFiles":
    """What an EEG recording's files hold, without loading the signal: in Jupyter three
    tables, also as .recording, .segments and .triggers.

        inspect_eeg("sub-001/ses-01/eeg_1/session.cnt")

    recording: format, electrodes, sampling rate, length, start, and the files read.
    segments: from ANT's .seg, the parts the recording was paused between (e.g. for
        impedance checks): each one's clock start (UTC), where it starts in the
        recording, its length, and the pause before it. Empty for other formats.
    triggers: per stream and event (see eeg_triggers): how many, first and last onset
        in seconds from the recording's start. From ANT's .evt; without it the .cnt's
        bare trigger codes.
    """
    path = Path(path)
    raw = read_eeg(path, report=False)
    kind = "ANT Neuro" if type(raw).__name__ == "RawANT" else type(raw).__name__.removeprefix("Raw")
    start = raw.info["meas_date"]
    files = [f"{path.name} ({path.stat().st_size / 1e6:.0f} MB)"] + [
        f"{c.name} ({holds})" if c.is_file() else f"{c.name}: missing, {lost}"
        for c, holds, lost in _companions(path, kind)
    ]
    recording = pd.Series(
        {
            "format": kind,
            "electrodes": f"{len(raw.ch_names)}: {', '.join(raw.ch_names)}",
            "sampling rate": f"{raw.info['sfreq']:g} Hz",
            "length": f"{raw.n_times} samples, {raw.times[-1] / 60:.1f} min",
            "start (UTC)": start.strftime("%Y-%m-%d %H:%M:%S") if start else "unknown",
            "files": "\n".join(files),
        },
        name=path.name,
    )

    seg = path.with_suffix(".seg")
    segments = pd.DataFrame()
    if kind == "ANT Neuro" and seg.is_file():
        rows = [
            line.split()
            for line in seg.read_text(errors="replace").splitlines()[1:]
            if line.strip()
        ]
        clock = [
            pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(r[0])) for r in rows
        ]  # OLE date: whole seconds, then the fraction
        clock = [c.round("s") + pd.Timedelta(seconds=float(r[1])) for c, r in zip(clock, rows)]
        samples = [int(r[2]) for r in rows]
        samples = [raw.n_times - sum(samples)] + samples  # the first: the rest
        clock = [pd.Timestamp(start).tz_localize(None) if start else pd.NaT] + clock
        sfreq = raw.info["sfreq"]
        at = np.cumsum([0] + samples[:-1]) / sfreq
        length = np.array(samples) / sfreq
        pause = [np.nan] + [
            (clock[k] - clock[k - 1]).total_seconds() - length[k - 1] for k in range(1, len(clock))
        ]
        segments = pd.DataFrame(
            {
                "clock start (UTC)": [
                    c.strftime("%H:%M:%S.%f")[:-3] if pd.notna(c) else "" for c in clock
                ],
                "start in recording (s)": at.round(1),
                "length (s)": length.round(1),
                "pause before (s)": np.round(pause, 1),
            },
            index=pd.RangeIndex(1, len(samples) + 1, name="segment"),
        )

    triggers = eeg_triggers(raw)
    triggers = (
        triggers.assign(stream=triggers["stream"].fillna("-"))
        .groupby(["stream", "event"], sort=False)["onset"]
        .agg(count="count", first_s="min", last_s="max")
        .round(1)
    )
    return EEGFiles(recording, segments, triggers)


class EEGFiles:
    """inspect_eeg's result: .recording (a Series), .segments and .triggers (tables)."""

    def __init__(self, recording: pd.Series, segments: pd.DataFrame, triggers: pd.DataFrame):
        self.recording, self.segments, self.triggers = recording, segments, triggers

    def _parts(self):
        return [
            ("Segments: the parts the recording was paused between", self.segments),
            ("Triggers, per stream and event", self.triggers),
        ]

    def _repr_html_(self):
        rows = "".join(
            f"<tr><th style='text-align:left'>{k}</th>"
            f"<td style='text-align:left'>{str(v).replace(chr(10), '<br>')}</td></tr>"
            for k, v in self.recording.items()
        )
        return f"<h4>Recording</h4><table>{rows}</table>" + "".join(
            f"<h4>{title}</h4>" + (table.to_html() if not table.empty else "<p>none</p>")
            for title, table in self._parts()
        )

    def __repr__(self):
        width = max(map(len, self.recording.index))
        head = "\n".join(
            f"{k:<{width}}  " + str(v).replace("\n", "\n" + " " * (width + 2))
            for k, v in self.recording.items()
        )
        return (
            "Recording\n"
            + head
            + "".join(
                f"\n\n{title}\n{table.to_string() if not table.empty else 'none'}"
                for title, table in self._parts()
            )
        )


def annotation_onsets(raw: mne.io.BaseRaw) -> np.ndarray:
    """raw's annotations' onsets in seconds from its first sample. MNE keeps them from the
    recording's start (or its date), which differs once raw is cropped (first_time)."""
    return raw.annotations.onset - raw.first_time


def from_first_sample(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """raw, or, for a cropped recording without a measurement date, the same data starting
    at time 0. MNE handles that case unevenly: it returns the annotations' onsets from the
    recording's start but takes them from the first sample when they are set, and adds the
    start twice when it cuts blocks into segments (events_from_annotations with
    chunk_duration), so the segments would come from elsewhere in the data."""
    if raw.info["meas_date"] is not None or not raw.first_time:
        return raw
    ann = raw.annotations
    new = mne.io.RawArray(raw.get_data(), raw.info, verbose="error")
    new.set_annotations(
        mne.Annotations(
            ann.onset - raw.first_time, ann.duration, ann.description, ch_names=ann.ch_names
        )
    )
    return new


def eeg_triggers(raw: mne.io.BaseRaw) -> pd.DataFrame:
    """raw's annotations as a table: onset (s from the first sample), event and stream.

    ANT Neuro's recordings name each trigger "<code>/<event>###<stream>", the stream
    being the task that sent it (e.g. "0/N0_BLOCK_START###N-back Triggers"); these are
    split into event and stream. Annotations named otherwise keep their name as the
    event, without a stream (e.g. "impedance").

        triggers = eeg_triggers(raw)
        triggers[triggers["stream"] == "N-back Triggers"]
    """
    ann = raw.annotations
    onset = annotation_onsets(raw)
    table = pd.DataFrame({"onset": onset, "duration": ann.duration, "description": ann.description})
    parts = table["description"].str.extract(r"^(?:\d+/)?(?P<event>.*?)(?:###(?P<stream>.*))?$")
    return table.join(parts)[["onset", "duration", "event", "stream", "description"]]


def split_tasks(
    raw: mne.io.BaseRaw,
    blocks: dict | None = None,
    margin_s: float = 10.0,
    sfreq: float | None = None,
    restart: str | None = "Experiment_START",
    report: bool = True,
) -> dict[str, mne.io.BaseRaw]:
    """A session's EEG cut into its tasks, one Raw per trigger stream (see eeg_triggers),
    in the order they were recorded; with `blocks`, each ready for EEGPro:

        parts = split_tasks(read_eeg("session.cnt"), sfreq=250,
                            blocks={"N0_BLOCK_START": ("0-back", 60.0),
                                    "N2_BLOCK_START": ("2-back", 60.0),
                                    "RS_START": ("rest", "RS_END")})
        e = EEGPro(parts["N-back Triggers"])        # its blocks: 0-back, 2-back

    Each task runs from its first trigger to its last, with margin_s on either side
    (within the recording); its time starts at 0. The cutting is MNE's
    (Raw.crop_by_annotations); MNE has no notion of a stream, so the spans are built here.

    blocks: {start event: (block name, duration in s, or the event that ends it)}. In a
        task with any of these events, its triggers become its blocks: annotations with
        a name and a duration, which EEGPro takes as they are. Tasks without them keep
        their own triggers (eeg_triggers lists them).
    restart: the event that starts a task's run. A task started more than once was
        restarted; only the blocks of its last run are kept. None keeps them all.
    sfreq: resample every task to this rate (e.g. 250 Hz), which also loads it.
    report: print each task's span, length, and its triggers or blocks.
    """
    triggers = eeg_triggers(raw)
    streams = triggers.dropna(subset=["stream"])
    if streams.empty:
        raise ValueError(
            "the triggers name no stream (<event>###<stream>), as ANT Neuro's "
            "exports do; for a recording whose markers are anonymous, see "
            "map_events and read_task"
        )
    spans = streams.groupby("stream")["onset"].agg(["min", "max", "count"])
    start = np.maximum(spans["min"] - margin_s, 0.0)
    end = np.minimum(spans["max"] + margin_s, raw.times[-1])
    tasks = mne.Annotations(
        start + raw.first_time, end - start, spans.index, orig_time=raw.annotations.orig_time
    )
    # MNE sorts annotations by onset, so the pieces come in time order: pair them by
    # the names in that order, not by spans' (alphabetical) one
    parts = {}
    for name, part in zip(tasks.description, raw.crop_by_annotations(tasks, verbose="error")):
        part = from_first_sample(part)
        bad = np.array(
            [d.lower().startswith(("bad", "edge")) for d in part.annotations.description],
            dtype=bool,
        )
        own = eeg_triggers(part)["stream"].eq(name).to_numpy()
        part.set_annotations(part.annotations[own | bad])
        found = _blocks(eeg_triggers(part), blocks or {}, restart, part.times[-1])
        if found is not None:
            table, runs = found
            part.set_annotations(
                mne.Annotations(
                    table["onset"] + part.first_time,
                    table["duration"],
                    table["trial_type"],
                    orig_time=part.annotations.orig_time,
                )
                + part.annotations[bad[own | bad]]
            )
        if sfreq is not None:
            part.load_data(verbose="error").resample(sfreq, verbose="error")
        parts[name] = part
        if report:
            line = (
                f"{name}: {float(start[name]):.0f}-{float(end[name]):.0f} s of the "
                f"session, {part.times[-1] / 60:.1f} min, "
            )
            if found is None:
                line += f"{spans.loc[name, 'count']} triggers"
            else:
                counts = table["trial_type"].value_counts(sort=False)
                line += "blocks " + ", ".join(f"{n} × {t}" for t, n in counts.items())
                if runs > 1:
                    line += f" (started {runs} times: the last run's)"
            print(line)
    return parts


def _blocks(triggers: pd.DataFrame, blocks: dict, restart: str | None, end_s: float):
    """One task's triggers as blocks (onset, duration, trial_type), and how many runs it
    had; None if none of its events starts a block."""
    if not triggers["event"].isin(blocks).any():
        return None
    runs = int((triggers["event"] == restart).sum()) if restart else 0
    if runs > 1:
        last = triggers.loc[triggers["event"] == restart, "onset"].max()
        triggers = triggers[triggers["onset"] >= last]
    rows = []
    for _, trigger in triggers[triggers["event"].isin(blocks)].iterrows():
        block, length = blocks[trigger["event"]]
        if isinstance(length, str):  # until the next end event
            ends = triggers.loc[
                (triggers["event"] == length) & (triggers["onset"] > trigger["onset"]), "onset"
            ]
            if ends.empty:
                print(
                    f"{trigger['event']} at {trigger['onset']:.1f} s has no {length} "
                    f"after it: left out"
                )
                continue
            length = float(ends.iloc[0]) - trigger["onset"]
        rows.append((trigger["onset"], min(length, end_s - trigger["onset"]), block))
    return pd.DataFrame(rows, columns=["onset", "duration", "trial_type"]), max(runs, 1)


def hms_to_seconds(timestamp: str) -> float:
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_trigger_log(path: Path, rec: Recording, blocks: dict) -> pd.DataFrame:
    """Raw NIRx/LSL trigger log (Timestamp/Event/Details columns). SOUND events
    are mapped to block trial_types via `blocks`, with onsets computed relative
    to rec's MeasurementDate. Returns cedalion's native stim schema."""
    log = pd.read_csv(path).query("Event == 'SOUND'").reset_index(drop=True)

    t0 = hms_to_seconds(rec.meta_data["MeasurementDate"].split()[1])
    onsets = log["Timestamp"].apply(hms_to_seconds) - t0
    df = pd.DataFrame(
        {
            "onset": onsets,
            "duration": onsets.shift(-1) - onsets,  # until the next event
            "trial_type": [
                next((name for prefix, name in blocks.items() if detail.startswith(prefix)), None)
                for detail in log["Details"]
            ],
        }
    ).dropna()

    trial_order = {c: i + 1 for i, c in enumerate(sorted(df["trial_type"].unique()))}
    df["value"] = df["trial_type"].map(trial_order)
    return df[["onset", "duration", "value", "trial_type"]]


def check_stim(
    stim,
    end_s: float | None = None,
    columns=STIM_COLUMNS,
    name: str = "rec.stim",
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Check that `stim` is a table of blocks, the form fNIRSPro and EEGPro take, and
    return it; raise a ValueError that says what is wrong and what is needed if not.

    The form: one row per block, as in constants.STIM_EXAMPLE (the error shows it too).

    onset: when the block starts, in seconds from the recording's start
    duration: how long it lasts, in seconds (more than 0: a block, not a marker)
    value: the block's height in the GLM's regressor, normally 1.0 (EEG ignores it)
    trial_type: the condition's name; blocks of one condition share it

    Recordings often carry event markers instead, e.g. a "N0_BLOCK_START" without a
    length, or one marker per trial. Those have to be turned into blocks first (see
    the error message, which shows how).

    end_s: the recording's length in seconds, to catch onsets beyond it (often
        milliseconds where seconds are needed).
    columns: the columns required; EEG does without value.
    allow_empty: whether no blocks at all is fine, e.g. for the quality steps, which
        do not need them.
    """

    def fail(problem: str, hint: str = ""):
        raise ValueError(
            f"{name} is not a table of blocks: {problem}\n\n"
            f"Needed: one row per block, onset and duration in seconds, e.g.\n\n"
            f"{STIM_EXAMPLE}\n\n"
            f"value is the block's height in the GLM's regressor, normally 1.0; "
            f"trial_type the condition." + (f"\n\n{hint}" if hint else "")
        )

    if not isinstance(stim, pd.DataFrame):
        fail(f"a {type(stim).__name__}, not a pandas DataFrame.")
    if len(stim) == 0:
        if allow_empty:
            return stim
        fail(f"it is empty. The responses and the GLM are built from blocks: set {name} to them.")
    missing = [c for c in columns if c not in stim.columns]
    if missing:
        fail(f"no column(s) {missing}; it has {list(stim.columns)}.")
    for column in ("onset", "duration"):
        values = pd.to_numeric(stim[column], errors="coerce")
        if values.isna().any():
            fail(f"{int(values.isna().sum())} {column} value(s) missing or not numbers.")

    markers = stim[stim["duration"] <= 0]
    if len(markers):
        counts = markers["trial_type"].value_counts()
        listed = ", ".join(f"{t} ({n})" for t, n in counts.head(6).items())
        fail(
            f"{len(markers)} row(s) with no duration, event markers rather than "
            f"blocks: {listed}{' ...' if len(counts) > 6 else ''}.",
            "Turn the markers into blocks first: keep the ones that start a block and "
            "give each its length. For markers named like N0_BLOCK_START, e.g.\n\n"
            f"{STIM_FROM_MARKERS}",
        )
    if (stim["onset"] < 0).any():
        fail(f"{int((stim['onset'] < 0).sum())} onset(s) before the recording's start.")
    if end_s is not None and (stim["onset"] > end_s).any():
        fail(
            f"{int((stim['onset'] > end_s).sum())} onset(s) after the recording's end "
            f"({end_s:.0f} s), up to {float(stim['onset'].max()):.0f}. Onsets in "
            f"milliseconds rather than seconds?"
        )
    return stim
