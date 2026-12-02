---
name: optopro-load
description: Load fNIRS (SNIRF) or EEG recordings with optopro and get their blocks or events into the form the pipelines need. Use when the user wants to read, open, inspect or import a recording, a session with several tasks, triggers, markers, a trigger log or an events file, or gets an error about `stim`, blocks or trial types.
---

# Load a recording with optopro

If `import optopro` fails, use the optopro-install skill first. Never copy a
participant's recording into the repository: read it from where it is.

## fNIRS: SNIRF

```python
from optopro import read_snirf, check_stim

rec = read_snirf("recording.snirf")[0]     # a list: one Recording per measurement in the file
rec["amp"]                                 # raw light: (channel, wavelength, time)
rec.stim                                   # the blocks, see below
```

Test data: `data/fnirs/finger_tapping_1.snirf` in
the repository (blocks "Tap left", "Tap right", "Rest").

## EEG: any format MNE reads, and ANT Neuro's .cnt

```python
from optopro import read_eeg, inspect_eeg, eeg_triggers, split_tasks

inspect_eeg("session.cnt")                 # what the files hold, without loading the signal
raw = read_eeg("session.cnt")              # an MNE Raw; says which companion files it found
eeg_triggers(raw)                          # the named triggers: event and stream
```

A session with several tasks: cut it into one Raw per task, the triggers made blocks:

```python
parts = split_tasks(raw, sfreq=250,
                    blocks={"N0_BLOCK_START": ("0-back", 60.0),    # start event: (block,
                            "RS_START": ("rest", "RS_END")})       #   seconds or end event)
```

## The blocks: one table, in exactly this form

```
     onset  duration  value   trial_type
0   44.020      15.0    1.0  TempCompOff
```

`onset` and `duration` in seconds from the recording's start, `value` normally 1.0,
`trial_type` the condition. For fNIRS it is `rec.stim`, for EEG `EEGPro(raw, stim=table)`
or the file's own annotations. Annotations with a duration are blocks, without one events
(event-related EEG).

Where it comes from; do not guess it, the protocol decides, so ask the user for the
block length and the condition names if the files do not say:

- **Already in the file:** `read_snirf` fills `rec.stim`. Look at it first:
  `rec.stim.groupby("trial_type").agg(n=("onset", "size"), duration=("duration", "median"))`.
- **Event markers** (one per block start): keep the starts, set `duration` from the
  protocol, `trial_type` from the marker's name.
- **A NIRx/LSL trigger log:** `read_trigger_log(path, rec, blocks={"CALIB_BLOCK": "letters"})`.
- **A BIDS events file:** `pd.read_csv(path, sep="\t")`, add `value = 1.0`.

Then check it: `check_stim(table)` returns it, or says what is wrong and what is needed;
both pipelines run it too.

## Before processing, tell the user

The number of channels and wavelengths, the sampling rate and length, and per condition
the number of blocks and their duration. Few blocks (under about 6 per condition) can
only show large responses: say so.

More: README.md, "Your own recordings" and "EEG: EEGPro"; the docstrings in
`optopro/io.py`.
