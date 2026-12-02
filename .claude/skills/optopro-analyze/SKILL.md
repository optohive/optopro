---
name: optopro-analyze
description: Statistics on processed optopro pipelines, and testing a pipeline against a known answer (ground truth). Use when the user asks whether a channel or region responds, to compare tasks, recordings or groups, for t, p or q values, significance, group analysis, regions, fNIRS-EEG correlation, or to validate or compare processing methods on injected activations.
---

# Analyse with optopro

On processed pipelines (optopro-process skill). Every `statistics()` returns a table per
channel, electrode or region: t, p, and q (column `q (FDR)`: p corrected for the
false-discovery rate across the rows). Significant is q < 0.05, not p.

## Which call, which test

The object decides the test, through what one value is:

| object | call | one value is | test |
|---|---|---|---|
| `fNIRSPro`, `EEGPro` | `o.statistics("task")` | a block / 2 s segment | one-sample against 0 |
| `fNIRSPro`, `EEGPro` | `o.statistics("task", compare="other")` | a block / segment | Welch |
| `fNIRSPro` | `o.statistics("task", compare=other_pipeline)` | a block | Welch |
| `fNIRSPro` after `glm()` | `o.statistics("task")` | the GLM's fit (`beta=False`: the blocks) | t on the GLM's contrast |
| `GroupPro` (fNIRS) | `g.statistics("task", compare="control")` | a subject | paired |
| `GroupPro` | `g.statistics("task", compare=other_group)` | a subject | Welch |

EEG adds `band="alpha"` (blocks) or `window=(0.15, 0.25)` (events, in s).

```python
from optopro import GroupPro, Multimodal, REGIONS

both.statistics("Tap left", compare="Tap right")
both.statistics("Tap left", compare="Tap right", regions=REGIONS)   # fewer tests
group = GroupPro(subjects, name="controls")       # subjects: {name: pipeline}, one recipe
group.caps; group.coverage()                      # which cap each wears; who kept what
group.statistics("task", compare="control")
m = Multimodal(fnirs=group_fnirs, eeg=group_eeg)
m.correlation("task", compare="control", band="theta")      # across subjects
```

## What to say with the numbers

- **One recording's blocks are not independent subjects:** a significant channel in one
  recording describes that recording. For a study, test across subjects with `GroupPro`.
- **Regions** (`regions=REGIONS`, or the study's own, lists of 10-10 electrodes) for a
  hypothesis about an area, and across cap sizes: per-channel group tests need one cap
  (`group.caps`), since the same optode name lies elsewhere on another size.
- **Report** the test, n (blocks or subjects), t, q, and the direction; HbO and HbR
  both. HbR is a few times smaller and often misses significance where HbO reaches it.
- **Do not** try several methods or thresholds and report the one that is significant.
  Fix the processing first (the quality checks, then SCR and the GLM), then test once.
- Known result to check a setup against: on `data/fnirs/finger_tapping_1.snirf`, SCR then the
  GLM (`o.filter("conc", o.suggest_filter(tasks))`), left against right tapping is significant on
  a few channels per channel test (q < 0.05): `SR...` with t > 0, `SL...` with t < 0.

Formulas, assumptions and worked examples: STATISTICS.md, `tutorial/tutorial_Statistics.ipynb`.

## Ground truth: does a pipeline find a known response? (experimental)

Adds a response of known place and size to a real recording, then scores a pipeline on
finding it. For comparing methods or settings, not for analysing a study.

```python
from optopro import fNIRSPro, read_snirf
from optopro.extras.sensitivity import head_sensitivity
from optopro.extras.ground_truth import (inject_activation, played_backwards, recovery,
                                            scalp_map, synthetic_blocks)

rec = played_backwards(read_snirf("recording.snirf")[0])    # real noise, no real responses
sens = head_sensitivity(rec, "cap.sensitivity.nc")          # read if the file exists
blocks = synthetic_blocks(rec, n=10, seed=1)
injected, truth = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15,
                                    scalp_uM=0.15, scalp_map=scalp_map(sens))
scr = fNIRSPro(injected).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5)).scr()
table, summary = recovery(scr, truth)       # hit rate, false alarms, amplitude found, AUC
```

To compare methods, `benchmark(rec, sens, {"SCR": lambda r: ..., "GLM": ...})` (from
`ground_truth`) runs each on the same 20 injections per size and 10 nulls, one row each.

- **The simulation needs a GPU (OpenCL),** about 30 minutes per cap size and layout.
  Ask before starting it. The test cap's is shipped:
  `data/mc/motor_cortex_cap.sensitivity.nc.gz`; a simulation fits only recordings
  with the same cap size and layout (it refuses others).
- **`shape="blob"`** in `inject_activation` makes the response a Gaussian along the cortex instead of
  a flat patch. **Motion:** `add_motion_artifacts(rec)` adds known spikes and steps, and
  `artifact_removal(clean, dirty, fixed)` scores what a step (e.g. `tddr()`) removed, against the
  recording processed without them.
- **Only a sensitivity simulated on our standard head works,** `head_sensitivity`'s; cedalion's
  precomputed ones (e.g. NN22) are refused.
- **One injection says little:** repeat over places and seeds, as the tutorial does (20),
  and give found, false and size together; a method that finds more often also raises
  more false alarms.
- It is one head model and one recording's noise: the order of methods may differ elsewhere.

## Where a response lies: DOT (experimental)

`o.plot_dot(task, sensitivity="cap.sensitivity.nc")` draws an image of the response on the
standard brain, `o.dot(...)` returns it (`image.attrs["peak"]`: its place and the nearest
10-10 position); `compare=True` draws the map without DOT above it. After `scr()` or `glm()` only: scalp left in the channels appears as brain.
Report the place from it, never amounts or significance: those come from `activation` and
`statistics`.

More: EXTRAS.md ("Ground truth", "DOT"), `tutorial/experimental/tutorial_DOT.ipynb`.
