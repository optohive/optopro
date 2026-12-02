---
name: optopro-process
description: Process an fNIRS or EEG recording with optopro, from raw data to haemodynamic responses (HbO/HbR) or band power and ERPs. Use when the user wants to preprocess, clean, filter, remove motion or scalp signal, run the GLM or the ICA, look at what a step changed, or plot a response or a brain map.
---

# Process a recording with optopro

Load it first (optopro-load skill). Run step by step and read what each step prints
("dropped 3 channel(s): ..."): report it to the user, do not hide it.

## fNIRS: fNIRSPro

```python
from optopro import fNIRSPro, Params

o = fNIRSPro(rec, Params(subject_age=30)).interpolate().snr().cv().cardiac().sci().psp()   # ask for the subject's age
tasks = ["Tap left", "Tap right"]                 # the task conditions in rec.stim
band = o.suggest_filter(tasks)                    # the high-pass the design allows, no low-pass
both = o.copy().filter("conc", band).scr().glm(trial_types=tasks)
```

- **The quality checks** are `interpolate().snr().sci().psp()` with their defaults, the same
  for every recording; no `tddr()` unless the user asks (it also shrinks slow responses;
  `tddr(local=True)`, experimental, repairs only inside the motion windows cedalion's `id_motion`
  finds, but can leave a level shift after each). Do
  not tune parameters per recording: `GroupPro` refuses subjects whose recipes differ. Change
  them only if the user asks, and then for all recordings.
- **Scalp correction, the default: SCR then the GLM,** as above (high-pass only: the GLM's
  noise model needs the fast fluctuations; `suggest_filter` gives min(0.01 Hz, 1/(2T)), T one
  block plus its rest). Alternatives, each on its own `o.copy()`:
  `o.copy().filter("conc", o.suggest_filter(tasks, glm=False)).scr()` (seconds, a quick look,
  with a 0.5 Hz low-pass) or `o.copy().filter("conc", band).glm(tasks)`. One method per copy; a
  second is refused.
- **`trial_types` are the task conditions only:** the rest is the baseline.
- **Stages** `o.amp`, `o.od`, `o.conc`: steps on amp and od in any order (amp follows od),
  conc's last; changing a stage recomputes conc. Steps never change their input: `o.copy()` forks.
- **The GLM is the slow step:** 10 s on a 9-minute recording, about 2 minutes on 20 minutes
  with 100 channels.

Look at it (figures; in a script, save with matplotlib or `export_responses`):

```python
o.quality()                          # per channel: SNR, SCI, PSP
o.plot_montage()                     # in use, dropped (red), outside the distance bands (blue)
before = o.copy(); o.tddr(); o.plot_compare(before)        # what a step changed
both.plot_response("SL16DL15", "Tap right")            # one channel beside the brain map
o.plot_stage("conc", scheme="dark")   # every figure: scheme="light" (default) or "dark"
both.export_responses("responses.pdf", "Tap right")    # every channel, as a PDF
both.steps(); both.recipe            # how the result was made; rerun with .run(both.recipe)
```

If many channels are dropped, show `o.quality()` and the montage and let the user decide:
do not loosen thresholds silently. Much movement: `blissard()`, `glm(..., tcca=True)`
(slow; EXTRAS.md).

## EEG: EEGPro

```python
from optopro import EEGPro, EEGParams

e = EEGPro(raw, params=EEGParams(line_freq=50.0))     # 50 Hz mains in Europe, 60 in the US
e.filter((1, 45)).bad_channels().notch().reference()  # in this order
e.ica()                                               # eye, muscle and heart components
e.rejection()                                         # drops outlying segments
```

Optional `e.csd()` after the ICA. Then, by design (a method given the other design's name
says which to use instead):

- **Blocks** (annotations with a duration): band power in dB against another task,
  `e.plot_response("O1", "focus", band="alpha", baseline="rest")`, `e.plot_spectrum()`.
- **Events** (no duration): `e.label_events("TIMER_ONSET", conditions)`, then
  `e.plot_erp("Cz", "long", compare="short")`.

## Many subjects

The same code for every subject, in a dict, then a group (optopro-analyze skill):

```python
# one band for all: GroupPro refuses subjects whose recipes differ, and suggest_filter can
# differ slightly between recordings of the same design
band = fNIRSPro(next(iter(recordings.values())), PARAMS).suggest_filter(tasks)
subjects = {sub: fNIRSPro(rec, PARAMS, name=sub).interpolate().snr().cv().cardiac().sci().psp()
                 .copy().filter("conc", band).scr().glm(trial_types=tasks)
            for sub, rec in recordings.items()}
```

More: README.md ("fNIRS: fNIRSPro", "EEG: EEGPro"), the tutorials
`tutorial/tutorial_fNIRSPro.ipynb` and `tutorial_EEGPro.ipynb`, and every method's docstring.
