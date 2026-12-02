# Optional methods: tCCA, BLISSARD, and the Monte Carlo sensitivity

Two methods for motion and scalp signals that `fNIRSPro` offers on top of its standard
steps (see the [README](README.md)). Both are slow and neither is part of the fixed
quality checks; neither runs unless called; use them when a recording has a lot of movement. Both need the
recording's IMU (accelerometer, and for tCCA also the gyroscope).

| Call | What it does | Time on the test recording |
|---|---|---|
| `o.blissard()` | removes continuous motion that follows the accelerometer, from `od`; after `tddr()` | ~4 min |
| `o.glm(trial_types, tcca=True)` | models the scalp and motion in the GLM with tCCA regressors instead of the average short channel | ~5 min (without tCCA ~2) |

Both are Python ports of the MATLAB originals, <https://github.com/avolu/BLISSARD> and
<https://github.com/avolu/tCCA-GLM>, in `optopro/extras/`: cite the papers below when
you use them. `import optopro` does not load them; only `o.blissard()` and
`o.glm(tcca=True)` import them, when called. Their functions, `blissard_correct` and
`tcca_regressors`, are in `optopro.extras`.

Four more rest on a Monte Carlo simulation of the light in the head, and are
experimental: [ground truth](#ground-truth-testing-methods-against-a-known-activation-experimental)
for testing methods against a known activation,
[scalp regression weighted by the simulation](#scalp-regression-weighted-by-the-monte-carlo-sensitivity-experimental),
[DOT](#dot-where-on-the-brain-a-response-lies-experimental), an image of where a response
lies, and [layout design](#layout-design-where-to-put-the-optodes-experimental), where to put
the optodes for a region.

## tCCA: the GLM's scalp and motion regressors

By default the GLM models the scalp with the average of the short channels. With
`glm(..., tcca=True)` it uses tCCA regressors instead (temporally embedded canonical
correlation analysis, after [von Lühmann et al. 2020](https://doi.org/10.1016/j.neuroimage.2019.116472)):

- **Inputs:** the short channels and the IMU (accelerometer and gyroscope, compressed to
  12 principal components), each shifted by 0–3 s in 0.5 s steps to allow for delayed
  coupling. The IMU goes through the same filters as `conc`.
- **Learnt on rest only:** the time before the first block, and each rest block from 20 s
  after its onset, once the previous response has faded. So the regressors cannot pick up
  the task response. Pass `trial_types` to `glm()`, naming only the task conditions:
  without it every condition, rest included, is a task, and tCCA stops with an error.
- **Checked on held-out rest:** fitted on every other rest stretch; a component is kept
  only if it still correlates with the long channels by 0.3 or more on the stretches in
  between. On the data it was fitted to, every component correlates almost perfectly.

## BLISSARD: continuous motion

TDDR catches abrupt motion. Slower, continuous movement looks too much like signal for
it, so `blissard()` uses the accelerometer ([von Lühmann et al.
2019](https://doi.org/10.1016/j.neuroimage.2019.06.021)): `od` is split into
independent components (ERBM-ICA), those that follow the time-shifted accelerometer are
found by CCA, and their share is subtracted.

- **After TDDR only.** BLISSARD subtracts one shared motion estimate from every channel.
  Before TDDR it spread motion spikes into clean channels, so `blissard()` refuses to run
  first.
- **Slow:** the ICA takes ~340 rounds on 40 components; a progress bar counts them.
- **Changed from the original:** the motion is fitted on high-passed data (fitted on the
  full band, the fit followed slow drift and added spikes), the ICA runs on the principal
  components explaining 99% of `od` (all channels would take hours), and its random start
  is fixed, so each run gives the same result.
- **On the test recording** it removes the large movement at the end that TDDR only half
  handles, and halves the remaining accelerometer-coupled signal; the block averages move
  by about a tenth of their size.
- `blissard.py` works around three deviations in cedalion's ICA
  (`cedalion.sigdecomp.ERBM`) from the MATLAB original (a SciPy 1.17 change, complex
  eigenvectors, and uniform instead of normal random starts); remove those once cedalion
  fixes them.

## Ground truth: testing methods against a known activation (experimental)

A real recording has no right answer to check a method against. `inject_activation` adds
one: a response of known place, timing and size in the cortex, carried to every channel
by a Monte Carlo simulation of the light through the standard head, and added to the raw
intensity of a real recording, its noise and all. Then any processing can be scored on
finding it, e.g. to compare SCR with the GLM, or quality-gate settings.

```python
from optopro import fNIRSPro, read_snirf
from optopro.extras.sensitivity import head_sensitivity
from optopro.extras.ground_truth import (inject_activation, recovery, scalp_map,
                                            synthetic_blocks)

rec = read_snirf("rest.snirf")[0]
sens = head_sensitivity(rec, "cap.nc")        # once per cap size and layout: ~30 min on a GPU (pmcxcl)
blocks = synthetic_blocks(rec, n=10, seed=1)  # random 15 s blocks, "synthetic"
injected, truth = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15,
                                    scalp_uM=0.15,                  # a task-locked scalp change,
                                    scalp_map=scalp_map(sens))      # uneven over the head
scr = fNIRSPro(injected).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5)).scr()
table, summary = recovery(scr, truth)         # hit rate, false alarms, amplitude found
```

| Call | What it does |
|---|---|
| `head_sensitivity(rec, path, shift_mm=0)` (in `extras.sensitivity`) | the Monte Carlo simulation (cedalion's forward model, MCX through pmcxcl on the GPU, [Yu et al. 2018](https://doi.org/10.1117/1.JBO.23.1.010504)), each wavelength with its own tissue properties: how many mm of each channel's light pass through each point of the cortex and scalp, `shift_mm` with the cap moved towards the nose; once per cap size and layout, cached in `path` |
| `synthetic_blocks(rec)` | random blocks, trial_type "synthetic" |
| `inject_activation(rec, sens, blocks, ...)` | the recording with a known brain activation (and optionally a task-locked scalp change) added to its light intensity, and the response each channel should show; `shape="blob"` for cedalion's Gaussian blob on the cortex instead of the flat patch |
| `scalp_map(sens)` | an uneven scalp change, smooth over the head, for `inject_activation` |
| `played_backwards(rec)` | the recording played backwards, without its annotations: real noise without its real responses |
| `add_motion_artifacts(rec, ...)` | the recording with known spikes and steps (cedalion's synthetic artifacts) added to its light intensity, and their timing |
| `artifact_removal(clean, dirty, fixed)` | how much of the artifacts a step removed: per channel and the median, against the signal without them |
| `cortex_under(sens, channel)` | the point of the cortex a channel sees most strongly, for `inject_activation`'s `at` |
| `plot_curves(found, true, title)` | the curves of `response_curves` for several methods against the injected signal |
| `recovery(o, truth)` | what a processed pipeline found against the truth: hit rate, false alarm rate, amplitude, AUC (how well its t ranks active above quiet channels) |
| `benchmark(rec, sens, methods)` | every method (a function from the injected recording to a processed pipeline) on the same injections, 20 per size and 10 nulls: one row of `recovery` per injection and method |
| `response_curves(o, truth)` | the mean response over time in the active and the quiet channels, found and injected |
| `plot_overlap(sens, truth, channels)` | how much each channel gets from the injection: its light laid over the activated patch |

Short channels see almost none of the activation (on the test cap, 0.1 to 0.2% of their light's
path is brain, against 9 to 12% for long channels, less at longer wavelengths), so it reaches them
as it would in reality.

**Motion.** The tests above score finding a response. `add_motion_artifacts` and
`artifact_removal` score the motion correction and the quality steps against a signal known
to be clean: the recording, with and without cedalion's spikes and steps (each as large as
the channel's own typical 10 s fluctuation), run through the same steps, one copy with the
step under test.

```python
clean = fNIRSPro(rec).interpolate()                       # the recording as it was
dirty_rec, timing = add_motion_artifacts(rec, n_spikes=8, n_shifts=3, seed=1)
dirty = fNIRSPro(dirty_rec).interpolate()                 # the artifacts, no correction
table, summary = artifact_removal(clean, dirty, dirty.copy().tddr())   # median removed, share worse
```

**Cedalion's own precomputed sensitivities cannot be used**, such as the one it ships with its
`nn22_resting_state` recording: they were simulated on another simplification of the head (15 002
points on the cortex against the standard head's 25 000), and their points cannot be matched to
ours, so `inject_activation` refuses them and says so. A sensitivity for another cap needs
`head_sensitivity`, on a GPU.

Limits: the head is the standard ICBM152 one and the optodes sit where the cap model puts
them, so the spread is typical rather than individual. Each wavelength has its own tissue
properties: cedalion's 830 nm values (the published ones), carried to 735, 810 and 850 nm by
each tissue's blood (oxygen saturation 0.70, Prahl's haemoglobin spectra) and water (Segelstein
1981), and scattering falling as a power of the wavelength (Jacques 2013); refractive index 1.37.
These describe a typical head, not the person's. The long channels' paths come out at a DPF of
6.0, 5.3 and 4.7 at 735, 810 and 850 nm, somewhat shorter than the age-based one the conversion
uses (6.3, 6.0, 5.2 at 30 years): the activation's size is therefore set in channel space
(`peak_uM`, the most activated channel's block mean). Not for testing an
image reconstruction that uses the same sensitivity. Experimental: the interface may
change.

`tutorial/experimental/tutorial_GroundTruth.ipynb` runs this test on the public finger-tapping recording
(`data/fnirs`), played backwards so that its own responses do not count, for every scalp correction.

## Scalp regression weighted by the Monte Carlo sensitivity (experimental)

SCR fits one weight per short channel to each long channel; when the scalp blood flow
rises and falls with the task, the fit takes part of the response with it.
`o.scr(sensitivity=path)` takes the weights from the simulation instead: each long
channel's scalp signal is the short channels near it, weighted by how much of its light
passes through the scalp around each; only one factor per channel is fitted, or given
(`factor=0.75`).

```python
from optopro.extras.sensitivity import head_sensitivity

head_sensitivity(rec, "cap.nc")               # once per cap size and layout: ~30 min on a GPU (pmcxcl)
scr = o.copy().filter("conc", (0.01, 0.5)).scr(sensitivity="cap.nc")
```

`plot_sensitivity(sens, rec)` draws the sensitivity map of the whole cap, on the brain;
`plot_sensitivity(sens, rec, channels)` the same for only those channels;
`plot_cross_section(o, channel, sensitivity=, factor=, path=)` what `o.scr(sensitivity=, factor=)` removes from it, in a slice: the skin's light times the factor, and the measured signal before and after;
`plot_weighted_signal(o, sens, channel)` the same on the recording itself. `tutorial/experimental/tutorial_GroundTruth.ipynb` runs the simulation and the regression step by
step.
The function itself is `sensitivity_regression(conc, sensitivity, geo3d, short, long)`.
The simulation's head is the standard one, with the cap where the brain maps put it; the
recipe records the sensitivity's file, so every recording with the same cap size and layout
can share it. Make one file per size and layout: the same channel name can lie elsewhere on
another. The default stays `o.scr().glm()`; which one to use is your decision.

`scr(sensitivity=)` compares each channel with where the file simulated it (a channel's
scalp sensitivity centres between its source and detector). It refuses a file more than
15 mm off (median over the channels), and says so above 3 mm, such as a file of another
cap size.

**Where the optodes are placed.** Moving each optode
to the nearest vertex of the scalp mesh, as cedalion does, put a short channel's source and
detector, 8 mm apart, at quite different distances on the head. A short channel's simulated
scalp sensitivity follows that length, so two short channels of equal length got very different
weights. `head_sensitivity` now keeps every optode's true separation (`_on_the_head`). A file simulated before this is
still accepted, with the old weights, and should be simulated again.

## DOT: where on the brain a response lies (experimental)

The channel analysis gives one number per channel, and the brain maps spread it around the
channel's midpoint. Diffuse optical tomography (DOT) estimates the place instead: the Monte
Carlo sensitivity says how a change at every point of the cortex shows up in every channel, and
the reconstruction solves that for the points.

```python
both = o.copy().filter("conc", (0.01, 0)).scr().glm(trial_types=tasks)
image = both.dot("Tap right", sensitivity="cap.nc")    # (vertex, chromo) on the standard brain
image.attrs["peak"]                                        # its place, the nearest 10-10 position
both.plot_dot("Tap right", sensitivity="cap.nc")       # the image, a green ring at its peak
both.plot_dot("Tap right", sensitivity="cap.nc", compare=True)   # above it, the map without DOT
```

It is a step after the scalp correction, not one of its own: apply it after `scr()` or `glm()`.
The file is the one `scr(sensitivity=)` takes. `tutorial/experimental/tutorial_DOT.ipynb` shows it
on the test recording and against a known response.

**How it works.** Every long channel's mean response over the block (`activation`, HbO and HbR)
is turned back into the change of optical density per wavelength. With $A$ the sensitivity of the
channels to the points of the cortex (mm), the image is the smallest one that explains the
channels:

$$
\Delta OD = A\,\Delta\mu_a, \qquad
\Delta\hat\mu_a = W A^{\mathsf T}\left(A W A^{\mathsf T} + \alpha\,\max\operatorname{diag}(A W A^{\mathsf T})\, I\right)^{-1} \Delta OD, \qquad
W_p = \frac{1}{s_p^2 + \kappa \max_p s_p^2}
$$

with $s_p^2$ point $p$'s squared sensitivity summed over the channels (the depth compensation,
$\kappa = 0.01$) and $\alpha = 1$ the regularisation. The extinction coefficients then turn
$\Delta\mu_a$ at the wavelengths into HbO and HbR per point, and the image is smoothed over
5 mm.

**What it is good for, and what not**, from known responses added to the test recording
(the data made with the cap simulated 1 cm off, `head_sensitivity(shift_mm=10)`,
the reconstruction with the normal simulation):

- **The place.** With the response alone, the image's peak lay closer to the patch's centre than
  the channel map's. With the recording's own noise and a task-locked scalp change on top, the two
  were level on this cap: the noise decides
  where either peak lands. DOT gains from channels that overlap, so from denser layouts and
  from averaging.
- **Not the amount.** The image shows only part of the true change in the tissue, and that
  share moves with `alpha`. For how large a response is and whether it is more than chance, use
  `activation` and `statistics`.
- **Not the scalp correction.** Without one, the scalp change put more into the patch than the
  response itself showed; after `scr()`, `scr().glm()` or `scr(sensitivity=)` little.
  Reconstructing scalp and brain together did not
  separate them on this cap.
- A test across the blocks at every point marks the same share of the cortex as of the channels:
  the image holds no more evidence than the channels it is made from.

The head is the standard one and the cap sits where the simulation has it, so the place is as
good as that fit.

## Layout design: where to put the optodes (experimental)

Which positions of a cap to fill for a study of one region, decided by simulation:
`optopro.extras.layout`, shown in `tutorial_LayoutDesign.ipynb`.

```python
from optopro.extras import layout

sim = layout.load("data/mc/full_head.npz", "data/mc/cap_grid.npz")      # candidates, the cap's 66
truth = layout.load("data/mc/full_head_shifted.npz", "data/mc/cap_grid_shifted.npz")  # 6 mm off
fig = layout.plot(sim, truth, "left central")     # the cap in the region, the best of the cap's
fig.placement                                     # positions, free ones; each free optode in 10-10
plain = layout.in_region(sim, "left central")     # the cap's positions in the region
within = layout.design(sim, "left central", len(plain), among=("today", "cap"))   # a few minutes
free = layout.design(sim, "left central", len(plain))
layout.compare(sim, truth, "left central", {"the cap": plain, "within": within, "free": free})
```

**How it works.** `simulate_positions()` sends light into the standard head from every
candidate position once (about 15 mm apart over the whole head, `candidate_positions()`), and
apart from them OptoHive's 66 cap positions (`cap_grid()`: a recording's optodes where they
are, the others from the cap's layout diagram fitted onto the head by them), and every pair up to 45 mm apart becomes a
channel with its brain sensitivity. A layout is judged by what DOT (`extras.dot.reconstruct`)
makes of known responses in the region (30 mm patches, as large as the test recording's
largest response, with its noise per channel): the distance from the image's peak to the
response. `design()` adds the optode that helps most until it has `n_optodes`, at least
`min_spacing_mm` apart (20 mm by default, as on OptoHive's cap), then swaps single optodes
while that helps. `compare()` scores layouts on other responses and noise, with the channels
seeing the light of the shifted simulation, and tests each against the first.

**Limits.** The standard head; an optode as one point (source and detector together) and one
wavelength; the cap's 50 empty positions estimated from its layout diagram, whose coordinates
per cap size the recordings do not hold; the noise of one recording (`snr=` scales it). The score is where DOT
places a response; whether one is there at all, the channels' statistics say.
