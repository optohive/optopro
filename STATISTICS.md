# The statistics, mathematically

What every `statistics()` call of optopro computes, in `fNIRSPro`, `EEGPro`, `GroupPro` and `Multimodal`: which test, its formula, what it assumes, and each worked through step by step. Back to the [README](README.md).

Worked through on real data, call by call: `tutorial/tutorial_Statistics.ipynb`.

Every `statistics()` (`fNIRSPro`, `EEGPro`, `GroupPro`, `Multimodal`) runs one test per
channel or electrode, on one value per **unit**: a block (`fNIRSPro`), a 2 s segment
(`EEGPro`), or a subject (`GroupPro`, where each subject's blocks are first averaged into
their activation). Notation: n units, x̄ their mean, s their standard deviation:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad s = \sqrt{\frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n - 1}}
$$

| test | question | used for |
|---|---|---|
| **one-sample t-test** (`scipy.stats.ttest_1samp`) | is the mean different from 0? | a task against its baseline; an EEG contrast (task against reference, in dB) across subjects |
| **paired t-test** (`scipy.stats.ttest_rel`) | do two conditions differ within the same subjects? | two tasks within an fNIRS group (`compare="control"`) |
| **Welch's t-test** (`scipy.stats.ttest_ind`, `equal_var=False`) | do two independent sets differ? | group against group; blocks or segments of one recording against another task or pipeline |
| **Spearman's r** (`scipy.stats.spearmanr`; Pearson's with `method="pearson"`) | do two measures rise together across subjects? | `Multimodal.correlation`: each fNIRS channel against its nearest EEG electrode |

**One-sample t-test:**

$$
t = \frac{\bar{x}}{s / \sqrt{n}}, \qquad df = n - 1
$$

**Paired t-test**, on each subject's difference dᵢ = aᵢ − bᵢ, with d̄ and s_d their mean and
standard deviation:

$$
t = \frac{\bar{d}}{s_d / \sqrt{n}}, \qquad df = n - 1
$$

**Welch's t-test**, for two sets with means x̄₁, x̄₂, standard deviations s₁, s₂ and sizes n₁, n₂:

$$
t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}, \qquad
df = \frac{\left(\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}\right)^2}{\dfrac{(s_1^2/n_1)^2}{n_1 - 1} + \dfrac{(s_2^2/n_2)^2}{n_2 - 1}}
$$

**Spearman's r:** Pearson's r of the ranks (see below), tested with

$$
t = r\,\sqrt{\frac{n - 2}{1 - r^2}}, \qquad df = n - 2
$$

**p**, for every test: the chance of a t at least as far from 0 if there were no effect,
from the t-distribution with df degrees of freedom, two-sided:

$$
p = 2 \cdot P\left(T_{df} \ge \lvert t \rvert\right)
$$

**q (FDR)**, across the m channels tested (Benjamini–Hochberg, `statsmodels`'
`multipletests`): with the p-values sorted, p₍₁₎ ≤ … ≤ p₍ₘ₎,

$$
q_{(k)} = \min\left(1,\ \min_{j \ge k}\ \frac{m}{j}\, p_{(j)}\right)
$$

Declaring every channel with q < 0.05 significant keeps the expected share of false
hits among them below 5 %. The tables show those rows in bold; the brain maps draw them
cyan.

What the tests assume:
- **one-sample, paired:** the values (paired: their differences dᵢ) are independent and
  roughly normal; for the paired test not that both conditions share a distribution or
  a variance, only the differences matter.
- **Welch:** each set roughly normal; the two may scatter differently (unlike Student's
  t-test, which assumes equal variances).
- **within one recording:** neighbouring blocks or segments are not fully independent
  (slow drift), so p is somewhat optimistic there; across subjects (`GroupPro`) it is not.

## Which test a call runs

`group.statistics("task", compare="control")` and
`o.statistics("Tap left", compare="Tap right")` look alike, but run different
tests. The object decides, through what one value is:

- **`GroupPro`: one value per subject.** Every subject has a value for both tasks, so each
  task value has a partner, the same subject's control value. The two tables are lined up
  by their row labels (`sub-001`, `sub-002`, …), only subjects with both values are kept,
  and their differences are tested: a **paired** t-test.
- **`fNIRSPro`, `EEGPro`: one value per block or segment.** A left-tapping block and a
  right-tapping block are different moments of the recording with nothing in common, so
  there are no pairs: **Welch's** t-test on two independent sets.

| object | `compare=` | one value is | test | why |
|---|---|---|---|---|
| `fNIRSPro` | a task | a block | Welch | different blocks, no pairs |
| `fNIRSPro` | another pipeline | a block | Welch | e.g. two recordings of one person: other blocks |
| `EEGPro` | a task | a 2 s segment | Welch | different segments, no pairs |
| `GroupPro` (fNIRS) | a task | a subject | **paired** | both tasks come from the group's own subjects, so each has a partner; a subject missing one is left out |
| `GroupPro` (EEG) | a task | a subject | one-sample, of the dB contrast | the pairing is already in each value: 10·log₁₀(P_task / P_compare) per subject |
| `GroupPro` | another group | a subject | Welch | treated as different subjects, even if the same people are in both |
| any | none | as above | one-sample against 0 | the task against its own baseline |

After a block-design `o.glm()`, `o.statistics()` tests the GLM's fit instead of the blocks, by
default (`beta=False` asks for the blocks): see [The GLM's betas](#the-glms-betas).

A block's value is its mean from 3 s after the onset to 3 s after the block ends, following the
haemodynamic delay, minus its mean over the 5 s before the onset, or the rest before it where that
is shorter.

Blocks of one recording are never paired, even where the protocol alternates them:
neighbouring blocks share slow drift rather than being "the same unit" twice.

`tutorial/tutorial_Statistics.ipynb` runs each test below on the finger-tapping recording
`sub-01` (`data/fnirs/finger_tapping_1.snirf`), 5 blocks of left and 5 of right tapping, 30 s
each; its tables hold the numbers.

## The GLM's betas

`o.statistics(task, compare=, regions=)` after a block-design `o.glm()` (or `beta=True`). A task
has one β per basis function, so what is tested is the combination that gives the block value of
its fitted response, the curve `plot_response` draws:

- **value:** c = K β, with K the response regressors averaged over the block value's window, from 3 s
  after the onset to 3 s after the block, minus the baseline before.
- **standard error:** from the spectrum of the fit's residuals. The last step of the fit is linear
  in the data, β = B y, so for noise with the residuals' spectrum P(f) and random phases the
  betas' covariance and the standard error of c are as below.
- **test:** t = c / se; p from the t-distribution with Satterthwaite's degrees of freedom, over
  the frequencies' shares v_f of the variance: few, because few slow frequencies carry it. Each
  frequency counts as one degree of freedom, although its cosine and sine could count as two:
  cautious.

$$
c = K\hat\beta, \qquad
\operatorname{cov}(\hat\beta) = \frac{2}{n^2} \sum_{f} P(f)\, \operatorname{Re}\left(B(f)\, B(f)^{\mathsf H}\right), \qquad
\mathrm{se}(c) = \sqrt{K \operatorname{cov}(\hat\beta)\, K^{\mathsf T}}
$$

$$
t = \frac{c}{\mathrm{se}(c)}, \qquad
df = \frac{\left(\sum_f v_f\right)^2}{\sum_f v_f^2}
$$

| symbol | meaning |
|---|---|
| β̂ | the task's fitted weights, one per basis function |
| K | the row that turns them into the block value: the mean from 3 s after the onset to 3 s after the block, minus the baseline before |
| B | the matrix of the fit's last step, β̂ = B y; B(f) its rows' Fourier transform |
| P(f) | the spectrum of the fit's residuals; n the number of samples |
| v_f | the share of the variance of c that frequency f carries |

| call | K | standard error |
|---|---|---|
| `statistics("a", beta=True)` | K_a | as above |
| `statistics("a", compare="b", beta=True)` | K_a − K_b | the same, so with the covariance between the two tasks' betas |
| `statistics("a", compare=other, beta=True)` | K_a, in each fit | independent fits: √(se₁² + se₂²), the smaller df |
| `regions=` | as above, averaged over the region's channels | the mean of the channels' standard errors |

**Why not the fit's own covariance.** It assumes that the whitened residuals are white. The AR model
reaches a few seconds; slower noise stays, exactly where a block's response lies, and the standard
error of the mean response came out too small. The spectrum assumes only that the
noise is stationary. A region's standard error is the mean of its channels', not the smaller one
independent channels would give, because neighbouring channels share their noise: that is cautious.

On test recordings with no response, the blocks' t-test reached p < 0.05 about as often as it should,
the betas' test per channel somewhat more often: its p-values are a little optimistic, so read a p
just under 0.05 with care. Per region the betas' test is the more cautious one. Across subjects use `GroupPro`.

Across subjects, `beta` says which value a subject with a block-design GLM gives: by default its K β
where every subject has such a GLM, with `beta=False` the mean of its block values. The t-tests across
subjects are the same. `beta=True` refuses subjects without such a GLM.

## One-sample t-test, step by step

`o.statistics("Tap left")`: is the response to the task different from 0? Each block
gives one value (its block value of ΔHbO); the test asks
whether their mean lies far enough from 0, given how much they scatter.

With n blocks, t = x̄ / (s/√n) with n − 1 degrees of freedom. In the notebook (section 2,
`o.statistics("Tap left")`) the table gives each channel's n, mean, sd, t, p and q: with five
blocks a channel can reach p < 0.05 on its own and still not pass q, the correction across all
the channels tested.

## Paired t-test, step by step

`group.statistics("task", compare="control")`: do two tasks differ within the same
subjects? First each subject's own difference dᵢ = taskᵢ − controlᵢ (each an activation),
then a one-sample test of those differences: t = d̄ / (s_d / √n). What a subject carries
into both tasks (e.g. how well its optodes sit) cancels in the difference, which makes the
test more sensitive than comparing the two tasks as independent sets.

## Welch's t-test across blocks, step by step

`o.statistics("Tap left", compare="Tap right")`: within one recording, each block
is a value; the two tasks' blocks are two independent sets, each with its own spread.

t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂), with Welch's degrees of freedom. In the notebook (section
2), left against right tapping: the largest differences lie over the left motor cortex, with
t < 0, since right-hand tapping raises HbO there; with five blocks per hand few pass q, if any.

## Welch's t-test between groups, step by step

`controls.statistics("task", compare=patients)` compares one task between two groups of
the same modality, per channel:

1. **One value per subject, for that one task.** Each subject's blocks of the task are
   averaged (each referenced to its baseline before onset), and that curve's block value is
   the subject's activation. The same for every subject in both groups.
2. **Mean and spread per group, across its subjects.** x̄₁, x̄₂ and the variances s₁², s₂²
   of each group's values: the table's `n …`, `mean …` and `difference` (x̄₁ − x̄₂).
3. **Welch's t-test.** SE = √(s₁²/n₁ + s₂²/n₂), the uncertainty of the difference;
   t = (x̄₁ − x̄₂) / SE; p from the t-distribution with Welch's df. Then q across all the
   channels tested.

The uncertainty grows with the scatter within each group and shrinks with more subjects;
a small group's term s²/n dominates, since a few values say little about its spread.

With `baseline="control"` only step 1 changes: each subject's value is their own task −
control difference, and steps 2–3 compare those effects between the groups. For two
groups that is usually the question, since it removes what both tasks share.

## Spearman's correlation, step by step

`both.correlation("task", compare="control", band="theta", electrode="Fz")`: does a
subject with a larger fNIRS effect also show a larger EEG effect? Each subject is one
point. Spearman's r replaces each value by its rank (1 = smallest) and takes Pearson's r
of the ranks: it asks whether the two rise *in order*, whatever the shape, and one extreme
subject cannot carry it alone.

**How Pearson's r is calculated**, in three steps:

1. **How far is each subject from the average?** For both measures:
   xᵢ − x̄ (fNIRS) and yᵢ − ȳ (EEG).
2. **Do the two go the same way?** Multiply each subject's two distances and add them up:
   Σ(xᵢ − x̄)(yᵢ − ȳ). A subject above average in both, or below in both, adds a positive
   amount; above in one and below in the other, a negative one.
3. **Make it unitless.** Divide by how much each measure scatters:

$$
r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2 \cdot \sum_i (y_i - \bar{y})^2}}
$$

r always lies between −1 and +1: +1 when all points lie on a rising line, −1 on a falling
one, 0 when there is no straight-line relation.

r is not the slope of the line through the points: the slope has units (e.g. dB per µM)
and grows when y scatters more, r does not. Spearman's r is the same calculation done on
the ranks: the ranks of both measures are 1 … n, so they scatter alike, and only there the
slope equals r.

Without ties it has a direct form, from each subject's rank difference
dᵢ = rank of its fNIRS effect − rank of its EEG effect:

$$
r_s = 1 - \frac{6 \sum_i d_i^2}{n\,(n^2 - 1)}
$$

An illustration with five made-up subjects:

| subject | A | B | C | D | E |
|---|---|---|---|---|---|
| rank, fNIRS | 1 | 2 | 3 | 4 | 5 |
| rank, EEG | 2 | 1 | 3 | 5 | 4 |
| dᵢ² | 1 | 1 | 0 | 1 | 1 |

Σdᵢ² = 4, so r_s = 1 − 6 · 4 / (5 · 24) = 1 − 24/120 = 0.8. Identical orders (every
dᵢ = 0) give r = 1, fully reversed ones r = −1. Ties (equal values) share their mean
rank, and then the direct form is only approximate; optopro always computes Pearson's r
of the ranks (`scipy.stats.spearmanr`), exact either way. With few subjects r must be
large to mean anything: with 5, even r = 0.9 only gives p = 0.037.

## q, step by step: the false-discovery-rate correction

Every table tests many channels at once, and some p-values fall below 0.05 by chance.
Benjamini–Hochberg sorts the p-values and compares the k-th smallest with 0.05 · k/m:
every channel up to the last one under that line is significant. q expresses the same as
a number per channel (the formula at the top), so that q < 0.05 marks exactly those channels:
the k-th smallest p is significant where

$$
p_{(k)} \le 0.05 \cdot \frac{k}{m}
$$

or where a larger p still is.

In the notebook (section 2, the GLM's fit, left against right tapping) many channels have
p < 0.05, but only the smallest few lie under the line: those have q < 0.05 (bold in the table,
cyan on the map), over both motor cortices, the left one with t < 0, the right one with t > 0.
The others are significant on their own, but not among all the channels tested.
