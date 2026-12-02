"""The block average: each condition's response as the data has it, averaged over its
blocks; the response of SCR, or of a pipeline without a method. glm.py is its
counterpart for the GLM."""

import numpy as np
import pandas as pd
import xarray as xr

from optopro._cedalion import units


class BlockAverage:
    """SCR's responses, or those of a pipeline without a method: the data, averaged
    over the blocks."""

    band = "±1 SD across blocks"
    after_s = 5.0
    missing = "dropped for lack of usable blocks"

    def curves(self, o, trial_types, blocks, before_s, after_s):
        # its notes (blocks leaving the recording, ...) are about the recording, so
        # the same in every copy: say them once, not at every plot
        reported = o._shared.setdefault("block notes", set())
        key = (tuple(sorted(blocks.items())), before_s, after_s)
        curves = block_average(
            o.conc,
            o.rec.stim,
            trial_types,
            o._long(o.conc),
            blocks,
            before_s,
            after_s,
            verbose=key not in reported,
        )
        reported.add(key)
        return curves

    def data(self, o):
        return o.conc.sel(channel=o._long(o.conc))


BLOCK_AVERAGE = BlockAverage()


def block_durations(
    stim: pd.DataFrame, trial_types=None, block_s: float | dict | None = None
) -> dict:
    """Block length in seconds per condition, read off the stim table.

    Conditions in one protocol can differ in length (a 20 s task next to a 60 s
    one), so each gets its own median rather than a shared guess. A scalar
    `block_s` overrides every condition, a dict overrides the named ones.
    """
    if trial_types is None:
        trial_types = sorted(stim["trial_type"].unique())
    if isinstance(block_s, dict):
        overrides = block_s
    elif block_s is not None:
        overrides = {t: float(block_s) for t in trial_types}
    else:
        overrides = {}

    return {
        t: float(overrides.get(t, stim.loc[stim["trial_type"] == t, "duration"].median()))
        for t in trial_types
    }


def block_average(
    data,
    stim: pd.DataFrame,
    trial_types,
    channels,
    blocks: dict,
    before_s: float,
    after_s: float,
    verbose: bool = True,
):
    """Mean and standard deviation across blocks, per condition, baselined pre-onset.

    Each condition is epoched over its own window, so a long task is not cut to the
    length of a short one. That leaves the conditions with different numbers of
    samples, so they are aligned on reltime when recombined and the shorter ones
    carry NaN past their own window, which plots as an absent line rather than a
    fabricated flat one.

    Conditions that lose blocks or are too sparse to have a spread are reported:
    both are invisible in the result, since a single-block condition still yields a
    mean and a standard deviation of exactly zero.
    """
    means, sds = [], []
    for trial_type in trial_types:
        selected = stim[stim["trial_type"] == trial_type]
        block_s = blocks[trial_type]
        epochs = data.sel(channel=channels).cd.to_epochs(
            selected, [trial_type], before=before_s * units.s, after=(block_s + after_s) * units.s
        )

        n_blocks, n_kept = len(selected), epochs.sizes.get("epoch", 0)
        if verbose and n_kept < n_blocks:
            print(
                f"{trial_type!r}: dropped {n_blocks - n_kept} of {n_blocks} block(s), "
                f"their {before_s + block_s + after_s:g}s window leaves the recording"
            )
        if n_kept == 0:
            if verbose:
                print(f"{trial_type!r}: no usable blocks, leaving it out")
            continue
        if verbose and n_kept < 2:
            print(
                f"{trial_type!r}: {n_kept} usable block(s), so it has no spread "
                f"and its ±1 SD band will be flat"
            )

        epochs = epochs - epochs.sel(reltime=epochs.reltime < 0).mean("reltime")
        grouped = epochs.groupby("trial_type")
        means.append(grouped.mean("epoch"))
        sds.append(grouped.std("epoch", ddof=1))

    if not means:
        raise ValueError(
            "no condition had a usable block; check the stim table "
            "against the recording's time span"
        )

    return (
        xr.concat(means, dim="trial_type", join="outer"),
        xr.concat(sds, dim="trial_type", join="outer"),
    )


def block_means(
    data: xr.DataArray,
    stim: pd.DataFrame,
    task: str,
    block_s: float,
    before_s: float = 5.0,
    start_s: float = 3.0,
    end_s: float = 3.0,
) -> xr.DataArray:
    """Each block's response as one number per channel and chromophore: the mean from
    `start_s` after the onset to `end_s` after the block ends, following the
    haemodynamic delay, minus the mean over the `before_s` before the onset (at most
    the rest before it), plain numpy means. Blocks whose window leaves the recording
    are skipped.

    data: (channel, chromo, time), e.g. conc. Returns (block, channel, chromo).
    """
    data = data.pint.dequantify() if hasattr(data, "pint") else data
    data = data.transpose("channel", "chromo", "time")
    values, t = data.values, data.time.values
    rows, onsets = [], []
    for onset in stim.loc[stim["trial_type"] == task, "onset"].sort_values():
        before = (t >= onset - before_s) & (t < onset)
        during = (t >= onset + start_s) & (t < onset + block_s + end_s)
        if onset - before_s < t[0] or onset + block_s + end_s > t[-1]:
            continue
        rows.append(
            np.nanmean(values[..., during], axis=-1) - np.nanmean(values[..., before], axis=-1)
        )
        onsets.append(float(onset))
    return xr.DataArray(
        np.stack(rows) if rows else np.empty((0,) + values.shape[:2]),
        dims=("block", "channel", "chromo"),
        coords={"block": onsets, "channel": data.channel.values, "chromo": data.chromo.values},
    )


def task_response(
    hrf, task: str, block_s: float, chromo: str = "HbO", start_s: float = 3.0, end_s: float = 3.0
):
    """Each channel's mean response over block_means' window, from `start_s` after the
    onset to `end_s` after the block, as a DataArray over channel.

    The mean, not the maximum: the curves are baselined to their own pre-onset
    level, so almost any channel has *some* positive excursion and a maximum comes
    back positive even where the response is plainly negative throughout. Averaging
    across the block keeps the sign the data actually has and does not hang on one
    noisy sample.
    """
    window = hrf.sel(trial_type=task, chromo=chromo).pint.dequantify()
    return window.sel(reltime=slice(start_s, block_s + end_s)).mean("reltime")
