"""Optional methods built on the ports of BLISSARD and tCCA (blissard.py, tCCA.py; see
there for the originals and the papers to cite). fNIRSPro imports them only when used,
o.blissard() and o.glm(tcca=True), so the rest of the library works without them."""

import numpy as np
import xarray as xr

import optopro._cedalion.models.glm as glm
import optopro._cedalion.sigproc.frequency  # noqa: F401  (makes cedalion.sigproc.frequency reachable)
from optopro import _cedalion as cedalion
from optopro._cedalion import units

from ..fnirs.processing import sampling_hz
from .tCCA import embed, rtcca_embedded, _zscore as zscore


def tcca_regressors(
    ts_short,
    ts_long,
    aux: xr.DataArray | None,
    rest: xr.DataArray,
    lag_s: float = 3.0,
    tau: int = 2,
    lowpass_hz: float = 0.5,
    min_corr: float = 0.3,
    validate: bool = True,
):
    """Scalp and motion regressors for the GLM, by von Lühmann's tCCA (see tCCA.py).

    von Lühmann et al. 2020 (NeuroImage 208:116472), as in the original's run_CCA.m:
    the auxiliary signals `aux` (low-passed to `lowpass_hz`) and the short channels
    are z-scored, embedded with delays of 0, tau, 2 tau, ... samples up to `lag_s`,
    and combined by shrinkage-regularised CCA into the components that correlate
    best with the long channels. Those components carry no brain signal of their
    own, since neither input reaches the cortex, and replace the averaged
    short-channel regressor.

    Two choices differ from run_CCA.m, which trains on a stretch of the recording
    and keeps every component whose correlation on it exceeds `min_corr`:
      - it is trained on `rest` only (see rest_mask), so it cannot learn the task
        response;
      - validate: with many auxiliary signals and little rest, nearly every
        component correlates on the data it was fitted to. So by default it is fitted on every other rest stretch, and
        only the components that still correlate by `min_corr` on the stretches in
        between are kept. validate=False keeps the original's selection.

    ts_short, ts_long: filtered concentrations, (channel, chromo, time).
    aux: e.g. the accelerometer from imu_signals, unfiltered, (time, channel); None
        for the short channels only, e.g. after BLISSARD has removed the motion
        that follows the accelerometer.
    """

    def columns(ts):  # (time, channel x chromo), unitless
        values = ts.pint.dequantify().transpose("time", ...).values
        return values.reshape(values.shape[0], -1)

    time = ts_long.time
    fs = sampling_hz(time)
    signals = [columns(ts_short)]
    if aux is not None:
        aux = cedalion.sigproc.frequency.freq_filter(
            aux, 0 * units.Hz, lowpass_hz * units.Hz, butter_order=4
        )
        signals.insert(0, aux.transpose("time", ...).values)
    aux = zscore(np.hstack(signals))
    n_emb = int(np.ceil(lag_s * fs / tau))
    embedded = embed(aux, tau, n_emb)  # the whole recording, so no delay crosses a gap
    X = columns(ts_long)

    rest = rest.values
    if validate:
        # number the rest stretches, then fit on the odd ones and check on the even ones
        stretch = np.cumsum(np.diff(rest.astype(int), prepend=0) == 1)
        fit_on, check_on = rest & (stretch % 2 == 1), rest & (stretch % 2 == 0)
        if not check_on.any():
            raise ValueError(
                "tCCA needs at least two separate stretches of rest; pass "
                "only the task conditions as trial_types, so the rest "
                "blocks count"
            )
    else:
        fit_on = check_on = rest
    fit = rtcca_embedded(X[fit_on], embedded[fit_on])
    if validate:
        U, V = zscore(X[check_on]) @ fit["Au"], zscore(embedded[check_on]) @ fit["Av"]
        corr = np.array([np.corrcoef(U[:, i], V[:, i])[0, 1] for i in range(U.shape[1])])
    else:
        corr = fit["ccac"]
    keep = corr > min_corr
    if not keep.any():
        raise ValueError(f"no tCCA component correlates by more than {min_corr}")
    print(
        f"tCCA: {keep.sum()} of {keep.size} components kept (correlation > {min_corr}"
        f"{' on held-out rest' if validate else ''}); {aux.shape[1]} signals x "
        f"{n_emb + 1} delays, trained on {fit_on.sum() / fs:.0f} s of rest"
    )

    regressors = zscore(embedded) @ fit["Av"][:, keep]
    common = xr.DataArray(
        np.repeat(regressors[:, :, None], ts_long.sizes["chromo"], axis=2),
        dims=("time", "regressor", "chromo"),
        coords={
            "time": time,
            "regressor": [f"tCCA {i}" for i in range(keep.sum())],
            "chromo": ts_long.chromo.values,
        },
    )
    return glm.design_matrix.DesignMatrix(common=common, channel_wise=[])


def blissard_correct(
    od: xr.DataArray, accel: xr.DataArray, keep_variance: float = 0.99, seed: int = 0, **kwargs
) -> xr.DataArray:
    """Optical density with the accelerometer-coupled motion removed (BLISSARD).

    von Lühmann et al. 2019 (NeuroImage 200:72-88), via the port in extras/blissard.py:
    od is split into independent components (ERBM-ICA), those that correlate with
    the time-shifted accelerometer are estimated and subtracted, and the rest is
    projected back. Applied to od rather than raw intensity, since a motion
    artifact scales the intensity and so only becomes additive, the kind a linear
    method can separate, after the logarithm.

    The ICA's cost grows with the square of the number of signals: hours for all
    channels x wavelengths. So it runs on od's first principal components, those
    explaining `keep_variance` of it, and the rest is passed through unchanged.

    accel: accelerometer on od's time axis, (time, channel); see imu_signals.
    seed: cedalion's ICA starts from a random guess, so without a fixed seed each
        run gives a slightly different result. NumPy's global random state is
        restored afterwards.
    kwargs: passed to blissard (e.g. ct, the correlation threshold).
    """
    from .blissard import blissard

    unit = od.pint.units
    data = od.pint.dequantify().transpose("time", "channel", "wavelength")
    values = data.values.reshape(data.sizes["time"], -1)
    mean, std = values.mean(0), values.std(0)
    z = (values - mean) / std

    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    n = int(np.searchsorted(np.cumsum(sv**2) / (sv**2).sum(), keep_variance)) + 1
    scores = z @ vt[:n].T
    rest = z - scores @ vt[:n]

    state = np.random.get_state()
    np.random.seed(seed)
    try:
        cleaned, info = blissard(
            scores, accel.values, sampling_hz(od.time), pca_flags=(True, False), **kwargs
        )
    finally:
        np.random.set_state(state)
    print(
        f"BLISSARD: {info['n_removed']} motion component(s) removed, from the first "
        f"{n} principal components ({keep_variance:.0%} of od's variance); "
        f"accelerometer correlations {np.round(info['ccac'][:3], 2)}"
    )

    values = (cleaned @ vt[:n] + rest) * std + mean
    return data.copy(data=values.reshape(data.shape)).pint.quantify(unit)
