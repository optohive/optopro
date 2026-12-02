"""GLM regressors that cedalion's PyPI release (25.1) does not have yet.

Adapted from cedalion (MIT licence, see THIRD_PARTY_NOTICES.md), from its development
version: cedalion.models.glm.design_matrix.drift_cosine_regressors and
hrf_extract_regressors, and cedalion.dataclasses.get_spatial_dimension. They build on
25.1's DesignMatrix and give the same arrays as the originals. Remove once a cedalion
release on PyPI has them.
"""

import numpy as np
import pandas as pd
import xarray as xr

import optopro._cedalion.xrutils as xrutils
from optopro._cedalion.models.glm.design_matrix import DesignMatrix
from optopro._cedalion.sigproc.frequency import sampling_rate
from ..constants import SPATIAL_DIMENSIONS


def spatial_dimension(array: xr.DataArray) -> str:
    """The name of `array`'s one spatial dimension, e.g. "channel"."""
    found = [d for d in array.dims if d in SPATIAL_DIMENSIONS]
    if len(found) != 1:
        raise ValueError(
            f"expected one spatial dimension of {SPATIAL_DIMENSIONS} in "
            f"{array.dims}, found {found or 'none'}"
        )
    return found[0]


def drift_cosine_regressors(ts: xr.DataArray, fmax) -> DesignMatrix:
    """Slow drifts as a discrete cosine basis, up to the cut-off frequency fmax
    (e.g. 0.005 * units.Hz): floor(2 * samples * fmax / sampling rate) cosines, the
    first of them a constant, which stays even where fmax leaves none (a design too
    slow for any drift cosine still needs its baseline)."""
    dim3 = xrutils.other_dim(ts, spatial_dimension(ts), "time")
    nt = ts.sizes["time"]
    n = max(1, int(np.floor(2 * nt * fmax / sampling_rate(ts))))

    phase = np.pi * (np.arange(nt) + 0.5) / nt
    regressors = np.repeat(
        np.cos(np.outer(phase, np.arange(n)))[:, :, None], ts.sizes[dim3], axis=2
    )
    return DesignMatrix(
        common=xr.DataArray(
            regressors,
            dims=["time", "regressor", dim3],
            coords={
                "time": ts.time,
                "regressor": [f"Drift Cos {i}" for i in range(n)],
                dim3: ts[dim3].values,
            },
        ),
        channel_wise=[],
    )


def hrf_extract_regressors(ts: xr.DataArray, stim: pd.DataFrame, basis_function) -> DesignMatrix:
    """The basis functions themselves, unconvolved, each scaled to a peak of 1, on the
    basis' own time axis: multiplied with the fitted betas, they give the modelled
    response to a single event of each trial_type in `stim`."""
    trial_types = stim.trial_type.unique()
    basis = basis_function(ts)
    components = basis.component.values
    other = xrutils.other_dim(ts, spatial_dimension(ts), "time")
    if other in basis.dims:
        if set(basis[other].values) != set(ts[other].values):
            raise ValueError(f"basis and timeseries don't match in dimension '{other}'")
    else:  # one shape for every chromophore: copy it along that dimension
        basis = (
            xr.concat(ts.sizes[other] * [basis], dim=other)
            .transpose("time", "component", other)
            .assign_coords({other: ts[other]})
        )

    if len(components) == 1:
        names = [f"HRF {t}" for t in trial_types]
    else:
        names = [f"HRF {t} {c}" for t in trial_types for c in components]
    regressors = np.zeros((basis.sizes["time"], len(names), ts.sizes[other]))
    for i_type in range(len(trial_types)):
        for i_comp in range(len(components)):
            for i_other, value in enumerate(ts[other].values):
                shape = np.asarray(basis.sel({other: value})[:, i_comp], float)
                regressors[:, i_type * len(components) + i_comp, i_other] = shape / shape.max()

    return DesignMatrix(
        common=xr.DataArray(
            regressors,
            dims=["time", "regressor", other],
            coords={"time": basis.time.values, "regressor": names, other: ts[other].values},
        ),
        channel_wise=[],
    )
