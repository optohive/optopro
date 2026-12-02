"""The Monte Carlo sensitivity of a montage, and scalp regression weighted by it.
Optional and experimental (see EXTRAS.md):

    from optopro.extras.sensitivity import (head_sensitivity, plot_cross_section, plot_sensitivity,
                                               plot_weighted_signal, sensitivity_regression)

head_sensitivity simulates the light of every optode in the standard head (cedalion's
forward model, pmcxcl on the GPU): for each channel, how many mm of its light pass
through each point of the cortex and the scalp. ground_truth uses it to add known
responses to recordings; sensitivity_regression to tell which short channels see the
scalp a long channel sees, used through fNIRSPro as o.scr(sensitivity="cap.nc").
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from optopro._cedalion.dataclasses.recording import Recording

from ..plots.brain import _trim, standard_head, standard_landmarks, standard_surfaces
from ..constants import OPTODE_MAX_MM
from ..constants import BRAIN_SCALE
from ..plots.scheme import colour_of, themed
from ..constants import (
    AT_830_NM,
    OXYGEN_SATURATION,
    REFRACTIVE_INDEX,
    SCATTERING_POWER,
    WATER_ABSORPTION,
    WATER_FRACTION,
)


def _on_the_head(head, geo3d):
    """The optodes on the standard head, for the simulation: registered by the landmarks
    (translation, rotation, one scale), then on the scalp.

    Not head.align_and_snap_to_scalp, which moves each point to the nearest vertex of the
    scalp mesh, about 5 mm apart: an optode's source and detector, 8 mm apart, then land 4
    to 15 mm apart, and a short channel's sensitivity, so its weight, follows that length.
    Here an optode keeps its true separation and direction, and each point goes to the
    closest point of the surface, between the vertices too.
    """
    from optopro._cedalion.geometry.registration import register_trans_rot_isoscale
    from trimesh.proximity import closest_point

    points = standard_landmarks(geo3d)
    moved = points.points.apply_transform(register_trans_rot_isoscale(head.landmarks, points))
    plain = moved.pint.dequantify()
    original = points.pint.to("mm").pint.dequantify()
    labels = [str(label) for label in plain.label.values]
    xyz = plain.values.astype(float)
    wanted = xyz.copy()
    for k, label in enumerate(labels):
        partner = "D" + label[1:]
        if label[0] != "S" or partner not in labels:
            continue
        j = labels.index(partner)
        true = float(np.linalg.norm(original.values[k] - original.values[j]))
        if true > OPTODE_MAX_MM:
            continue
        middle = (xyz[k] + xyz[j]) / 2
        half = (xyz[j] - xyz[k]) / np.linalg.norm(xyz[j] - xyz[k]) * true / 2
        wanted[k], wanted[j] = middle - half, middle + half
    on_scalp, _, _ = closest_point(head.scalp.mesh, wanted)
    return moved.copy(data=on_scalp * moved.data.units)


def _shifted_forward(head, placed, shift_mm: float):
    """The placed optodes, `shift_mm` towards the nose over the head and back on the
    scalp: a rotation about the axis through the ears. Landmarks stay where they are."""
    from trimesh.proximity import closest_point

    landmarks = head.landmarks.pint.dequantify()
    landmarks = {
        str(label).upper(): np.asarray(xyz, float)
        for label, xyz in zip(landmarks.label.values, landmarks.values)
    }
    axis = landmarks["RPA"] - landmarks["LPA"]
    axis /= np.linalg.norm(axis)
    centre = (landmarks["LPA"] + landmarks["RPA"]) / 2

    def rotated(points, angle):
        v = points - centre
        return (
            centre
            + v * np.cos(angle)
            + np.cross(axis, v) * np.sin(angle)
            + axis * np.dot(v, axis)[..., None] * (1 - np.cos(angle))
        )

    xyz = placed.pint.dequantify().values.astype(float)
    optode = np.array(["LANDMARK" not in str(kind) for kind in placed.type.values])
    angle = shift_mm / np.median(np.linalg.norm(np.cross(xyz[optode] - centre, axis), axis=1))
    if (rotated(landmarks["CZ"], angle) - landmarks["CZ"]) @ (landmarks["NZ"] - centre) < 0:
        angle = -angle
    xyz[optode] = closest_point(head.scalp.mesh, rotated(xyz[optode], angle))[0]
    return placed.copy(data=xyz * placed.data.units)


def _forward_model(head, rec: Recording, shift_mm: float = 0.0):
    """cedalion's forward model with the optodes where _on_the_head puts them: its
    constructor moves them to scalp voxels at mesh vertices again, undoing that."""
    import optopro._cedalion.imagereco.forward_model as forward_model

    placed = _on_the_head(head, rec.geo3d)
    if shift_mm:
        placed = _shifted_forward(head, placed, shift_mm)
    model = forward_model.ForwardModel(head, placed, rec._measurement_lists["amp"])
    exact = placed.sel(label=model.optode_pos.label).pint.dequantify()
    model.optode_pos = model.optode_pos.copy(data=exact.values.astype(float))
    return model


# --- the tissues' optical properties at each wavelength ---------------------------------
#
# cedalion 25.1 gives every tissue one set of properties for all wavelengths, those
# published for 830 nm (FIXME in its tissue_properties.py). Here they keep those values at
# 830 nm and change with the wavelength as the tissue's make-up says (see tissue_properties).


def _water_mua(nm) -> np.ndarray:
    """Water's absorption at `nm`, in 1/mm."""
    nm, water = np.atleast_1d(np.asarray(nm, float)), np.asarray(WATER_ABSORPTION)
    if nm.min() < water[0, 0] or nm.max() > water[-1, 0]:
        raise ValueError(
            f"tissue properties are tabulated from {water[0, 0]:.0f} to "
            f"{water[-1, 0]:.0f} nm, not {nm.tolist()}"
        )
    return np.interp(nm, water[:, 0], water[:, 1]) / 10


def _blood_mua_shape(nm) -> np.ndarray:
    """Blood's absorption at `nm`, up to a factor: the haemoglobin at OXYGEN_SATURATION,
    with the extinction coefficients the library converts with (Prahl)."""
    import optopro._cedalion.nirs as nirs

    e = nirs.get_extinction_coefficients("prahl", np.atleast_1d(np.asarray(nm, float)))
    e = e.pint.dequantify() if hasattr(e, "pint") else e
    return (
        OXYGEN_SATURATION * e.sel(chromo="HbO") + (1 - OXYGEN_SATURATION) * e.sel(chromo="HbR")
    ).values


def optical_properties(tissue: str, nm) -> tuple[np.ndarray, np.ndarray]:
    """A tissue's absorption μa and reduced scattering μs' at the wavelengths `nm`, 1/mm.

    Absorption is the blood's and the water's:

        μa(λ) = (μa(830) − W μa,water(830)) · blood(λ) / blood(830)  +  W μa,water(λ)

    with W the tissue's water fraction (WATER_FRACTION) and blood(λ) the haemoglobin's
    extinction at OXYGEN_SATURATION. Scattering falls with the wavelength as a power law,
    μs'(λ) = μs'(830) (λ / 830 nm)^−b, b from Jacques 2013 (SCATTERING_POWER). At 830 nm
    both are cedalion's values (AT_830_NM), so only how they change with the wavelength is
    new. The fluid is water alone, scaled to its 830 nm value.
    """
    mua_830, mus_830 = AT_830_NM[tissue]
    water = WATER_FRACTION[tissue]
    nm = np.atleast_1d(np.asarray(nm, float))
    if water >= 1:
        mua = mua_830 * _water_mua(nm) / _water_mua(830)
    else:
        blood = mua_830 - water * _water_mua(830)[0]
        mua = blood * _blood_mua_shape(nm) / _blood_mua_shape(830) + water * _water_mua(nm)
    mus = mus_830 * (nm / 830) ** -SCATTERING_POWER[tissue]
    return mua, mus


def tissue_properties(segmentation_masks: xr.DataArray, nm) -> np.ndarray:
    """MCX's table of optical properties, one per wavelength: (tissue label + 1, 4,
    wavelength), each row [μa, μs, g, n] in 1/mm, row 0 the air around the head.

    μs is the reduced scattering μs' with an anisotropy g of 0.001, as cedalion has it:
    light that scatters μs' times per mm, evenly in every direction, spreads like light that
    scatters μs times, mostly forwards (the similarity relation, μs' = μs (1 − g)).
    """
    nm = np.atleast_1d(np.asarray(nm, float))
    props = np.zeros((segmentation_masks.sizes["segmentation_type"] + 1, 4, len(nm)))
    props[0, 2:, :] = 1.0  # air: no absorption, n = 1
    for name in segmentation_masks.segmentation_type.values:
        label = int(segmentation_masks.sel(segmentation_type=name).values.max())
        if str(name) not in AT_830_NM:
            raise ValueError(f"no optical properties for the tissue {name!r}")
        mua, mus = optical_properties(str(name), nm)
        props[label, 0], props[label, 1] = mua, mus
        props[label, 2], props[label, 3] = 0.001, REFRACTIVE_INDEX
    return props


def _simulate(model, fluence_fname: str, nm, nphoton: float):
    """cedalion's ForwardModel.compute_fluence_mcx, with each wavelength simulated with its
    own tissue properties instead of the 830 nm ones copied to all of them."""
    from optopro._cedalion.imagereco.forward_model import FluenceFile

    props = tissue_properties(model.head_model.segmentation_masks, nm)
    wavelengths = model.measurement_list.wavelength.unique()
    labels = model.optode_pos.label.values
    at_optodes = xr.DataArray(
        np.zeros((len(labels), len(labels), len(wavelengths))),
        dims=["optode1", "optode2", "wavelength"],
        coords={"optode1": labels, "optode2": labels, "wavelength": wavelengths},
        attrs={"units": "1 / millimeter ** 2"},
    )
    with FluenceFile(fluence_fname, "w") as fluence_file:
        fluence_file.create_fluence_dataset(
            model.optode_pos, wavelengths, model.volume.shape, "1 / millimeter ** 2"
        )
        for i_wl, wavelength in enumerate(wavelengths):
            prop = props[:, :, list(np.asarray(nm, float)).index(float(wavelength))]
            for i_opt, label in enumerate(labels):
                print(
                    f"simulating {label} at {float(wavelength):.0f} nm. "
                    f"{i_wl * len(labels) + i_opt + 1} / {len(wavelengths) * len(labels)}"
                )
                fluence = model._get_fluence_from_mcx(
                    i_opt, nphoton=nphoton, cuda=False, prop=prop, isreflect=1
                )
                at_optodes[i_opt, :, i_wl] = model._fluence_at_optodes(fluence, i_opt)
                fluence_file.set_fluence_by_index(i_opt, i_wl, fluence)
        fluence_file.set_fluence_at_optodes(at_optodes)


def head_sensitivity(
    rec: Recording, path: str | Path | None = None, nphoton: float = 1e8, shift_mm: float = 0.0
) -> xr.DataArray:
    """How strongly each point of the cortex and the scalp affects each channel of this
    recording's montage, (channel, vertex, wavelength), in mm: cedalion's forward model
    (ForwardModel.compute_fluence_mcx, then compute_sensitivity) on the ICBM152 head,
    with the optodes placed as for the brain maps.

        sens = head_sensitivity(rec, "cap_m.nc")     # computed once, then read from the file

    A Monte Carlo simulation of `nphoton` photons from every optode, on the GPU through
    pmcxcl (OpenCL): about 20 s per optode and wavelength at 1e8 on an M3 Pro. The light of every optode is kept on disk while the channels are
    computed (about 50 MB per optode, compressed), then deleted. The result depends only
    on where the optodes are, so on the cap size and the layout: every recording with
    the same size and layout shares it, so give `path` to compute it once. The same
    channel name can lie elsewhere in another size or layout: compute one file for each.

    Each wavelength is simulated with its own tissue properties (tissue_properties), so a
    32-optode cap with three wavelengths takes about 30 minutes.

    `shift_mm` moves the whole cap that far towards the nose before simulating, a cap worn
    off its place: head_sensitivity(rec, "cap_shifted.nc", shift_mm=10), e.g. to test a
    method on a head it was not built from.
    """
    if path is not None and Path(path).exists():
        return _load_sensitivity(path)
    head = standard_head()
    model = _forward_model(head, rec, shift_mm)
    with tempfile.TemporaryDirectory() as tmp:
        fluence = os.path.join(tmp, "fluence.h5")
        target = str(path) if path is not None else os.path.join(tmp, "sensitivity.nc")
        _simulate(model, fluence, rec["amp"].wavelength.values, nphoton)
        model.compute_sensitivity(fluence, target)
        return _load_sensitivity(target)


def _load_sensitivity(path) -> xr.DataArray:
    from optopro._cedalion.io.forward_model import load_Adot

    return load_Adot(str(path)).load()


def sensitivity_regression(
    conc: xr.DataArray,
    sensitivity: xr.DataArray,
    geo3d,
    short_channels,
    long_channels,
    factor: float | None = None,
) -> xr.DataArray:
    """Regress the scalp signal out of each long channel, with weights from the Monte
    Carlo sensitivity instead of fitted ones; through fNIRSPro: o.scr(sensitivity=...).

    Each point of the scalp is assigned to its nearest short channel, which is taken
    to report the scalp's change there. A long channel's scalp signal is then the sum
    of the short channels, each weighted by how much of the long channel's light
    passes through its patch of scalp, relative to how much of its own does (and by
    their distances, to convert between their concentrations):

        w = sum(long's sensitivity over the patch) / sum(short's over the scalp)
              * short distance / long distance

    That prediction is subtracted, scaled by one factor per channel and chromophore,
    fitted to the data (least squares, 0 or above): the shape comes from the physics,
    only the size from the data. SCR fits one weight per short channel instead, and
    with them can fit away part of a response when the scalp changes with the task.

    On responses added to the test recording (tutorial_GroundTruth), with the scalp
    changing with the task and unevenly, and the same simulation making the responses
    (which favours it): with the fitted factor it found 72% of the active channels with
    28% false alarms, with factor=0.75 51% with 9%, against 43% with 17% for SCR then the
    GLM.
    The sensitivity is the standard head's, with the cap where the brain maps put it.

    Refuses a sensitivity simulated with the optodes elsewhere (see _check_positions):
    channel names do not tell, since the same name can lie elsewhere on another cap size
    or layout.

    conc: (channel, chromo, time), µM, band-passed as for SCR. sensitivity:
    head_sensitivity of this montage. geo3d: the optode positions (the recording's).
    factor: how much of the prediction to subtract, the same for every channel: 1 all of it,
    0 nothing. Unset, it is fitted per channel. A fitted factor comes out below 1, since least
    squares shrinks a predictor that is no perfect copy of the signal.
    """
    missing = [
        c
        for c in list(short_channels) + list(long_channels)
        if c not in set(map(str, sensitivity.channel.values))
    ]
    if missing:
        raise ValueError(
            f"the sensitivity has no {', '.join(missing[:5])}"
            f"{' ...' if len(missing) > 5 else ''}: it was computed for "
            f"another montage; compute it for this one (head_sensitivity)"
        )
    weights = _short_weights(conc, sensitivity, geo3d, short_channels, long_channels)

    short = conc.sel(channel=list(short_channels)).pint.dequantify()
    short = (short - short.mean("time")).transpose("chromo", "channel", "time").values
    predicted = np.einsum("ls,cst->lct", weights, short)  # (long, chromo, time)
    corrected = conc.pint.dequantify().copy()
    scales = []
    for i, channel in enumerate(long_channels):
        for j, chromo in enumerate(conc.chromo.values):
            y = corrected.sel(channel=channel, chromo=chromo).values
            r = predicted[i, j]
            scale = _fitted_scale(y, r) if factor is None else factor
            corrected.loc[dict(channel=channel, chromo=chromo)] = y - scale * r
            scales.append((chromo, scale))
    if factor is None:
        for c in conc.chromo.values:
            print(
                f"{c}: median scale of the predicted scalp signal "
                f"{np.median([s for k, s in scales if k == c]):.2f}"
            )
    return corrected.pint.quantify(conc.pint.units)


def _short_weights(conc, sensitivity, geo3d, short_channels, long_channels) -> np.ndarray:
    """How much of each short channel's signal each long channel takes in, (long, short):
    see sensitivity_regression."""
    scalp = sensitivity.isel(vertex=np.where(~sensitivity.is_brain.values)[0])
    scalp = scalp.mean("wavelength")
    head = standard_surfaces()  # the scalp and the landmarks: not the tissue volumes (GBs)
    snapped = _on_the_head(head, geo3d).pint.dequantify()
    snapped = {
        str(label): np.asarray(xyz, float)
        for label, xyz in zip(snapped.label.values, snapped.values)
    }
    scalp_xyz = np.asarray(head.scalp.vertices.pint.dequantify().values, float)

    def middle(channel):
        c = conc.sel(channel=channel)
        return (snapped[str(c.source.values)] + snapped[str(c.detector.values)]) / 2

    channels = list(short_channels) + list(long_channels)
    _check_positions(
        scalp.sel(channel=channels).transpose("channel", "vertex").values,
        scalp_xyz,
        np.array([middle(c) for c in channels]),
    )
    patch = np.argmin(
        ((scalp_xyz[:, None, :] - np.array([middle(s) for s in short_channels])[None]) ** 2).sum(
            -1
        ),
        axis=1,
    )
    own = scalp.sel(channel=list(short_channels)).values.sum(1)
    seen = scalp.sel(channel=list(long_channels)).values
    weights = np.stack(
        [seen[:, patch == k].sum(1) / own[k] for k in range(len(short_channels))], axis=1
    )
    distance = _distances(conc, geo3d)
    return weights * (
        distance.loc[list(short_channels)].values[None, :]
        / distance.loc[list(long_channels)].values[:, None]
    )


def _fitted_scale(y, predicted) -> float:
    """The one factor of a long channel: least squares, 0 or above."""
    return (
        max(predicted @ (y - y.mean()) / (predicted @ predicted), 0.0)
        if predicted @ predicted > 0
        else 0.0
    )


def _weighted_parts(band, sens: xr.DataArray, channel: str, chromo: str):
    """One long channel of a band-passed pipeline, as sensitivity_regression treats it:
    its signal, each short channel times its weight ({channel: (weight, signal)}), and the
    fitted factor."""
    short, _ = band._split()
    conc = band.conc
    weights = _short_weights(conc, sens, band.geo3d, short, [channel])[0]
    plain = conc.pint.dequantify()
    x = plain.sel(channel=list(short), chromo=chromo).transpose("channel", "time").values
    x = x - x.mean(1, keepdims=True)
    y = plain.sel(channel=channel, chromo=chromo).values
    return (
        y,
        {s: (w, w * xs) for s, w, xs in zip(map(str, short), weights, x)},
        _fitted_scale(y, weights @ x),
    )


@themed
def plot_weighted_signal(
    o,
    sens: xr.DataArray,
    channel: str,
    chromo: str = "HbO",
    shade: list[str] | None = None,
    time: tuple | None = None,
):
    """How scr(sensitivity=...) corrects one long channel, on the recording; returns the
    figure.

        fig = plot_weighted_signal(o, sens, "SL16DL15", shade=["Tap left"], time=(300, 420))

    Three rows: each short channel times its weight; their sum times the fitted factor,
    the predicted scalp signal, over the long channel; and the long channel minus that,
    what the regression returns. o: the pipeline before any scalp correction.
    """
    import matplotlib.pyplot as plt

    band = o.copy().filter("conc", (0.01, 0.5))
    long = band._split()[1]
    if channel not in long:
        raise ValueError(f"{channel} is not a long channel kept by this pipeline: e.g. {long[:3]}")
    y, parts, scale = _weighted_parts(band, sens, channel, chromo)
    t = band.conc.time.values
    window = np.ones(len(t), bool) if time is None else (t >= time[0]) & (t <= time[1])
    ranked = sorted(parts, key=lambda s: parts[s][0], reverse=True)
    predicted = scale * sum(parts[s][1] for s in ranked)
    y = y - y[window].mean()
    predicted = predicted - predicted[window].mean()
    corrected = y - predicted

    fig, axes = plt.subplots(3, 1, figsize=(12, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.08, hspace=0.42)
    colours = (colour_of("methods")[0], colour_of("methods")[2], colour_of("methods")[1])
    total = sum(parts[s][0] for s in ranked)
    named = [s for s in ranked[:3] if parts[s][0] >= 0.01 * total]  # the rest has next to no weight
    for name, colour in zip(named, colours):
        weight, signal = parts[name]
        axes[0].plot(
            t[window], signal[window], color=colour, lw=1.3, label=f"{name} × {weight:.2f}"
        )
    others = [s for s in ranked if s not in named and parts[s][0] >= 0.01 * total]
    if others:
        axes[0].plot(
            t[window],
            sum(parts[s][1] for s in others)[window],
            color=colour_of("before"),
            lw=1,
            label=f"the other {len(others)} with weight",
        )
    axes[1].plot(
        t[window], y[window], color=colour_of("before"), lw=1.2, label=f"{channel}, measured"
    )
    axes[1].plot(
        t[window],
        predicted[window],
        color=colour_of("text"),
        lw=1.5,
        label=f"predicted scalp signal: their sum × {scale:.2f}",
    )
    axes[2].plot(t[window], y[window], color=colour_of("before"), lw=0.9, label="measured")
    axes[2].plot(
        t[window],
        corrected[window],
        color=colour_of("methods")[3],
        lw=1.6,
        label="measured − predicted: what scr(sensitivity=...) returns",
    )
    heads = (
        "1. The short channels, each times its weight from the simulation",
        "2. Their sum, times the one factor fitted to the data, predicts the scalp signal",
        "3. Subtracted from the long channel",
    )
    blocks = (
        band.rec.stim if shade is None else band.rec.stim[band.rec.stim["trial_type"].isin(shade)]
    )
    for ax, head in zip(axes, heads):
        if shade is not None:
            for _, block in blocks.iterrows():
                ax.axvspan(
                    block.onset,
                    block.onset + block.duration,
                    color=colour_of("block"),
                    alpha=0.15,
                    lw=0,
                )
        ax.set_title(head, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(f"{chromo} (µM)")
        ax.legend(loc="upper right", ncol=4, fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    if time is not None:
        axes[0].set_xlim(*time)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(
        f"The Monte Carlo weights on the recording: {channel}",
        x=0.07,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    return fig


@themed
def plot_cross_section(
    o,
    channel: str,
    sensitivity: str | Path | xr.DataArray,
    factor: float | None = None,
    path: str | Path | None = None,
):
    """What o.scr(sensitivity=..., factor=...) removes from one long channel, in a slice
    through the head along its source and detector; returns the figure.

        fig = plot_cross_section(o, "SL16DL15", sensitivity="cap.nc", factor=0.75, path="slice.npz")

    Takes `sensitivity` and `factor` as scr does. One row each for HbO and HbR. Left, the
    channel's light: how strongly each point affects its reading. Middle, what the
    regression removes, in the model behind the weights: the factor times the light in the
    skin (the weights are built so that the short channels stand for the whole skin the long
    channel sees), plus the small share of the brain the short channels see themselves.
    Right, what stays. The skull and the fluid carry no blood change in the model, so nothing
    is removed there and their light stays. The colour scale is linear, so that 38% left looks like 38%, and
    ends at twice the middle of the channel: the few mm under the optodes are stronger. Above each row, the measured sizes: the channel's
    signal on the recording before and after, in µM, and the factor. factor: from 0 to 1, by
    default fitted per chromophore as scr does. o: the pipeline before any scalp correction,
    which says which short channels are kept and fits the factor.

    The sensitivity file holds surfaces only, so the slice needs the light of the optodes
    involved simulated again (about 20 s each on a GPU, the few that carry 97% of the
    weights); give `path` to keep it, as for head_sensitivity. It belongs to that channel and
    the short channels kept when it was made.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    if factor is not None and not 0 <= factor <= 1:
        raise ValueError(f"factor={factor}: from 0 to 1, as in o.scr(sensitivity=path, factor=1)")
    sens = sensitivity if isinstance(sensitivity, xr.DataArray) else _load_sensitivity(sensitivity)
    band = o.copy().filter("conc", (0.01, 0.5))
    short, long = band._split()
    if channel not in long:
        raise ValueError(f"{channel} is not a long channel kept by this pipeline: e.g. {long[:3]}")
    conc = band.conc
    sizes = {}
    for chromo in ("HbO", "HbR"):
        signal, parts, fitted = _weighted_parts(band, sens, channel, chromo)
        scale = fitted if factor is None else factor
        sizes[chromo] = dict(
            scale=scale,
            before=float(np.std(signal)),
            after=float(np.std(signal - scale * sum(p[1] for p in parts.values()))),
        )
    with_distance = np.array([parts[str(c)][0] for c in short])
    distance = _distances(conc, band.geo3d)
    weights = (
        with_distance * distance[channel] / distance.loc[list(short)].values
    )  # in optical density
    surfaces = sens.sel(channel=[channel] + list(short)).mean("wavelength")
    on = lambda mask: surfaces.isel(vertex=np.where(mask)[0]).sum("vertex")
    brain_part, skin_part = on(sens.is_brain.values), on(~sens.is_brain.values)
    leak = float(
        weights
        @ brain_part.sel(channel=list(short)).values
        / brain_part.sel(channel=channel).values
    )
    skin = float(
        weights @ skin_part.sel(channel=list(short)).values / skin_part.sel(channel=channel).values
    )
    if path is not None and Path(path).exists():
        cut = dict(np.load(path))
        if str(cut["channel"]) != channel:
            raise ValueError(
                f"{path} holds the slice of {cut['channel']}, not {channel}: give "
                f"another path to simulate this one"
            )
    else:
        cut = _slice_of(band.rec, channel, dict(zip(map(str, short), weights)))
        if path is not None:
            np.savez_compressed(path, **cut)

    light = LinearSegmentedColormap.from_list(
        "light", ["#f7f4ee", "#f6c58f", "#e8743b", "#b2182b", "#4a0c1f"]
    )
    us, vs, tissue, long_light = cut["us"], cut["vs"], cut["tissue"], cut["long"]
    middle = tissue[:, np.argmin(np.abs(us - float(cut["length"]) / 2))]
    reference = long_light[:, np.argmin(np.abs(us - float(cut["length"]) / 2))][middle > 0].max()
    share = long_light / reference
    norm = plt.Normalize(0, 2)
    extent = [us[0], us[-1], vs[-1], vs[0]]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.83, bottom=0.17, wspace=0.05, hspace=0.42)
    how = "fitted to the data" if factor is None else "as given"
    for row, (chromo, size) in zip(axes, sizes.items()):
        before, after, scale = size["before"], size["after"], size["scale"]
        removed_share = np.where(
            tissue == 1, scale * skin, np.where(tissue >= 4, scale * leak, 0.0)
        )
        panels = [
            (f"{chromo}: the light of {channel}", share),
            (f"Removed in the model: {scale:.2f} × the skin", share * removed_share),
            ("What stays", share * (1 - removed_share)),
        ]
        for ax, (title, values) in zip(row, panels):
            ax.imshow(
                np.where(tissue > 0, values, np.nan),
                cmap=light,
                norm=norm,
                aspect="equal",
                extent=extent,
                interpolation="bilinear",
            )
            ax.contour(
                us, vs, tissue, levels=[1.5, 2.5, 3.5], colors=colour_of("text"), linewidths=0.6
            )
            ax.plot(
                [0, float(cut["length"])], [0, 0], ls="", marker="v", color=colour_of("text"), ms=8
            )
            ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("depth below the scalp (mm)")
        for numbers, name in (((1,), "scalp"), ((2,), "skull"), ((4, 5), "brain")):
            rows = np.where(np.isin(middle, numbers))[0]
            if len(rows):
                row[0].text(
                    us[-1] - 1, vs[int(np.median(rows))], name, fontsize=8, ha="right", va="center"
                )
        top = row[0].get_position().y1
        fig.text(
            0.055,
            top + 0.058,
            f"{chromo}, measured on the recording: {before:.3f} → {after:.3f} µM "
            f"(standard deviation), {100 * (1 - after / before):.0f}% smaller. Factor {scale:.2f}, {how}.",
            fontsize=9.5,
            color=colour_of("text"),
        )
        fig.text(
            0.055,
            top + 0.034,
            f"In the model: of a change of blood in the skin it removes {100 * scale * skin:.0f}%, "
            f"of one in the brain {100 * scale * leak:.1f}%; the skull and the fluid carry none.",
            fontsize=9.5,
            color=colour_of("label"),
        )
    for ax in axes[1]:
        ax.set_xlabel("along the channel (mm); ▼ source and detector")
    call = "" if factor is None else f", factor={factor:g}"
    fig.suptitle(
        f"What scr(sensitivity=...{call}) removes from {channel}",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.925,
        f"Short channels {', '.join(map(str, cut['shorts']))}.",
        fontsize=9.5,
        color=colour_of("label"),
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=light),
        cax=fig.add_axes([0.25, 0.075, 0.5, 0.02]),
        orientation="horizontal",
        extend="max",
    )
    bar.set_ticks([0, 0.5, 1, 1.5, 2], labels=["0", "50%", "100%", "150%", "200%, and more"])
    bar.set_label(
        "how strongly a point affects the channel, relative to the middle of the channel (linear scale)",
        fontsize=9,
    )
    return fig


def _slice_of(rec, channel: str, weights: dict) -> dict:
    """The long channel and its weighted short channels in a slice along it, and the tissue
    there; the light of the optodes carrying 97% of the weights simulated again."""
    import contextlib
    import io

    from scipy.ndimage import map_coordinates

    head = standard_head()
    model = _forward_model(head, rec)
    labels = list(model.optode_pos.label.values)
    position = dict(zip(labels, np.asarray(model.optode_pos.values, float)))
    amp = rec["amp"]
    ends = {
        str(c): (str(s), str(d))
        for c, s, d in zip(amp.channel.values, amp.source.values, amp.detector.values)
    }
    simulated = {}
    nm = float(amp.wavelength.max())  # the longest, as plot_sensitivity shows
    prop = tissue_properties(head.segmentation_masks, [nm])[:, :, 0]

    def field(name):
        source, detector = ends[name]
        for optode in (source, detector):
            if optode not in simulated:
                with contextlib.redirect_stdout(io.StringIO()):
                    simulated[optode] = model._get_fluence_from_mcx(
                        labels.index(optode), nphoton=1e8, cuda=False, prop=prop, isreflect=1
                    )
        at_detector = model._fluence_at_optodes(simulated[source], labels.index(source))
        return simulated[source] * simulated[detector] / at_detector[labels.index(detector)]

    ranked = sorted(weights, key=weights.get, reverse=True)
    total = sum(weights.values())
    used = [s for k, s in enumerate(ranked) if sum(weights[r] for r in ranked[:k]) / total < 0.97]
    long_light = field(channel)
    predicted = sum(weights[s] * field(s) for s in used)

    tissue = np.zeros(head.segmentation_masks.shape[1:], np.int8)
    for number, name in enumerate(["scalp", "skull", "csf", "gm", "wm"], 1):
        tissue[head.segmentation_masks.sel(segmentation_type=name).values > 0] = number
    source, detector = position[ends[channel][0]], position[ends[channel][1]]
    length = float(np.linalg.norm(detector - source))
    along = (detector - source) / length
    down = np.asarray(head.scalp.mesh.vertices, float).mean(0) - (source + detector) / 2
    down -= down @ along * along
    down /= np.linalg.norm(down)
    us, vs = np.arange(-20, length + 20, 0.5), np.arange(-4, 38, 0.5)
    U, V = np.meshgrid(us, vs)
    points = (source[:, None, None] + along[:, None, None] * U + down[:, None, None] * V).reshape(
        3, -1
    )

    def cut(volume, order=1):
        return map_coordinates(volume, points, order=order).reshape(U.shape)

    in_tissue = [np.isin(tissue, numbers) for numbers in ((1,), (2,), (3,), (4, 5))]
    return dict(
        channel=channel,
        shorts=np.array(used),
        us=us,
        vs=vs,
        length=length,
        long=cut(long_light).astype("f4"),
        predicted=cut(predicted).astype("f4"),
        path_long=np.array([long_light[m].sum() for m in in_tissue]),
        path_short=np.array([predicted[m].sum() for m in in_tissue]),
        tissue=cut(tissue, order=0).astype("i1"),
    )


@themed
def plot_sensitivity(sens: xr.DataArray, rec: Recording, channel: str | list[str] | None = None):
    """The sensitivity map on the brain, from the left, above and the right; returns the figure.

        fig = plot_sensitivity(sens, rec)                              # the whole cap
        fig = plot_sensitivity(sens, rec, ["SL16DL15", "SL12DL13"])    # only these channels

    Without `channel`, all the long channels (20-40 mm) added up: where the cap can see. With
    one name or a list, only those channels added up; the title then gives the share of their
    sensitivity that lies in the brain. At the longest wavelength and on a log scale, relative
    to the strongest point.
    """
    import matplotlib.pyplot as plt
    import pyvista as pv
    from matplotlib.colors import LinearSegmentedColormap

    from ..constants import VIEW_ANGLES

    if channel is None:
        distance = _distances(rec["amp"], rec.geo3d)
        channels = [
            c
            for c in map(str, sens.channel.values)
            if c in distance.index and 20 <= distance[c] <= 40
        ]
    else:
        channels = [channel] if isinstance(channel, str) else list(channel)
        missing = [c for c in channels if c not in set(map(str, sens.channel.values))]
        if missing or not channels:
            raise ValueError(
                f"the sensitivity has no channel {', '.join(missing) or '(none given)'}; "
                f"o.long_channels lists the long channels of a recording"
            )
    plain = "#e9e4dc"
    light = LinearSegmentedColormap.from_list(
        "light", [plain, "#f6c58f", "#e8743b", "#b2182b", "#4a0c1f"]
    )
    head = standard_head()
    is_brain = sens.is_brain.values
    values = (
        sens.sel(wavelength=float(sens.wavelength.max()), channel=channels)
        .transpose("channel", "vertex")
        .values
    )
    covered = values[:, is_brain].sum(0)
    mesh = pv.PolyData(
        np.asarray(head.brain.mesh.vertices, float),
        np.hstack([np.full((len(head.brain.mesh.faces), 1), 3), head.brain.mesh.faces]).astype(
            np.int64
        ),
    )
    mesh.point_data["v"] = np.log10(np.clip(covered / covered.max(), 1e-6, None))
    centre = np.asarray(head.brain.mesh.vertices, float).mean(0)

    def view(name):
        direction, up, distance_mm = VIEW_ANGLES[name]
        plotter = pv.Plotter(off_screen=True, window_size=(640, 600))
        plotter.set_background(colour_of("background"))
        plotter.add_mesh(
            mesh,
            scalars="v",
            cmap=light,
            clim=(-2, 0),
            below_color=plain,
            smooth_shading=True,
            show_scalar_bar=False,
            ambient=0.45,
            diffuse=0.6,
            specular=0,
        )
        plotter.camera_position = [
            tuple(centre + np.array(direction) * distance_mm * 0.62),
            tuple(centre),
            up,
        ]
        image = plotter.screenshot(return_img=True, scale=BRAIN_SCALE)
        plotter.close()
        return _trim(image)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.17, wspace=0.03)
    for ax, name in zip(axes, ("left", "top", "right")):
        ax.imshow(view(name))
        ax.axis("off")
        ax.set_title(f"from the {name}" if name != "top" else "from above", fontsize=10)
    if channel is None:
        title = f"Where the cap can see: {len(channels)} long channels added up"
    else:
        names = ", ".join(channels) if len(channels) <= 6 else f"{len(channels)} channels"
        title = (
            f"Where {names} can see: {100 * covered.sum() / values.sum():.1f}% of it in the brain"
        )
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    bar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=light, norm=plt.Normalize(-2, 0)),
        cax=fig.add_axes([0.3, 0.09, 0.4, 0.028]),
        orientation="horizontal",
    )
    bar.set_ticks([-2, -1, 0], labels=["1%", "10%", "100%"])
    bar.set_label("sensitivity on the cortex, relative to its strongest point", fontsize=9)
    return fig


def _check_positions(scalp, scalp_xyz, middles, note_mm: float = 3.0, refuse_mm: float = 15.0):
    """Whether a sensitivity was simulated with the optodes where this recording has them.

    A channel's scalp sensitivity centres between its source and detector, so the file
    itself says where it was simulated, without storing the positions. The median distance
    to the recording's channel midpoints (mm, on the standard head): 1 for the right file,
    3 to 5 for another cap size, 10 with the optodes moved 1 cm, 19 with 2 cm, about 70 for
    the same names in another numbering. Above refuse_mm it raises; above note_mm it says
    so. The regression held up with the file 1 cm off, hence the gap between the two.

    scalp: (channel, vertex). scalp_xyz: (vertex, 3). middles: (channel, 3).
    """
    centres = scalp @ scalp_xyz / scalp.sum(axis=1, keepdims=True)
    off = float(np.median(np.linalg.norm(centres - middles, axis=1)))
    if off > refuse_mm:
        raise ValueError(
            f"the sensitivity was simulated with the optodes elsewhere: its "
            f"channels lie {off:.0f} mm (median) from this recording's. It "
            f"belongs to another cap size or layout; compute one for this "
            f"recording (head_sensitivity)"
        )
    if off > note_mm:
        print(
            f"The sensitivity's channels lie {off:.0f} mm (median) from this recording's, "
            f"as for another cap size; head_sensitivity "
            f"on this recording would fit exactly."
        )


def _distances(conc, geo3d):
    """Source-detector distance of every channel of conc, mm."""
    geo = geo3d.pint.to("mm").pint.dequantify()
    return pd.Series(
        {
            str(c): float(
                np.linalg.norm(geo.sel(label=str(s)).values - geo.sel(label=str(d)).values)
            )
            for c, s, d in zip(conc.channel.values, conc.source.values, conc.detector.values)
        }
    )
