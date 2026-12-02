"""The Monte Carlo extras: an added response comes back exactly as the truth says;
the scalp regression weighted by the sensitivity.

The Monte Carlo simulation itself (head_sensitivity) needs a GPU and minutes, so a
stand-in sensitivity of random values is used: the mechanics do not depend on it.
"""

import numpy as np
import pytest
import xarray as xr

from conftest import DATA


def _stand_in(rec):
    """A sensitivity of the right shape, (channel, vertex, wavelength), random values."""
    from optopro.plots.brain import standard_head

    head = standard_head()
    n_brain, n_scalp = head.brain.nvertices, head.scalp.nvertices
    amp = rec["amp"]
    values = np.random.default_rng(0).uniform(
        0, 1e-3, (amp.sizes["channel"], n_brain + n_scalp, amp.sizes["wavelength"])
    )
    return xr.DataArray(
        values.astype(np.float32),
        dims=("channel", "vertex", "wavelength"),
        coords={
            "channel": amp.channel.values,
            "wavelength": amp.wavelength.values,
            "is_brain": ("vertex", np.arange(n_brain + n_scalp) < n_brain),
        },
    )


def _stand_in_on_scalp(rec, channels=None):
    """_stand_in, with each channel's scalp sensitivity centred between its optodes, as a
    real simulation's is; `channels` puts them where those channels lie instead."""
    from optopro.plots.brain import standard_head, standard_landmarks

    sens = _stand_in(rec)
    head = standard_head()
    snapped = head.align_and_snap_to_scalp(
        standard_landmarks(rec.geo3d), mode="trans_rot_isoscale"
    ).pint.dequantify()
    optode = {str(l): np.asarray(v, float) for l, v in zip(snapped.label.values, snapped.values)}
    amp = rec["amp"]
    middle = {
        str(c): (optode[str(s)] + optode[str(d)]) / 2
        for c, s, d in zip(amp.channel.values, amp.source.values, amp.detector.values)
    }
    xyz = np.asarray(head.scalp.vertices.pint.dequantify().values, float)
    where = list(map(str, amp.channel.values)) if channels is None else channels
    values = sens.values.copy()
    for i, c in enumerate(where):
        gauss = np.exp(-((xyz - middle[c]) ** 2).sum(1) / (2 * 15.0**2))
        values[i, ~sens.is_brain.values] = gauss[:, None]
    return sens.copy(data=values)


def test_inject_activation():
    """fNIRSPro's conc of the injected recording, minus the original's, averaged over
    the synthetic blocks, is the truth; the most activated long channel shows peak_uM."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.ground_truth import inject_activation, synthetic_blocks
    from optopro.fnirs.block import block_means

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    blocks = synthetic_blocks(rec, n=8, seed=1)
    injected, truth = inject_activation(
        rec, _stand_in(rec), blocks, at="C3", peak_uM=0.15, scalp_uM=0.1
    )

    assert np.isclose(truth.loc[truth.distance >= 20, "brain HbO"].max(), 0.15)
    assert np.isclose(truth.loc[truth.distance <= 10, "scalp HbO"].median(), 0.1)
    added = fNIRSPro(injected).conc.pint.dequantify() - fNIRSPro(rec).conc.pint.dequantify()
    measured = block_means(added, blocks, "synthetic", 15).mean("block").to_pandas()
    expected = (truth["brain HbO"] + truth["scalp HbO"]).reindex(measured.index)
    assert np.allclose(measured["HbO"], expected, atol=1e-9)
    assert (injected.stim["trial_type"] == "synthetic").sum() == len(blocks)


def test_scalp_map():
    """An uneven scalp change averages 1 over the scalp; a uniform map is no map."""
    from optopro import read_snirf
    from optopro.extras.ground_truth import inject_activation, scalp_map, synthetic_blocks

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    sens = _stand_in(rec)
    uneven = scalp_map(sens, seed=1)
    assert np.isclose(uneven.mean(), 1, atol=0.05) and (uneven > 0).all()
    blocks = synthetic_blocks(rec, n=8, seed=1)
    flat = np.ones(int((~sens.is_brain.values).sum()))
    _, plain = inject_activation(rec, sens, blocks, peak_uM=0, scalp_uM=0.1)
    _, mapped = inject_activation(rec, sens, blocks, peak_uM=0, scalp_uM=0.1, scalp_map=flat)
    assert np.allclose(plain["scalp HbO"], mapped["scalp HbO"])


def test_inject_blob():
    """cedalion's blob as the activation: a Gaussian along the cortex, sized like the patch,
    the same peak in channel space; a sensitivity of another head model is refused."""
    from optopro import read_snirf
    from optopro.extras.ground_truth import _blob, inject_activation, synthetic_blocks
    from optopro.plots.brain import standard_head

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    sens = _stand_in(rec)
    blocks = synthetic_blocks(rec, n=8, seed=1)
    _, patch = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15)
    _, blob = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15, shape="blob")
    assert blob.attrs["shape"] == "blob" and patch.attrs["shape"] == "patch"
    assert np.isclose(blob.loc[blob.distance >= 20, "brain HbO"].max(), 0.15)
    assert not np.allclose(blob["brain HbO"], patch["brain HbO"])
    assert (blob["brain HbO"] * patch["brain HbO"]).sum() > 0  # the same channels, same sign

    head = standard_head()
    xyz = head.brain.vertices.pint.dequantify().values
    weights = _blob(head, xyz, xyz[12000], 5.0)
    assert weights.shape == (len(xyz),) and weights[12000] == 1.0 and weights.min() >= 0
    assert 3 < (weights > 0.5).sum() < (weights > 0.01).sum() < len(xyz) / 4
    near = np.linalg.norm(xyz - xyz[12000], axis=1) < 5
    assert weights[near].mean() > weights[~near].mean() * 10

    with pytest.raises(ValueError, match='"patch" or "blob"'):
        inject_activation(rec, sens, blocks, shape="cone")
    with pytest.raises(ValueError, match="another head model"):
        inject_activation(rec, sens.isel(vertex=slice(100, None)), blocks)


def test_motion_artifacts():
    """Known spikes and steps are added to the intensity, repeatably, only where asked;
    TDDR removes a good part of them, and a step that changes nothing scores 0."""
    import contextlib
    import io

    from optopro import fNIRSPro, read_snirf
    from optopro.extras.ground_truth import add_motion_artifacts, artifact_removal

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    dirty_rec, timing = add_motion_artifacts(rec, n_spikes=8, n_shifts=3, seed=1)
    assert timing["trial_type"].value_counts().to_dict() == {"spike": 8, "shift": 3}
    assert (timing["onset"].between(20, 664.5 - 20)).all() and timing[
        "onset"
    ].is_monotonic_increasing
    again, _ = add_motion_artifacts(rec, n_spikes=8, n_shifts=3, seed=1)
    assert np.array_equal(
        again["amp"].pint.dequantify().values, dirty_rec["amp"].pint.dequantify().values
    )

    def values(r):  # the recording keeps its milliseconds, the copy has seconds
        return r["amp"].pint.dequantify().transpose("channel", "wavelength", "time").values

    added = values(dirty_rec) - values(rec)
    assert added.min() >= 0 and added.max() > 0  # positive, and there
    assert dirty_rec.stim.equals(rec.stim)

    one, _ = add_motion_artifacts(rec, n_spikes=5, n_shifts=0, channels=["SL16DL15"], seed=2)
    moved = np.abs(values(one) - values(rec)).max(axis=(1, 2)) > 0
    assert [str(c) for c in rec["amp"].channel.values[moved]] == ["SL16DL15"]
    none, empty = add_motion_artifacts(rec, n_spikes=0, n_shifts=0)
    assert empty.empty and np.array_equal(values(none), values(rec))
    with pytest.raises(ValueError, match="too short"):
        add_motion_artifacts(rec, margin_s=400)

    with contextlib.redirect_stdout(io.StringIO()):
        clean = fNIRSPro(rec).interpolate()
        dirty = fNIRSPro(dirty_rec).interpolate()
        fixed = dirty.copy().tddr()
    table, summary = artifact_removal(clean, dirty, fixed)
    assert summary["removed (median)"] > 0.3 and summary["worse"] < 0.5 and summary["dropped"] == 0
    assert (table["dirty"] > 0).all() and len(table) == summary["channels"]
    nothing, summary = artifact_removal(clean, dirty, dirty)
    assert np.allclose(nothing["removed"], 0) and summary["worse"] == 0
    with pytest.raises(ValueError, match="no channel"):
        artifact_removal(clean, dirty, fNIRSPro(rec).interpolate().snr(threshold=1e9))


def test_sensitivity_regression():
    """Long channels lose the scalp signal predicted from the short channels, never
    gain variance; short channels stay as they were."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import sensitivity_regression

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5))
    short, long = o._split()
    before = o.conc.pint.dequantify()
    after = sensitivity_regression(o.conc, _stand_in_on_scalp(rec), o.geo3d, short, long)
    after = after.pint.dequantify()
    assert np.array_equal(after.sel(channel=short).values, before.sel(channel=short).values)
    assert (
        after.sel(channel=long).var("time") <= before.sel(channel=long).var("time") + 1e-12
    ).all()
    assert not np.allclose(after.sel(channel=long).values, before.sel(channel=long).values)


def test_sensitivity_regression_refuses_other_positions():
    """A sensitivity with the right channel names, simulated with the optodes elsewhere,
    is refused: names do not tell, since another size or layout reuses them."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import sensitivity_regression

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5))
    short, long = o._split()
    elsewhere = _stand_in_on_scalp(rec, channels=list(map(str, rec["amp"].channel.values[::-1])))
    with pytest.raises(ValueError, match="optodes elsewhere"):
        sensitivity_regression(o.conc, elsewhere, o.geo3d, short, long)


def test_shipped_sensitivity():
    """The simulation shipped for the tapping recordings' cap reads without a GPU, and
    covers every channel of the recording (it was made for the same cap with two midline
    optodes more)."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import head_sensitivity

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    path = DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz"
    simulated = set(map(str, head_sensitivity(rec, path).channel.values))
    assert set(map(str, rec["amp"].channel.values)) <= simulated
    o = (
        fNIRSPro(rec)
        .interpolate()
        .snr()
        .cv()
        .cardiac()
        .sci()
        .psp()
        .filter("conc", (0.01, 0.5))
        .scr(sensitivity=str(path))
    )
    assert o.method == "scr"


def test_monte_carlo_weights_are_named():
    """Figures and tables tell the Monte Carlo weights from plain SCR, also in a comparison
    of the two, which share their step names; the logic still sees "scr"."""
    from optopro import fNIRSPro, read_snirf

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5))
    plain = o.copy().scr()
    weighted = o.copy().scr(sensitivity=str(DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz"))
    assert weighted.method == plain.method == "scr"
    assert plain._name == "SCR"
    assert weighted._name == "SCR (Monte Carlo weights)"
    assert weighted._differences(plain) == ("SCR (Monte Carlo weights)", "SCR")


def test_plot_sensitivity():
    """Always the brain from three sides; with channels, only their sensitivity."""
    import matplotlib

    matplotlib.use("Agg")
    from optopro import read_snirf
    from optopro.extras.sensitivity import head_sensitivity, plot_sensitivity

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    whole, two = plot_sensitivity(sens, rec), plot_sensitivity(sens, rec, ["SL16DL15", "SL12DL13"])
    assert len(whole.axes) == len(two.axes) == 4  # three views and the colour bar
    assert "SL16DL15, SL12DL13" in two._suptitle.get_text()
    assert "cap can see" in whole._suptitle.get_text()
    assert not (whole.axes[0].images[0].get_array() == two.axes[0].images[0].get_array()).all()
    with pytest.raises(ValueError, match="no channel SXDX"):
        plot_sensitivity(sens, rec, ["SL16DL15", "SXDX"])


def test_response_curves():
    """The injected signal as a curve: its mean over the block is the truth's."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.ground_truth import (
        inject_activation,
        recovery,
        response_curves,
        synthetic_blocks,
    )
    from optopro.extras.sensitivity import head_sensitivity

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    blocks = synthetic_blocks(rec, n=6, gap_s=(15, 25), seed=1)
    injected, truth = inject_activation(rec, sens, blocks, at="C3", radius_mm=30, peak_uM=0.3)
    o = (
        fNIRSPro(injected)
        .interpolate()
        .snr()
        .cv()
        .cardiac()
        .sci()
        .psp()
        .filter("conc", (0.01, 0.5))
        .scr()
    )
    found, true = response_curves(o, truth)
    assert list(found.columns) == ["active", "quiet"] and found.index.equals(true.index)
    table, _ = recovery(o, truth)
    block = true[(true.index >= 0) & (true.index < 15)].mean()
    assert abs(block["active"] - table.loc[table.kind == "active", "true"].mean()) < 1e-3
    assert abs(block["quiet"]) < 0.03


def test_benchmark():
    """One response and one null per method: a row each, the AUC in [0, 1] where there
    are active channels, none for the null."""
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.ground_truth import benchmark
    from optopro.extras.sensitivity import head_sensitivity

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    scr = lambda r: (
        fNIRSPro(r).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5)).scr()
    )
    results = benchmark(rec, sens, {"SCR": scr}, sizes=(0.3,), n=1, nulls=1)
    assert list(results["size"]) == [0.3, 0.0] and (results["method"] == "SCR").all()
    assert 0 <= results["auc"][0] <= 1 and np.isnan(results["auc"][1])


def test_plot_overlap():
    """Each channel's light against the injected patch: one panel per channel."""
    import matplotlib

    matplotlib.use("Agg")
    from optopro import read_snirf
    from optopro.extras.ground_truth import inject_activation, plot_overlap, synthetic_blocks
    from optopro.extras.sensitivity import head_sensitivity

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    blocks = synthetic_blocks(rec, n=2, gap_s=(15, 25), seed=1)
    _, truth = inject_activation(rec, sens, blocks, at="C3", radius_mm=30)
    fig = plot_overlap(sens, truth, ["SL12DL13", "SL16DL15"])
    assert len([a for a in fig.axes if a.images]) == 2


def test_plot_cross_section():
    """The shipped slice reads without a GPU; a slice kept for another channel is refused."""
    import matplotlib

    matplotlib.use("Agg")
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import head_sensitivity, plot_cross_section

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp()
    path = DATA / "mc" / "SL16DL15.cross_section.npz"
    assert (
        len(plot_cross_section(o, "SL16DL15", sens, path=path).axes) == 7
    )  # two rows of three slices, one colour bar
    assert any(
        "Factor 0.75, as given" in text.get_text()
        for text in plot_cross_section(o, "SL16DL15", sens, factor=0.75, path=path).texts
    )
    with pytest.raises(ValueError, match="from 0 to 1"):
        plot_cross_section(o, "SL16DL15", sens, factor=1.5, path=path)
    with pytest.raises(ValueError, match="holds the slice"):
        plot_cross_section(o, "SL12DL15", sens, path=path)


def test_plot_weighted_signal():
    """What the figure shows as the result is what scr(sensitivity=...) returns."""
    import matplotlib

    matplotlib.use("Agg")
    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import (
        _weighted_parts,
        head_sensitivity,
        plot_weighted_signal,
    )

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    path = DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz"
    sens = head_sensitivity(rec, path)
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp()
    band = o.copy().filter("conc", (0.01, 0.5))
    y, parts, scale = _weighted_parts(band, sens, "SL16DL15", "HbO")
    corrected = y - scale * sum(signal for _, signal in parts.values())
    returned = (
        o.copy().filter("conc", (0.01, 0.5)).scr(sensitivity=str(path)).conc.pint.dequantify()
    )
    assert np.allclose(corrected, returned.sel(channel="SL16DL15", chromo="HbO").values, atol=1e-6)
    assert len(plot_weighted_signal(o, sens, "SL16DL15", time=(300, 420)).axes) == 3


def test_sensitivity_factor():
    """A fixed factor scales the prediction: 0 changes nothing, 1 subtracts it whole, and the
    fitted one lies where least squares puts it; a factor without a sensitivity is refused."""
    from optopro import fNIRSPro, read_snirf

    folder = DATA / "fnirs"
    rec = read_snirf(folder / "finger_tapping_1.snirf")[0]
    path = str(DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    o = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5))
    plain = lambda p: p.conc.pint.dequantify().sel(channel="SL16DL15", chromo="HbO").values
    before = plain(o)
    assert np.allclose(plain(o.copy().scr(sensitivity=path, factor=0)), before)
    full = plain(o.copy().scr(sensitivity=path, factor=1)) - before
    half = plain(o.copy().scr(sensitivity=path, factor=0.5)) - before
    assert np.allclose(half, full / 2)
    fitted = plain(o.copy().scr(sensitivity=path)) - before
    assert 0 < float(fitted @ full / (full @ full)) < 1
    named = o.copy().scr(sensitivity=path, factor=1)
    assert named._name == "SCR (Monte Carlo weights, factor 1)" and named.method == "scr"
    with pytest.raises(ValueError, match="only with sensitivity"):
        o.copy().scr(factor=1)
    with pytest.raises(ValueError, match="from 0 to 1"):
        o.copy().scr(sensitivity=path, factor=1.5)


def test_shifted_cap():
    """shift_mm moves the optodes by about that far, forwards, and keeps them on the scalp."""
    import numpy as np
    from trimesh.proximity import closest_point

    from optopro import read_snirf
    from optopro.extras.sensitivity import _on_the_head, _shifted_forward
    from optopro.plots.brain import standard_head

    head = standard_head()
    placed = _on_the_head(head, read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0].geo3d)
    moved = _shifted_forward(head, placed, 10.0)
    optode = np.array(["LANDMARK" not in str(kind) for kind in placed.type.values])
    before = placed.pint.dequantify().values.astype(float)[optode]
    after = moved.pint.dequantify().values.astype(float)[optode]
    assert 8 < np.median(np.linalg.norm(after - before, axis=1)) < 12
    assert closest_point(head.scalp.mesh, after)[1].max() < 1e-6


def test_tissue_properties_per_wavelength():
    """Each wavelength has its own tissue properties: cedalion's at 830 nm, less absorption
    and more scattering at 735 nm as the published 690 nm values show, MCX's table layout."""
    from optopro.extras.sensitivity import optical_properties, tissue_properties
    from optopro.constants import AT_830_NM
    from optopro.plots.brain import standard_head

    for tissue, (mua_830, mus_830) in AT_830_NM.items():
        mua, mus = optical_properties(tissue, [735, 830, 850])
        assert np.allclose([mua[1], mus[1]], [mua_830, mus_830])
        assert mua[0] < mua[1] < mua[2]
        assert mus[0] >= mus[1] >= mus[2]
    masks = standard_head().segmentation_masks
    props = tissue_properties(masks, [735, 810, 850])
    assert props.shape == (masks.sizes["segmentation_type"] + 1, 4, 3)
    assert np.all(props[0, :2] == 0) and np.all(props[0, 3] == 1)  # the air
    assert np.all(props[1:, 3] == 1.37) and not np.allclose(props[..., 0], props[..., 2])
    with pytest.raises(ValueError, match="tabulated"):
        optical_properties("scalp", [650])


def test_dot_reconstructs_a_patch():
    """What a patch of cortex gives the channels, reconstructed, peaks on the patch."""
    from optopro import read_snirf
    from optopro.extras.dot import reconstruct
    from optopro.extras.sensitivity import head_sensitivity
    from optopro.plots.brain import standard_head

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc/motor_cortex_cap.sensitivity.nc.gz")
    distance = np.linalg.norm(
        rec.geo3d.sel(label=rec["amp"].source.values).pint.dequantify().values
        - rec.geo3d.sel(label=rec["amp"].detector.values).pint.dequantify().values,
        axis=1,
    )
    long = [str(c) for c, d in zip(rec["amp"].channel.values, distance * 1000) if 20 <= d <= 40]
    A = sens.sel(channel=long).isel(wavelength=0).values[:, sens.is_brain.values]
    xyz = standard_head().brain.vertices.pint.dequantify().values
    centre = xyz[int(np.argmax(A.sum(0)))]
    patch = np.linalg.norm(xyz - centre, axis=1) <= 15
    found = reconstruct(A[:, patch].sum(1), A)
    assert np.linalg.norm(xyz[int(np.argmax(found))] - centre) < 20


def test_dot_image(tapping, capsys, tmp_path):
    """o.dot(): right-hand tapping peaks over the left hemisphere and left-hand tapping over
    the right; plot_dot draws it; a pipeline without scalp correction is told so."""
    import matplotlib.pyplot as plt

    from optopro import fNIRSPro, read_snirf
    from optopro.extras.sensitivity import _load_sensitivity
    from optopro.plots.brain import standard_head

    path = str(DATA / "mc/motor_cortex_cap.sensitivity.nc.gz")
    landmarks = standard_head().landmarks.pint.dequantify()
    place = {str(l): landmarks.sel(label=l).values for l in ("C3", "C4")}
    for task, near, far in [("Tap right", "C3", "C4"), ("Tap left", "C4", "C3")]:
        image = tapping.dot(task, sensitivity=path)
        assert image.dims == ("vertex", "chromo") and list(image.chromo.values) == ["HbO", "HbR"]
        peak = np.array(image.attrs["peak"]["xyz"])
        assert np.linalg.norm(peak - place[near]) < np.linalg.norm(peak - place[far])
    fig = tapping.plot_dot("Tap right", sensitivity=path)
    assert len(fig.axes) == 4  # three views and the colour bar
    both = tapping.plot_dot("Tap right", sensitivity=path, compare=True)
    assert len(both.axes) == 8  # the map without DOT above it
    plt.close("all")

    capsys.readouterr()
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp().dot("Tap right", sensitivity=path)
    assert "no scalp correction" in capsys.readouterr().out
    sens = _load_sensitivity(path)
    with pytest.raises(ValueError, match="simulated at"):
        tapping.dot("Tap right", sensitivity=sens.assign_coords(wavelength=[700.0, 800.0, 900.0]))
    saved = tmp_path / "image.nc"
    image.assign_attrs(peak=str(image.attrs["peak"])).to_netcdf(saved)
    assert saved.exists()


def test_played_backwards():
    """The light runs the other way, the annotations are gone, the recording is untouched."""
    import numpy as np

    from optopro import read_snirf
    from optopro.extras.ground_truth import played_backwards

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    reversed_rec = played_backwards(rec)
    assert np.array_equal(reversed_rec["amp"].values[..., 0], rec["amp"].values[..., -1])
    assert len(reversed_rec.stim) == 0 and len(rec.stim) > 0


def test_cortex_under_and_plot_curves():
    """cortex_under gives a point of the cortex; plot_curves draws both kinds of channel."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from optopro import read_snirf
    from optopro.extras.ground_truth import cortex_under, plot_curves
    from optopro.extras.sensitivity import head_sensitivity

    data = DATA / "fnirs"
    rec = read_snirf(data / "finger_tapping_1.snirf")[0]
    sens = head_sensitivity(rec, DATA / "mc" / "motor_cortex_cap.sensitivity.nc.gz")
    assert len(cortex_under(sens, "SL12DL13")) == 3

    curve = pd.DataFrame({"active": [0.0, 1.0], "quiet": [0.0, 0.1]}, index=[0.0, 15.0])
    fig = plot_curves({"SCR": curve, "GLM": curve}, curve, "t")
    assert [ax.get_title(loc="left").split(":")[0] for ax in fig.axes] == [
        "Active channels",
        "Inactive channels",
    ]
    assert np.isclose(fig.axes[0].lines[-1].get_ydata()[-1], 1.0)
    plt.close(fig)


def test_layout_design():
    """Candidates cover the head about 15 mm apart; design() finds a layout that places
    responses in a region better than one beside it (a stand-in for the Monte Carlo: each
    pair sees the cortex around its midpoint); 10-10 names are spelled as written."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    from optopro.extras import layout

    pos = layout.candidate_positions()
    gap = cKDTree(pos).query(pos, k=2)[0][:, 1]
    assert len(pos) > 300 and 10 < np.median(gap) < 20

    brain = layout._brain()
    centre = brain[layout._region_points("left central")].mean(0)
    near = pos[np.argsort(np.linalg.norm(pos - centre, axis=1))[:24]]
    d = np.linalg.norm(near[:, None] - near[None], axis=2)
    pairs = np.array([(i, j) for i in range(24) for j in range(i + 1, 24) if d[i, j] <= 45])
    middle = (near[pairs[:, 0]] + near[pairs[:, 1]]) / 2
    A = np.exp(-((brain[None] - middle[:, None]) ** 2).sum(2) / (2 * 12.0**2))
    A *= (d[pairs[:, 0], pairs[:, 1]] / 30)[:, None] ** 2
    A[A < 1e-3] = 0
    sim = dict(
        positions=near,
        moved=near,
        kind=np.array(["grid"] * 24),
        pairs=pairs,
        distance=d[pairs[:, 0], pairs[:, 1]],
        A=sp.csr_array(A),
        shift_mm=0.0,
    )
    beside = [int(k) for k in np.argsort(-np.linalg.norm(near - centre, axis=1))[:5]]
    best = layout.design(sim, "left central", n_optodes=3)
    table = layout.compare(sim, sim, "left central", {"beside": beside, "best": best})
    assert table.loc["beside", "channels"] >= 2
    assert table.loc["best", "median error (mm)"] < table.loc["beside", "median error (mm)"]
    assert list(layout.where(sim, best).columns) == [
        "position",
        "nearest 10-10",
        "off by (mm)",
        "towards",
    ]
    assert [layout._spelled(n) for n in ("FPZ", "CPZ", "FC3")] == ["Fpz", "CPz", "FC3"]

    # the map: Cz in the middle, the nose up, the left on the left
    from optopro.regions import electrode_positions

    ep = electrode_positions()
    cz, fz, c3, c4 = layout._flat(np.array([ep[n] for n in ("CZ", "FZ", "C3", "C4")]))
    assert np.allclose(cz, 0, atol=1e-6) and fz[1] > 30 and c3[0] < -30 < 30 < c4[0]
    # the cap in a region: its positions whose nearest 10-10 position the region lists
    sim["kind"] = np.array(["today", "cap"] + ["grid"] * 22)
    sim["names"] = np.array(["L1", "L2"] + [""] * 22)
    at_c3 = dict(sim, positions=np.vstack([near[:1], ep["C3"], near[2:]]))
    assert layout.in_region(at_c3, "left central")[-1] == 1
    assert layout.in_region(dict(at_c3, positions=-at_c3["positions"]), "left central") == []
    # within the cap: design() chooses among the cap's positions only
    assert layout.design(sim, "left central", n_optodes=1, among=("today", "cap"))[0] in (0, 1)


def test_cap_grid_and_load(tmp_path):
    """OptoHive's 66 positions: the recording's own optodes exactly where cap_positions()
    puts them, the others from the layout diagram, spaced like a cap; load() reads several
    simulations as one, each file's pairs among its own positions."""
    import scipy.sparse as sp

    from optopro import read_snirf
    from optopro.extras import layout

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    xyz, names = layout.cap_grid(rec)
    assert len(names) == 66 == len(set(names)) and xyz.shape == (66, 3)
    at = [names.index(n) for n in layout.cap_names(rec)]
    assert np.allclose(xyz[at], layout.cap_positions(rec))
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    np.fill_diagonal(d, np.inf)
    assert 20 < d.min() and d.min(1).max() < 40

    for name, n in (("a.npz", 3), ("b.npz", 2)):
        A = sp.csr_array(np.eye(n - 1, 5))
        np.savez_compressed(
            tmp_path / name,
            positions=np.zeros((n, 3)),
            moved=np.zeros((n, 3)),
            kind=np.array(["grid"] * n),
            names=np.array([""] * n),
            pairs=np.array([(i, i + 1) for i in range(n - 1)]),
            distance=np.ones(n - 1),
            data=A.data,
            indices=A.indices,
            indptr=A.indptr,
            shape=np.array(A.shape),
            shift_mm=0.0,
        )
    sim = layout.load(tmp_path / "a.npz", tmp_path / "b.npz")
    assert len(sim["positions"]) == 5 and sim["A"].shape == (3, 5)
    assert sim["pairs"].tolist() == [[0, 1], [1, 2], [3, 4]]
