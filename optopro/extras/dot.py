"""Diffuse optical tomography (DOT): where on the brain a response lies, as an image.
Optional and experimental (see EXTRAS.md):

    image = o.dot("Tap right", sensitivity="cap.nc")      # after scr() or glm()
    o.plot_dot("Tap right", sensitivity="cap.nc")

The channel analysis gives one number per channel. DOT uses the Monte Carlo sensitivity
(optopro.extras.sensitivity.head_sensitivity) the other way round: it says how a
change at every point of the cortex shows up in every channel, ΔOD = A Δμa, and the
reconstruction solves that for the points. It answers where a response lies; how large
it is, and whether it is more than chance, the channels say (activation, statistics).
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ..plots.brain import _trim, standard_head
from ..constants import VIEW_ANGLES
from ..plots.figures import ACTIVATION_CMAP, _header, _style_bar
from .sensitivity import _check_positions, _distances, _load_sensitivity, _on_the_head
from ..constants import BRAIN_SCALE
from ..plots.scheme import colour_of, themed


def reconstruct(
    od: np.ndarray, A: np.ndarray, alpha: float = 1.0, kappa: float = 0.01
) -> np.ndarray:
    """The smallest change of absorption on the points that explains the channels:
    od (channel,) and A (channel, point), mm, give Δμa (point,), 1/mm.

    A regularised minimum-norm solution with depth compensation:

        x = W Aᵀ (A W Aᵀ + α max(diag(A W Aᵀ)) I)⁻¹ y,    W = 1 / (s² + κ max(s²))

    with s a point's sensitivity summed (in squares) over the channels. There are far
    more points than channels, so many images fit the data; this one is the smallest.
    W keeps the points the light barely reaches from being left out for it, and alpha
    trades detail against noise: 1 held up best against known responses, lower values
    put the peak further off.
    """
    s2 = (A**2).sum(0)
    weighted = A / (s2 + kappa * s2.max())
    gram = weighted @ A.T
    return weighted.T @ np.linalg.solve(gram + alpha * np.diag(gram).max() * np.eye(len(gram)), od)


def _smoothed(xyz: np.ndarray, values: np.ndarray, sigma_mm: float) -> np.ndarray:
    """values (point, ...) averaged over each point's neighbours, a Gaussian sigma_mm wide."""
    from scipy.spatial import cKDTree

    if not sigma_mm:
        return values
    distance, index = cKDTree(xyz).query(xyz, k=40)
    weight = np.exp(-(distance**2) / (2 * sigma_mm**2))
    weight = weight / weight.sum(1, keepdims=True)
    return np.einsum("pk,pk...->p...", weight, values[index])


def dot_image(
    o,
    task: str,
    sensitivity,
    block_s: float | dict | None = None,
    alpha: float = 1.0,
    smooth_mm: float = 5.0,
) -> xr.DataArray:
    """The image of `task`'s response on the standard brain, from a processed pipeline;
    through fNIRSPro: o.dot(task, sensitivity=...).

    Each long channel's block value (o.activation, HbO and HbR) is turned
    back into the change of optical density at each wavelength (the modified Beer-Lambert
    law undone, with the channel's distance and DPF), reconstructed per wavelength on the
    cortex (reconstruct), turned into HbO and HbR per point with the extinction
    coefficients, and smoothed over smooth_mm.

    Returns (vertex, chromo) in µM, with each point's place as the coordinates x, y, z (mm,
    the standard head's). attrs["peak"] is where HbO rises most: its place, the nearest
    10-10 position and how far from it. A netCDF file cannot hold that entry: to save the
    image, image.assign_attrs(peak=str(image.attrs["peak"])).to_netcdf(path).

    What the tests against known responses showed (tutorial_GroundTruth's method; see
    EXTRAS.md): the peak's place is the result. The amounts are not calibrated, about a
    third of the true change with the defaults, and move with alpha. The image is of the
    brain only, so a scalp change the steps before left in the channels appears in it as
    brain: apply scr() or glm() first.
    """
    import optopro._cedalion.nirs as nirs

    sens = (
        _load_sensitivity(sensitivity)
        if isinstance(sensitivity, (str, bytes)) or hasattr(sensitivity, "__fspath__")
        else sensitivity
    )
    if o.method is None:
        print(
            "note: no scalp correction was applied; a scalp change that follows the task "
            "appears in the image as brain. Apply scr() or glm() first"
        )
    hbo, hbr = (o.activation(task, chromo, block_s=block_s) for chromo in ("HbO", "HbR"))
    channels = [str(c) for c in hbo.channel.values]
    missing = [c for c in channels if c not in set(map(str, sens.channel.values))]
    if missing:
        raise ValueError(
            f"the sensitivity has no {', '.join(missing[:5])}"
            f"{' ...' if len(missing) > 5 else ''}: it was computed for another "
            f"montage; compute it for this one (head_sensitivity)"
        )
    if len(channels) < 4:
        raise ValueError(
            f"an image needs several channels: this pipeline has {len(channels)} long ones"
        )

    head = standard_head()
    is_brain = sens.is_brain.values
    conc = o.conc.sel(channel=channels)
    _check(sens, head, o.geo3d, conc, channels)

    wavelengths = [float(w) for w in sens.wavelength.values]
    recorded = [float(w) for w in o.dpf.wavelength.values]
    if set(wavelengths) != set(recorded):
        raise ValueError(
            f"the sensitivity was simulated at {wavelengths} nm, this recording "
            f"measures at {recorded} nm; compute it for this one (head_sensitivity)"
        )
    extinction = nirs.get_extinction_coefficients("prahl", wavelengths)
    extinction = (
        extinction.pint.to("1 / millimeter / molar")
        .pint.dequantify()
        .sel(chromo=["HbO", "HbR"])
        .transpose("wavelength", "chromo")
        .values
    )
    dpf = o.dpf.pint.dequantify() if hasattr(o.dpf, "pint") else o.dpf
    dpf = np.asarray(dpf.sel(wavelength=wavelengths).values, float)
    distance = _distances(conc, o.geo3d)[channels].values
    molar = np.stack([_plain(hbo), _plain(hbr)], axis=1) * 1e-6  # (channel, 2)
    od = (molar @ extinction.T) * distance[:, None] * dpf[None, :]  # (channel, wl)

    A = (
        sens.sel(channel=channels)
        .transpose("channel", "vertex", "wavelength")
        .values[:, is_brain, :]
    )
    mua = np.stack(
        [reconstruct(od[:, k], A[:, :, k], alpha) for k in range(len(wavelengths))], axis=1
    )  # (point, wl)
    xyz = np.asarray(head.brain.vertices.pint.dequantify().values, float)
    image = _smoothed(xyz, mua @ np.linalg.pinv(extinction).T * 1e6, smooth_mm)  # µM

    result = xr.DataArray(
        image,
        dims=("vertex", "chromo"),
        coords={
            "chromo": ["HbO", "HbR"],
            "x": ("vertex", xyz[:, 0]),
            "y": ("vertex", xyz[:, 1]),
            "z": ("vertex", xyz[:, 2]),
        },
        attrs={
            "units": "µM",
            "task": task,
            "alpha": alpha,
            "smooth_mm": smooth_mm,
            "channels": len(channels),
            "pipeline": o._name,
            **({"note": o._scalp_note} if o._scalp_note else {}),
        },
    )  # a str: netCDF takes no None
    result.attrs["peak"] = _peak(head, xyz, image[:, 0])
    return result


def _plain(values) -> np.ndarray:
    values = values.pint.dequantify() if hasattr(values, "pint") else values
    return np.asarray(values.values, float)


def _check(sens, head, geo3d, conc, channels):
    """Refuse a sensitivity simulated with the optodes elsewhere, as scr(sensitivity=) does."""
    scalp = sens.isel(vertex=np.where(~sens.is_brain.values)[0]).mean("wavelength")
    snapped = _on_the_head(head, geo3d).pint.dequantify()
    snapped = {
        str(label): np.asarray(xyz, float)
        for label, xyz in zip(snapped.label.values, snapped.values)
    }
    middles = np.array(
        [
            (
                snapped[str(conc.sel(channel=c).source.values)]
                + snapped[str(conc.sel(channel=c).detector.values)]
            )
            / 2
            for c in channels
        ]
    )
    _check_positions(
        scalp.sel(channel=channels).transpose("channel", "vertex").values,
        np.asarray(head.scalp.vertices.pint.dequantify().values, float),
        middles,
    )


def _peak(head, xyz: np.ndarray, values: np.ndarray) -> dict:
    """Where the image is largest: its point, and the nearest 10-10 position."""
    index = int(np.argmax(values))
    landmarks = head.landmarks.pint.dequantify()
    names = [str(label) for label in landmarks.label.values]
    off = np.linalg.norm(np.asarray(landmarks.values, float) - xyz[index], axis=1)
    nearest = int(np.argmin(off))
    return {
        "vertex": index,
        "xyz": tuple(float(v) for v in xyz[index]),
        "value": float(values[index]),
        "nearest": names[nearest],
        "nearest_mm": float(off[nearest]),
    }


def channel_map(
    o, task: str, chromo: str = "HbO", block_s: float | dict | None = None
) -> xr.DataArray:
    """The map without DOT, on the same brain as dot_image's: each long channel's block
    value (o.activation), spread around the point of the cortex under
    the channel's midpoint, as plot_response draws it. (vertex,), µM averaged over the
    channel's light path, 0 where no channel reaches; for plot_dot(image, without=...)."""
    from ..plots.brain import channel_endpoints, spread_to_surface

    values = o.activation(task, chromo, block_s=block_s)
    channels = [str(c) for c in values.channel.values]
    ends = channel_endpoints(o.head, o.conc.sel(channel=channels))
    channels = [c for c in channels if c in ends]
    head = standard_head()
    xyz = np.asarray(head.brain.vertices.pint.dequantify().values, float)
    points = np.array([o.head.project(c, ends[c]) for c in channels])
    spread = spread_to_surface(xyz, points, _plain(values.sel(channel=channels)))
    result = xr.DataArray(
        spread,
        dims="vertex",
        coords={"x": ("vertex", xyz[:, 0]), "y": ("vertex", xyz[:, 1]), "z": ("vertex", xyz[:, 2])},
        attrs={"units": "µM", "task": task, "chromo": chromo},
    )
    result.attrs["peak"] = _peak(head, xyz, spread)
    return result


@themed
def plot_dot(
    image: xr.DataArray,
    chromo: str = "HbO",
    views=("left", "top", "right"),
    scale: float | None = None,
    title: str | None = None,
    without: xr.DataArray | None = None,
):
    """The image of dot_image on the standard brain; returns the figure. Through fNIRSPro:
    o.plot_dot(task, sensitivity=...).

    Orange is an increase and purple a decrease, as on the other brain maps. A green ring
    marks the peak and leaves it visible; it is drawn in the views that see the peak.
    views: from "left", "top", "right", "front", "back".
    scale: the colour scale's end in µM; the image's largest value if unset.
    without: the map without DOT (channel_map), drawn in a row above the image for
        comparison, with its own colour scale and its own peak: the two are in different
        units, µM over a channel's whole light path and µM in the tissue.
    """
    import pyvista as pv

    unknown = [v for v in views if v not in VIEW_ANGLES]
    if unknown or not views:
        raise ValueError(f"views: from {list(VIEW_ANGLES)}, not {unknown or views}")
    head = standard_head()
    xyz = np.stack([image.x.values, image.y.values, image.z.values], axis=1)
    faces = np.asarray(head.brain.mesh.faces)
    faces = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64)
    centre = xyz.mean(0)
    values = image.sel(chromo=chromo).values
    peak = image.attrs["peak"] if chromo == "HbO" else _peak(head, xyz, values)
    rows = [
        dict(
            values=values,
            peak=peak,
            scale=scale or float(np.abs(values).max()) or 1.0,
            bar=f"Δ{chromo} in the tissue (µM, not calibrated)",
            heading="With DOT: the image reconstructed from all the channels together",
        )
    ]
    if without is not None:
        plain = np.asarray(without.values, float)
        rows.insert(
            0,
            dict(
                values=plain,
                peak=without.attrs["peak"],
                scale=float(np.abs(plain).max()) or 1.0,
                bar=f"Δ{chromo} over each channel's light path (µM)",
                heading="Without DOT: each channel's value, spread around its midpoint",
            ),
        )

    def ring(at, camera, inner, outer, lift=0.4):
        """A flat ring around the peak as the camera sees it: on the line from the peak to
        the camera, in front of the brain, so that no fold cuts through it, and smaller by
        as much as it is nearer, so that it looks the same size wherever the peak lies."""
        ray = camera - at
        distance = float(np.linalg.norm(ray))
        ray = ray / distance
        shrink = 1 - lift
        return pv.Disc(
            center=at + lift * distance * ray,
            inner=inner * shrink,
            outer=outer * shrink,
            normal=ray,
            c_res=96,
        )

    def seen(at, camera) -> bool:
        """Whether this view sees the peak: nothing but the folds right beside it (25 mm)
        lies between it and the camera."""
        ray = (camera - at) / np.linalg.norm(camera - at)
        hits, _, _ = head.brain.mesh.ray.intersects_location((at + ray)[None], ray[None])
        return not len(hits) or float(np.linalg.norm(hits - at, axis=1).max()) < 25.0

    def view(row, name):
        direction, up, distance_mm = VIEW_ANGLES[name]
        camera = centre + np.array(direction, float) * distance_mm * 0.62
        mesh = pv.PolyData(xyz, faces)
        mesh.point_data["v"] = row["values"]
        plotter = pv.Plotter(off_screen=True, window_size=(640, 600))
        plotter.set_background(colour_of("background"))
        plotter.add_mesh(
            mesh,
            scalars="v",
            cmap=ACTIVATION_CMAP,
            clim=(-row["scale"], row["scale"]),
            smooth_shading=True,
            show_scalar_bar=False,
            ambient=0.45,
            diffuse=0.6,
            specular=0,
        )
        at = np.asarray(row["peak"]["xyz"], float)
        if seen(at, camera):
            plotter.add_mesh(
                ring(at, camera, 5.4, 9.6, lift=0.38), color=colour_of("halo"), lighting=False
            )  # a halo behind the ring
            plotter.add_mesh(ring(at, camera, 6.3, 8.7), color=colour_of("target"), lighting=False)
        plotter.camera_position = [tuple(camera), tuple(centre), up]
        shot = plotter.screenshot(return_img=True, scale=BRAIN_SCALE)
        plotter.close()
        return _trim(shot)

    task = image.attrs.get("task", "")
    lines = [
        f"{image.attrs.get('pipeline', '')}, {image.attrs.get('channels', '?')} long channels; "
        f"minimum-norm reconstruction on the standard brain (alpha {image.attrs.get('alpha', '?')})"
    ]
    if without is None:
        lines.append(f"green ring: the peak; the 10-10 position nearest to it is {peak['nearest']}")
    else:
        apart = float(
            np.linalg.norm(np.asarray(peak["xyz"]) - np.asarray(without.attrs["peak"]["xyz"]))
        )
        lines.append(
            f"green rings: each map's peak, nearest to {without.attrs['peak']['nearest']} "
            f"without DOT and to {peak['nearest']} with it; the two lie {apart:.0f} mm apart"
        )
    lines.append("the place is the result; the amounts with DOT are not calibrated")
    if image.attrs.get("note"):
        lines.append(image.attrs["note"])

    head_in = 0.3 if len(rows) > 1 else 0.0  # each row's heading
    top_in, row_in, bar_in = 0.55 + 0.17 * len(lines) + 0.25, 3.3 + head_in, 0.95
    width, height = 4.0 * len(views), top_in + len(rows) * (row_in + bar_in)
    fig = plt.figure(figsize=(width, height))
    for r, row in enumerate(rows):
        top = 1 - (top_in + r * (row_in + bar_in)) / height
        for k, name in enumerate(views):
            ax = fig.add_axes(
                [
                    0.01 + k * 0.98 / len(views),
                    top - row_in / height,
                    0.98 / len(views) - 0.01,
                    (row_in - 0.3 - head_in) / height,
                ]
            )
            ax.imshow(view(row, name))
            ax.axis("off")
            ax.set_title(
                "from above" if name == "top" else f"from the {name}",
                fontsize=9,
                color=colour_of("label"),
                pad=4,
                loc="center",
                fontweight="normal",
            )
        if len(rows) > 1:
            fig.text(
                0.02,
                top - 0.02 / height,
                row["heading"],
                fontsize=10,
                fontweight="semibold",
                va="top",
            )
        bar = fig.colorbar(
            plt.cm.ScalarMappable(plt.Normalize(-row["scale"], row["scale"]), ACTIVATION_CMAP),
            cax=fig.add_axes([0.3, top - (row_in + 0.25) / height, 0.4, 0.1 / height]),
            orientation="horizontal",
        )
        _style_bar(bar, f"{row['bar']};  purple = decrease,  orange = increase", size=9)
    what = "with and without DOT" if without is not None else "(DOT)"
    _header(
        fig,
        title or f"{str(task).capitalize()}: where the response lies {what}  ·  {chromo}",
        lines,
        height,
        left=0.02,
    )
    return fig
