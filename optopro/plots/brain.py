"""Where a task's response sits on the head.

Renders the montage on a standard head model: every channel's response to one task
spread over the cortex, with one channel picked out in green, so its response curve
can be read next to the place it came from.

The surface map is an interpolation between sparse channels, not a reconstruction.
A channel reports on the tissue between its optodes and cannot localise within it,
so read the map as "roughly here, roughly this strong".
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pooch
import pyvista as pv
from matplotlib.colors import to_rgb
import trimesh
from scipy.spatial import cKDTree

import nibabel

import optopro._cedalion.dataclasses as cdc
import optopro._cedalion.xrutils as xrutils
from optopro._cedalion import units
from optopro._cedalion.imagereco.forward_model import TwoSurfaceHeadModel
from optopro._cedalion.io import read_mrk_json
from optopro._cedalion.io.anatomy import _get_affine_from_niftii

from .figures import ACTIVATION_CMAP
from .scheme import colour_of
from ..constants import (
    HEAD_MODEL_HASH,
    HEAD_MODEL_URL,
    BRAIN_SCALE,
    HEAD_VIEWS,
    LANDMARK_NAMES,
    MAX_DEPTH_MM,
    MIN_WEIGHT,
    OPTODE_MAX_MM,
    RADIUS_MM,
    REGION_RADIUS_MM,
    SIGMA_MM,
    VIEW_ANGLES,
)

pv.global_theme.allow_empty_mesh = True


def views(names=HEAD_VIEWS) -> list:
    """The camera settings for the named views, in order, e.g. ("front", "left")."""
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in VIEW_ANGLES]
    if unknown or not names:
        raise ValueError(
            f"head: views from {list(VIEW_ANGLES)}, e.g. "
            f'head=["front", "top", "left"]; not {unknown or names}'
        )
    return [VIEW_ANGLES[n] for n in names]


VIEWS = views()


@dataclass
class HeadGeometry:
    """A head model with one recording's optodes snapped onto its scalp."""

    brain: pv.PolyData
    scalp: pv.PolyData
    brain_mesh: trimesh.Trimesh  # undecimated, for ray-casting
    scalp_mesh: trimesh.Trimesh
    optodes: pd.DataFrame  # xyz per optode label
    source_xyz: np.ndarray  # sources and detectors on their own, if any
    detector_xyz: np.ndarray
    optode_xyz: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    optode_names: list = field(default_factory=list)  # one per optode_xyz, e.g. "L15"
    _projected: dict = field(default_factory=dict)
    electrodes: bool = False  # EEG: detector_xyz are electrodes, drawn as discs on the scalp

    @property
    def centre(self):
        return np.asarray(self.brain.points).mean(0)

    @property
    def cortex_xyz(self):
        return np.asarray(self.brain.points)

    def project(self, channel: str, ends) -> np.ndarray:
        """Scalp midpoint -> straight in along the scalp normal -> first cortical hit.

        Where that hit lies deeper than MAX_DEPTH_MM, the line has passed into the gap
        between the hemispheres (a channel across the midline: 50-60 mm deep, on the
        hemispheres' inner walls, out of sight), and the nearest cortex to the
        midpoint is taken instead, the visible edge beside the gap. Elsewhere the
        cortex lies 10-20 mm below the scalp.

        Memoised: the ray-casting is the slow part and the montage does not move
        between plots.
        """
        if channel not in self._projected:
            mid = 0.5 * (ends[0] + ends[1])
            _, _, face = trimesh.proximity.closest_point(self.scalp_mesh, mid[None])
            inward = -self.scalp_mesh.face_normals[face[0]]
            hits, _, _ = self.brain_mesh.ray.intersects_location(
                mid[None], inward[None] / np.linalg.norm(inward)
            )
            hit = hits[np.argmin(np.linalg.norm(hits - mid, axis=1))] if len(hits) else None
            if hit is None or np.linalg.norm(hit - mid) > MAX_DEPTH_MM:
                hit = trimesh.proximity.closest_point(self.brain_mesh, mid[None])[0][0]
            self._projected[channel] = hit
        return self._projected[channel]


def region_patches(cortex_xyz, points, names, values, radius: float = RADIUS_MM):
    """Each cortical vertex's region: that of the nearest channel within `radius` mm
    (-1 beyond), and the surface painted flat with each region's value. names and
    values: one per point. Returns (label per vertex, painted, the region names)."""
    regions = list(dict.fromkeys(names))
    distance, nearest = cKDTree(points).query(cortex_xyz, distance_upper_bound=radius)
    covered = np.isfinite(distance)
    index = np.array([regions.index(n) for n in names])
    label = np.full(len(cortex_xyz), -1)
    label[covered] = index[nearest[covered]]
    painted = np.zeros(len(cortex_xyz))
    painted[covered] = np.asarray(values, float)[nearest[covered]]
    return label, painted, regions


def region_outlines(
    geom: "HeadGeometry", label: np.ndarray, marked: set, lift: float = 0.8
) -> tuple[list, list]:
    """The borders between regions (and around them), traced through the cortex's
    triangles: where a triangle's corners belong to different regions, its edges'
    midpoints are joined. Lifted `lift` mm off the surface so they stay visible.
    Returns (segments, segments of the `marked` regions' borders)."""
    xyz = geom.cortex_xyz
    faces = np.asarray(geom.brain.faces).reshape(-1, 4)[:, 1:]
    out = xyz - geom.centre
    lifted = xyz + lift * out / np.linalg.norm(out, axis=1)[:, None]
    plain, bold = [], []
    for a, b, c in faces[(label[faces] >= 0).any(axis=1)]:
        la, lb, lc = label[a], label[b], label[c]
        if la == lb == lc:
            continue
        mids = [
            (lifted[i] + lifted[j]) / 2
            for i, j, li, lj in ((a, b, la, lb), (b, c, lb, lc), (c, a, lc, la))
            if li != lj
        ]
        if len(mids) == 2:
            pieces = [(mids[0], mids[1])]
        else:  # three regions meet: to the centre
            centre = (lifted[a] + lifted[b] + lifted[c]) / 3
            pieces = [(m, centre) for m in mids]
        target = bold if marked & {la, lb, lc} else plain
        target.extend(pieces)
    return plain, bold


def spread_to_surface(cortex_xyz, points, values) -> np.ndarray:
    """Gaussian-weighted average of the channel values at every cortical vertex.

    Cortex further than RADIUS_MM from any channel, or only weakly covered, is left
    at zero rather than being filled in from far-away channels.
    """
    total = np.zeros(len(cortex_xyz))
    weight = np.zeros(len(cortex_xyz))
    for point, value in zip(points, values):
        d = np.linalg.norm(cortex_xyz - point, axis=1)
        near = d < RADIUS_MM
        w = np.exp(-(d[near] ** 2) / (2 * SIGMA_MM**2))
        total[near] += w * value
        weight[near] += w
    seen = weight > 0
    total[seen] /= weight[seen]
    total[weight < MIN_WEIGHT * weight.max()] = 0  # leave uncovered cortex blank
    return total


def _to_pyvista(mesh, reduction: float) -> pv.PolyData:
    """trimesh -> pyvista, with a fraction of the triangles removed for lighter drawing."""
    faces = np.asarray(mesh.faces).astype(np.int32)
    poly = pv.PolyData(
        np.asarray(mesh.vertices, float), np.hstack([np.full((len(faces), 1), 3, np.int32), faces])
    )
    return poly.decimate(reduction)


def standard_landmarks(geo3d):
    """geo3d with its landmarks renamed to the head model's names (see LANDMARK_NAMES);
    optodes and unknown landmarks keep their labels."""
    labels = [
        LANDMARK_NAMES.get(str(label).upper(), str(label))
        if str(kind).split(".")[-1] == "LANDMARK"
        else str(label)
        for label, kind in zip(geo3d.label.values, geo3d.type.values)
    ]
    return geo3d.assign_coords(label=labels)


def _head_files(model: str) -> Path:
    """The folder of the standard head's files. Downloaded once (~150 MB), then cached on disk."""
    if model != "icbm152":
        raise ValueError(f'head model {model!r}: only "icbm152" is available')
    # where and under the name cedalion keeps it, so a head it downloaded is reused
    files = pooch.retrieve(
        HEAD_MODEL_URL,
        HEAD_MODEL_HASH,
        fname="hm_icbm152.zip",
        path=pooch.os_cache("cedalion") / "26.5.1",
        processor=pooch.Unzip(),
    )
    return next(Path(f).parent for f in files if f.endswith("landmarks.mrk.json"))


@lru_cache(maxsize=1)
def standard_surfaces(model: str = "icbm152") -> TwoSurfaceHeadModel:
    """The standard head's brain and scalp surfaces and its 10-10 landmarks, as standard_head
    has them, without its tissue volumes: all the maps and the optodes' places need. Reading
    the volumes and mapping their voxels to the surfaces, which only the light simulation and
    DOT use, is what takes most of standard_head's memory (~5 GB) and time (~30 s)."""
    base = _head_files(model)
    # the voxels' place in mm, from the header of the first mask, as standard_head reads it
    t_ijk2ras = _get_affine_from_niftii(nibabel.load(base / "mask_csf.nii"))
    t_ras2ijk = xrutils.pinv(t_ijk2ras)
    landmarks = read_mrk_json(str(base / "landmarks.mrk.json"), crs=t_ijk2ras.dims[0])

    def surface(name):
        mesh = cdc.TrimeshSurface(trimesh.load(str(base / name)), "ijk", units.Unit("1"))
        return mesh.fix_vertex_normals()

    return TwoSurfaceHeadModel(
        segmentation_masks=None,
        brain=surface("mask_brain.obj"),
        scalp=surface("mask_scalp.obj"),
        landmarks=landmarks.points.apply_transform(t_ras2ijk),
        t_ijk2ras=t_ijk2ras,
        t_ras2ijk=t_ras2ijk,
        voxel_to_vertex_brain=None,
        voxel_to_vertex_scalp=None,
    )


@lru_cache(maxsize=1)
def standard_head(model: str = "icbm152") -> TwoSurfaceHeadModel:
    """The ICBM152 standard head: brain and scalp surfaces in mm, the 10-10 positions as
    its landmarks, and its tissue volumes (for the light simulation). Without the volumes,
    standard_surfaces is far lighter."""
    base = _head_files(model)
    return TwoSurfaceHeadModel.from_surfaces(
        segmentation_dir=str(base),
        mask_files={
            "csf": "mask_csf.nii",
            "gm": "mask_gray.nii",
            "scalp": "mask_skin.nii",
            "skull": "mask_bone.nii",
            "wm": "mask_white.nii",
        },
        brain_surface_file=str(base / "mask_brain.obj"),
        scalp_surface_file=str(base / "mask_scalp.obj"),
        landmarks_ras_file=str(base / "landmarks.mrk.json"),
        brain_face_count=None,
        scalp_face_count=None,
        smoothing=0,
    )


def head_geometry(geo3d, model: str = "icbm152") -> HeadGeometry:
    """Fit a standard head to this montage. Slow enough to be worth caching."""
    head = standard_surfaces(model)
    geo3d = standard_landmarks(geo3d)
    common = set(map(str, geo3d.label.values)) & set(map(str, head.landmarks.label.values))
    if len(common) < 3:
        found = [
            str(label)
            for label, kind in zip(geo3d.label.values, geo3d.type.values)
            if str(kind).split(".")[-1] == "LANDMARK"
        ]
        raise ValueError(
            f"the head model needs at least 3 of the landmarks Nz, Iz, LPA, RPA, Cz to fit "
            f"this montage; the recording has {sorted(common) or 'none of them'} among its "
            f"landmarks {found or '(none)'}. Add a spelling to optopro.constants.LANDMARK_NAMES if one "
            f"of them is a standard landmark under another name."
        )
    snapped = head.align_and_snap_to_scalp(geo3d, mode="trans_rot_isoscale").pint.dequantify()

    optodes = pd.DataFrame(
        snapped.values, columns=list("xyz"), index=[str(label) for label in snapped.label.values]
    )
    kind = dict(zip(optodes.index, (str(t).split(".")[-1] for t in snapped.type.values)))

    # Devices whose optodes each hold a source and a detector (OptoHive: S15 and D15,
    # 8 mm apart) show one point per optode: both labels at its centre, so every
    # channel line runs from optode to optode.
    pairs = {
        s: "D" + s[1:]
        for s in optodes.index
        if kind[s] == "SOURCE"
        and s.startswith("S")
        and kind.get("D" + s[1:]) == "DETECTOR"
        and np.linalg.norm(optodes.loc[s] - optodes.loc["D" + s[1:]]) < OPTODE_MAX_MM
    }
    centres = []
    for s, d in pairs.items():
        centre = (optodes.loc[s] + optodes.loc[d]) / 2
        optodes.loc[s] = optodes.loc[d] = centre
        centres.append(centre.to_numpy(float))
    paired = set(pairs) | set(pairs.values())
    alone = [label for label in optodes.index if label not in paired]

    return HeadGeometry(
        brain=_to_pyvista(head.brain.mesh, 0.5),
        scalp=_to_pyvista(head.scalp.mesh, 0.6),
        brain_mesh=head.brain.mesh,
        scalp_mesh=head.scalp.mesh,
        optodes=optodes,
        source_xyz=optodes.loc[[l for l in alone if kind[l] == "SOURCE"]].to_numpy(float),
        detector_xyz=optodes.loc[[l for l in alone if kind[l] == "DETECTOR"]].to_numpy(float),
        optode_xyz=np.array(centres).reshape(-1, 3),
        optode_names=[s[1:] for s in pairs],
    )


def electrode_geometry(names, model: str = "icbm152") -> tuple[HeadGeometry, dict]:
    """A standard head with EEG electrodes at its own 10-10 positions, found by name.

    Returns (geometry, {electrode: (xyz, xyz)}), the form channel_endpoints gives: an
    electrode is drawn as a channel whose two ends coincide, so render_channels shows
    EEG as it shows fNIRS. Electrodes the head model has no position for (e.g. T9 and
    T10, below the 10-10 grid) are left out.
    """
    head = standard_surfaces(model)
    landmarks = head.landmarks.pint.dequantify()
    position = {
        str(label).upper(): np.asarray(xyz, float)
        for label, xyz in zip(landmarks.label.values, landmarks.values)
    }
    ends = {str(n): (position[str(n).upper()],) * 2 for n in names if str(n).upper() in position}
    xyz = np.array([end[0] for end in ends.values()])

    return HeadGeometry(
        brain=_to_pyvista(head.brain.mesh, 0.5),
        scalp=_to_pyvista(head.scalp.mesh, 0.6),
        brain_mesh=head.brain.mesh,
        scalp_mesh=head.scalp.mesh,
        optodes=pd.DataFrame(xyz, columns=list("xyz"), index=list(ends)),
        source_xyz=np.empty((0, 3)),
        detector_xyz=xyz,  # the electrodes, drawn as discs on the scalp
        electrodes=True,
    ), ends


def channel_endpoints(geom: HeadGeometry, data) -> dict:
    """{channel: (source_xyz, detector_xyz)} for the channels present in `data`."""
    ends = {}
    for channel, source, detector in zip(
        data.channel.values, data.source.values, data.detector.values
    ):
        try:
            ends[str(channel)] = (
                geom.optodes.loc[str(source)].to_numpy(float),
                geom.optodes.loc[str(detector)].to_numpy(float),
            )
        except KeyError:  # optode missing from the head model's montage
            continue
    return ends


def _markers(geom: HeadGeometry):
    """(points, colour) for the optodes to draw: whole optodes, then sources and
    detectors on their own; empty groups left out."""
    groups = [
        (geom.optode_xyz, colour_of("optode")),
        (geom.source_xyz, colour_of("source")),
        (geom.detector_xyz, colour_of("detector")),
    ]
    return [(xyz, colour) for xyz, colour in groups if len(xyz)]


def half_lines(*groups) -> list[list]:
    """Each group's channels, {channel: (source xyz, detector xyz)}, as line segments:
    from the source halfway to the detector where the channel the other way (the same
    two optodes, swapped) is also in one of the groups, so each half shows its own
    channel, e.g. kept grey on one side and dropped red on the other; the whole way
    where the path is measured one way only. One list of segments per group."""

    def key(xyz):
        return tuple(np.round(np.asarray(xyz, float), 3))

    present = {(key(a), key(b)) for group in groups for a, b in group.values()}
    out = []
    for group in groups:
        segments = []
        for a, b in group.values():
            a, b = np.asarray(a, float), np.asarray(b, float)
            both_ways = key(a) != key(b) and (key(b), key(a)) in present
            segments.append((a, (a + b) / 2) if both_ways else (a, b))
        out.append(segments)
    return out


def _outward(geom: HeadGeometry, xyz) -> np.ndarray:
    """The scalp's outward normal at the point nearest xyz."""
    _, _, face = trimesh.proximity.closest_point(geom.scalp_mesh, np.asarray(xyz, float)[None])
    normal = np.asarray(geom.scalp_mesh.face_normals[face[0]], float)
    return -normal if normal @ (np.asarray(xyz, float) - geom.centre) < 0 else normal


def _disc(
    geom: HeadGeometry, xyz, radius: float, lift: float = 1.0, inner: float = 0.0
) -> pv.PolyData:
    """A flat ring of `radius` (mm) lying on the scalp at xyz, raised `lift` mm off it so
    it is not hidden in the surface: how an optode or an EEG electrode sits on the
    head. Open inside `inner` (mm); a filled disc with inner=0."""
    normal = _outward(geom, xyz)
    return pv.Disc(
        center=np.asarray(xyz, float) + lift * normal,
        normal=normal,
        inner=inner,
        outer=radius,
        c_res=40,
    )


def _add_optodes(plotter, geom: HeadGeometry, radius: float = 2.5):
    """The optodes as small filled discs on the scalp, one mesh per colour (whole
    optodes, sources, detectors)."""
    for xyz, colour in _markers(geom):
        plotter.add_mesh(
            pv.merge([_disc(geom, p, radius) for p in xyz.astype(float)]),
            color=colour,
            smooth_shading=True,
        )


def _tubes(geom: HeadGeometry, segments, radius: float = 1.5, lift_mm: float = 2.5) -> pv.PolyData:
    """Channels as shaded tubes between their optodes, lifted `lift_mm` off the scalp so
    the curved head does not cut them."""
    lift = lambda p: np.asarray(p, float) + lift_mm * _outward(geom, p)
    return pv.merge(
        [pv.Line(lift(a), lift(b)).tube(radius=radius, n_sides=24) for a, b in segments]
    )


def _active(plotter, geom: HeadGeometry, ends) -> list:
    """The picked channel in green: a tube between its two optodes (_tubes), and its
    optodes as larger green discs with a white rim, above the others. Returns the actors,
    to remove them again."""
    return [
        plotter.add_mesh(
            _tubes(geom, [ends]), color=colour_of("active"), smooth_shading=True, ambient=0.45
        ),
        plotter.add_mesh(
            pv.merge([_disc(geom, p, 5.5, lift=2.2) for p in ends]),
            color=colour_of("halo"),
            smooth_shading=True,
        ),
        plotter.add_mesh(
            pv.merge([_disc(geom, p, 4.0, lift=2.6) for p in ends]),
            color=colour_of("active"),
            smooth_shading=True,
        ),
    ]


def _lines(segments) -> pv.PolyData:
    points = np.array([xyz for segment in segments for xyz in segment])
    connectivity = np.hstack([[2, 2 * i, 2 * i + 1] for i in range(len(segments))])
    return pv.PolyData(points, lines=connectivity)


def _trim(image, pad: int = 6):
    """Crop the uniform background away, so a head fills its own panel."""
    image = np.asarray(image)[:, :, :3]
    background = np.array(to_rgb(colour_of("background"))) * 255
    ink = np.where((np.abs(image - background) > 5).any(axis=2))
    rows, cols = ink[0], ink[1]
    return image[
        max(rows.min() - pad, 0) : rows.max() + pad, max(cols.min() - pad, 0) : cols.max() + pad
    ]


def _side_by_side(images, gap: int = 24):
    """Lay the trimmed views out in a row, vertically centred, with a narrow gutter."""
    height = max(im.shape[0] for im in images)
    background = np.round(np.array(to_rgb(colour_of("background"))) * 255).astype(np.uint8)
    padded = []
    for im in images:
        above = (height - im.shape[0]) // 2
        canvas = np.empty((height, im.shape[1], 3), np.uint8)
        canvas[:] = background
        canvas[above : above + im.shape[0]] = im[:, :, :3]
        padded.append(canvas)
    spacer = np.full((height, gap, 3), background, np.uint8)
    row = padded[0]
    for im in padded[1:]:
        row = np.hstack([row, spacer, im])
    return row


def render_channels(
    geom: HeadGeometry,
    ends: dict,
    active: str | None = None,
    values=None,
    cmap=ACTIVATION_CMAP,
    views=VIEWS,
    window_size=(800, 760),
    scale: float | None = None,
    dropped: dict | None = None,
    highlight=(),
    regions: dict | None = None,
    marked_regions=(),
    active_region: str | None = None,
):
    """The montage on the head. Returns (RGB image, colour scale).

    `values` maps channel -> one number for the task being shown; it is spread over
    the cortex and coloured symmetrically about zero, so the colours keep meaning
    the same thing between plots. Without it the cortex is drawn plain and the scale
    comes back as None. `scale` fixes the colour range (±scale), so two maps can be
    compared; by default it is the 95th percentile of what this map shows.
    `dropped`: channels the quality checks removed, {channel: (xyz, xyz)}, drawn as
    fine red lines so the whole montage shows; they add nothing to the map.
    `highlight`: channels to draw as cyan tubes, thicker than the others (EEG
    electrodes as larger cyan discs), e.g. the significant ones.
    `regions`: {channel: region}, for values per region: each region painted flat in
    its value, outlined thinly, the `marked_regions` (e.g. the significant ones)
    outlined in cyan, the `active_region` (the one a response figure shows) in green.
    """
    kept_lines, dropped_lines = half_lines(ends, dropped or {})
    images = []
    outlines = None

    if values is not None:
        if regions:
            shown = [c for c in ends if regions.get(c) is not None and c in values]
            points = np.array([geom.project(c, ends[c]) for c in shown])
            label, painted, names = region_patches(
                geom.cortex_xyz,
                points,
                [regions[c] for c in shown],
                [values[c] for c in shown],
                REGION_RADIUS_MM[geom.electrodes],
            )
            outlines = region_outlines(
                geom, label, {names.index(r) for r in marked_regions if r in names}
            )
            if active_region in names:
                outlines += (region_outlines(geom, label, {names.index(active_region)})[1],)
        else:
            points = np.array([geom.project(c, ends[c]) for c in ends])
            painted = spread_to_surface(geom.cortex_xyz, points, [values[c] for c in ends])
        geom.brain["activation"] = painted
        covered = painted[painted != 0]
        if scale is None:
            scale = float(np.percentile(np.abs(covered), 95)) if covered.size else 1.0

    for direction, up, distance in views:
        plotter = pv.Plotter(off_screen=True, window_size=window_size, border=False)
        plotter.set_background(colour_of("background"))
        if values is None:
            plotter.add_mesh(geom.brain, color=colour_of("brain"), smooth_shading=True)
        else:
            plotter.add_mesh(
                geom.brain,
                scalars="activation",
                cmap=cmap,
                clim=[-scale, scale],
                smooth_shading=True,
                show_scalar_bar=False,
            )
        plotter.add_mesh(geom.scalp, color=colour_of("scalp"), opacity=0.18, smooth_shading=True)

        if outlines is not None:
            plain, bold, *active_line = outlines
            if plain:
                plotter.add_mesh(_lines(plain), color=colour_of("region"), line_width=1.6)
            if bold:
                plotter.add_mesh(
                    _lines(bold),
                    color=colour_of("significant"),
                    line_width=5,
                    render_lines_as_tubes=True,
                    smooth_shading=True,
                )
            if active_line and active_line[0]:
                plotter.add_mesh(
                    _lines(active_line[0]),
                    color=colour_of("active"),
                    line_width=5,
                    render_lines_as_tubes=True,
                    smooth_shading=True,
                )
        if dropped_lines:
            plotter.add_mesh(_lines(dropped_lines), color=colour_of("dropped"), line_width=1.5)
        if kept_lines:
            plotter.add_mesh(_lines(kept_lines), color=colour_of("channel"), line_width=2.5)
        bold = [ends[c] for c in highlight if c in ends]
        lines = [(a, b) for a, b in bold if not np.allclose(a, b)]
        if lines:  # a white casing under a slimmer cyan tube, so it reads on any colour
            plotter.add_mesh(
                _tubes(geom, lines, 1.7), color=colour_of("halo"), smooth_shading=True, ambient=0.6
            )
            plotter.add_mesh(
                _tubes(geom, lines, 1.0, lift_mm=3.3),
                color=colour_of("significant"),
                smooth_shading=True,
                ambient=0.5,
            )
        if geom.electrodes:  # EEG: discs lying on the scalp
            significant = {tuple(np.round(a, 3)) for a, b in bold}
            active_xyz = tuple(np.round(ends[active][0], 3)) if active in ends else None
            for xyz in geom.detector_xyz:
                key = tuple(np.round(xyz, 3))
                colour, radius = (
                    (colour_of("active"), 4.5)
                    if key == active_xyz
                    else (colour_of("significant"), 4.5)
                    if key in significant
                    else (colour_of("electrode"), 2.5)
                )
                plotter.add_mesh(_disc(geom, xyz, radius), color=colour, smooth_shading=True)
        else:
            _add_optodes(plotter, geom)
            if active in ends:
                _active(plotter, geom, ends[active])

        plotter.camera_position = [geom.centre + np.array(direction) * distance, geom.centre, up]
        images.append(_trim(plotter.screenshot(return_img=True, scale=BRAIN_SCALE)))
        plotter.close()

    return _side_by_side(images), scale


def region_paint(geom: HeadGeometry, ends: dict, regions: dict, colours: dict):
    """The cortex coloured by region, for the montage figures: each region's cortex
    (around its channels) in its colour, the rest plain, and the regions' outlines.
    regions: {channel: region}; colours: {region: colour}. Returns (RGB per vertex,
    outline segments), or None when no channel has a region."""

    shown = [c for c in ends if regions.get(c) is not None]
    if not shown:
        return None
    points = np.array([geom.project(c, ends[c]) for c in shown])
    label, _, names = region_patches(
        geom.cortex_xyz,
        points,
        [regions[c] for c in shown],
        np.zeros(len(shown)),
        REGION_RADIUS_MM[geom.electrodes],
    )
    palette = np.array([to_rgb(colours[n]) for n in names] + [to_rgb(colour_of("brain"))])
    plain, _ = region_outlines(geom, label, set())
    return (palette[label] * 255).astype(np.uint8), plain  # label -1: the last, plain


def _add_brain(plotter, geom: HeadGeometry, paint):
    """The cortex, plain or coloured by region (region_paint) with its outlines."""
    if paint is None:
        plotter.add_mesh(geom.brain, color=colour_of("brain"), smooth_shading=True)
        return
    geom.brain["regions"] = paint[0]
    plotter.add_mesh(geom.brain, scalars="regions", rgb=True, smooth_shading=True)
    if paint[1]:
        plotter.add_mesh(_lines(paint[1]), color=colour_of("region"), line_width=1.6)


def _add_labels(plotter, geom: HeadGeometry, direction=None):
    """The optodes' names (fNIRS, e.g. "L15") or the electrodes' (EEG, e.g. "C3")
    beside them, lifted a little off the scalp so the head does not hide them; only
    those facing the camera at `direction` (the far side's would show through the
    translucent scalp, on the wrong side of the head)."""
    if geom.electrodes:
        xyz, names = geom.optodes[list("xyz")].to_numpy(float), list(geom.optodes.index)
    else:
        xyz, names = geom.optode_xyz, list(geom.optode_names)
    if not names:
        return
    out = xyz - geom.centre
    out = out / np.linalg.norm(out, axis=1, keepdims=True)
    if direction is not None:
        facing = out @ (np.asarray(direction, float) / np.linalg.norm(direction)) > 0.1
        xyz, out, names = xyz[facing], out[facing], [n for n, f in zip(names, facing) if f]
        if not names:
            return
    lifted = xyz + 12 * out
    plotter.add_point_labels(
        lifted,
        names,
        font_size=20,
        point_size=0,
        shape="rounded_rect",
        shape_color=colour_of("halo"),
        shape_opacity=0.6,
        margin=1,
        text_color=colour_of("head_label"),
        show_points=False,
        always_visible=False,
    )


def render_layout(
    geom: HeadGeometry,
    ends: dict,
    paint=None,
    views=VIEWS,
    window_size=(800, 760),
    faint: dict | None = None,
    labels: bool = True,
):
    """Channels (or electrodes) on the head, the cortex plain or coloured by region
    (paint, from region_paint); `faint` channels as fine red lines (e.g. too few
    subjects kept them); the optodes or electrodes named with `labels`. Returns the
    RGB image. With names, at the window's own size: VTK draws the names (2D labels) only within
    the default window's area, so at BRAIN_SCALE most of them would be missing."""
    lines = [ends[c] for c in ends if not np.allclose(*ends[c])]
    faint_lines = [e for e in (faint or {}).values() if not np.allclose(*e)]
    images = []
    for direction, up, distance in views:
        plotter = pv.Plotter(off_screen=True, window_size=window_size, border=False)
        plotter.set_background(colour_of("background"))
        _add_brain(plotter, geom, paint)
        plotter.add_mesh(geom.scalp, color=colour_of("scalp"), opacity=0.18, smooth_shading=True)
        if faint_lines:
            plotter.add_mesh(_lines(faint_lines), color=colour_of("dropped"), line_width=1.5)
        if lines:
            plotter.add_mesh(_lines(lines), color=colour_of("channel"), line_width=2.0)
        if geom.electrodes:
            for xyz in geom.detector_xyz:
                plotter.add_mesh(
                    _disc(geom, xyz, 2.5), color=colour_of("electrode"), smooth_shading=True
                )
        else:
            _add_optodes(plotter, geom)
        if labels:
            _add_labels(plotter, geom, direction)
        plotter.camera_position = [geom.centre + np.array(direction) * distance, geom.centre, up]
        scale = 1 if labels else BRAIN_SCALE
        images.append(_trim(plotter.screenshot(return_img=True, scale=scale)))
        plotter.close()
    return _side_by_side(images)


def render_montage(
    geom: HeadGeometry, layers, views=VIEWS, window_size=(800, 760), labels: bool = True, paint=None
):
    """The montage on the cortex, plain or coloured by region (paint, from
    region_paint): `layers`, [(segments, colour, line width)], drawn in order (later on
    top), then the optodes, named beside them with `labels`. Returns the RGB image. With names,
    at the window's own size: VTK draws the names (2D labels) only within the default window's
    area, so at BRAIN_SCALE most of them would be missing."""
    images = []
    for direction, up, distance in views:
        plotter = pv.Plotter(off_screen=True, window_size=window_size, border=False)
        plotter.set_background(colour_of("background"))
        _add_brain(plotter, geom, paint)
        plotter.add_mesh(geom.scalp, color=colour_of("scalp"), opacity=0.18, smooth_shading=True)
        for segments, colour, width in layers:
            if segments:
                plotter.add_mesh(_lines(segments), color=colour, line_width=width)
        _add_optodes(plotter, geom)
        if labels:
            _add_labels(plotter, geom, direction)
        plotter.camera_position = [geom.centre + np.array(direction) * distance, geom.centre, up]
        scale = 1 if labels else BRAIN_SCALE
        images.append(_trim(plotter.screenshot(return_img=True, scale=scale)))
        plotter.close()
    return _side_by_side(images)


def render_each(
    geom: HeadGeometry,
    ends: dict,
    channels,
    values,
    cmap=ACTIVATION_CMAP,
    views=VIEWS,
    window_size=(800, 760),
    scale: float | None = None,
    dropped: dict | None = None,
):
    """render_channels for each of `channels` as the active one, the map the same.

    Yields (RGB image, colour scale) per channel. One render window per view, opened
    once: between images only the picked channel's line and optodes change. Opening a
    new window per image, as render_channels does, slows down with each one and
    stalls after a hundred or so on macOS, where the windows are not fully released.
    """
    points = np.array([geom.project(c, ends[c]) for c in ends])
    painted = spread_to_surface(geom.cortex_xyz, points, [values[c] for c in ends])
    brain = geom.brain.copy()  # its own surface: two of these may run side by side
    brain["activation"] = painted
    covered = painted[painted != 0]
    if scale is None:
        scale = float(np.percentile(np.abs(covered), 95)) if covered.size else 1.0

    plotters = []
    try:
        for direction, up, distance in views:
            plotter = pv.Plotter(off_screen=True, window_size=window_size, border=False)
            plotter.set_background(colour_of("background"))
            plotter.add_mesh(
                brain,
                scalars="activation",
                cmap=cmap,
                clim=[-scale, scale],
                smooth_shading=True,
                show_scalar_bar=False,
            )
            plotter.add_mesh(
                geom.scalp, color=colour_of("scalp"), opacity=0.18, smooth_shading=True
            )
            kept_lines, dropped_lines = half_lines(ends, dropped or {})
            if dropped_lines:
                plotter.add_mesh(_lines(dropped_lines), color=colour_of("dropped"), line_width=1.5)
            if kept_lines:  # every channel; the picked one goes on top
                plotter.add_mesh(_lines(kept_lines), color=colour_of("channel"), line_width=2.5)
            _add_optodes(plotter, geom)
            plotter.camera_position = [
                geom.centre + np.array(direction) * distance,
                geom.centre,
                up,
            ]
            plotters.append(plotter)

        for channel in channels:
            images = []
            for plotter in plotters:
                picked = []
                if channel in ends:
                    picked += _active(plotter, geom, ends[channel])
                images.append(_trim(plotter.screenshot(return_img=True, scale=BRAIN_SCALE)))
                for actor in picked:
                    plotter.remove_actor(actor)
            yield _side_by_side(images), scale
    finally:
        for plotter in plotters:
            plotter.close()
