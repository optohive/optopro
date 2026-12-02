"""Where to put the optodes for a brain region. Optional and experimental (see EXTRAS.md):

    from optopro.extras import layout
    sim = layout.load("full_head.npz", "cap_grid.npz")    # simulate_positions, computed once
    truth = layout.load("full_head_shifted.npz", "cap_grid_shifted.npz")   # the cap 6 mm off
    fig = layout.plot(sim, truth, "left central")   # the cap in the region, within the cap, free
    fig.placement                                   # where each free optode lies (10-10)
    plain = layout.in_region(sim, "left central")
    free = layout.design(sim, "left central", len(plain))
    table = layout.compare(sim, truth, "left central", {"the cap": plain, "free": free})

The Monte Carlo light of every candidate position on the standard head (ICBM152) is
simulated once, so that every pair of positions is a channel whose brain sensitivity is
known. A layout is then judged by what DOT (extras.dot.reconstruct) makes of known
responses in the region with the recording's noise added: how far from the response the
image's peak lies. design() chooses the positions that keep that distance smallest;
compare() scores layouts on other responses, other noise and light simulated with the cap
6 mm off, as a real cap never sits where the model puts it.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..plots.brain import standard_head
from ..regions import electrode_positions
from ..constants import (
    CANDIDATE_MM,
    CHANNEL_MM,
    NOISE_OD,
    OPTOHIVE_GRID_2D,
    PAIR_MM,
    REGIONS,
    RESPONSE_OD,
)
from .dot import reconstruct
from ..constants import BRAIN_SCALE
from ..plots.scheme import colour_of, themed


def candidate_positions(spacing_mm: float = CANDIDATE_MM) -> np.ndarray:
    """Points on the standard head's scalp, about `spacing_mm` apart, over the area the
    10-10 positions of REGIONS cover (within 15 mm of one): (point, xyz) in the head's
    coordinates (mm). Farthest-point sampling, stopped where every scalp point lies within
    a hexagonal grid's reach (spacing / √3) of a chosen one."""
    from scipy.spatial import cKDTree

    head = standard_head()
    scalp = np.asarray(head.scalp.vertices.pint.dequantify().values, float)
    ep = electrode_positions()
    listed = np.array(
        [ep[e.upper()] for names in REGIONS.values() for e in names if e.upper() in ep]
    )  # the head has no FT9/TP9 and alike
    scalp = scalp[cKDTree(listed).query(scalp)[0] <= 15.0]
    chosen = [int(np.argmin(np.linalg.norm(scalp - ep["CZ"], axis=1)))]
    gap = np.linalg.norm(scalp - scalp[chosen[0]], axis=1)
    while gap.max() > spacing_mm / np.sqrt(3):
        chosen.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(scalp - scalp[chosen[-1]], axis=1))
    return scalp[chosen]


def cap_positions(rec) -> np.ndarray:
    """The optodes of a recording on the standard head, as for the brain maps: the middle
    of each optode's source and detector, (optode, xyz), mm."""
    from trimesh.proximity import closest_point
    from .sensitivity import _on_the_head

    head = standard_head()
    placed = _on_the_head(head, rec.geo3d)
    labels = [str(label) for label in placed.label.values]
    xyz = placed.pint.dequantify().values.astype(float)
    middles = [
        (xyz[k] + xyz[labels.index("D" + label[1:])]) / 2
        for k, label in enumerate(labels)
        if label.startswith("S") and "D" + label[1:] in labels
    ]
    return closest_point(head.scalp.mesh, np.array(middles))[0]


def cap_names(rec) -> list[str]:
    """The names of the optodes cap_positions() returns, in its order (e.g. "L12", "M3")."""
    labels = [str(label) for label in rec.geo3d.label.values]
    return [label[1:] for label in labels if label.startswith("S") and "D" + label[1:] in labels]


def cap_grid(rec) -> tuple[np.ndarray, list[str]]:
    """OptoHive's 66 cap positions on the standard head: (position, xyz) in mm and their
    names (L1-31, R1-31, M1-4). The optodes of `rec` stay where cap_positions() puts them;
    the others are placed from the layout diagram (OPTOHIVE_GRID_2D), fitted onto the
    head's flat map (_flat) by the optodes of `rec` (one scale, rotation and shift; about
    3.5 mm off for the Motor Cortex cap's 16, at most 7 mm), and put back on the scalp.

    shortcut: an estimate from a drawing, best near the recording's optodes and less sure
    towards the edge of the cap (M1, L10, L30); replace it with the cap's measured
    positions once known.
    """
    names = cap_names(rec)
    known = cap_positions(rec)
    uv = np.array([OPTOHIVE_GRID_2D[n] for n in names]) * [1, -1]
    z, w = uv @ [1, 1j], _flat(known) @ [1, 1j]
    (scale, shift), *_ = np.linalg.lstsq(np.c_[z, np.ones(len(z))], w, rcond=None)
    all_names = list(OPTOHIVE_GRID_2D)
    flat = scale * (np.array([OPTOHIVE_GRID_2D[n] for n in all_names]) * [1, -1] @ [1, 1j]) + shift
    xyz = _unflat(np.c_[flat.real, flat.imag])
    for name, at in zip(names, known):
        xyz[all_names.index(name)] = at
    return xyz, all_names


def simulate_positions(
    path,
    positions: np.ndarray,
    kind=None,
    nphoton: float = 5e7,
    wavelength: float = 850.0,
    shift_mm: float = 0.0,
    max_pair_mm: float = PAIR_MM,
    names=None,
) -> dict:
    """The Monte Carlo light of each position once (pmcxcl, ~10 s per position at 5·10⁷
    photons on an M3 Pro), and from it the brain sensitivity of every pair of positions up
    to `max_pair_mm` apart, as for a channel (the adjoint method of cedalion's
    compute_sensitivity), saved to `path` (.npz) and returned (see load).

        sim = simulate_positions("head.npz", candidate_positions())
        truth = simulate_positions("head_shifted.npz", candidate_positions(), shift_mm=6)

    `kind`: a label per position (e.g. "grid", "cap"); `names`: a name per position, ""
    where it has none (e.g. a cap's optodes by cap_names(), shown by plot()). `shift_mm` moves every position
    that far towards the nose before simulating (sensitivity._shifted_forward); the pairs
    and their distances stay those of the unshifted positions, so both files line up.

    shortcut: a position is one point, an optode's source and detector together (8 mm
    apart in OptoHive's), and one wavelength; enough to compare layouts.
    """
    import scipy.sparse as sp

    import optopro._cedalion.dataclasses as cdc
    import optopro._cedalion.imagereco.forward_model as forward_model
    from .sensitivity import _shifted_forward, tissue_properties

    positions = np.asarray(positions, float)
    n = len(positions)
    kind = np.asarray(kind if kind is not None else ["grid"] * n)
    names = np.asarray(names if names is not None else [""] * n)
    labels = [f"P{k:03d}" for k in range(n)]
    head = standard_head()
    placed = cdc.build_labeled_points(
        positions, crs="ijk", units="1", labels=labels, types=[cdc.PointType.SOURCE] * n
    )
    if shift_mm:
        placed = _shifted_forward(head, placed, shift_mm)
    model = forward_model.ForwardModel(head, placed, pd.DataFrame({"wavelength": [wavelength]}))
    model.optode_pos = model.optode_pos.copy(data=placed.pint.dequantify().values.astype(float))
    prop = tissue_properties(head.segmentation_masks, [wavelength])[:, :, 0]

    to_vertex = sp.csr_array(head.voxel_to_vertex_brain)
    rows = np.unique(to_vertex.nonzero()[0])  # the voxels the cortex is made of
    to_vertex = to_vertex[rows]
    light = np.zeros((n, len(rows)), np.float32)
    at_optodes = np.zeros((n, n))
    for i in range(n):
        print(f"simulating position {i + 1} / {n}", flush=True)
        fluence = model._get_fluence_from_mcx(
            i, nphoton=nphoton, cuda=False, prop=prop, isreflect=1
        )
        at_optodes[i] = model._fluence_at_optodes(fluence, i)
        light[i] = fluence.ravel()[rows]

    distance = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    pairs = np.array(
        [(i, j) for i in range(n) for j in range(i + 1, n) if distance[i, j] <= max_pair_mm]
    )
    A = np.zeros((len(pairs), to_vertex.shape[1]), np.float32)
    for k, (i, j) in enumerate(pairs):
        norm = (at_optodes[i, j] + at_optodes[j, i]) / 2
        A[k] = (light[i].astype(float) * light[j]) @ to_vertex / norm
    A[A < 1e-3 * A.max(1, keepdims=True)] = 0  # thinned: below 0.1% of the pair's peak
    A = sp.csr_array(A)
    np.savez_compressed(
        path,
        positions=positions,
        moved=placed.pint.dequantify().values.astype(float),
        kind=kind,
        names=names,
        pairs=pairs,
        distance=distance[pairs[:, 0], pairs[:, 1]],
        data=A.data,
        indices=A.indices,
        indptr=A.indptr,
        shape=np.array(A.shape),
        shift_mm=shift_mm,
    )
    return load(path)


def load(*paths) -> dict:
    """A simulation saved by simulate_positions: positions (the intended ones), moved (where
    they were simulated), kind, names, pairs (i, j), distance (mm), A (pair, cortex vertex),
    mm. Several files are read as one, their positions one after the other: pairs only
    within each file, so a layout takes its positions from one of them.

        sim = layout.load("full_head.npz", "cap_grid.npz")     # candidates and the cap's 66
    """
    import scipy.sparse as sp

    parts = []
    for path in paths:
        f = np.load(Path(path), allow_pickle=False)
        sim = {k: f[k] for k in ("positions", "moved", "kind", "pairs", "distance")}
        sim["A"] = sp.csr_array((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
        sim["shift_mm"] = float(f["shift_mm"])
        sim["names"] = f["names"] if "names" in f.files else np.full(len(sim["kind"]), "")
        parts.append(sim)
    if len({part["shift_mm"] for part in parts}) > 1:
        raise ValueError(
            f"load: {paths} are simulated with different shifts; load the normal "
            f"and the shifted files apart"
        )
    offsets = np.cumsum([0] + [len(part["positions"]) for part in parts[:-1]])
    sim = {
        k: np.concatenate([part[k] for part in parts])
        for k in ("positions", "moved", "kind", "names", "distance")
    }
    sim["pairs"] = np.concatenate([part["pairs"] + o for part, o in zip(parts, offsets)])
    sim["A"] = sp.vstack([part["A"] for part in parts], format="csr")
    sim["shift_mm"] = parts[0]["shift_mm"]
    return sim


# --- judging layouts ---------------------------------------------------------------------


def _region_points(region) -> np.ndarray:
    """The cortex vertices whose nearest 10-10 position belongs to `region` (a REGIONS
    name, or a list of them), as for the region maps."""
    names = [region] if isinstance(region, str) else list(region)
    unknown = [n for n in names if n not in REGIONS]
    if unknown:
        raise ValueError(f"region: from {list(REGIONS)}, not {unknown}")
    return np.where(np.isin(_nearest_electrode(), [e.upper() for n in names for e in REGIONS[n]]))[
        0
    ]


@lru_cache(maxsize=1)
def _nearest_electrode() -> np.ndarray:
    """The nearest 10-10 position of every cortex vertex, by name."""
    from scipy.spatial import cKDTree

    ep = electrode_positions()
    labels = np.array(list(ep))
    return labels[cKDTree(np.array([ep[k] for k in labels])).query(_brain())[1]]


@lru_cache(maxsize=1)
def _brain() -> np.ndarray:
    brain = np.asarray(standard_head().brain.vertices.pint.dequantify().values, float)
    brain.flags.writeable = False
    return brain


class _Problem:
    """A region, the candidates near it and the cortex an image of it can lie on, with
    responses and noise drawn once per seed, so that every layout meets the same ones."""

    def __init__(self, sim, region, reach_mm: float = 60.0, zone_mm: float = 80.0):
        brain = _brain()
        self.sim, self.region = sim, _region_points(region)
        self.centre = brain[self.region].mean(0)
        on_scalp = sim["positions"] - self.centre
        self.pool = np.where(
            np.linalg.norm(on_scalp, axis=1) <= reach_mm + np.linalg.norm(on_scalp, axis=1).min()
        )[0]
        self.zone = np.where(np.linalg.norm(brain - self.centre, axis=1) <= zone_mm)[0]
        self.xyz = brain[self.zone]
        self.targets = np.where(np.isin(self.zone, self.region))[0]  # within zone
        inside = np.isin(sim["pairs"], self.pool).all(1)
        self.pair_ids = np.where(inside)[0]
        self.A = {}

    def matrix(self, sim, pair_ids):
        key = id(sim)
        if key not in self.A:
            self.A[key] = sim["A"][self.pair_ids][:, self.zone].toarray().astype(float)
        return self.A[key][np.searchsorted(self.pair_ids, pair_ids)]

    def cases(self, seed, n_targets=40, draws=8, radius_mm=15.0):
        rng = np.random.default_rng(seed)
        tg = rng.choice(self.targets, min(n_targets, len(self.targets)), replace=False)
        patch = np.linalg.norm(self.xyz[None] - self.xyz[tg][:, None], axis=2) <= radius_mm
        distance = self.sim["distance"][self.pair_ids]
        sigma = np.exp(NOISE_OD[0] + NOISE_OD[1] * distance)
        noise = rng.standard_normal((len(self.pair_ids), len(tg) * draws)) * sigma[:, None]
        patch = np.repeat(patch.astype(float), draws, 0)
        # the response's size: a 20-40 mm channel over it shows the test recording's largest
        A = self.matrix(self.sim, self.pair_ids)
        usual = (distance >= CHANNEL_MM[0]) & (distance <= CHANNEL_MM[1])
        size = RESPONSE_OD / np.median(np.abs(A[usual] @ patch.T).max(0))
        return dict(
            tg=np.repeat(tg, draws), patch=patch * size, noise=noise, radius=radius_mm, draws=draws
        )

    def channels(self, layout, channel_mm):
        chosen = np.isin(self.sim["pairs"][self.pair_ids], list(layout)).all(1)
        distance = self.sim["distance"][self.pair_ids]
        return self.pair_ids[chosen & (distance >= channel_mm[0]) & (distance <= channel_mm[1])]

    def errors(self, layout, channel_mm, case, truth=None, snr: float = 1.0):
        """How far (mm) the image's peak lies from each response: DOT reconstructs with
        `self.sim`, the channels see the light of `truth` (another simulation) or the same."""
        ch = self.channels(layout, channel_mm)
        if len(ch) < 2:
            return np.full(len(case["tg"]), np.inf)
        row = np.searchsorted(self.pair_ids, ch)
        y = self.matrix(truth or self.sim, ch) @ case["patch"].T + case["noise"][row] / snr
        image = reconstruct(y, self.matrix(self.sim, ch), 1.0)
        return np.linalg.norm(self.xyz[image.argmax(0)] - self.xyz[case["tg"]], axis=1)


def design(
    sim,
    region,
    n_optodes: int = 8,
    min_spacing_mm: float = 20.0,
    channel_mm: tuple = CHANNEL_MM,
    snr: float = 1.0,
    seed: int = 0,
    among=("grid",),
) -> list[int]:
    """The `n_optodes` candidate positions (indices into sim["positions"]) from which DOT
    places responses in `region` best: the smallest mean distance between the image's
    peak and the response, over 40 responses of 30 mm across the region with noise as in
    the test recording (`snr` times better). Greedy, one optode at a time, then single
    swaps until none helps.

        best = layout.design(sim, "left central", n_optodes=8)

    `min_spacing_mm`: no two optodes closer, 20 mm for a cap like OptoHive's (its
    positions are 23-26 mm apart); lower it for denser hardware. `channel_mm`: the
    source-detector distances used as channels (optopro keeps 20-40 mm). `among`: the
    kinds of position to choose from, the free candidates ("grid") by default, or the
    cap's positions (("today", "cap"), from cap_grid). Only candidates within 60 mm of the
    region are considered. Takes a minute or two.
    """
    p = _Problem(sim, region)
    case = p.cases(seed, n_targets=80, draws=12)  # fewer let the search fit the noise
    xyz = sim["positions"]

    def score(layout):
        return float(np.mean(np.minimum(p.errors(layout, channel_mm, case, snr=snr), 200)))

    def fits(layout, k):
        return all(np.linalg.norm(xyz[k] - xyz[j]) >= min_spacing_mm for j in layout)

    pool = [int(k) for k in p.pool if sim["kind"][k] in among]
    layout = [min(pool, key=lambda k: np.linalg.norm(xyz[k] - p.centre))]
    while len(layout) < n_optodes:
        options = [k for k in pool if k not in layout and fits(layout, k)]
        if not options:
            raise ValueError(
                f"only {len(layout)} optodes fit {min_spacing_mm:g} mm apart near "
                f"{region}; ask for fewer or a smaller min_spacing_mm"
            )
        layout.append(min(options, key=lambda k: score(layout + [k])))
    best = score(layout)
    for _ in range(3):
        improved = False
        for i in range(n_optodes):
            rest = layout[:i] + layout[i + 1 :]
            for k in pool:
                if k in layout or not fits(rest, k):
                    continue
                s = score(rest[:i] + [k] + rest[i:])
                if s < best - 1e-9:
                    layout, best, improved = rest[:i] + [k] + rest[i:], s, True
                    rest = layout[:i] + layout[i + 1 :]
        if not improved:
            break
    return layout


def compare(
    sim, truth, region, layouts: dict, snr: float = 1.0, radius_mm: float = 15.0, seed: int = 1
) -> pd.DataFrame:
    """Each layout scored on 60 responses (`radius_mm`) across `region`, ten noise draws
    each, other than those design() chose with, the channels seeing the light of `truth`
    (the simulation with the cap off its place) while DOT reconstructs with `sim`.

        layout.compare(sim, truth, "left central", {"today's cap": cap, "designed": best})

    layouts: {name: positions} or {name: (positions, channel_mm)}. One row per layout:
    optodes, channels, the median and mean distance (mm) from the image's peak to the
    response, the share of peaks inside the response (within its radius + 5 mm), and,
    against the first layout, the mean change per response with its 95% interval
    (bootstrap over responses) and a Wilcoxon signed-rank p.
    """
    from scipy.stats import wilcoxon

    p = _Problem(sim, region)
    case = p.cases(seed, n_targets=60, draws=10, radius_mm=radius_mm)
    rows, first = [], None
    for name, value in layouts.items():
        positions, channel_mm = value if isinstance(value, tuple) else (value, CHANNEL_MM)
        e = p.errors(positions, channel_mm, case, truth, snr)
        per_response = e.reshape(-1, case["draws"]).mean(1)
        row = {
            "layout": name,
            "optodes": len(positions),
            "channels": len(p.channels(positions, channel_mm)),
            "median error (mm)": np.median(e),
            "mean error (mm)": e.mean(),
            "peak in response": np.mean(e <= radius_mm + 5),
        }
        if first is None:
            first = per_response
        else:
            change = per_response - first
            boot = [
                np.random.default_rng(b).choice(change, len(change)).mean() for b in range(2000)
            ]
            row.update(
                {
                    "vs first (mm)": change.mean(),
                    "95% interval": tuple(np.round(np.percentile(boot, [2.5, 97.5]), 1)),
                    "p": wilcoxon(change).pvalue,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("layout")


def over(sim, region, positions) -> list[int]:
    """The positions (indices into sim["positions"]) near enough to `region` to matter
    for it, as design() and compare() count them: e.g. today's cap optodes over a region,
    to design a layout with as many."""
    pool = set(_Problem(sim, region).pool.tolist())
    return [int(k) for k in positions if k in pool]


def in_region(sim, region, max_mm: float = 30.0) -> list[int]:
    """The cap's positions (sim's "today" and "cap" kinds, indices into sim["positions"])
    that lie in `region`: whose nearest 10-10 position is one the region lists, within
    `max_mm`, as a channel joins a region. Filled all, they are the plain layout for it.

        plain = layout.in_region(sim, "left central")
    """
    from scipy.spatial import cKDTree

    ep = electrode_positions()
    tens = np.array([n for n in ep if n not in ("NZ", "IZ", "LPA", "RPA")])
    listed = {
        e.upper() for r in ([region] if isinstance(region, str) else region) for e in REGIONS[r]
    }
    cap = np.where(np.isin(sim["kind"], ["today", "cap"]))[0]
    gap, nearest = cKDTree(np.array([ep[n] for n in tens])).query(sim["positions"][cap])
    return [int(k) for k, n, g in zip(cap, tens[nearest], gap) if n in listed and g <= max_mm]


def where(sim, positions) -> pd.DataFrame:
    """Where each optode of a layout goes, told by the 10-10 system: the nearest 10-10
    position, how far (mm) and towards which other 10-10 position."""
    ep = electrode_positions()
    names = [n for n in ep if n not in ("NZ", "IZ", "LPA", "RPA")]
    xyz = np.array([ep[n] for n in names])
    rows = []
    for k in positions:
        at = sim["positions"][k]
        d = np.linalg.norm(xyz - at, axis=1)
        first, second = np.argsort(d)[:2]
        rows.append(
            {
                "position": int(k),
                "nearest 10-10": _spelled(names[first]),
                "off by (mm)": round(float(d[first]), 1),
                "towards": _spelled(names[second]) if d[first] > 3 else "",
            }
        )
    return pd.DataFrame(rows)


def _spelled(name: str) -> str:
    """A 10-10 name as it is written (FC3, CPz, Fp1), from electrode_positions' upper case."""
    name = name.upper().replace("FP", "Fp")
    return name[:-1] + "z" if name.endswith("Z") else name


def region_errors(
    sim,
    truth,
    region,
    positions,
    channel_mm=CHANNEL_MM,
    snr: float = 1.0,
    radius_mm: float = 15.0,
    seed: int = 2,
) -> np.ndarray:
    """The mean distance (mm) from the image's peak to a response at each cortex vertex
    of `region` (NaN elsewhere): responses at up to 150 points, six noise draws each,
    spread to the region's other vertices from the nearest one."""
    from scipy.spatial import cKDTree

    p = _Problem(sim, region)
    case = p.cases(seed, n_targets=150, draws=6, radius_mm=radius_mm)
    e = p.errors(positions, channel_mm, case, truth, snr).reshape(-1, 6).mean(1)
    centres = p.xyz[case["tg"][::6]]
    values = np.full(len(_brain()), np.nan)
    values[p.region] = e[cKDTree(centres).query(_brain()[p.region])[1]]
    return values


def _flat(points) -> np.ndarray:
    """Points on (or in) the head flattened onto a map seen from above, nose up, the
    subject's left on the left: the angle from the vertex (Cz) about the middle between the
    ears becomes the distance from the map's centre (azimuthal equidistant), in mm along
    the scalp at Cz's height, as EEG topographies draw a head."""
    ep = electrode_positions()
    origin = (ep["LPA"] + ep["RPA"]) / 2
    up = ep["CZ"] - origin
    radius = np.linalg.norm(up)
    up = up / radius
    front = ep["NZ"] - origin
    front = front - (front @ up) * up
    front = front / np.linalg.norm(front)
    right = np.cross(front, up)
    v = np.atleast_2d(points) - origin
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    angle = np.arccos(np.clip(v @ up, -1, 1))
    across = v - (v @ up)[:, None] * up
    across = across / (np.linalg.norm(across, axis=1, keepdims=True) + 1e-12)
    return radius * angle[:, None] * np.c_[across @ right, across @ front]


def _unflat(xy) -> np.ndarray:
    """Points of the flat map (_flat) back on the scalp: the scalp vertex in the direction
    the map gives, from the middle between the ears."""
    ep = electrode_positions()
    origin = (ep["LPA"] + ep["RPA"]) / 2
    up = ep["CZ"] - origin
    radius = np.linalg.norm(up)
    up = up / radius
    front = ep["NZ"] - origin
    front = front - (front @ up) * up
    front = front / np.linalg.norm(front)
    right = np.cross(front, up)
    xy = np.atleast_2d(xy)
    angle = np.linalg.norm(xy, axis=1) / radius
    across = (xy[:, :1] * right + xy[:, 1:] * front) / (
        np.linalg.norm(xy, axis=1, keepdims=True) + 1e-12
    )
    direction = np.cos(angle)[:, None] * up + np.sin(angle)[:, None] * across
    scalp = np.asarray(standard_head().scalp.vertices.pint.dequantify().values, float)
    towards = (scalp - origin) / np.linalg.norm(scalp - origin, axis=1, keepdims=True)
    return scalp[np.argmax(direction @ towards.T, axis=1)]


@themed
def plot(
    sim,
    truth,
    region,
    n_optodes: int = None,
    within=None,
    free=None,
    snr: float = 1.0,
    scale_mm: float = 30.0,
):
    """Three layouts for `region` with as many optodes each: the cap's positions in the
    region, all filled (in_region()); the best choice among the cap's 66 positions
    (design(among=("today", "cap"))); and free positions on the head (design()). `sim`
    and `truth` hold both the free candidates and the cap's positions
    (load("full_head.npz", "cap_grid.npz")). Two panels:

    Where to put them (left): the head flattened, seen from above with the nose up, the
    10-10 positions in grey, the region shaded green. The cap's positions are circles by
    name, filled grey where they lie in the region; a black ring marks the positions the
    layout within the cap fills. The free layout's optodes are numbered red diamonds.
    Below, which positions the layout within the cap swaps, and where each free optode
    lies by the 10-10 system (where()).

    How good it is (right): the three layouts on the standard head, from the region's side
    and from above, the region outlined in green and its cortex coloured by the
    localisation error there: how far (mm) DOT puts the peak of the image of a response
    from the response itself (light yellow: close; black: lost), with each layout's
    median error.

        fig = layout.plot(sim, truth, "left central")          # designs both, a few minutes
        fig = layout.plot(sim, truth, "left central", 8)       # with 8 optodes each
        fig.layouts, fig.placement                             # what it shows

    `n_optodes`: by default as many as the cap has in the region. `within`, `free`:
    layouts made before (positions, indices into sim["positions"]), designed here when not
    given.
    """
    import matplotlib.pyplot as plt
    import pyvista as pv
    from matplotlib.patches import Ellipse
    from scipy.spatial import cKDTree

    from ..plots.brain import _trim
    from ..constants import VIEW_ANGLES

    kind, xyz, names = sim["kind"], sim["positions"], sim["names"]
    cap = [int(k) for k in np.where(np.isin(kind, ["today", "cap"]))[0]]
    if not cap:
        raise ValueError(
            "sim has no cap positions: load the cap's simulation with the "
            'candidates, layout.load("full_head.npz", "cap_grid.npz")'
        )
    plain = in_region(sim, region)
    n = n_optodes or len(plain)
    if within is None:
        within = design(sim, region, n, snr=snr, among=("today", "cap"))
    if free is None:
        free = design(sim, region, n, snr=snr)
    layouts = {
        "the cap in the region": plain,
        "within the layout": [int(k) for k in within],
        "free": [int(k) for k in free],
    }
    head, brain, ep = standard_head(), _brain(), electrode_positions()
    inside = _region_points(region)
    centre = brain[inside].mean(0)
    side = (
        "left"
        if np.linalg.norm(centre - ep["C3"]) <= np.linalg.norm(centre - ep["C4"])
        else "right"
    )
    views = (side, "top")
    table = where(sim, layouts["free"]).drop(columns="position")
    table.index = pd.RangeIndex(1, len(table) + 1, name="free optode")

    # --- the heads: how good each layout is
    faces = np.asarray(head.brain.mesh.faces)
    faces = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64)
    scalp = head.scalp.mesh
    scalp_faces = np.hstack([np.full((len(scalp.faces), 1), 3), scalp.faces]).astype(np.int64)
    scalp = pv.PolyData(np.asarray(scalp.vertices, float), scalp_faces)
    middle = np.asarray(scalp.points).mean(0)
    outline = (
        pv.PolyData(brain, faces)
        .extract_points(inside, adjacent_cells=False)
        .extract_surface()
        .extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
    )
    pairs, distance = sim["pairs"], sim["distance"]
    shots, medians = {}, {}
    for name, positions in layouts.items():
        values = region_errors(sim, truth, region, positions, CHANNEL_MM, snr)
        medians[name] = float(np.nanmedian(values))
        chosen = (
            np.isin(pairs, positions).all(1)
            & (distance >= CHANNEL_MM[0])
            & (distance <= CHANNEL_MM[1])
        )
        for view in views:
            direction, up, distance_mm = VIEW_ANGLES[view]
            plotter = pv.Plotter(off_screen=True, window_size=(760, 700))
            plotter.set_background(colour_of("background"))
            mesh = pv.PolyData(brain, faces)
            mesh.point_data["e"] = values
            plotter.add_mesh(
                mesh,
                scalars="e",
                cmap="inferno_r",
                clim=(0, scale_mm),
                nan_color=colour_of("brain"),
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.45,
                diffuse=0.6,
                specular=0,
            )
            plotter.add_mesh(
                outline, color=colour_of("target"), line_width=5, render_lines_as_tubes=True
            )
            plotter.add_mesh(
                scalp, color=colour_of("scalp"), opacity=0.18, smooth_shading=True, culling="back"
            )  # the far side would show the face from inside
            for i, j in pairs[chosen]:
                plotter.add_mesh(pv.Tube(xyz[i], xyz[j], radius=0.7), color=colour_of("channel"))
            for k in positions:
                plotter.add_mesh(
                    pv.Sphere(radius=4.0, center=xyz[k]), color=colour_of("halo"), specular=0.4
                )
            camera = middle + np.array(direction, float) * distance_mm * 0.62
            plotter.camera_position = [tuple(camera), tuple(middle), up]
            plotter.reset_camera()  # the whole head in view
            plotter.camera.zoom(1.15)
            shots[name, view] = _trim(plotter.screenshot(return_img=True, scale=BRAIN_SCALE))
            plotter.close()

    fig = plt.figure(figsize=(17, 8.8))
    outer = fig.add_gridspec(
        1, 2, width_ratios=[1, 1.3], wspace=0.05, top=0.86, left=0.03, right=0.98
    )
    left = outer[0].subgridspec(2, 1, height_ratios=[2.8, 2.0], hspace=0.04)
    right = outer[1].subgridspec(3, 3, height_ratios=[1, 1, 0.05], hspace=0.08, wspace=0.02)
    grey, dark, filled = colour_of("label"), colour_of("text"), colour_of("position")

    # --- the map: where to put them
    ax = fig.add_subplot(left[0])
    ring = np.linalg.norm(
        _flat(np.array([ep[n] for n in ("FPZ", "T7", "T8", "OZ")])), axis=1
    ).mean()
    edge = 1.06 * ring
    ax.add_patch(plt.Circle((0, 0), edge, fill=False, color=colour_of("guide"), lw=1.2))
    ax.plot(
        [-0.09 * edge, 0, 0.09 * edge],
        [0.995 * edge, 1.1 * edge, 0.995 * edge],
        color=colour_of("guide"),
        lw=1.2,
    )  # the nose
    for x in (-edge, edge):  # the ears
        ax.add_patch(
            Ellipse(
                (x * 1.025, 0),
                0.06 * edge,
                0.2 * edge,
                fill=False,
                color=colour_of("guide"),
                lw=1.2,
            )
        )
    # the region as REGIONS defines it: where its 10-10 positions are the nearest, on the map
    tens = [n for n in ep if n not in ("NZ", "IZ", "LPA", "RPA")]
    tens_xy = _flat(np.array([ep[n] for n in tens]))
    listed = {
        e.upper() for r in ([region] if isinstance(region, str) else region) for e in REGIONS[r]
    }
    gx, gy = np.meshgrid(np.arange(-edge, edge, 1.0), np.arange(-edge, edge, 1.0))
    gap, nearest = cKDTree(tens_xy).query(np.c_[gx.ravel(), gy.ravel()])
    shade = (
        np.isin(np.array(tens)[nearest], list(listed))
        & (gap <= 32)
        & (np.hypot(gx.ravel(), gy.ravel()) <= edge)
    ).reshape(gx.shape)
    ax.contourf(
        gx, gy, shade, levels=[0.5, 1.5], colors=[colour_of("target")], alpha=0.14, zorder=1
    )
    ax.contour(gx, gy, shade, levels=[0.5], colors=[colour_of("target")], linewidths=1.4, zorder=1)
    keep = np.linalg.norm(tens_xy, axis=1) <= edge
    ax.scatter(*tens_xy[keep].T, s=5, color=colour_of("guide"), lw=0, zorder=2)
    for t, (x, y) in zip(np.array(tens)[keep], tens_xy[keep]):
        if np.linalg.norm(ep[t] - centre) <= 70:
            ax.text(
                x,
                y - 5,
                _spelled(t),
                fontsize=6.5,
                color=colour_of("before"),
                ha="center",
                va="top",
                zorder=2,
                clip_on=True,
            )
    picked = set(layouts["within the layout"])
    for k, (x, y) in zip(cap, _flat(xyz[cap])):
        on = k in plain
        ax.scatter(
            x,
            y,
            s=250,
            marker="o",
            zorder=3,
            facecolor=filled if on else colour_of("background"),
            edgecolor=dark if k in picked else (filled if on else colour_of("guide")),
            lw=2.4 if k in picked else 1.0,
        )
        ax.text(
            x,
            y,
            names[k],
            fontsize=6,
            ha="center",
            va="center",
            zorder=4,
            clip_on=True,
            color=colour_of("halo")
            if on
            else (colour_of("text") if k in picked else colour_of("before")),
            fontweight="semibold",
        )
    for number, (x, y) in zip(table.index, _flat(xyz[layouts["free"]])):
        ax.scatter(
            x,
            y,
            s=130,
            marker="D",
            zorder=6,
            lw=1.4,
            edgecolor=colour_of("free"),
            facecolor=colour_of("free"),
        )
        ax.text(
            x,
            y,
            str(number),
            fontsize=6.5,
            ha="center",
            va="center",
            zorder=7,
            color=colour_of("halo"),
            fontweight="bold",
        )
    shown_xy = np.vstack(
        [
            _flat(xyz[plain + layouts["within the layout"] + layouts["free"]]),
            np.c_[gx[shade], gy[shade]],
        ]
    )
    lo, hi = shown_xy.min(0) - 22, shown_xy.max(0) + 22
    box = ax.get_position()  # widen the view to the panel's shape, to fill it
    shape = box.height * fig.get_figheight() / (box.width * fig.get_figwidth())
    half = np.maximum((hi - lo) / 2, [(hi - lo)[1] / 2 / shape, (hi - lo)[0] / 2 * shape])
    mid = (lo + hi) / 2
    ax.set_xlim(mid[0] - half[0], mid[0] + half[0])
    ax.set_ylim(mid[1] - half[1], mid[1] + half[1])
    ax.set_aspect("equal")
    ax.axis("off")
    marks = [
        plt.Line2D([], [], ls="", marker="o", ms=9, mfc=filled, mec=filled, label="in the region"),
        plt.Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=9,
            mfc=colour_of("background"),
            mec=colour_of("guide"),
            label="a cap position outside it",
        ),
        plt.Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=9,
            mfc=colour_of("background"),
            mec=dark,
            mew=2.2,
            label="within the layout: fill these",
        ),
        plt.Line2D(
            [],
            [],
            ls="",
            marker="D",
            ms=7,
            mfc=colour_of("free"),
            mec=colour_of("free"),
            label="free",
        ),
        plt.Line2D(
            [], [], ls="", marker="s", ms=9, color=colour_of("target"), alpha=0.3, label=region
        ),
    ]
    ax.legend(
        handles=marks,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        fontsize=7.5,
        frameon=False,
        labelcolor=colour_of("label"),
        handletextpad=0.4,
        columnspacing=1.2,
    )

    # --- below the map: what to change, and the free optodes
    tab = fig.add_subplot(left[1])
    tab.axis("off")
    natural_order = lambda ks: sorted(
        (str(names[k]) for k in ks), key=lambda t: (t[0], int(t[1:]) if t[1:].isdigit() else 0)
    )
    put_on = natural_order(set(layouts["within the layout"]) - set(plain))
    take_off = natural_order(set(plain) - set(layouts["within the layout"]))
    lines = [
        (
            "Within the layout",
            colour_of("text"),
            f"{len(put_on)} of {len(plain)} positions differ from the region's",
        ),
        ("", colour_of("text"), f"leave empty  {', '.join(take_off) or 'none'}"),
        ("", colour_of("text"), f"fill instead  {', '.join(put_on) or 'none'}"),
        ("Free", colour_of("free"), "where each optode lies, by the 10-10 system"),
    ]
    for i, (head_text, ink, text) in enumerate(lines):
        y = 1.0 - 0.055 * i - (0.02 if head_text == "Free" else 0)
        tab.text(
            0,
            y,
            head_text,
            fontsize=8.5,
            fontweight="semibold",
            color=ink,
            transform=tab.transAxes,
            va="top",
        )
        tab.text(
            0.2, y, text, fontsize=8.5, color=colour_of("text"), transform=tab.transAxes, va="top"
        )
    columns = list(table.columns)
    cells = [
        [str(i)] + [f"{r[c]:.0f}" if isinstance(r[c], float) else str(r[c]) for c in columns]
        for i, r in table.iterrows()
    ]
    shown = tab.table(
        cellText=cells,
        colLabels=["free optode"] + columns,
        bbox=[0, 0, 1, 0.74],
        cellLoc="center",
        edges="horizontal",
    )
    shown.auto_set_font_size(False)
    shown.set_fontsize(7)
    for (r, _), cell in shown.get_celld().items():
        cell.set_edgecolor(colour_of("grid"))
        cell.get_text().set_color(colour_of("label") if r == 0 else colour_of("text"))

    # --- the heads
    for c, name in enumerate(layouts):
        for r, view in enumerate(views):
            ax = fig.add_subplot(right[r, c])
            ax.imshow(shots[name, view])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if r == 0:
                error = (
                    f"median error {medians[name]:.0f} mm"
                    if np.isfinite(medians[name])
                    else "no channels over the region"
                )
                ax.set_title(
                    f"{name}\n",
                    fontsize=10.5,
                    fontweight="semibold",
                    linespacing=1.6,
                    color=colour_of("free") if name == "free" else colour_of("text"),
                )
                ax.text(
                    0.5,
                    1.02,
                    f"{len(layouts[name])} optodes · {error}",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=grey,
                )
            if c == 0:
                ax.set_ylabel(
                    "from above" if view == "top" else f"from the {view}",
                    fontsize=8.5,
                    color=grey,
                    labelpad=6,
                )
    for x, heading in ((0.03, "Where to put them"), (0.455, "How good it is")):
        fig.text(x, 0.925, heading, fontsize=11.5, fontweight="semibold")
    bar_ax = fig.add_subplot(right[2, :])
    bar = plt.cm.ScalarMappable(cmap="inferno_r", norm=plt.Normalize(0, scale_mm))
    cb = fig.colorbar(bar, cax=bar_ax, orientation="horizontal", extend="max")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=colour_of("label"), length=0)
    cb.set_label(
        "localisation error: distance from a response to the peak of its image (mm)",
        fontsize=8.5,
        color=colour_of("label"),
    )
    fig.suptitle(f"Optode layout for {region}", fontsize=13.5, fontweight="semibold", y=0.99)
    fig.layouts, fig.placement = layouts, table
    return fig
