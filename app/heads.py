"""The 3D heads of the brain view: the standard head with the recording's channels, the cortex
painted with each pipeline's activation, drawn in the browser by heads.js (plotly.js), every
head turned to the chosen channel."""

from pathlib import Path

import numpy as np
import plotly
import streamlit as st
from streamlit import runtime
from matplotlib.colors import to_hex

from optopro.constants import REGION_RADIUS_MM, SCHEMES
from optopro.plots.brain import (
    channel_endpoints,
    region_outlines,
    region_patches,
    spread_to_surface,
)
from optopro.plots.figures import ACTIVATION_CMAP
from pipelines import load, regions

# plotly.js from the installed plotly package (offline): Streamlit serves a declared component's
# folder (this one is never shown), so heads.js can load the file from there
PLOTLY = st.components.v1.declare_component(
    "plotlyjs", path=str(Path(plotly.__file__).parent / "package_data")
)
if runtime.exists():  # declared outside a page's run (preload.py), Streamlit leaves it unregistered
    runtime.get_instance().component_registry.register_component(PLOTLY)
HEADS = st.components.v2.component(
    "heads", js=Path(__file__).with_name("heads.js").read_text(), isolate_styles=False
)
COLOURS = [[t, to_hex(ACTIVATION_CMAP(t))] for t in np.linspace(0, 1, 11)]  # purple to orange


def show(path: str, age: int, painted: list, choice: str, members: list, scale: float, source):
    """The heads side by side: `painted` [{name, paint}] (paint() each), ±`scale` µM, all
    turned to `choice`, a channel or a region (`members`: its channels, blue; a region also
    outlined green); drawn again only when `source`, what the paint comes from, changes."""
    geom, ends = parts(path, age)
    toward, up = camera(geom.centre, np.mean([(ends[c][0] + ends[c][1]) / 2 for c in members], 0))
    HEADS(
        key="heads",
        data=dict(
            plotly=f"component/{PLOTLY.name}/plotly.min.js",
            **head_data(path, age),
            heads=painted,
            choice=choice,
            chosen=members,
            view=dict(eye=toward.round(4).tolist(), up=up.round(4).tolist()),
            outline=[] if choice in ends else outline(path, age, choice),
            scale=scale,
            colorscale=COLOURS,
            colours=SCHEMES["light"],
            height=320,
            version=hash(repr(source)),  # small to hash, unlike the paint
        ),
    )


@st.cache_resource(max_entries=4, show_spinner=False)
def parts(path: str, age: int) -> tuple:
    """The standard head with this recording's optodes on it, as optopro's brain maps have it,
    and each channel's two ends."""
    o = load(path, age)
    return o.head, channel_endpoints(o.head, o.amp)


@st.cache_data(max_entries=64, show_spinner=False)
def paint(path: str, age: int, values: tuple) -> list | None:
    """The cortex painted with `values` ((channel, activation) pairs) as optopro's maps paint it:
    a value per brain vertex; None without values."""
    geom, ends = parts(path, age)
    shown = [(ch, v) for ch, v in values if ch in ends and np.isfinite(v)]  # NaN: nothing to show
    if not shown:
        return None
    points = np.array([geom.project(ch, ends[ch]) for ch, _ in shown])
    return spread_to_surface(geom.cortex_xyz, points, [v for _, v in shown]).round(4).tolist()


@st.cache_data(max_entries=32, show_spinner=False)
def outline(path: str, age: int, region: str) -> list:
    """The region's border on the cortex, as optopro's region maps draw it: segments [start,
    end] in mm (the cortex nearest its channels, within optopro's region radius)."""
    geom, ends = parts(path, age)
    found = regions(path, age)
    long = [ch for ch in ends if not np.allclose(*ends[ch])]
    points = np.array([geom.project(ch, ends[ch]) for ch in long])
    label, _, names = region_patches(
        geom.cortex_xyz,
        points,
        [found[ch] for ch in long],
        np.zeros(len(long)),
        REGION_RADIUS_MM[False],
    )
    return np.round(region_outlines(geom, label, {names.index(region)})[1], 1).tolist()


@st.cache_data(max_entries=4, show_spinner=False)
def head_data(path: str, age: int) -> dict:
    """The head for heads.js: brain and scalp; each channel as the points to draw; the box
    around the head (the brain and the scalp's 25 mm)."""
    geom, ends = parts(path, age)
    centre = geom.centre

    def mesh(surface):
        xyz, faces = np.asarray(surface.points).round(1), surface.faces.reshape(-1, 4)[:, 1:]
        return dict(zip("xyzijk", [*xyz.T.tolist(), *faces.T.tolist()]))

    def lifted(xyz):  # 3 mm off the scalp, so the scalp does not hide it
        return xyz + 3 * (xyz - centre) / np.linalg.norm(xyz - centre)

    def channel(a, b) -> list:  # a long channel: a line between its optodes; a short one: a dot
        return [lifted(p).round(1).tolist() for p in ((a,) if np.allclose(a, b) else (a, b))]

    return dict(
        brain=mesh(geom.brain),
        scalp=mesh(geom.scalp),
        lines={ch: channel(a, b) for ch, (a, b) in ends.items()},
        centre=centre.round(1).tolist(),
        half=float(np.abs(geom.cortex_xyz - centre).max()) + 25,  # the head, not the neck
    )


def camera(centre, point) -> tuple:
    """Looking straight at `point` from outside the head (along the line from the head's centre
    through it), the top of the head up (seen from above: the front): the direction to the
    camera and the picture's up, as unit vectors."""
    toward = (point - centre) / np.linalg.norm(point - centre)
    up = (0, 0, 1) if abs(toward[2]) < 0.9 else (0, 1, 0)
    right = np.cross(up, toward)
    right /= np.linalg.norm(right)
    return toward, np.cross(toward, right)
