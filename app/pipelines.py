"""The computing: optopro's steps, a branch run step by step (each step kept, so a change runs
only that step and the ones after it), the activation, and what sets branches apart.
"""

import contextlib
import hashlib
import inspect
import io
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import optopro
import store

from optopro import REGIONS, GroupPro, Params, fNIRSPro, read_snirf, split_channels
from optopro.fnirs.glm import SHAPES
from optopro.plots.fnirs import sides
from optopro.regions import assign

# fNIRSPro's steps, in their order in the source; the filter, which works at any stage, is a step
# of its own at every stage ("filter amp", ...), so a branch can filter at several
METHODS = sorted(
    (n for n in dir(fNIRSPro) if getattr(getattr(fNIRSPro, n), "is_step", False) and n != "filter"),
    key=lambda n: inspect.unwrap(getattr(fNIRSPro, n)).__code__.co_firstlineno,
)
FILTERS = {f"filter {stage}": stage for stage in fNIRSPro.STAGES}
# the order data flows: each stage's steps, then its filter; at conc the filter first, since SCR
# and the GLM work on filtered data
STEPS = []
for _stage in fNIRSPro.STAGES:
    _own = [m for m in METHODS if getattr(fNIRSPro, m).stage == _stage]
    STEPS += [f"filter {_stage}", *_own] if _stage == "conc" else [*_own, f"filter {_stage}"]
# one step at a time catches its notes: sys.stdout is shared by every session's thread
NOTES = threading.Lock()
CHOICES = {
    ("glm", "shape"): list(SHAPES),
    ("sci", "pairs"): ["mean", "min", "max"],  # how the wavelength pairs combine; one pair: saved
    ("psp", "pairs"): ["mean", "min", "max"],
}
HIDDEN = {("glm", "basis")}
# the settings shown as sliders, with their range (widened to take a saved value outside it); every
# max_fraction from 0 to 1
SLIDERS = {
    ("snr", "threshold"): (0.0, 100.0),
    ("cv", "threshold"): (0.0, 1.0),
    ("cardiac", "threshold"): (0.0, 1.0),
    ("sci", "threshold"): (0.0, 1.0),
    ("psp", "threshold"): (0.0, 0.5),
}  # an object, not typed in: `shape` chooses among optopro's


@st.cache_resource(max_entries=8, show_spinner=False)
def load(path: str, age: int):
    o = fNIRSPro(read_snirf(path)[0], Params(subject_age=age))
    o.name = "unprocessed"  # the curve every branch is drawn over
    return o


@st.cache_resource(max_entries=8, show_spinner=False)
def baseline(path: str, age: int, stage: str):
    """The recording as measured, at `stage`. Optical density and concentration take a
    logarithm: where the recording has samples at or below zero, those are filled in first
    (o.interpolate()), and the curve says so."""
    o = load(path, age)
    try:
        getattr(o, stage)
        return o
    except ValueError:  # samples at or below zero: no logarithm
        o = o.copy().interpolate()
        o.name = "unprocessed, gaps filled"
        getattr(o, stage)
        return o


# a step kept on disk takes this long at least (s): reading one back takes 1-5 s, so the
# quick ones (most quality checks) are computed again and leave the space to the GLM and SCR
SLOW_S = 1.0
SLOW = set()  # the keys of the steps that took that long: run() keeps them while they are in use


def _fingerprint() -> str:
    """optopro's code and this file's (with_units, named), in short: a result computed with
    other code is not taken from disk."""
    files = [*sorted(Path(optopro.__file__).parent.rglob("*.py")), Path(__file__)]
    return hashlib.sha1(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]


LIBRARY = _fingerprint()


def key(path: str, age: int, recipe: tuple) -> str:
    """What a result is kept under: the recording (name, size, date), age, steps, optopro."""
    found = Path(path).stat()
    made = (Path(path).name, found.st_size, found.st_mtime_ns, age, recipe, LIBRARY)
    return hashlib.sha1(repr(made).encode()).hexdigest()[:24]


@st.cache_resource(max_entries=128, show_spinner=False)
def upto(path: str, age: int, recipe: tuple) -> tuple:
    """The pipeline after the steps of `recipe`, the error that stopped it (if one did), and
    what each step said: optopro prints notes as it works (e.g. "dropped 3 channel(s): ..."),
    kept here as (step, text) pairs. Each step runs once, on the result of the step before,
    shared by every branch that begins the same way, and, where it is slow (SLOW_S), kept on
    disk (store.keep), so a change after a restart also runs only from the changed step on.
    """
    if not recipe:
        return load(path, age), None, ()
    if (found := store.kept(Path(path).name, key(path, age, recipe))) is not None:
        return found
    o, error, said = upto(path, age, recipe[:-1])
    if error:
        return o, error, said  # an earlier step stopped the branch
    printed = io.StringIO()
    try:
        started = time.monotonic()
        with NOTES, contextlib.redirect_stdout(printed):
            o = o.copy().run([(recipe[-1][0], with_units(*recipe[-1]))])
        done = o, None, (*said, (named(*recipe[-1]), printed.getvalue().strip()))
        if time.monotonic() - started >= SLOW_S:  # a quick step is computed again, not read
            SLOW.add(key(path, age, recipe))
            store.keep(Path(path).name, key(path, age, recipe), done)
        return done
    except Exception as failure:  # the step says why, e.g. what to run before it
        return o, str(failure), said


def run(path: str, age: int, name: str, recipe: list, working, slot: str | None = None) -> tuple:
    """A branch to its end: its pipeline, named for the figures, where it stopped (None if it
    ran through) with the reason, and what its steps said (upto). `working(text)` says which
    step it computes. What it keeps on disk is the measurement's results for `slot` (default
    "branch <name>"; a group's page "group <name>"): computed anew, they replace the old."""
    keys = [key(path, age, tuple(recipe[:k])) for k in range(1, len(recipe) + 1)]
    measurement = Path(path).name
    store.claim(measurement, slot or f"branch {name}", keys)
    # from the longest part kept on disk (none: from the start)
    start = next((k for k in range(len(recipe), 0, -1) if store.has(measurement, keys[k - 1])), 1)
    for k, (method, arguments) in enumerate(recipe, 1):
        if k < start:
            continue
        step = named(method, arguments)  # e.g. "filter od"
        with working(f"Branch {name}: {step}"):
            o, error, said = upto(path, age, tuple(recipe[:k]))
        if error:
            return o, (step, error), said
        if keys[k - 1] in SLOW and not store.has(measurement, keys[k - 1]):  # deleted meanwhile
            if not store.keep(measurement, keys[k - 1], (o, error, said)):  # e.g. a full disk
                SLOW.discard(keys[k - 1])  # not tried again on every run
    last, _, said = upto(path, age, tuple(recipe))
    try:
        with working(f"Branch {name}: concentration"):
            _ = last.conc  # computed on first use: optical density can fail (samples at or below 0)
    except Exception as failure:
        return last, ("concentration", str(failure)), said
    o = last.copy()
    o.name = name
    return o, None, said


@st.cache_data(max_entries=64, show_spinner=False)
def activation(path: str, age: int, recipe: tuple, task: str) -> tuple:
    """Each long channel's activation for `task`, (channel, µM) pairs, after the steps of
    `recipe`; without steps, of the recording as measured."""
    o = upto(path, age, recipe)[0] if recipe else baseline(path, age, "conc")
    return tuple(o.activation(task).to_series().items())


@st.cache_data(max_entries=64, show_spinner=False)
def tests(
    path: str, age: int, recipe: tuple, task: str, by_region: bool = False, chromo: str = "HbO"
) -> pd.DataFrame:
    """optopro's test of each long channel's (or region's) `chromo` response to `task`
    (o.statistics): after a GLM its contrast (a "se" column), otherwise a t-test across the
    blocks ("n", "sd")."""
    o = upto(path, age, recipe)[0] if recipe else baseline(path, age, "conc")
    return o.statistics(task, chromo=chromo, regions=REGIONS if by_region else None)


@st.cache_data(max_entries=64, show_spinner=False)
def averaged(path: str, age: int, recipe: tuple, task: str, chromo: str = "HbO") -> dict:
    """The `chromo` response to `task` as optopro's plot_response draws it (plots.fnirs.sides):
    the blocks averaged, or a GLM's modelled response, after the steps of `recipe`: "hrf" and
    "block_s" only, not the pipeline and head sides() also gives (some 100 MB a hit would copy)."""
    o = upto(path, age, recipe)[0] if recipe else baseline(path, age, "conc")
    s = sides(o, task, None, None, 2, chromo)[0]
    return {"hrf": s["hrf"], "block_s": s["block_s"]}


@st.cache_data(max_entries=16, show_spinner=False)
def group_tests(
    members: tuple, recipe: tuple, task: str, chromo: str, other: tuple = (), names=(None, None)
) -> pd.DataFrame:
    """optopro's group test (GroupPro.statistics) of the `chromo` response to `task`: one value
    per measurement ((path, age) pairs), each after the steps of `recipe`, tested across them per
    channel against 0; with `other` measurements, the two groups against each other (Welch's
    t-test), their columns named by `names`."""

    def group(pairs, name):
        return GroupPro({Path(p).stem: upto(p, age, recipe)[0] for p, age in pairs}, name=name)

    compare = group(other, names[1]) if other else None
    return pd.DataFrame(group(members, names[0]).statistics(task, compare=compare, chromo=chromo))


def defaults(branch: dict, raw, tasks: list) -> dict:
    """optopro's defaults for a branch's settings: the filters' band from the task blocks, with a
    GLM high-pass only (its noise model needs the fast fluctuations a low-pass removes), the
    intensities' low-pass only (a high-pass would make them negative); the GLM's tasks."""
    glm = "glm" in branch
    band = (0.01, 0) if glm else (0.01, 0.5)
    if tasks:
        band = tuple(float(f) for f in raw.suggest_filter(tasks, glm=glm))
    filters = {f: {"band": band} for f in FILTERS}
    filters["filter amp"] = {"band": (0, band[1] or 0.5)}  # intensities: low-pass only (optopro)
    return {**filters, "glm": {"trial_types": tasks}}


def marked(table: pd.DataFrame, chosen=None):
    """A test table to show: t in bold only where q < 0.05, the significant ones; the row of the
    channel (or pipeline) chosen on a light green, the picked-out colour, whatever its q."""
    q = pd.to_numeric(table["q (FDR)"], errors="coerce")

    def style(row):
        out = ["background-color: #e3f1ec" if row.name == chosen else ""] * len(row)
        if "t" in row.index and q[row.name] < 0.05:
            out[list(row.index).index("t")] += "; font-weight: bold"
        return out

    return table.style.apply(style, axis=1)


def how(table: pd.DataFrame, name: str, region: bool) -> str:
    """How a test table's t came about, in words."""
    if "se" in table:
        return (
            "GLM contrast: the fitted response's block value / its standard error (from the"
            " residuals' spectrum), Satterthwaite's degrees of freedom"
            + (", over the region: the mean of its channels and of their errors" if region else "")
        )
    of = " (the region's mean)" if region else ""
    return (
        f"blocks: one-sample t-test of the {int(table.loc[name, 'n'])} block values{of} against 0"
    )


@st.cache_data(max_entries=8, show_spinner=False)
def regions(path: str, age: int) -> dict:
    """Each channel's brain region, in REGIONS' order (left frontal, ..., occipital; "other"
    beyond 30 mm of every region): the region of the 10-10 electrode nearest the channel's
    middle, for a short channel its optode (optopro.regions.assign)."""
    o = load(path, age)
    table = assign(o, [str(c) for c in o.amp.channel.values], REGIONS, 30.0)
    found = {ch: region or "other" for ch, region in table["region"].items()}
    order = [*REGIONS, "other"]
    return dict(sorted(found.items(), key=lambda item: order.index(item[1])))


def short_and_long(raw) -> tuple[set, set]:
    """The recording's short and long channels, by source-detector distance."""
    split = split_channels(raw.amp, raw.geo3d, raw.params.short_range, raw.params.long_range)
    return tuple(set(map(str, channels)) for channels in split)


def stage_of(step: str) -> str:
    return FILTERS.get(step) or getattr(fNIRSPro, step).stage


def parameters(step: str) -> list:
    """A step's settings (a filter's without its stage: that is the step's own)."""
    method = "filter" if step in FILTERS else step
    found = list(inspect.signature(getattr(fNIRSPro, method)).parameters.values())[1:]
    return [p for p in found if not (step in FILTERS and p.name == "stage")]


def named(method: str, arguments: dict) -> str:
    """A recipe entry's step as the editor names it: a filter by its stage, e.g. "filter od"."""
    return f"filter {arguments['stage']}" if method == "filter" else method


def plain(value):
    """A default as the editor and the settings have it: a quantity as its number (e.g. 5 for
    5 s), its unit shown beside the input and added back when the step runs (with_units)."""
    return float(value.magnitude) if hasattr(value, "units") else value


def with_units(step: str, arguments: dict) -> dict:
    """A step's arguments as it takes them: a number back with the unit its default has."""
    units = {p.name: p.default.units for p in parameters(step) if hasattr(p.default, "units")}
    return {k: v * units[k] if k in units else v for k, v in arguments.items()}


def recipe_of(changes: dict, defaults: dict) -> list:
    """A branch's steps for run(), as fNIRSPro's methods, in the branch's order: the steps it has
    on, with the settings that differ from optopro's (a filter with its stage, e.g. ("filter",
    {"stage": "od", ...}))."""
    recipe = []
    for step in changes:
        if step in STEPS:
            given = {**defaults.get(step, {}), **changes[step]}
            arguments = {
                p.name: given[p.name]
                for p in parameters(step)
                if given.get(p.name, plain(p.default)) != plain(p.default)
            }
            if step in FILTERS:
                recipe.append(("filter", {"stage": FILTERS[step], **arguments}))
            else:
                recipe.append((step, arguments))
    return recipe


def placed(branch: dict, step: str, settings: dict) -> dict:
    """The branch with `step` and its settings: where it is, or, new, before the first step on a
    later stage, so conc's steps stay last (e.g. tddr added after the quality checks); crop
    first, so every step sees only what it keeps."""
    if step in branch:
        return {**branch, step: settings}
    rank = fNIRSPro.STAGES.index
    items = list(branch.items())
    at = (
        0
        if step == "crop"
        else next(
            (i for i, (s, _) in enumerate(items) if rank(stage_of(s)) > rank(stage_of(step))),
            len(items),
        )
    )
    return dict([*items[:at], (step, settings), *items[at:]])


def misplaced(order: list) -> str | None:
    """Why `order` cannot run as it is, or None. amp and od steps go in any order (amp follows od),
    but conc is recomputed from od: a step on amp or od after one on conc would undo it."""
    first = next((s for s in order if stage_of(s) == "conc"), None)
    if first is None:
        return None
    late = [s for s in order[order.index(first) :] if stage_of(s) != "conc"]
    if late:
        return (
            f"{', '.join(late)} after {first}: conc is computed from od, so a step on amp or od"
            " after one on conc would undo it. conc's steps come last."
        )
    return None


def differences(recipes: dict, names: list) -> pd.DataFrame:
    """What differs between the branches: a row per step some have on and others not, and per
    setting they set differently (optopro's default where one does not set it); a column per
    branch."""
    rows = {}
    steps = {n: {named(m, a): a for m, a in recipes[n]} for n in names}
    for step in STEPS:
        given = {n: steps[n].get(step) for n in names}  # None: the step is off
        if len({a is None for a in given.values()}) > 1:
            rows[step] = {n: "off" if a is None else "on" for n, a in given.items()}
        for p in parameters(step):
            values = {n: a.get(p.name, plain(p.default)) for n, a in given.items() if a is not None}
            if len({repr(v) for v in values.values()}) > 1:
                rows[f"{step}: {p.name}"] = {
                    n: repr(values[n]) if n in values else "–" for n in names
                }
    return pd.DataFrame(rows, index=names).T
