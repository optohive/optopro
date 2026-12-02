"""optopro in the browser (Streamlit), after PJ04. Read top to bottom, as the page is built:

1. the page laid out (look.py), before anything slow is imported
2. the sidebar: measurements (store.py), the branches and the one edited (sidebar.py)
3. the top panel: measurement, view, branches compared, channel; every branch run (pipelines.py)
4. the view: amp, od, conc (the choice at one wavelength, as measured and in each branch, its
   motion below; at amp the quality checks between: quality.py), brain (a head each, heads.py),
   blocks (the block averages, the motion averaged likewise); the steps of the branch edited at the
   bottom

Branch A starts as the steps of the tests' known results (store.PRESET_STEPS), and a new upload
opens on them; a change takes effect with Apply. Everything is saved in
app_data/. Run: docker compose up.
"""

import math
import re

import streamlit as st

import look

look.page()
page = look.skeleton()

# the rest after the page is laid out: optopro and the plotting libraries take seconds to import
import pandas as pd

import groups
import heads
import pipelines
import quality
import sidebar
import store
from optopro import fNIRSPro

VIEWS = look.VIEWS  # the stage control's choices, with their symbols


def working(text: str):
    return look.working(page.status, text)


# --- 2. the sidebar: the measurements, the branches
saved = store.read()
branches = saved.get("branches", {"A": store.PRESET_STEPS})  # new: the known results' steps
if st.session_state.get("selected") not in branches:
    st.session_state["selected"] = (
        saved.get("selected") if saved.get("selected") in branches else "A"
    )
with page.measurements:  # a switch: the measurements or the groups, a row each
    known = store.groups(saved)
    if st.session_state.get("group") not in known:  # deleted, or none open
        st.session_state["group"] = None
    # the switch follows what is open: a group, or a measurement; Groups with none made yet
    # stays, its page says how to make one
    if st.session_state["group"]:
        st.session_state["lists"] = "Groups"
    elif known or st.session_state.get("lists") != "Groups":
        st.session_state["lists"] = "Measurements"

    def switch():  # Groups: the group open last (at first the first); Measurements: its own
        if st.session_state["lists"] == "Groups":
            last = st.session_state.get("last group")
            now = store.groups(store.read())  # read here: a callback runs before the next run
            st.session_state["group"] = last if last in now else next(iter(now), None)
        else:
            st.session_state["group"] = None

    st.segmented_control(
        "Show",
        ["Measurements", "Groups"],
        key="lists",
        on_change=switch,
        label_visibility="collapsed",
        width="stretch",
    )
    found = store.measurements()
    if st.session_state["lists"] == "Measurements":  # each: its name chosen with a click
        added = store.add(
            st.file_uploader("Add .snirf files", type="snirf", accept_multiple_files=True)
        )
        found = store.measurements()
        if added:  # a new measurement opens on the known results' steps: their branch, made if none
            st.session_state["file"] = added[-1]
            preset = next((n for n, b in branches.items() if b == store.PRESET_STEPS), None)
            if preset is None:
                preset = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in branches)
                branches = {**branches, preset: store.PRESET_STEPS}
                store.save({**saved, "branches": branches, "selected": preset}, saved)
                saved = store.read()
            st.session_state["selected"] = preset
        if st.session_state.get("file") not in [p.name for p in found]:  # a start: the example
            st.session_state["file"] = store.EXAMPLES[0].name
        for path in found:
            with st.container(horizontal=True, gap="small", key=f"measurement-{found.index(path)}"):
                st.button(
                    path.name,
                    key=f"open {path.name}",
                    type="primary"
                    if path.name == st.session_state["file"] and not st.session_state.get("group")
                    else "tertiary",
                    width="stretch",
                    on_click=st.session_state.update,
                    kwargs={"file": path.name, "group": None},
                )
                if path in store.EXAMPLES:
                    st.caption("example")
                else:
                    with st.popover("", icon=":material/delete:", type="tertiary"):
                        st.caption(f"Delete {path.name} and its age and task blocks?")
                        st.button(
                            "Delete", key=f"delete {path.name}", on_click=store.delete, args=(path,)
                        )
    else:  # each: its name chosen with a click, deleted with the bin
        for i, name in enumerate(known):
            with st.container(horizontal=True, gap="small", key=f"measurement-group-{i}"):
                st.button(
                    name,
                    key=f"group {name}",
                    type="primary" if st.session_state.get("group") == name else "tertiary",
                    width="stretch",
                    on_click=st.session_state.update,
                    kwargs={"group": name},
                )
                with st.popover("", icon=":material/delete:", type="tertiary"):
                    st.caption(f"Delete the group {name}? Its measurements stay.")
                    st.button(
                        "Delete",
                        key=f"delete group {name}",
                        on_click=store.delete_group,
                        args=(name,),
                    )
        with st.popover("New group", icon=":material/add:", width="stretch"):
            st.text_input("Name", key="new group name")
            st.multiselect(
                "Measurements (two at least)", [p.name for p in found], key="new group members"
            )
            st.selectbox(  # copied: the group's own steps, applied alike to its measurements
                "Steps from branch", list(branches), key="new group steps"
            )

            def make():  # read here: what was typed last arrives with the click
                name = st.session_state["new group name"].strip()
                members = st.session_state["new group members"]
                if not name or name in known or len(members) < 2:
                    st.session_state["group problem"] = (
                        f"{name} is taken: another name."
                        if name in known
                        else "A group needs a name and two measurements at least."
                    )
                    return
                saved_branches = store.read().get("branches", {"A": store.PRESET_STEPS})
                steps = saved_branches.get(st.session_state["new group steps"], store.PRESET_STEPS)
                store.add_group(name, members, steps)
                st.session_state.update(
                    {
                        "group": name,
                        "new group name": "",
                        "new group members": [],
                        "group problem": "",
                    }
                )

            st.button("Make group", key="make group", on_click=make)
            if st.session_state.get("group problem"):
                st.caption(st.session_state["group problem"])
if st.session_state.get("group") in known:  # its own page, to its end
    st.session_state["last group"] = st.session_state["group"]
    groups.show(st.session_state["group"], known, saved, page, working)
if st.session_state["lists"] == "Groups":  # none made yet: how to make one
    for spot in [*page.top, page.branches, page.content]:
        spot.empty()
    st.info("No group yet: make one with *New group* in the sidebar, of two measurements at least.")
    st.stop()

# --- 3. the top panel: measurement and view; the measurement's age and task blocks as applied
file = next(p for p in found if p.name == st.session_state["file"])
if st.session_state.get("opened file") != file.name:  # the example: on its clearest channel
    st.session_state["opened file"] = file.name
    if file in store.EXAMPLES:
        st.session_state["channel"] = store.OPENS["channel"]
        st.session_state[f"task:{file.name}"] = store.OPENS["task"]
with page.top[0].container(key="measurement"):  # above the stage
    st.markdown(f"**{file.name}**", help=store.named(file))
view = page.top[1].segmented_control(
    "Stage", list(VIEWS), format_func=lambda v: f"{VIEWS[v]} {v}", default="conc", key="stage"
)
view = view or "conc"  # a second click on the chosen view clears it
stage = view if view in fNIRSPro.STAGES else "conc"  # brain and blocks: responses, read off conc

# as applied: changed with Apply
measurement = saved.get("measurements", {}).get(file.name, {})
age = measurement.get("age", 30)
with working(f"Reading {file.name}"):
    raw = pipelines.load(str(file), age)
counts = raw.rec.stim.trial_type.value_counts()
guess = [t for t in sorted(counts.index) if counts[t] > 1 and t.lower() != "rest"]  # repeated
tasks = measurement.get("tasks", guess)
applied = {"age": age, "tasks": tasks}


def defaults_of(branch: dict) -> dict:
    return pipelines.defaults(branch, raw, tasks)


page.branches.empty()  # the branches take their grey box's place
with st.sidebar:
    sidebar.chips(branches, saved)
    edited = branches[st.session_state["selected"]]
    # a fragment: editing reruns only it; Apply saves the branch and runs the page again
    sidebar.editor(file, sorted(counts.index), applied, defaults_of(edited), branches, saved)
selected = st.session_state["selected"]

# every branch to its end (each step kept); the branches compared
recipes = {name: pipelines.recipe_of(b, defaults_of(b)) for name, b in branches.items()}
results = {
    name: pipelines.run(str(file), age, name, recipe, working) for name, recipe in recipes.items()
}
page.content.empty()  # the content takes its grey box's place
known, chosen = st.session_state.get("known", []), st.session_state.get("shown", list(branches))
st.session_state["shown"] = [n for n in branches if n in chosen or n not in known]  # new: shown
st.session_state["known"] = list(branches)
shown = page.top[2].multiselect("Compare branches", list(branches), key="shown")


def remedy(name: str, step: str, why: str) -> str:
    """What a stopped branch means for its later steps, and what to do in the sidebar where
    optopro's message names it (interpolate first)."""
    names = [pipelines.named(*e) for e in recipes[name]]
    after = names[names.index(step) + 1 :] if step in names else []
    text = (
        f"The steps after it ({', '.join(after)}) do not run until this is fixed, so changes"
        " to them show no effect yet. "
        if after
        else ""
    )
    if "interpolate()" in why:
        text += (
            f"In the sidebar, drag interpolate above {step}."
            if "interpolate" in after
            else f"Add interpolate (Add a step) before {step}."
        )
    if "channels left after" in why:  # a quality check dropped every short or long channel
        before = names[: names.index(step)] if step in names else names
        checks = [s for s in before if s in quality.CHECKS] or ["the checks"]
        text += (
            f"In the sidebar, loosen {' or '.join(checks)} (a lower threshold, a higher max"
            " fraction) or take it out; the amp view shows, in red, the windows each check fails."
        )
    return text.strip()


def plain(why: str) -> str:
    """optopro's message without its advice in code (o.sci(...)): remedy() says it for the app."""
    return why.split(" Leave out the step")[0]


@st.dialog("A branch stopped")
def stopped(name: str, step: str, why: str):
    """Why a branch stopped, once per new reason: the page shows it in red as well."""
    st.error(f"Branch {name} stops at **{step}**: {plain(why)}")
    if text := remedy(name, step, why):
        st.markdown(text)


# in a container of their own, however many: what follows keeps its place on the page (Streamlit
# reuses elements by position; one more or fewer above would redraw the heads and views below)
with st.container(key="stops"):
    for name, (_, stop, _) in results.items():
        if stop and name in shown:
            st.error(f"Branch {name} stops at {stop[0]}: {plain(stop[1])} {remedy(name, *stop)}")
    told = st.session_state.setdefault("told", set())  # the stops already shown in the dialog
    new = [
        (name, *stop)
        for name, (_, stop, _) in results.items()
        if stop and (name, *stop) not in told
    ]
    if new:  # one dialog at a time: the first new stop
        told.add(new[0])
        stopped(*new[0])
done = {name: o for name, (o, stop, _) in results.items() if not stop and name in shown}

# the choice: a channel or a region. The channels this view can show (every channel at a stage;
# in brain and blocks only the long ones, a short one has no response), each under its region; a
# region stands for the mean of its long channels (the short ones measure the scalp)
base = pipelines.baseline(str(file), age, stage)
every = [str(c) for c in raw.amp.channel.values]
kept = {name: {str(c) for c in getattr(o, stage).channel.values} for name, o in done.items()}
short, long = pipelines.short_and_long(raw)
regions = pipelines.regions(str(file), age)  # channel -> its region, in the regions' order
offered = [c for c in regions if view in fNIRSPro.STAGES or c in long]
areas = {}  # region -> its long channels
for ch, region in regions.items():
    if ch in long:
        areas.setdefault(region, []).append(ch)
if st.session_state.get("channel") not in [*offered, *areas]:  # another measurement or view
    common = [c for c in offered if all(c in k for k in kept.values())]
    st.session_state["channel"] = (common or offered)[0]
choice = st.session_state["channel"]
is_region = choice in areas
members = areas[choice] if is_region else [choice]
without = [n for n in done if not any(c in kept[n] for c in members)]  # branches lacking it


def label(ch: str) -> str:
    absent = [n for n in done if ch not in kept[n]]
    return " · ".join(
        [ch, *["short"] * (ch in short), *[f"not in {', '.join(absent)}"] * bool(absent)]
    )


def choose(name: str):
    """A button of the popover: choose this channel or region."""
    return dict(
        key=f"choose {name}",
        type="primary" if name == choice else "secondary",
        on_click=st.session_state.__setitem__,
        args=("channel", name),
    )


with page.top[3].container(
    key="channel-choice"
):  # click it, see the regions, choose a region or one of its channels
    st.caption(":material/neurology: Channel or region")
    button_text = (
        f"{choice} · {len(members)} channels"
        if is_region
        else f"{label(choice)} · {regions[choice]}"
    )
    with st.popover(button_text, width="stretch"):
        # magenta: the channels and regions whose response differs from the baseline (q < 0.05)
        # in the branch edited, for the task and chromophore chosen, as the blocks view tests them
        task_now = st.session_state.get(f"task:{file.name}") or (tasks[0] if tasks else None)
        chromo_now = st.session_state.get("chromo", "HbO")
        significant = set()
        mine, stopped_at, _ = results[selected]  # a crop can leave the task no block: none marked
        if task_now in tasks and not stopped_at and (mine.rec.stim.trial_type == task_now).any():
            for by_region in (False, True):
                table = pipelines.tests(
                    str(file), age, tuple(recipes[selected]), task_now, by_region, chromo_now
                )
                significant |= {str(n) for n in table.index[table["q (FDR)"] < 0.05]}
            st.caption(
                f"magenta: a response to {task_now} against the baseline, q < 0.05"
                f" ({chromo_now}, branch {selected})"
            )
        if significant:  # the buttons' keys as Streamlit writes them into their class
            keys = [f".st-key-choose-{re.sub(r'[^A-Za-z0-9_-]', '-', n)}" for n in significant]
            st.html(  # magenta text; the chosen one (green) keeps its white text, ringed magenta
                "<style>"
                + ", ".join(f"{k} [kind=secondary] p" for k in keys)
                + f" {{color: {look.SIGNIFICANT}; font-weight: 600}}"
                + ", ".join(f"{k} [kind=primary]" for k in keys)
                + f" {{box-shadow: 0 0 0 2px {look.SIGNIFICANT}}}</style>"
            )
        for region in dict.fromkeys(regions[c] for c in offered):
            if region in areas:
                st.button(f"**{region}** · the mean of {len(areas[region])}", **choose(region))
            else:
                st.markdown(f"**{region}**")
            with st.container(horizontal=True, gap="small"):
                for ch in [c for c in offered if regions[c] == region]:
                    st.button(label(ch), **choose(ch))


def scalp_reference(name: str) -> str:
    """Why a branch has no short channel at conc: SCR took them as the scalp reference (a GLM
    after it has none of its own), or else the GLM did; both keep the long channels only. ""
    if neither ran."""
    methods = [m for m, _ in recipes[name]]
    used = "SCR" if "scr" in methods else "the GLM" if "glm" in methods else ""
    if stage != "conc" or not used:
        return ""
    return f"{used} used them as the scalp reference, keeping the long ones only"


with st.container(key="kept"):  # there with no branch compared too: what follows keeps its place
    if kept:  # at conc after SCR, the short ones are gone: SCR's scalp reference
        st.caption(
            " · ".join(
                f"Branch {n}: Short channels: {len(k & set(short))}"
                + (
                    f" ({why})"
                    if not k & set(short) and short and (why := scalp_reference(n))
                    else ""
                )
                + f", Long channels: {len(k & set(long))}"
                + (
                    f", Other channels: {other}"
                    if (other := len(k - set(short) - set(long)))
                    else ""
                )
                for n, k in kept.items()
            )
            + (  # e.g. a path across the midline, longer than the long band: not tested either
                " (other: neither short nor long, outside both distance bands)"
                if any(k - set(short) - set(long) for k in kept.values())
                else ""
            )
        )


def picked(data):
    """The chosen channel's data, or the region's: the mean of its channels this data has."""
    if not is_region:
        return data
    present = [c for c in members if c in data.channel.values]
    return data.sel(channel=present).mean("channel").expand_dims(channel=[choice])


def notes():
    """What sets the compared branches apart; optopro's notes on their steps; a note for each
    branch without the choice; for a short channel after SCR, that SCR leaves it as it is (the
    scalp, not corrected)."""
    if len(done) > 1:
        table = pipelines.differences(recipes, list(done))
        if len(table):
            st.dataframe(table)
        else:
            st.caption("The branches compared run the same steps with the same settings.")
    for name in done:  # what optopro noted while running a branch's steps, e.g. a misused filter
        for step, text in results[name][2]:
            for line in text.splitlines():
                if line.startswith("note:"):
                    st.caption(f"Branch {name}, {step}: {line[5:].strip()}")
    what = f"channel of {choice}" if is_region else choice
    for name in without:
        st.caption(f"Branch {name} has no {what} at {stage}: one of its steps removed it.")
    scr = [n for n in done if n not in without and any(s == "scr" for s, _ in recipes[n])]
    if stage == "conc" and choice in short and scr:
        st.caption(
            f"{choice} is a short channel: SCR leaves it as it is, the scalp reference for the"
            f" long ones (branch {', '.join(scr)})."
        )


def bottom():
    """The bottom panel, in every view: the steps of the branch the sidebar edits, and what each
    one said while it ran."""
    o, stop, said = results[selected]
    if not stop:
        with panel, st.expander(f"Steps of branch {selected}"):
            st.dataframe(o.steps(), height=240)
            for step, text in said:
                if text:
                    st.caption(f"**{step}**: " + text.replace("\n", " · "))


mean_of = [f"{choice}: the mean of its {len(members)} long channels"] if is_region else []

# --- brain and blocks: the recording as measured and each compared branch, their response to one
# task, the activation on one scale so they compare. The heads are drawn in every view, hidden
# outside brain, at one place on the page: Streamlit keeps them, so brain shows them at once
# (drawing them takes the browser seconds); look.STYLE shows and hides them by the stage clicked.
with st.container(key="notes"):  # one element whatever the notes: the heads' place stays the same
    notes()
with st.container(key="brainview"):
    if tasks:
        task = st.selectbox("Task", tasks, key=f"task:{file.name}")
        measured = pipelines.baseline(str(file), age, "conc")
        shown_pipelines = {
            measured.name: (measured, ()),
            **{name: (o, tuple(recipes[name])) for name, o in done.items()},
        }
        # a branch cropped to where the task has no block has no response to it: said, left out
        # of the heads and the blocks (optopro refuses a response without blocks)
        with st.container(key="no-blocks"):  # however many: the heads below keep their place
            for name, (o, _) in list(shown_pipelines.items()):
                if not (o.rec.stim.trial_type == task).any():
                    del shown_pipelines[name]
                    st.caption(f"Branch {name} keeps no {task} block: its crop leaves them out.")
        with working("Reading the responses"):
            values = {
                name: pipelines.activation(str(file), age, recipe, task)
                for name, (_, recipe) in shown_pipelines.items()
            }
        scale = max([abs(v) for vs in values.values() for _, v in vs if math.isfinite(v)] + [1e-9])
        with st.container(key="brainheads"):
            marked = (
                f"green: {choice}'s outline, blue: its channels" if is_region else f"blue: {choice}"
            )
            st.caption(f"purple: decrease, orange: increase, ±{scale:.2f} µM · {marked}")
            with working("Painting the heads"):
                painted = [
                    dict(
                        name=n if n == measured.name else f"Branch {n}",
                        paint=heads.paint(str(file), age, v),
                    )
                    for n, v in values.items()
                ]
            source = (
                str(file),
                age,
                task,
                [(n, r) for n, (_, r) in shown_pipelines.items()],
                scale,
            )
            heads.show(str(file), age, painted, choice, members, scale, source)

# a place for every view and for the bottom panel, always there and in this order: Streamlit
# reuses elements by their position, so a view's old content never shows in another's place
# while the page reruns; the views not chosen hidden the moment one is clicked (look.py)
slots = {v: st.container(key=f"view-{v}") for v in VIEWS}
panel = st.container(key="bottom")  # bottom(): here in every view, shown last (look.py)

# --- 4a. amp, od, conc: the choice at one wavelength (HbO or HbR at conc), as measured and in
# each branch compared, its optodes' motion below; at amp, the checks of the branch edited between
if view in fNIRSPro.STAGES:
    with slots[view]:
        conc = stage == "conc"
        levels = ["HbO", "HbR"] if conc else [float(w) for w in raw.amp.wavelength.values]
        level = st.segmented_control(
            "Chromophore" if conc else "Wavelength",
            levels,
            format_func=lambda v: v if conc else f"{v:g} nm",
            default=st.session_state.get("chromo", "HbO") if conc else levels[0],
            key=f"{'chromophore' if conc else 'wavelength'}:{file.name}",
        )
        level = levels[0] if level is None else level
        if conc:  # kept for blocks: a widget's own value goes when another view is drawn
            st.session_state["chromo"] = level
        compared = {base.name: base, **{f"branch {n}": o for n, o in done.items()}}
        if view == "amp" and is_region:
            st.info(
                f"amp shows one channel, as the quality checks judge each alone: choose one of"
                f" {choice}'s ({', '.join(members)})."
            )
        elif view == "amp":
            quality.channel_figure(
                str(file),
                age,
                recipes[selected],
                branches[selected],
                choice,
                tasks,
                selected,
                level,
                compared,
            )
        else:  # a region: the mean of its channels
            curves, unit = quality.stage_curves(
                compared, stage, level, lambda d: picked(d).sel(channel=[choice])
            )
            for line in [
                *mean_of,
                *(f"{o.name}: {o._scalp_note}" for o in done.values() if conc and o._scalp_note),
            ]:
                st.caption(line)
            quality.figure(
                curves,
                (level if conc else f"{level:g} nm") + (f" ({unit})" if unit else ""),
                f"stage:{stage}",
                quality.motion_of(str(file), age, raw, members),
                quality.task_spans(base.rec.stim, tasks),
                cut=quality.cropped(compared),
            )
    bottom()
    st.stop()

if not tasks:
    st.info("Choose the task blocks in the sidebar.")
    bottom()
    st.stop()
for name, vs in values.items():  # a pipeline whose values are no numbers (NaN): said, not drawn
    if not any(math.isfinite(v) for _, v in vs):
        glm = any(s == "glm" for s, _ in shown_pipelines[name][1])
        rest = "rest" in map(str.lower, tasks)
        st.warning(
            f"{name}: no response to {task}, every value is NaN."
            + (
                " Its GLM cannot be fitted with Rest among the task blocks: leave Rest out."
                if glm and rest
                else ""
            )
        )


def impact():
    """A region's channels: each one's activation in every pipeline, and their mean, the
    region's, so it shows which channels carry it."""
    if is_region:
        table = pd.DataFrame({n: {c: v for c, v in vs if c in members} for n, vs in values.items()})
        table.loc["mean"] = table.mean()
        st.caption(f"{choice}: each channel's activation for {task} (µM), and their mean")
        st.dataframe(table.round(3))


# --- 4b. brain: the heads, drawn above, and each channel's part in a region's
if view == "brain":
    with slots["brain"]:
        impact()

# --- 4c. blocks: every block average of the choice, on one plot, and each one's test
else:
    with slots["blocks"]:
        chromo = st.segmented_control(  # as in conc: the choice kept between the two views
            "Chromophore",
            ["HbO", "HbR"],
            default=st.session_state.get("chromo", "HbO"),
            key=f"chromophore:{file.name}",
        )
        chromo = st.session_state["chromo"] = chromo or "HbO"
        with working("Averaging the blocks"):  # optopro's responses, as plot_response draws them
            averaged = {
                name: pipelines.averaged(str(file), age, recipe, task, chromo)
                for name, (_, recipe) in shown_pipelines.items()
                if name not in without
            }
        # each one's time from the onset as the figure's time
        curves = {
            n: picked(s["hrf"].sel(trial_type=task).rename(reltime="time"))
            for n, s in averaged.items()
        }
        first = next(iter(curves))

        def series(data):  # the choice's response: (time from onset, µM)
            data = data.sel(channel=choice)
            data = data.sel(chromo=chromo) if "chromo" in data.dims else data
            data = data.pint.dequantify()
            return data.time.values, data.values

        for line in mean_of:
            st.caption(line)
        reltime = curves[first].time.values
        onsets = base.rec.stim.onset[base.rec.stim.trial_type == task].values
        moving = quality.motion_of(str(file), age, raw, members)
        quality.figure(
            {n: series(c) for n, c in curves.items()},
            f"{task}: {chromo} (µM)",
            f"blocks:{task}",
            moving and quality.over_blocks(moving, onsets, reltime),
            [(0.0, averaged[first]["block_s"])],
            x_title="time from onset (s), averaged over the blocks",
        )
        # each one's test of the choice, said how it was made: a GLM tests its fit, the others their
        # blocks; a region, optopro's test of its mean
        with working("Testing the responses"):
            tables = {
                n: pipelines.tests(str(file), age, shown_pipelines[n][1], task, is_region, chromo)
                for n in averaged
            }
        st.dataframe(
            pipelines.marked(
                pd.DataFrame(
                    {
                        n: {
                            "value (µM)": f"{table.loc[choice, 'mean']:.3f}",
                            "t": f"{table.loc[choice, 't']:.2f}",
                            "p": f"{table.loc[choice, 'p']:.3g}",
                            "q (FDR)": f"{table.loc[choice, 'q (FDR)']:.3g}",
                            "how": pipelines.how(table, choice, is_region),
                        }
                        for n, table in tables.items()
                    }
                ).T
            )
        )
        st.caption(
            "The value: the response's mean from 3 s after the onset to 3 s after the block, minus the"
            f" 5 s before. q: p corrected across the {'regions' if is_region else 'channels'}"
            " (false-discovery rate); t in bold where q < 0.05. In full: STATISTICS.md."
        )
        unit = "region" if is_region else "channel"
        for n, table in tables.items():  # every one, as tutorial_Statistics lists them
            found = int((table["q (FDR)"] < 0.05).sum())
            with st.expander(
                f"{n}: every {unit}'s {chromo} response to {task} against the baseline ·"
                f" {found} of {len(table)} with q < 0.05"
            ):
                st.dataframe(pipelines.marked(table.sort_values("p"), choice).format(precision=3))
        impact()
bottom()
