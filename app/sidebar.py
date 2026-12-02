"""The sidebar's branches: a chip per branch to choose the one to edit, and its editor (the
measurement's age and task blocks, then the branch's steps in their order, to drag, add and take
out, each with its settings), which takes effect with Apply."""

import ast
import inspect
import json
import re
import textwrap
from pathlib import Path

import streamlit as st

import store
from optopro import fNIRSPro
from optopro.constants import SCHEMES
from pipelines import (
    CHOICES,
    SLIDERS,
    FILTERS,
    HIDDEN,
    STEPS,
    misplaced,
    parameters,
    placed,
    plain,
    stage_of,
)


def chips(branches: dict, saved: dict):
    """The branch list: a chip each, all as wide, its name to edit it, ✕ to delete it; the one
    edited outlined."""

    def drop(name: str):  # delete a branch, and edit the first one left
        left = {n: b for n, b in branches.items() if n != name}
        st.session_state["selected"] = next(iter(left))
        store.save({**saved, "branches": left, "selected": st.session_state["selected"]}, saved)
        store.release(f"branch {name}")  # its results, in every measurement

    st.subheader("Branches")
    st.html(
        f"<style>.st-key-chip{st.session_state['selected']}"
        " {border-color: #1a1a1a; background: #ebebeb}</style>"  # the light scheme's text and grid
    )
    with st.container(horizontal=True, gap="small"):
        for name in branches:
            chip = st.container(
                horizontal=True,
                border=True,
                width=58,
                key=f"chip{name}",
                vertical_alignment="center",
            )
            chip.button(
                name,
                key=f"edit{name}",
                type="tertiary",
                help=f"edit branch {name}",
                on_click=st.session_state.__setitem__,
                args=("selected", name),
            )
            if len(branches) > 1:
                chip.button(
                    "",
                    icon=":material/close:",
                    key=f"drop{name}",
                    type="tertiary",
                    help=f"delete branch {name}",
                    on_click=drop,
                    args=(name,),
                )


DRAG = st.components.v2.component(  # a step's header dragged to move the step (steps.js)
    "step_drag", js=Path(__file__).with_name("steps.js").read_text(), isolate_styles=False
)


@st.fragment
def editor(file, trial_types: list, applied: dict, defaults: dict, branches: dict, saved: dict):
    """The branch edited: the measurement's age and task blocks (every branch's), its steps in
    their order (drag to move, ✕ to take out, + to add) and their settings. A fragment: a change
    here reruns only the editor, nothing is computed. Apply saves the branch (and the
    measurement's age and task blocks) and runs the page again: the branch from its first
    changed step on (other task blocks change the filters' and the GLM's defaults), or all of it
    for another age. "Branch from" saves the changes as a new branch instead."""
    selected = st.session_state["selected"]
    st.header(f"Branch {selected}")
    tasks = st.multiselect(
        "Task blocks",
        trial_types,
        applied["tasks"],
        key="tasks" + file.name,
        help="The conditions whose blocks are averaged and tested, and the GLM models; the"
        " filters' default bands follow their timing (suggest_filter). The others are rest.",
    )
    age = st.number_input(
        "Age (for the DPF)",
        1,
        100,
        applied["age"],
        key="age" + file.name,
        help="Sets the differential pathlength factor per wavelength (scholkmann_dpf),"
        " which od2conc divides by: how far the light travels in the head.",
    )
    held = drafted(selected, list(branches[selected]))
    st.markdown(
        "**Steps**",
        help="Applied top to bottom; drag a step's header to move it. Steps on amp and od go in"
        " any order (amp follows od, e.g. the quality checks after tddr judge the corrected"
        " light); conc's come last.",
    )
    # the inputs start afresh for another measurement or tasks (their defaults differ)
    prefix = f"{selected}:{abs(hash(repr(defaults)))}:"
    changes = steps(prefix, held, branches[selected], defaults, selected)
    adder(selected, held)
    changes = json.loads(json.dumps(changes))  # as saved
    edited = {"age": age, "tasks": tasks}
    settings = {  # all that is saved (the groups too), with the editor's part as it is now
        **saved,
        "branches": branches,
        "selected": selected,
        "measurements": {**saved.get("measurements", {}), file.name: applied},
    }
    if st.session_state.pop("apply", False):  # Apply, clicked: saved, then the page runs with it
        settings["branches"] = {**branches, selected: changes}
        settings["measurements"][file.name] = edited
        store.save(settings, saved)
        st.rerun()
    same = list(changes.items()) == list(branches[selected].items())  # the order counts
    st.button(
        "Apply",
        type="primary",
        icon=":material/check:",
        disabled=same and edited == applied,
        width="stretch",
        on_click=st.session_state.__setitem__,
        args=("apply", True),
    )
    if st.button(
        f"Branch from {selected}",
        icon=":material/call_split:",
        help="a copy of this branch, to change",
        disabled=len(branches) == 26,  # A to Z
    ):
        new = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in branches)
        settings["branches"] = {**branches, new: changes}
        settings["selected"] = st.session_state["selected"] = new
        store.save(settings, saved)
        st.rerun()
    store.save(settings, saved)


def label(step: str) -> str:
    """A step as the sidebar names it, beside or under its stage: "filter", not "filter conc"."""
    return "filter" if step in FILTERS else step


def drafted(selected: str, saved_order: list) -> dict:
    """The branch's steps in their order, a draft until Apply ({"from", "order"}): from the order
    saved, and again whenever that changes (Apply, or "Use in branch" in a view)."""
    held = st.session_state.get(f"order:{selected}")
    if not held or held["from"] != saved_order:
        held = st.session_state[f"order:{selected}"] = {"from": saved_order, "order": saved_order}
    return held


def steps(prefix: str, held: dict, saved: dict, defaults: dict, selected: str) -> dict:
    """A dropdown (expander) per step of the draft order, numbered, the header of a step on amp or
    od dragged to move it among them (steps.js; amp follows od, conc's steps stay last as added): what the step does, an input per setting (thresholds and max_fraction as sliders)
    and "Take out". An order with a step on amp or od after one on conc is refused, and said why
    (pipelines.misplaced). Returns {step: the settings that differ from the defaults}, in order."""

    def keyed():  # each step's container key, for steps.js
        return {"steprow-" + re.sub(r"[^a-z0-9]+", "-", s): s for s in held["order"]}

    # the dragging mounted first, so a new order counts at once
    moved = DRAG(
        key=f"drag:{selected}",
        data=dict(
            rows=keyed(),
            movable=[r for r, s in keyed().items() if stage_of(s) != "conc"],
            colour=SCHEMES["light"]["point"],
        ),
        on_order_change=lambda: None,
    )
    if moved.order is not None and list(moved.order) != held["order"]:
        why = misplaced(list(moved.order))
        if why:
            st.warning(why)
        else:
            held["order"] = list(moved.order)
    changes = {}
    for i, (row, step) in enumerate(keyed().items(), 1):
        base = {
            p.name: defaults.get(step, {}).get(p.name, plain(p.default)) for p in parameters(step)
        }
        changes[step] = {}
        shown = [
            p
            for p in parameters(step)
            if base[p.name] is not p.empty
            and editable(base[p.name])
            and (step, p.name) not in HIDDEN
        ]
        with (
            st.container(key=row),
            st.expander(
                f"{'' if stage_of(step) == 'conc' else '⠿  '}{i} · {stage_of(step)} · {label(step)}"
            ),
        ):
            st.caption(explained(step, {**base, **saved.get(step, {})}))
            for p in shown:
                unit = f" ({p.default.units:~})" if hasattr(p.default, "units") else ""
                if (step, p.name) == ("scr", "sensitivity"):  # a file: chosen, or added
                    value = sensitivity(f"{prefix}scr:sensitivity", saved.get(step, {}).get(p.name))
                    if value is not None:
                        changes[step][p.name] = value
                    continue
                value = setting(
                    f"{prefix}{step}:{p.name}",
                    p.name + unit,
                    saved.get(step, {}).get(p.name, base[p.name]),
                    CHOICES.get((step, p.name)),
                    described(step, p.name),
                    (0.0, 1.0) if p.name == "max_fraction" else SLIDERS.get((step, p.name)),
                )
                if value != base[p.name]:
                    changes[step][p.name] = value
            st.button(
                "Take out",
                key=f"out:{prefix}{step}",
                icon=":material/close:",
                on_click=lambda step=step: held.update(
                    order=[s for s in held["order"] if s != step]
                ),
            )
    return changes


def adder(selected: str, held: dict):
    """ "Add a step": the steps not in the draft, by stage; one added goes before the first step
    on a later stage (pipelines.placed)."""
    with st.popover("Add a step", icon=":material/add:", width="stretch"):
        for stage in fNIRSPro.STAGES:
            left = [s for s in STEPS if stage_of(s) == stage and s not in held["order"]]
            if left:
                st.caption(f"{fNIRSPro.STAGE_NAMES[stage]} ({stage})")
            for step in left:
                st.button(
                    label(step),
                    key=f"add:{selected}:{step}",
                    help=_doc(step).split(chr(10))[0],
                    on_click=lambda step=step: held.update(
                        order=list(placed(dict.fromkeys(held["order"]), step, None))
                    ),
                )


def sensitivity(key: str, value: str | None) -> str | None:
    """scr's sensitivity: none (its own fit), or a Monte Carlo sensitivity map, the clone's or
    one added here (only a real map is kept, store.add_sensitivity)."""
    upload = st.file_uploader(
        "Add a sensitivity map (.nc, .nc.gz)", type=["nc", "gz"], key=key + ":add"
    )
    if upload:
        store.add_sensitivity(upload)
    maps = [None, *store.sensitivity_maps()]
    return st.selectbox(
        "sensitivity",
        maps,
        maps.index(value) if value in maps else 0,
        format_func=lambda m: "none: scr's own fit" if m is None else Path(m).name,
        key=key,
        help="a Monte Carlo sensitivity of this cap (head_sensitivity); one of another cap is refused",
    )


def setting(
    key: str, label: str, value, choices: list | None = None, help: str | None = None, span=None
):
    """One setting's input: a choice among `choices`, a slider over `span` (low, high), a
    checkbox, a number, or text read as a Python value."""
    if span and isinstance(value, (int, float)) and not isinstance(value, bool):
        low, high = min(span[0], value), max(span[1], value)
        chosen = st.slider(
            label, float(low), float(high), float(value), (high - low) / 200, key=key, help=help
        )
        return round(chosen, 6)  # the slider's float steps, e.g. 0.7000000000000001
    if choices:
        choices = choices if value in choices else [*choices, value]  # e.g. one saved pair
        return st.selectbox(label, choices, choices.index(value), key=key, help=help)
    if isinstance(value, bool):
        return st.checkbox(label, value, key=key, help=help)
    if isinstance(value, (int, float)):
        return st.number_input(label, value=value, format="%g", key=key, help=help)
    text = st.text_input(label, repr(value), key=key, help=help)
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        st.error(f"{label}: {text!r} is not a value, e.g. 0.5, (0.01, 0.5), 'mean', None")
        st.stop()


def editable(value) -> bool:
    """Whether a default can be typed in and read back: numbers, text, tuples, None; not units."""
    try:
        return ast.literal_eval(repr(value)) == value
    except (ValueError, SyntaxError):
        return False


# the help (?) of a step and of its settings: optopro's own docstrings, so they say what it does
def _doc(step: str) -> str:
    return inspect.getdoc(getattr(fNIRSPro, "filter" if step in FILTERS else step)) or ""


def explained(step: str, arguments: dict) -> str:
    """A step's help: its docstring up to its settings' entries, and the function doing the work
    (as o.steps() names it, for these settings)."""
    names = {p.name for p in parameters(step)}
    intro = []
    for paragraph in _doc(step).split("\n\n"):
        head = paragraph.split(":")[0] if ":" in paragraph.split("\n")[0] else ""
        if {n.strip() for n in head.split(",")} & names:  # "name: ...", a setting's entry
            break
        intro.append(paragraph)
    uses = getattr(fNIRSPro, "filter" if step in FILTERS else step).uses
    try:
        uses = uses(arguments) if callable(uses) else uses
    except Exception:  # a setting it cannot read yet: the step says so when it runs
        return "\n\n".join(intro)
    return "\n\n".join([*intro, f"Uses `{uses}`."])


def described(step: str, name: str) -> str:
    """A setting's help: its entry in the step's docstring ("name: ..." and the lines indented
    under it), else the paragraph that names it, else the step's first."""
    lines = _doc(step).splitlines()
    indent = lambda line: len(line) - len(line.lstrip())  # noqa: E731
    for i, line in enumerate(lines):
        if re.search(rf"(?<![\w.`]){name}(?:, \w+)*:", line):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or indent(lines[j]) > indent(line)):
                j += 1
            return (line.strip() + "\n" + textwrap.dedent("\n".join(lines[i + 1 : j]))).strip()
    paragraphs = _doc(step).split("\n\n")
    return next((t for t in paragraphs if re.search(rf"\b{name}\b", t)), paragraphs[0])
