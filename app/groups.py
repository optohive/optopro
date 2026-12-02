"""A group's page: its measurements, every one run with the group's own steps (one recipe, as
GroupPro needs: the filter band from the first one's blocks), each with its own age, on the tasks
all of them have; their block averages at a channel and optopro's group test (GroupPro.statistics)
of every channel. Other groups are compared with it as branches are with each other: run with its
steps, a mean curve each, and each one tested against it (Welch's t-test)."""

import numpy as np
import pandas as pd
import streamlit as st

import pipelines
import quality
import store


def tasks_of(path, settings: dict, raw) -> list:
    """A measurement's tasks: as set for it, else those of its blocks repeated (not Rest)."""
    counts = raw.rec.stim.trial_type.value_counts()
    guess = [t for t in sorted(counts.index) if counts[t] > 1 and t.lower() != "rest"]
    return settings.get("measurements", {}).get(path.name, {}).get("tasks", guess)


def ages_of(members: list, settings: dict) -> dict:
    """Each measurement's age, as set for it (30 if not)."""
    return {p: settings.get("measurements", {}).get(p.name, {}).get("age", 30) for p in members}


def common_tasks(members: list, ages: dict, settings: dict, working) -> dict:
    """The group's tasks (those every measurement has), {measurement: its tasks} for a message,
    and each measurement read (pipelines.load)."""
    raws = {}
    for p in members:
        with working(f"Reading {p.name}"):
            raws[p] = pipelines.load(str(p), ages[p])
    each = {p: tasks_of(p, settings, raws[p]) for p in members}
    return [t for t in each[members[0]] if all(t in e for e in each.values())], each, raws


def ran(members: list, ages: dict, recipe: tuple, working, slot: str):
    """Each measurement to the recipe's end, kept as a branch's are, under `slot` (the group's
    page); a stop said, the page ends."""
    for p in members:
        _, stop, _ = pipelines.run(str(p), ages[p], p.stem, list(recipe), working, slot)
        if stop:
            st.error(f"{p.name} stops at {stop[0]}: {stop[1]}")
            st.stop()


def settings_of(name, members, ages, tasks, recipe, settings, where):
    """The group's settings at a glance, in a popover: its steps with their settings (one recipe
    for every measurement), its tasks, each measurement's age; for a group made here, its steps
    taken anew from a branch (a copy: the measurements' branches stay as they are)."""
    with where.popover("Group settings", icon=":material/tune:", width="stretch"):
        st.caption(
            "Applied alike to every measurement of the group; the measurements' own branches are"
            " not changed."
        )
        st.markdown(
            "\n".join(
                f"{i}. {pipelines.named(m, a)}"
                + (
                    f" · {', '.join(f'{k}={pipelines.plain(v)}' for k, v in a.items() if k != 'stage')}"
                    if any(k != "stage" for k in a)
                    else ""
                )
                for i, (m, a) in enumerate(recipe, 1)
            )
        )
        st.caption(
            f"Tasks: {', '.join(tasks)}. Ages: " + ", ".join(f"{p.name} {ages[p]}" for p in members)
        )
        branches = settings.get("branches", {"A": store.PRESET_STEPS})  # as the sidebar has them
        if branches:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                branch = st.selectbox(
                    "Take steps from branch", list(branches), key=f"group from:{name}"
                )
                st.button(
                    "Apply",
                    key=f"group apply:{name}",
                    on_click=store.set_group_steps,
                    args=(name, branches[branch]),
                )


def show(name: str, known: dict, settings: dict, page, working):
    members = known[name]
    ages = ages_of(members, settings)
    tasks, each, raws = common_tasks(members, ages, settings, working)

    with page.top[0].container(key="measurement"):  # above the task
        st.markdown(f"**{name}** :gray[· group]", help=", ".join(p.name for p in members))
    for spot in page.top[1:]:
        spot.empty()
    page.branches.empty()
    page.content.empty()
    steps = store.group_steps(settings, name)  # its own: the same for all, apart from branches
    if not tasks:
        st.warning(
            "These measurements have no task in common: "
            + "; ".join(f"{p.name}: {', '.join(e) or 'none'}" for p, e in each.items())
            + ". Set their task blocks (open each one) so they share at least one."
        )
        st.stop()
    first = members[0]
    recipe = tuple(pipelines.recipe_of(steps, pipelines.defaults(steps, raws[first], tasks)))
    ran(members, ages, recipe, working, f"group {name}")
    settings_of(
        name, members, ages, tasks, recipe, settings, page.top[2].container(key="group-settings")
    )

    opens = store.OPENS["task"] if store.OPENS["task"] in tasks else tasks[0]
    task = page.top[1].segmented_control("Task", tasks, default=opens, key=f"group task:{name}")
    task = task or opens
    # the group's page below the top panel, hidden at once when Measurements is clicked (look.py)
    with st.container(key="groupview"):
        with st.container(horizontal=True):
            chromo = st.segmented_control(  # as in blocks
                "Chromophore", ["HbO", "HbR"], default="HbO", key=f"group chromo:{name}"
            )
            chromo = chromo or "HbO"
            compared = st.multiselect(  # as branches are compared
                "Compare groups", [g for g in known if g != name], key=f"group compare:{name}"
            )
        # the groups compared, with this one's steps; one lacking the task is said and left out
        groups = {name: (members, ages)}
        for other in compared:
            their = ages_of(known[other], settings)
            theirs, _, _ = common_tasks(known[other], their, settings, working)
            if task not in theirs:
                st.caption(f"{other} is left out: not every one of its measurements has {task}.")
                continue
            ran(known[other], their, recipe, working, f"group {name}")
            groups[other] = (known[other], their)

        def pairs(group):
            return tuple((str(p), group[1][p]) for p in group[0])

        with working("Testing the groups"):
            try:
                tables = {
                    g: pipelines.group_tests(pairs(group), recipe, task, chromo)
                    for g, group in groups.items()
                }
                against = {
                    g: pipelines.group_tests(
                        pairs(groups[g]), recipe, task, chromo, pairs(groups[name]), (g, name)
                    )
                    for g in list(groups)[1:]
                }
            except Exception as failure:  # e.g. different caps: optopro says what differs
                st.error(f"optopro's group test: {failure}")
                st.stop()
        channels = list(tables[name].index)
        wanted = store.OPENS["channel"]
        channel = page.top[3].selectbox(
            "Channel",
            channels,
            index=channels.index(wanted) if wanted in channels else 0,
            key=f"group channel:{name}",
        )

        st.caption(
            f"{', '.join(p.name for p in members)}: each with its own age, the group's steps"
            + f"; the filter band from {first.name}'s blocks, one recipe for every measurement"
            + (" and group compared" if len(groups) > 1 else "")
            + ", as a group needs."
        )
        curves = {}  # alone: each measurement and their mean; compared: each group's mean
        for g, (who, their) in groups.items():
            with working(f"Averaging {g}'s blocks"):
                mine = {}
                for p in who:
                    s = pipelines.averaged(str(p), their[p], recipe, task, chromo)
                    data = s["hrf"].sel(trial_type=task)
                    if channel not in data.channel:  # dropped in this measurement
                        continue
                    data = data.sel(channel=channel)
                    data = data.sel(chromo=chromo) if "chromo" in data.dims else data
                    data = data.pint.dequantify()
                    mine[p.stem] = data.reltime.values, data.values
                    block_s = s["block_s"]
            if not mine:
                continue
            x = next(iter(mine.values()))[0]
            mean = np.mean(
                [np.interp(x, t, y) for t, y in mine.values()], 0
            )  # on the first's times
            curves[g if len(groups) > 1 else "mean"] = x, mean
            if len(groups) == 1:
                curves |= mine
        quality.figure(
            curves,
            f"{task}: {chromo} (µM)",
            f"group:{list(groups)}:{recipe}:{task}:{chromo}:{channel}",
            spans=[(0.0, block_s)],
            x_title="time from onset (s), averaged over the blocks",
        )
        if len(groups) == 1:
            st.dataframe(pipelines.marked(tables[name], channel).format(precision=3))
        else:  # as branches: each group's test at the channel, then each against this one
            st.dataframe(
                pipelines.marked(
                    pd.DataFrame(
                        {
                            g: {
                                "n": f"{t.loc[channel, 'n']}",
                                "value (µM)": f"{t.loc[channel, 'mean']:.3f}",
                                "t": f"{t.loc[channel, 't']:.2f}",
                                "p": f"{t.loc[channel, 'p']:.3g}",
                                "q (FDR)": f"{t.loc[channel, 'q (FDR)']:.3g}",
                            }
                            for g, t in tables.items()
                            if channel in t.index
                        }
                    ).T
                )
            )
            st.dataframe(
                pipelines.marked(
                    pd.DataFrame(
                        {
                            f"{g} against {name}": {
                                "difference (µM)": f"{t.loc[channel, 'difference']:.3f}",
                                "t": f"{t.loc[channel, 't']:.2f}",
                                "p": f"{t.loc[channel, 'p']:.3g}",
                                "q (FDR)": f"{t.loc[channel, 'q (FDR)']:.3g}",
                            }
                            for g, t in against.items()
                            if channel in t.index
                        }
                    ).T
                )
            )
        n = len(members)
        st.caption(
            f"Per channel: each measurement's value (its {chromo} response to {task}), tested across"
            " a group's measurements against 0 (one-sample t-test"
            + (
                "; with two, a demonstration more than a test"
                if n == 2 and len(groups) == 1
                else ""
            )
            + ")"
            + (
                "; a group against another: Welch's t-test of their values, the difference the first's"
                " mean minus the second's"
                if len(groups) > 1
                else ""
            )
            + ". q: p corrected across the channels (false-discovery rate); t in bold where q < 0.05."
            " In full: STATISTICS.md."
        )
    st.stop()
