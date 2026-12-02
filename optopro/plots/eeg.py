"""EEGPro's figures, and an EEG group's: one electrode's band power around a task, or
an event's potential, beside the maps of every electrode."""

import numpy as np

from .brain import render_channels, views
from .figures import plot_response


def response(
    e, channel, task, band, baseline, compare, before_s, after_s, scale, head, regions=None
):
    """EEGPro.plot_response, for pipeline `e` and what `compare` names (a task of e,
    or another pipeline); with regions, `channel` names a region."""
    geom, ends = e.head
    if regions is None and channel not in ends:
        raise ValueError(f"{channel!r} is not an electrode on the head. Electrodes: {list(ends)}")
    if isinstance(compare, str):
        sides = [(e, task, task), (e, compare, compare)]
    elif compare is not None:
        mine, theirs = e._labels(compare)
        sides = [(e, task, mine), (compare, task, theirs)]
    else:
        sides = [(e, task, e._label())]

    drawn = []
    for pipeline, name, label in sides:
        mean, sd, spread = pipeline._course(name, band, baseline, before_s, after_s)
        values = pipeline.activation(name, band, baseline).sel(channel=list(ends))
        side = dict(
            curve=mean,
            sd=sd,
            task=name,
            label=label,
            band_text=spread,
            block_s=block_length(pipeline.blocks, name),
            values={c: float(values.sel(channel=c)) for c in ends},
        )
        if regions is not None:
            from ..regions import curves_by_region, membership, region_means, spread_values

            member, names = membership(pipeline, list(ends), regions)
            side.update(
                curve=curves_by_region(mean, member, names),
                sd=curves_by_region(sd, member, names),
                member=member,
                values=spread_values(region_means(side["values"], member), member),
                band_text=f"{spread}, averaged over the region's electrodes",
            )
        drawn.append(side)

    what = task[:1].upper() + task[1:]
    first, second = drawn[0], drawn[-1]
    steps = f"steps: {e._label()}"
    if len(drawn) == 1:
        title = f"{what} — {band} power"
        subtitle = [steps, f"{first['block_s']:.0f} s blocks, shaded;  band {first['band_text']}"]
    elif isinstance(compare, str):
        title = f"{what} against {compare} — {band} power"
        subtitle = [
            steps,
            f"{task} ({first['block_s']:.0f} s blocks, shaded) against "
            f"{compare} ({second['block_s']:.0f} s blocks);  bands {first['band_text']}",
        ]
    else:
        title = f"{what} — {band} power, {first['label']} against {second['label']}"
        subtitle = [f"{first['block_s']:.0f} s blocks, shaded;  bands {first['band_text']}"]
    draw(
        drawn,
        geom,
        ends,
        channel,
        band,
        ", ".join(e._baseline(task, baseline)),
        title,
        subtitle,
        scale,
        head,
    )


def draw(drawn, geom, ends, channel, band, base, title, subtitle, scale, head):
    """One electrode's band-power curves beside the maps of every electrode, on one
    colour scale. drawn: [{curve, sd, task, block_s, label, values}], first solid; with
    `member` ({electrode: region}) in them, `channel` names a region, the maps paint
    the regions and outline it in green."""
    regional = "member" in drawn[0]
    if regional:
        known = list(map(str, drawn[0]["curve"].channel.values))
        if channel not in known:
            raise ValueError(f"{channel!r} is not a region with electrodes. Regions: {known}")
    elif channel not in ends:
        raise ValueError(f"{channel!r} is not an electrode on the head. Electrodes: {list(ends)}")
    scale = scale or max(
        float(np.percentile(np.abs(list(d["values"].values())), 95)) for d in drawn
    )

    def counts(d):
        values, unit = d["values"], "electrodes"
        if regional:
            from ..regions import region_means

            values, unit = region_means(values, d["member"]), "regions"
        v = np.array(list(values.values()))
        return f"{int((v > 0).sum())} of {v.size} {unit} increase, {int((v < 0).sum())} decrease"

    angles = views(head)
    maps = [
        (
            render_channels(
                geom,
                ends,
                active=None if regional else channel,
                scale=scale,
                views=angles,
                values=d["values"],
                regions=d.get("member"),
                active_region=channel if regional else None,
            )[0],
            f"{d['label']}:  {counts(d)}" if len(drawn) > 1 else counts(d),
        )
        for d in drawn
    ]
    curves = [
        (d["curve"], d["sd"], d["task"], d["block_s"], d["label"] if len(drawn) > 1 else "")
        for d in drawn
    ]
    plot_response(
        curves,
        maps,
        channel,
        f"{title}  ·  {'region' if regional else 'electrode'} {channel}",
        scale,
        subtitle,
        name=band,
        ylabel=f"{band} power (dB against {base})",
        map_label=f"{band} power over the block (dB against {base})\n"
        f"purple = decrease,  orange = increase,  green = {channel}",
        n_views=len(angles),
    )


def erp(e, channel, event, compare, window, scale, head):
    """EEGPro.plot_erp (and GroupPro's, for an EEG group): one electrode's
    event-related potential (its mean, ±1 SE) beside the map of every electrode's
    amplitude in `window`. e: anything with head, _erp(event) -> (mean, se, n),
    _window_mean(event, window), _erp_note(), _unit, _label() and _labels(other)."""
    geom, ends = e.head
    if channel not in ends:
        raise ValueError(f"{channel!r} is not an electrode on the head. Electrodes: {list(ends)}")
    if isinstance(compare, str):
        sides = [(e, event, event), (e, compare, compare)]
    elif compare is not None:
        mine, theirs = e._labels(compare)
        sides = [(e, event, mine), (compare, event, theirs)]
    else:
        sides = [(e, event, "")]

    courses = [(pipeline, name, label, pipeline._erp(name)) for pipeline, name, label in sides]
    if window is None:  # around the first curve's largest deflection
        mean = courses[0][3][0].sel(channel=channel)
        after = mean.where(mean.reltime >= 0, drop=True)
        peak = float(after.reltime[int(np.abs(after).argmax())])
        window = (round(peak - 0.05, 3), round(peak + 0.05, 3))
    drawn = []
    for pipeline, name, label, (mean, se, n) in courses:
        values = pipeline._window_mean(name, window)
        drawn.append(
            dict(
                curve=mean.expand_dims(trial_type=[name]),
                sd=se.expand_dims(trial_type=[name]),
                task=name,
                label=f"{label} (n = {n})".strip() if label else f"n = {n}",
                block_s=0.0,
                values={c: float(values[c]) for c in ends},
            )
        )

    unit = e._unit[0]
    scale = scale or max(
        float(np.percentile(np.abs(list(d["values"].values())), 95)) for d in drawn
    )
    angles = views(head)
    maps = [
        (
            render_channels(
                geom, ends, active=channel, scale=scale, views=angles, values=d["values"]
            )[0],
            d["label"] if len(drawn) > 1 else "",
        )
        for d in drawn
    ]
    curves = [
        (d["curve"], d["sd"], d["task"], 0.0, d["label"] if len(drawn) > 1 else "") for d in drawn
    ]
    what = event[:1].upper() + event[1:]
    against = (
        f" against {compare}"
        if isinstance(compare, str)
        else f", {drawn[0]['label']} against {drawn[1]['label']}"
        if compare is not None
        else ""
    )
    ms = f"{window[0] * 1000:.0f}-{window[1] * 1000:.0f} ms"
    plot_response(
        curves,
        maps,
        channel,
        f"{what}{against} — event-related potential  ·  electrode {channel}",
        scale,
        [f"steps: {e._label()}", f"{e._erp_note()};  shaded: {ms}, the maps"],
        name="ERP",
        ylabel=f"amplitude ({unit})",
        map_label=f"amplitude {ms} after the event ({unit})\n"
        f"purple = negative,  orange = positive,  green = {channel}",
        n_views=len(angles),
        span=window,
        xlabel="time from the event (s)",
    )


def block_length(blocks, task) -> float:
    """The median length of `task`'s blocks, in s."""
    return float(blocks.loc[blocks["trial_type"] == task, "duration"].median())
