"""fNIRSPro's figures: the montage, the responses, the statistics on the brain. Each
takes the pipeline (or pipelines) it draws; fNIRSPro's methods call them."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..fnirs.block import task_response
from ..fnirs.processing import split_channels
from .brain import (
    channel_endpoints,
    half_lines,
    region_paint,
    render_channels,
    render_each,
    render_montage,
    views,
)
from .scheme import colour_of, themed
from .figures import plot_montage, plot_response, plot_response_page, plot_statistic_map


def montage(
    o,
    head,
    labels: bool = True,
    regions=None,
    max_mm: float = 30.0,
    kept=None,
    few=(),
    title: str | None = None,
    notes=None,
    few_label: str = "",
):
    """fNIRSPro.plot_montage (and GroupPro's, per cap): every recorded channel on the
    head, by what the analysis does with it, with the lists of channels under it; with
    regions, the cortex coloured by region and the channels in use listed per region.

    kept: the channels in use (a group's: those enough subjects kept); o's own if
        unset. few: a group's channels some subjects kept, too few to analyse, drawn
        thin and light grey (few_label says how many is enough). The rest of the
        recorded long channels count as dropped. title, notes: a group's heading and
        its lines in place of o's steps."""
    recorded = o.rec["amp"]
    short, long = split_channels(recorded, o.geo3d, o.params.short_range, o.params.long_range)
    short, long = set(map(str, short)), set(map(str, long))
    kept = set(map(str, o.amp.channel.values)) if kept is None else set(map(str, kept))
    few = set(map(str, few))
    groups = {
        "long": [],
        "few": [],
        "dropped": [],
        "unused": [],
        "short kept": [],
        "short dropped": [],
    }
    for c in map(str, recorded.channel.values):
        if c in long:
            groups["long" if c in kept else "few" if c in few else "dropped"].append(c)
        elif c in short:
            groups["short kept" if c in kept else "short dropped"].append(c)
        else:
            groups["unused"].append(c)

    def ends(names):
        return channel_endpoints(o.head, recorded.sel(channel=names))

    # a path measured both ways shows each direction as the half at its source
    unused, dropped, too_few, in_use = half_lines(
        ends(groups["unused"]), ends(groups["dropped"]), ends(groups["few"]), ends(groups["long"])
    )
    angles = views(head)
    paint = region_info = None
    if regions is not None:
        from ..regions import assign, region_parts, rule

        region_info = region_parts(assign(o, groups["long"], regions, max_mm), regions)
        paint = region_paint(o.head, ends(groups["long"]), *region_info[:2])
    image = render_montage(
        o.head,
        [
            (unused, colour_of("unused"), 1.5),
            (dropped, colour_of("dropped"), 1.5),
            (too_few, colour_of("few"), 1.5),
            (in_use, colour_of("channel"), 2.5),
        ],
        views=angles,
        labels=labels,
        paint=paint,
    )
    n_optodes = len(o.head.optode_xyz) + len(o.head.source_xyz) + len(o.head.detector_xyz)
    lo, hi = o.params.min_long * 1000, o.params.max_long * 1000
    n_short = len(groups["short kept"]) + len(groups["short dropped"])
    legend = [
        (f"optodes ({n_optodes})", colour_of("optode"), None),
        (f"long channels in use ({len(groups['long'])})", colour_of("channel"), 2.5),
    ]
    if groups["few"]:
        legend.append(
            (f"{few_label or 'too few subjects'} ({len(groups['few'])})", colour_of("few"), 1.5)
        )
    legend += [
        (f"dropped ({len(groups['dropped'])})", colour_of("dropped"), 1.5),
        (f"outside {lo:g}-{hi:g} mm, not used ({len(groups['unused'])})", colour_of("unused"), 1.5),
    ]
    subtitle = list(notes) if notes is not None else []
    subtitle += [
        f"steps: {', '.join(o.steps) or 'none'}",
        "a path measured both ways: each half is the channel whose source is at that end",
        f"short channels (within one optode): {len(groups['short kept'])} of "
        f"{n_short} in use;  below, every channel: SL2DM1 = source L2, detector M1",
    ]

    # the channels below the figure, by their names (SL2DM1: source L2, detector M1)
    def natural(text):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]

    def named(channels):
        return sorted(map(str, channels), key=natural)

    in_use = [(f"in use ({len(groups['long'])})", colour_of("channel"), named(groups["long"]))]
    if region_info is not None:  # the channels in use by region instead
        in_use = region_info[3]
        legend += region_info[2]
        subtitle.append(rule(False, max_mm))
    if groups["few"]:
        in_use.append(
            (
                f"{few_label or 'too few subjects'} ({len(groups['few'])})",
                colour_of("few"),
                named(groups["few"]),
                "line",
                colour_of("label"),
            )
        )
    # each name in the colour its line has on the head: dropped red, unused blue
    lists = in_use + [
        (
            f"dropped ({len(groups['dropped'])})",
            colour_of("dropped"),
            named(groups["dropped"]),
            "line",
            colour_of("dropped"),
        ),
        (
            f"outside {lo:g}-{hi:g} mm, not used ({len(groups['unused'])})",
            colour_of("unused"),
            named(groups["unused"]),
            "line",
            colour_of("unused"),
        ),
        (
            f"short channels in use, within one optode ({len(groups['short kept'])})",
            colour_of("optode"),
            named(groups["short kept"]),
        ),
    ]
    if groups["short dropped"]:
        lists.append(
            (
                f"short channels dropped ({len(groups['short dropped'])})",
                colour_of("dropped"),
                named(groups["short dropped"]),
                "line",
                colour_of("dropped"),
            )
        )
    plot_montage(
        image,
        title or ((f"{o.name}: " if o.name else "") + "montage"),
        subtitle,
        legend,
        n_views=len(angles),
        lists=lists,
    )


# --- responses ----------------------------------------------------------------------


def side(o, task, block_s, before_s, chromo, after_s=None) -> dict:
    """What a response figure draws for one pipeline and task: its block-averaged (or
    modelled) response to `after_s` after the block (o's own if unset), the map's values,
    and the montage on its head."""
    conc, long, hrf, sd, blocks, task = o._responses(task, block_s, before_s, after_s or o._after_s)
    response = task_response(hrf, task, blocks[task], chromo)
    # the recording's long channels the steps have dropped, drawn on the map in red
    recorded = o.rec["amp"]
    _, all_long = split_channels(recorded, o.geo3d, o.params.short_range, o.params.long_range)
    kept = set(map(str, long))
    gone = [c for c in all_long if str(c) not in kept]
    return dict(
        hrf=hrf,
        sd=sd,
        task=task,
        block_s=blocks[task],
        name=o._name,
        pipeline=o,
        note=o._scalp_note,
        band=o._measured.band,
        head=o.head,
        ends=channel_endpoints(o.head, conc.sel(channel=long)),
        dropped=channel_endpoints(o.head, recorded.sel(channel=gone)),
        values={str(c): float(response.sel(channel=c)) for c in response.channel.values},
    )


def sides(o, task, compare, block_s, before_s, chromo) -> list[dict]:
    """What a response figure draws, per analysis: o's `task`, then what `compare`
    names, another task of o (a str) or the same task in another pipeline. Every side is
    drawn to the same time after the block, the longest of the pipelines', so the curves
    compared span the same time (a GLM models further than a block average)."""
    after_s = max(o._after_s, getattr(compare, "_after_s", 0))
    drawn = [side(o, task, block_s, before_s, chromo, after_s)]
    task = drawn[0]["task"]
    if isinstance(compare, str):
        drawn.append(side(o, compare, block_s, before_s, chromo, after_s))
        labels = (task, drawn[1]["task"])
    elif compare is not None:
        drawn.append(side(compare, task, block_s, before_s, chromo, after_s))
        labels = o._differences(compare)
    else:
        labels = (o._name,)
    for s, label in zip(drawn, labels):
        s["label"] = label
    return drawn


def by_region(drawn: list[dict], regions: dict, max_mm: float = 30.0) -> list[dict]:
    """sides() per region (fNIRSPro.plot_response with regions): each side's curves
    averaged over each region's channels, its band the channels' bands averaged (an
    approximation: the spread of the region's mean would be smaller), its map values
    the region's mean activation on every channel of the region."""
    from ..regions import curves_by_region, membership, region_means, spread_values

    for s in drawn:
        member, names = membership(s["pipeline"], s["values"], regions, max_mm)
        s["hrf"] = curves_by_region(s["hrf"], member, names)
        s["sd"] = curves_by_region(s["sd"], member, names)
        s["values"] = spread_values(region_means(s["values"], member), member)
        s["member"] = member
        s["band"] = f"{s['band']}, averaged over the region's channels"
    return drawn


def response(drawn: list[dict], channel: str, scale, chromo, head, notes=()):
    """One channel's response beside the maps of every channel (fNIRSPro.plot_response,
    GroupPro.plot_response): `drawn` from sides(), `notes` extra lines under the title.
    Sides per region (by_region, GroupPro's) draw a region: `channel` names it, the
    maps paint the regions, the region outlined in green."""
    angles = views(head)
    regional = "member" in drawn[0]
    known = list(map(str, drawn[0]["hrf"].channel.values)) if regional else list(drawn[0]["values"])
    if channel not in known:
        what = "a region with a response" if regional else "a long channel with a response"
        raise ValueError(
            f"{channel!r} is not {what} to {drawn[0]['task']!r}. "
            f"{'Regions' if regional else 'Long channels'}: {known}"
        )
    scale = scale or common_scale(drawn)
    if regional:
        from ..regions import region_means

        maps = [
            (
                render_channels(
                    s["head"],
                    s["ends"],
                    values=s["values"],
                    scale=scale,
                    views=angles,
                    dropped=s["dropped"],
                    regions=s["member"],
                    active_region=channel,
                )[0],
                f"{s['label']}:  {counts(region_means(s['values'], s['member']))}".replace(
                    "channels", "regions"
                ),
            )
            for s in drawn
        ]
    else:
        maps = [
            (
                render_channels(
                    s["head"],
                    s["ends"],
                    active=channel,
                    values=s["values"],
                    scale=scale,
                    views=angles,
                    dropped=s["dropped"],
                )[0],
                f"{s['label']}:  {counts(s['values'])}",
            )
            for s in drawn
        ]
    title, subtitle = describe(drawn)
    plot_response(
        [curve(s, len(drawn) > 1) for s in drawn],
        maps,
        channel,
        f"{title}  ·  {'region' if regional else 'channel'} {channel}",
        scale,
        subtitle + list(notes),
        chromo,
        map_label=map_label(chromo, channel, drawn),
        n_views=len(angles),
    )


@themed
def export_responses(
    o, path, task, channels, compare, rows, columns, block_s, before_s, scale, chromo, head
) -> Path:
    """fNIRSPro.export_responses: plot_response for many channels, as a PDF."""
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    drawn = sides(o, task, compare, block_s, before_s, chromo)
    known = [str(c) for c in drawn[0]["hrf"].channel.values]
    channels = known if channels is None else list(channels)
    unknown = [c for c in channels if c not in known]
    if unknown:
        raise ValueError(f"not long channels with a response to {drawn[0]['task']!r}: {unknown}")
    scale = scale or common_scale(drawn)

    size = (500, 475)  # a cell's map, not a figure's
    renders = [
        render_each(
            s["head"],
            s["ends"],
            channels,
            s["values"],
            scale=scale,
            window_size=size,
            views=views(head),
            dropped=s["dropped"],
        )
        for s in drawn
    ]
    title, subtitle = describe(drawn)
    means = " / ".join(s["label"] for s in drawn)
    subtitle = [
        f"{len(channels)} of {len(known)} long channels"
        + (" in the recording's order" if channels == known else "")
        + (f";  headings: Δ{chromo} block value, {means}" if len(drawn) > 1 else ""),
        ";  ".join(subtitle),
    ]

    def heading(c):
        values = [f"{s['values'][c]:+.3f}" if c in s["values"] else "—" for s in drawn]
        return (
            f"{c}   Δ{chromo} {values[0]} µM"
            if len(drawn) == 1
            else f"{c}\nΔ{chromo} {' / '.join(values)} µM"
        )

    per_page = rows * columns
    pages = -(-len(channels) // per_page)
    with PdfPages(path) as pdf:
        pdf.infodict()["Title"] = title
        for page in range(pages):
            cells = [
                (c, [next(r)[0] for r in renders], heading(c))
                for c in channels[page * per_page : (page + 1) * per_page]
            ]
            fig = plot_response_page(
                cells,
                [curve(s, len(drawn) > 1) for s in drawn],
                f"{title}   (page {page + 1} of {pages})",
                scale,
                subtitle,
                chromo,
                rows,
                columns,
                map_label=map_label(chromo, "the channel above", drawn),
            )
            pdf.savefig(fig)
            plt.close(fig)
            print(f"\rpage {page + 1} of {pages}", end="", flush=True)
    print(
        f"\nwritten: {path} ({len(channels)} channels on {pages} pages, "
        f"{path.stat().st_size / 1e6:.1f} MB)"
    )
    return path


def statistic_image(table, value, alpha, scale, head, o, regions=None):
    """One column of a statistics() table rendered on the brain of pipeline `o` (its
    head and montage): the tested channels coloured on one scale (±scale), the
    significant ones (q < alpha) bold, the recording's other long channels fine red.
    Returns (image, number significant, number tested)."""
    shown = shown_values(table, value)
    recorded = o.rec["amp"]
    _, all_long = split_channels(recorded, o.geo3d, o.params.short_range, o.params.long_range)
    present = set(map(str, recorded.channel.values))
    tested = [c for c in shown.index if c in present]
    significant = ranked(table, alpha, tested)
    marked = {regions[c] for c in significant if c in (regions or {})}
    image, _ = render_channels(
        o.head,
        channel_endpoints(o.head, recorded.sel(channel=tested)),
        values=shown.to_dict(),
        scale=scale,
        views=views(head),
        highlight=() if regions else significant,
        regions=regions,
        marked_regions=marked,
        dropped=channel_endpoints(
            o.head, recorded.sel(channel=[c for c in map(str, all_long) if c not in set(tested)])
        ),
    )
    return image, significant, len(tested)


def statistic_map(
    table, value, alpha, scale, head, o, title, what, counted=None, regions=None, note=None
):
    """One column of a statistics() table on the brain of pipeline `o`, as a figure.
    counted: (significant, tested, "regions"), when the table's rows are regions
    spread over their channels (GroupPro with regions). note: a further grey line, e.g.
    where the GLM has no short-channel regressor of its own."""
    scale = scale or symmetric_scale([shown_values(table, value)])
    image, significant, n_tested = statistic_image(table, value, alpha, scale, head, o, regions)
    n_sig, n_tested, unit = counted or (len(significant), n_tested, "channels")
    plot_statistic_map(
        image,
        title,
        [
            what,
            f"cyan{' outline' if regions else ''}: q < {alpha:g} after "
            f"FDR correction across {unit}, "
            f"{n_sig} of {n_tested};  fine red: not tested;  "
            f"the {unit}: statistics()",
            *([note] if note else []),
        ],
        scale,
        f"{value}\npurple = lower,  orange = higher",
        n_views=len(views(head)),
    )


def ranked(table, alpha, tested) -> list[str]:
    """The channels with q < alpha among `tested`, the smallest p first (the table is
    sorted by p)."""
    return [c for c in table.index[table["q (FDR)"] < alpha] if c in set(tested)]


def shown_values(table, value):
    """The column `value` of a statistics() table, for the channels that were tested."""
    if value not in table:
        raise ValueError(
            f"value: a column of the table, e.g. 't'; this one has {list(table.columns)}"
        )
    shown = table[value].dropna().astype(float)
    if shown.empty:
        raise ValueError("no channel was tested (too few blocks or subjects)")
    return shown


def symmetric_scale(columns) -> float:
    """One colour range, ±scale, for several maps: the 95th percentile of |value|."""
    return float(np.percentile(np.abs(np.concatenate([np.asarray(c) for c in columns])), 95))


# --- what the response figures have in common ----------------------------------------


def curve(s: dict, named: bool = True) -> tuple:
    """A side as the figures' curves take it; unnamed when it is alone."""
    return (s["hrf"], s["sd"], s["task"], s["block_s"], s["label"] if named else "")


def counts(values: dict) -> str:
    v = np.array(list(values.values()))
    return f"{int((v > 0).sum())} of {v.size} channels increase, {int((v < 0).sum())} decrease"


def common_scale(drawn) -> float:
    """One colour range for every map: the 95th percentile of the largest's values."""
    return max(float(np.percentile(np.abs(list(s["values"].values())), 95)) for s in drawn)


def map_label(chromo: str, green: str, drawn=()) -> str:
    dropped = any(s["dropped"] for s in drawn)
    return (
        f"Δ{chromo}, 3 s after onset to 3 s after the block (µM)\n"
        f"purple = decrease,  orange = increase\n"
        f"green = {green}" + (",  fine red = dropped channels" if dropped else "")
    )


def describe(drawn) -> tuple[str, list[str]]:
    """A response figure's title and the lines under it: what is drawn, what the blocks
    and bands are, and how each side's scalp signal was removed (its "note": SCR, the
    GLM's own regressor, or SCR then a GLM without one): said once if every side has the
    same, else with the side it belongs to."""
    title, lines = _describe(drawn)
    notes = [(s["name"], s["note"]) for s in drawn if s.get("note")]
    if len(notes) == len(drawn) and len({note for _, note in notes}) == 1:
        return title, lines + [notes[0][1]]
    return title, lines + [f"{name}: {note}" for name, note in notes]


def _describe(drawn) -> tuple[str, list[str]]:
    def task(s):
        return s["task"][:1].upper() + s["task"][1:]

    first = drawn[0]
    if len(drawn) == 1:
        return (
            f"{task(first)} — {first['label']}",
            [f"{first['block_s']:.0f} s blocks, shaded;  band {first['band']}"],
        )
    second = drawn[1]
    if first["task"] != second["task"]:
        same = abs(first["block_s"] - second["block_s"]) <= 0.5
        return (
            f"{task(first)} against {second['task']} — {first['name']}",
            [
                f"solid: {first['task']} ({first['block_s']:.0f} s blocks, shaded);  "
                f"dashed, hatched: {second['task']} ({second['block_s']:.0f} s blocks"
                + (")" if same else ", dotted line)"),
                f"bands {first['band']}",
            ],
        )
    blocks = f"{first['block_s']:.0f} s blocks, shaded"
    if first["band"] == second["band"]:
        return (
            f"{task(first)} — {first['label']} against {second['label']}",
            [
                f"solid: {first['label']};  dashed, hatched: {second['label']}",
                f"{blocks};  bands {first['band']}",
            ],
        )
    return (
        f"{task(first)} — {first['label']} against {second['label']}",
        [
            f"solid: {first['label']}, band {first['band']};  "
            f"dashed, hatched: {second['label']}, band {second['band']}",
            blocks,
        ],
    )
