"""Regions: groups of fNIRS channels or EEG electrodes, named by the 10-10 electrodes
they cover, so that both modalities share one definition. A group's statistics can
then run per region (the mean of its channels) instead of per channel: fewer tests,
so the correction for them costs less."""

from functools import lru_cache

import numpy as np
import pandas as pd
import xarray as xr

from .plots.brain import channel_endpoints, standard_surfaces
from .constants import LOBE_COLOURS, MUTED, REGIONS
from .plots.scheme import colour_of, themed


@lru_cache(maxsize=2)
def electrode_positions(model: str = "icbm152") -> dict:
    """{electrode: xyz} for every 10-10 position on the standard head, by upper-case
    name."""
    landmarks = standard_surfaces(model).landmarks.pint.dequantify()
    return {
        str(label).upper(): np.asarray(xyz, float)
        for label, xyz in zip(landmarks.label.values, landmarks.values)
    }


def assign(o, channels: list[str], regions: dict, max_mm: float = 30.0) -> pd.DataFrame:
    """Which region each channel (fNIRS) or electrode (EEG) of pipeline `o` belongs to:
    channel x (region, electrode, distance in mm).

    An electrode belongs to the region that lists it. An fNIRS channel belongs to the
    region of the listed electrode nearest to its midpoint (between source and
    detector, on the standard head), if that lies within max_mm; otherwise to none. A
    region may also list fNIRS channels by name, which then belong to it directly.
    """
    member = {}
    for region, names in regions.items():
        for name in names:
            if name in member and member[name] != region:
                raise ValueError(f"regions: {name!r} is in both {member[name]!r} and {region!r}")
            member[name] = region
    by_upper = {name.upper(): region for name, region in member.items()}
    rows = {}
    if hasattr(o, "electrodes"):  # EEG
        for c in channels:
            rows[c] = (by_upper.get(c.upper()), c, 0.0)
    else:  # fNIRS
        recorded = o.rec["amp"]
        present = [c for c in channels if c in set(map(str, recorded.channel.values))]
        ends = channel_endpoints(o.head, recorded.sel(channel=present))
        positions = electrode_positions()
        listed = [n for n in by_upper if n in positions]
        xyz = np.array([positions[n] for n in listed])
        for c in channels:
            if c in member:
                rows[c] = (member[c], None, 0.0)
            elif c in ends and listed:
                a, b = ends[c]
                distance = np.linalg.norm(xyz - (np.asarray(a) + np.asarray(b)) / 2, axis=1)
                k = int(np.argmin(distance))
                near = by_upper[listed[k]] if distance[k] <= max_mm else None
                rows[c] = (near, _display(listed[k], regions), round(float(distance[k]), 1))
            else:
                rows[c] = (None, None, np.nan)
    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["region", "electrode", "distance (mm)"]
    )
    table.index.name = "channel"
    return table


def _display(upper: str, regions: dict) -> str:
    """An electrode's name as the regions spell it."""
    return next(n for names in regions.values() for n in names if n.upper() == upper)


def average(values: pd.DataFrame, table: pd.DataFrame, regions: dict) -> pd.DataFrame:
    """values (subject x channel) averaged per region (subject x region): each subject's
    mean over the region's channels it kept; NaN where it kept none. Regions in the
    order given; those without any channel left out."""
    out = {}
    for region in regions:
        columns = [c for c in table.index[table["region"] == region] if c in values]
        if columns:
            out[region] = values[columns].mean(axis=1, skipna=True)
    result = pd.DataFrame(out, index=values.index)
    result.columns.name = "region"
    return result


def spread(table: pd.DataFrame, assignment: pd.DataFrame) -> pd.DataFrame:
    """A per-region statistics table as a per-channel one: every channel carries its
    region's row, so the maps colour a region's channels alike (and mark them all
    when the region is significant)."""
    rows = {c: table.loc[r] for c, r in assignment["region"].dropna().items() if r in table.index}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "channel"
    return out.sort_values("p") if "p" in out else out


def by_region(o, values: pd.DataFrame, regions: dict, max_mm: float = 30.0) -> pd.DataFrame:
    """values (rows x channel, e.g. block x channel) of pipeline `o`, averaged per
    region: rows x region."""
    channels = [str(c) for c in values.columns]
    return average(values.set_axis(channels, axis=1), assign(o, channels, regions, max_mm), regions)


def activation_by_region(o, values: xr.DataArray, regions: dict) -> xr.DataArray:
    """One value per channel (an activation) averaged per region: one per region."""
    row = by_region(o, values.to_series().to_frame().T, regions).iloc[0]
    return xr.DataArray(
        row.values, dims=("region",), coords={"region": list(row.index)}, attrs=values.attrs
    )


def for_map(table: pd.DataFrame, assignment: pd.DataFrame, alpha: float) -> dict:
    """What a statistics map needs from a per-region table: the table spread over the
    channels, the regions counted (significant, tested), and {channel: region}."""
    return dict(
        table=spread(table, assignment),
        counted=(int((table["q (FDR)"] < alpha).sum()), int(table["p"].notna().sum()), "regions"),
        regions=assignment["region"].dropna().to_dict(),
    )


def colours(names) -> dict:
    """{region: colour} for drawing the regions apart."""
    from matplotlib.colors import to_hex, to_rgb

    out, others = {}, iter(MUTED * 3)
    for name in names:
        lower = name.lower()
        lobe = next((l for l in LOBE_COLOURS if l in lower), None)
        if lobe is None:
            out[name] = next(others)
            continue
        base = np.array(to_rgb(LOBE_COLOURS[lobe]))
        if "left" in lower:
            base = base * 0.72  # darker
        elif "right" in lower:
            base = base + (1 - base) * 0.42  # lighter
        elif "midline" in lower:  # greyer: apart from both sides,
            base = 0.45 * base + 0.55 * 0.62  # still the lobe's hue
        out[name] = to_hex(base)
    return out


def natural(text: str):
    """Sort key: L2 before L10."""
    import re

    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def region_parts(assignment: pd.DataFrame, regions: dict):
    """What a montage figure needs of the regions: {channel: region}, {region: colour},
    the legend entries (one square each, with its count) and the lists of channels
    per region, those in none last."""
    member = assignment["region"].dropna().to_dict()
    names = [r for r in regions if r in set(member.values())]
    colour = colours(names)
    listed = {r: sorted((c for c, m in member.items() if m == r), key=natural) for r in names}
    legend = [(f"{r} ({len(listed[r])})", colour[r], "patch") for r in names]
    lists = [(f"{r} ({len(listed[r])})", colour[r], listed[r], "patch") for r in names]
    outside = sorted(assignment.index[assignment["region"].isna()], key=natural)
    if outside:
        lists.append((f"in no region ({len(outside)})", colour_of("few"), outside, "patch"))
    return member, colour, legend, lists


def rule(eeg: bool, max_mm: float) -> str:
    return (
        "regions: each electrode in the region that lists it"
        if eeg
        else f"regions: each channel in the region of the 10-10 electrode nearest to its "
        f"midpoint, within {max_mm:g} mm"
    )


@themed
def plot_layout(
    o,
    channels: list[str],
    regions: dict | None,
    head,
    title: str,
    max_mm: float = 30.0,
    faint: list[str] = (),
    notes: list[str] = (),
    labels: bool = True,
):
    """The channels (fNIRS) or electrodes (EEG) of pipeline `o` on its head, the
    cortex coloured by region if `regions` is given, with the lists of what each holds;
    `faint` channels as fine red lines. For EEGPro, GroupPro and Multimodal; fNIRSPro's
    own montage (plots.fnirs.montage) takes regions the same way."""
    from .plots.brain import region_paint, render_layout, views
    from .plots.figures import plot_montage

    eeg = hasattr(o, "electrodes")
    if eeg:
        geom, every = o.head
        ends = {c: every[c] for c in channels if c in every}
        faint_ends = {}
    else:
        recorded = o.rec["amp"]
        present = set(map(str, recorded.channel.values))
        geom = o.head
        ends = channel_endpoints(
            geom, recorded.sel(channel=[c for c in channels if c in present and c not in faint])
        )
        faint_ends = channel_endpoints(
            geom, recorded.sel(channel=[c for c in faint if c in present])
        )
    unit = "electrodes" if eeg else "channels"
    legend = [
        (
            f"{unit} ({len(ends)})",
            colour_of("electrode") if eeg else colour_of("channel"),
            None if eeg else 2.0,
        )
    ]
    if faint_ends:
        legend.append((f"too few subjects ({len(faint_ends)})", colour_of("dropped"), 1.5))
    paint, lists, subtitle = None, [], list(notes)
    if regions is not None:
        member, colour, region_legend, lists = region_parts(
            assign(o, list(ends), regions, max_mm), regions
        )
        paint = region_paint(geom, ends, member, colour)
        legend += region_legend
        subtitle.append(rule(eeg, max_mm))
    angles = views(head)
    image = render_layout(geom, ends, paint, angles, faint=faint_ends, labels=labels)
    plot_montage(image, title, subtitle, legend, n_views=len(angles), lists=lists)


@themed
def plot_regions(regions: dict = REGIONS, head=("left", "front", "top", "back", "right")):
    """The regions on the standard head, to choose from: each region's cortex in its
    colour around the 10-10 positions it lists (drawn as discs), from every side, and the
    positions of each region listed below.

        from optopro.regions import plot_regions
        plot_regions()                              # REGIONS
        plot_regions({"motor": ["C3", "C1", "Cz"]}, head=["top"])
    """
    from .plots.brain import electrode_geometry, region_paint, render_layout, views
    from .plots.figures import plot_montage

    listed = [name for names in regions.values() for name in names]
    geom, ends = electrode_geometry(listed)
    by_upper = {name.upper(): region for region, names in regions.items() for name in names}
    assignment = pd.DataFrame({"region": [by_upper[n.upper()] for n in ends]}, index=list(ends))
    member, colour, legend, lists = region_parts(assignment, regions)
    angles = views(head)
    image = render_layout(geom, ends, region_paint(geom, ends, member, colour), angles)
    plot_montage(image, "The regions", [rule(True, 0)], legend, n_views=len(angles), lists=lists)


def curves_by_region(curve: xr.DataArray, member: dict, names: list[str]) -> xr.DataArray:
    """Curves over channels (..., channel, ...) averaged over each region's channels,
    with the regions in place of the channels (the dimension keeps its name, so the
    figures draw a region as they draw a channel)."""
    if hasattr(curve, "pint"):
        curve = curve.pint.dequantify()
    present = [c for c in map(str, curve.channel.values) if c in member]
    grouped = (
        curve.sel(channel=present)
        .assign_coords(region=("channel", [member[c] for c in present]))
        .groupby("region")
        .mean("channel")
    )
    order = [n for n in names if n in set(grouped.region.values)]
    return grouped.sel(region=order).rename(region="channel")


def membership(o, channels, regions: dict, max_mm: float = 30.0) -> tuple[dict, list]:
    """({channel: region} for those in one, the regions in the order given) for
    pipeline `o`'s channels."""
    member = assign(o, [str(c) for c in channels], regions, max_mm)["region"].dropna().to_dict()
    return member, [r for r in regions if r in set(member.values())]


def spread_values(values: dict, member: dict) -> dict:
    """Per-region values {region: v} as per-channel ones, for the maps."""
    return {c: values[r] for c, r in member.items() if r in values}


def region_means(values: dict, member: dict) -> dict:
    """Per-channel values averaged per region: {region: mean of its channels'}."""
    out = {}
    for c, r in member.items():
        if c in values and np.isfinite(values[c]):
            out.setdefault(r, []).append(values[c])
    return {r: float(np.mean(v)) for r, v in out.items()}
