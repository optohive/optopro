"""Figures. Kept apart from processing so the steps stay importable headlessly."""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import ListedColormap, to_rgb
import numpy as np
import xarray as xr
from ..constants import FIGURE_SIZE, GREEK, UNIT_NAMES
from .scheme import colour_of, themed


def _seen(colour) -> list:
    """An outline in the label colour for a mark about as dark (or light) as the
    background, e.g. the black optodes on the dark scheme; none otherwise."""
    near = abs(np.mean(to_rgb(colour)) - np.mean(to_rgb(colour_of("background")))) < 0.2
    return [patheffects.withStroke(linewidth=3.5, foreground=colour_of("label"))] if near else []


def _lab(rgb):
    """sRGB (0-1) to CIE L*a*b* (D65)."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = (
        c
        @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
        / np.array([0.95047, 1.0, 1.08883])
    )
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def _rgb(lab):
    """CIE L*a*b* (D65) to sRGB (0-1), clipped to the displayable range."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 0.2069, f**3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    c = xyz @ np.array(
        [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]]
    )
    return np.clip(
        np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c), 0, 1
    )


def _balanced(name: str = "PuOr_r", darkest: float = 25.0) -> ListedColormap:
    """A diverging map whose two sides are equally dark at equal distance from the
    middle. PuOr's orange side is much lighter than its purple one (L* 80 against 73 at
    a third of the scale, close to the brain's 85), so increases faded into the cortex
    while decreases stood out. Here the purple side stays, and each orange keeps its
    hue but takes the lightness of the purple opposite it (no darker than `darkest`,
    so the strongest increase stays orange rather than brown-black)."""
    colours = matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3]
    lab = _lab(colours)
    half = 128
    lab[half:, 0] = np.maximum(lab[half - 1 :: -1, 0], darkest)
    return ListedColormap(_rgb(lab), name="activation")


# Brain maps show one chromophore's increase and decrease. Red and blue already mean
# HbO and HbR in the curves beside them, so the maps use other colours.
ACTIVATION_CMAP = _balanced()  # purple: decrease, orange: increase, equally dark


@themed
def plot_response(
    curves,
    maps,
    channel: str,
    title: str,
    scale: float,
    subtitle: list[str] = (),
    name: str = "HbO",
    ylabel: str = "Δ concentration (µM)",
    map_label: str = "",
    n_views: int = 2,
    span: tuple | None = None,
    xlabel: str = "time from onset (s)",
):
    """One channel's response beside where it sits on the head.

    curves: [(hrf, std, task, block_s, label), ...], the analysis first, then what it
        is compared with (see _curves for how the two are told apart). The first
        task's block is shaded; a second task's block, if it ends elsewhere, is marked
        by a dotted line.
    maps: [(brain image, heading), ...], one per analysis, stacked on the right on one
        colour scale (±scale), the channel in green in each.
    name: what the maps show: the chromophore (HbO, HbR) or, for EEG, the band.
    subtitle: grey lines under the title, e.g. what the bands mean.
    map_label: the colour bar's label.
    n_views: how many views of the head each map shows, side by side; the figure
        widens with them (2.5 inches each beyond two), so each view keeps its size.
    span: the (start, end) shaded on the curves, in s; the first task's block if unset
        (an event-related response shades the window its maps average over instead).
    """
    n = len(maps)
    # the header above both panels, so a long grey line cannot run into the maps' headings
    top_in = max(1.0, 0.7 + 0.17 * len("\n".join(subtitle).splitlines()))
    height = (4.9 if n == 1 else 2.75 * n + 1.9) + top_in - 1.0  # inches
    curve_in, view_in, gap_in, left_in, right_in = 6.0, 2.5, 0.4, 0.81, 0.19
    n_views = max(n_views, 2)  # one view still gets room for its heading and label
    width = left_in + curve_in + gap_in + view_in * n_views + right_in
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[curve_in, view_in * n_views],
        wspace=gap_in / ((curve_in + view_in * n_views) / 2),
        left=left_in / width,
        right=1 - right_in / width,
        top=1 - top_in / height,
        bottom=1.0 / height,
    )
    curve = fig.add_subplot(grid[0])
    _curves(curve, curves, channel, name, span)
    curve.set(xlabel=xlabel, ylabel=ylabel)
    curve.legend(fontsize=8, loc="best", frameon=False)

    heads = grid[1].subgridspec(n, 1, hspace=0.18)
    for row, (image, heading) in enumerate(maps):
        head = fig.add_subplot(heads[row])
        head.imshow(image)
        head.axis("off")
        head.set_title(heading, fontsize=9, color=colour_of("label"), pad=4)
    _colour_bar(fig, head, scale, map_label, height)
    _header(fig, title, subtitle, height, left=left_in / width)
    plt.show()


@themed
def plot_montage(image, title: str, subtitle: list[str], legend, n_views: int = 2, lists=()):
    """The montage on the head, with a legend under it and, below that, the paths of
    each category in aligned columns.

    image: from plots.brain.render_montage; legend: [(label, colour, line width, None for
    a point or "patch" for a square), ...]; lists: [(heading, colour, [entries],
    marker, text colour)], one block each, the entries in a grid as wide as the figure;
    marker "line" (a kind of channel, as drawn on the head) or "patch" (a region, as in
    the legend), the entries in dark grey unless a text colour is given (e.g. red for
    dropped channels). The figure widens with the number of views, so each keeps its
    size, and grows downwards with the lists.
    """
    view_in, image_in = 3.6, 3.9
    width = max(7.5, view_in * n_views + 0.6)
    rows = 1 if n_views >= 3 else 2  # legend rows: two when narrow
    rows = max(rows, -(-len(legend) // max(1, int(width // 2.3))))  # more if they need
    left_in, cell_in, row_in, head_in, gap_in = 0.45, 1.0, 0.19, 0.24, 0.12
    columns = max(1, int((width - 2 * left_in) // cell_in))
    lists = [tuple(block) + ("line", colour_of("label"))[len(block) - 3 :] for block in lists]
    blocks = [
        (heading, colour, entries, marker, ink, -(-len(entries) // columns))
        for heading, colour, entries, marker, ink in lists
        if entries
    ]
    text_in = sum(head_in + row_in * n + gap_in for *_, n in blocks)
    legend_in = 0.25 * rows + 0.15
    # the title and its grey lines: room for each line, so the optodes' names along the
    # top of the head stay clear of them
    header_in = max(1.0, 0.75 + 0.19 * len(subtitle))
    height = header_in + image_in + legend_in + text_in + 0.25

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes(
        [0.3 / width, (0.25 + text_in + legend_in) / height, 1 - 0.6 / width, image_in / height]
    )
    ax.imshow(image)
    ax.axis("off")
    handles = [
        plt.Line2D(
            [], [], color=colour, marker="s", ls="", ms=10, label=label, path_effects=_seen(colour)
        )
        if lw == "patch"
        else plt.Line2D([], [], color=colour, lw=lw, label=label, path_effects=_seen(colour))
        if lw
        else plt.Line2D(
            [], [], color=colour, marker="o", ls="", ms=6, label=label, path_effects=_seen(colour)
        )
        for label, colour, lw in legend
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=-(-len(handles) // rows),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, (0.25 + text_in) / height),
    )

    y = 0.25 + text_in  # inches from the bottom, downwards
    for heading, colour, entries, marker, ink, n_rows in blocks:
        y -= head_in
        if marker == "patch":  # a region: its colour, as a square
            fig.add_artist(
                plt.Line2D(
                    [(left_in + 0.125) / width],
                    [(y + 0.06) / height],
                    color=colour,
                    marker="s",
                    ms=10,
                    ls="",
                    path_effects=_seen(colour),
                )
            )
        else:  # a kind of channel: its line
            fig.add_artist(
                plt.Line2D(
                    [left_in / width, (left_in + 0.25) / width],
                    [(y + 0.06) / height] * 2,
                    color=colour,
                    lw=2.5,
                    path_effects=_seen(colour),
                )
            )
        fig.text(
            (left_in + 0.35) / width,
            y / height,
            heading,
            fontsize=9,
            color=colour_of("text"),
            fontweight="semibold",
            va="bottom",
        )
        for i, entry in enumerate(entries):  # down the columns, then across
            col, row = divmod(i, n_rows)
            fig.text(
                (left_in + 0.35 + col * cell_in) / width,
                (y - row_in * (row + 1)) / height,
                entry,
                fontsize=8.5,
                color=ink,
                va="bottom",
            )
        y -= row_in * n_rows + gap_in
    _header(fig, title, subtitle, height, left=0.3 / width)
    plt.show()


@themed
def plot_statistic_map(
    images, title: str, subtitle: list[str], scale: float, label: str, n_views: int = 2
):
    """A statistic per channel on the brain, e.g. t, with its colour bar under it.

    images: one brain image, or [(image, heading), ...] stacked on one colour scale
    (e.g. fNIRS above EEG). The figure widens with the number of views, so each keeps
    its size."""
    if not isinstance(images, list):
        images = [(images, None)]
    view_in, image_in, bar_in, heading_in = 3.6, 3.9, 1.1, 0.3
    width = max(7.5, view_in * n_views + 0.6)
    row_in = image_in + (heading_in if any(h for _, h in images) else 0)
    height = 1.0 + 0.17 * max(0, len(subtitle) - 2) + row_in * len(images) + bar_in
    fig = plt.figure(figsize=(width, height))
    for k, (image, heading) in enumerate(images):
        bottom = bar_in + row_in * (len(images) - 1 - k)
        ax = fig.add_axes([0.3 / width, bottom / height, 1 - 0.6 / width, image_in / height])
        ax.imshow(image)
        ax.axis("off")
        if heading:
            ax.set_title(heading, fontsize=10, color=colour_of("label"), pad=4)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(plt.Normalize(-scale, scale), ACTIVATION_CMAP),
        cax=fig.add_axes([0.3, 0.62 / height, 0.4, 0.12 / height]),
        orientation="horizontal",
    )
    _style_bar(bar, label, size=9)
    _header(fig, title, subtitle, height, left=0.3 / width)
    plt.show()


@themed
def plot_scatter(x, y, labels, title: str, subtitle: list[str], xlabel: str, ylabel: str):
    """One point per subject, named, with the least-squares line through them."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    fig.subplots_adjust(top=0.78, left=0.14, right=0.96, bottom=0.12)
    ax.axhline(0, color=colour_of("guide"), lw=0.8)
    ax.axvline(0, color=colour_of("guide"), lw=0.8)
    ax.scatter(
        x,
        y,
        s=46,
        color=colour_of("point"),
        edgecolor=colour_of("background"),
        linewidth=1.2,
        zorder=3,
    )
    for xi, yi, name in zip(x, y, labels):
        ax.annotate(
            name,
            (xi, yi),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            color=colour_of("label"),
        )
    if len(x) > 1:
        slope, intercept = np.polyfit(x, y, 1)
        line = np.linspace(min(x), max(x), 2)
        ax.plot(
            line, slope * line + intercept, color=colour_of("point"), lw=1.5, alpha=0.6, zorder=2
        )
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _header(fig, title, subtitle, 5.2, left=0.03)
    plt.show()


@themed
def plot_response_page(
    cells,
    curves,
    title: str,
    scale: float,
    subtitle: list[str] = (),
    name: str = "HbO",
    rows: int = 2,
    columns: int = 4,
    ylabel: str = "Δ concentration (µM)",
    map_label: str = "",
):
    """A page of channels, `rows` x `columns` (A4 landscape): each its response curve
    above its brain map(s). Returns the figure, not shown, e.g. for a PDF.

    cells: [(channel, [brain image, ...], heading), ...], one image per analysis,
        stacked under the curve and named at the side by its curve's label.
    curves: as in plot_response, the same for every cell. Each curve panel is scaled
        to its own curves and bands, so all of them show; the headings carry the
        means to compare channels by.
    scale: the maps' colour range (±scale), drawn once at the bottom of the page.
    """
    width, height = 11.69, 8.27
    fig = plt.figure(figsize=(width, height))
    outer = fig.add_gridspec(
        rows,
        columns,
        left=0.06,
        right=0.99,
        top=1 - 1.25 / height,
        bottom=0.85 / height,
        hspace=0.14,
        wspace=0.18,
    )
    labels = [label for *_, label in curves]
    legend = {}
    for k, (channel, images, heading) in enumerate(cells):
        cell = outer[k // columns, k % columns].subgridspec(
            1 + len(images),
            1,
            height_ratios=[1] + [1.15 / len(images) ** 0.3] * len(images),
            hspace=0.22 if len(images) == 1 else 0.1,
        )
        curve = fig.add_subplot(cell[0])
        _curves(curve, curves, channel, name)
        curve.set_title(heading, fontsize=8, pad=3)
        curve.tick_params(labelsize=6, length=2, pad=1)
        if k % columns == 0:
            curve.set_ylabel(ylabel, fontsize=7)
        legend.update(zip(*reversed(curve.get_legend_handles_labels())))
        for m, image in enumerate(images):
            head = fig.add_subplot(cell[1 + m])
            head.imshow(image)
            head.axis("off")
            if len(images) > 1:
                head.text(
                    0,
                    0.5,
                    labels[m],
                    transform=head.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=7,
                    color=colour_of("label"),
                )

    fig.legend(
        list(legend.values()),
        list(legend),
        loc="upper right",
        fontsize=8,
        ncol=max(1, len(legend) // 2),
        frameon=False,
        bbox_to_anchor=(0.99, 0.985),
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(plt.Normalize(-scale, scale), ACTIVATION_CMAP),
        cax=fig.add_axes([0.3, 0.4 / height, 0.4, 0.11 / height]),
        orientation="horizontal",
    )
    _style_bar(bar, map_label, size=8)
    _header(fig, title, subtitle, height, left=0.06, fontsize=10)  # a page's title is long
    return fig


def _curves(ax, curves, channel: str, name: str, span: tuple | None = None):
    """Each analysis's response at `channel`, on one axis: the first solid with its
    band filled; the next, for fNIRS, dashed with its band hatched (its colours
    already mean HbO and HbR), for EEG solid in a contrasting colour."""
    first_block = curves[0][3]
    for k, (hrf, std, task, block_s, label) in enumerate(curves):
        if channel not in hrf.channel.values:
            continue
        eeg = "chromo" not in hrf.dims
        for extra, colour, trace in _traces(hrf, name):
            if k and eeg:
                colour = colour_of("compare_bands").get(name, colour_of("compare"))
            pick = dict(trial_type=task, channel=channel, **extra)
            _draw(
                ax,
                _plain(hrf.sel(pick)),
                _plain(std.sel(pick)),
                colour,
                f"{trace} {label}".strip(),
                style="--" if k and not eeg else "-",
                hatched=bool(k) and not eeg,
                second=bool(k),
            )
        if k and abs(block_s - first_block) > 0.5:
            ax.axvline(block_s, color=colour_of("label"), ls=":", lw=1)
    ax.axvspan(*(span or (0, first_block)), color=colour_of("block"), alpha=0.12, lw=0)
    if span is not None:
        ax.axvline(0, color=colour_of("axis"), lw=0.8, ls="--")
    ax.axhline(0, color=colour_of("text"), lw=0.6)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _colour_bar(fig, above, scale: float, label: str, height: float):
    """The maps' colour bar, centred under the map `above`, wherever its image landed."""
    above.apply_aspect()
    box = above.get_position()
    cax = fig.add_axes(
        [box.x0 + 0.2 * box.width, box.y0 - 0.2 / height, 0.6 * box.width, 0.1 / height]
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(plt.Normalize(-scale, scale), ACTIVATION_CMAP),
        cax=cax,
        orientation="horizontal",
    )
    _style_bar(bar, label, size=9)


def _style_bar(bar, label: str, size: float):
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=size - 1, pad=2)
    bar.set_label(label, fontsize=size, labelpad=3, color=colour_of("label"))


def _header(fig, title: str, lines, height: float, left: float, fontsize: float = 13):
    """The title, top left, with grey lines under it; placed in inches, so it sits the
    same whatever the figure's height."""
    fig.text(
        left, 1 - 0.38 / height, title, fontsize=fontsize, fontweight="semibold", va="baseline"
    )
    if lines:
        fig.text(
            left,
            1 - 0.5 / height,
            "\n".join(lines),
            fontsize=8.5,
            color=colour_of("label"),
            va="top",
            linespacing=1.45,
        )


def _plain(data):
    """data without units, whether it carries them (fNIRS) or not (EEG)."""
    return data.pint.dequantify() if hasattr(data, "pint") else data


def _traces(hrf, name: str):
    """(selection, colour, label) per curve: HbO and HbR for fNIRS, one for EEG, in its
    band's colour."""
    if "chromo" in hrf.dims:
        return [
            ({"chromo": "HbO"}, colour_of("hbo"), "HbO"),
            ({"chromo": "HbR"}, colour_of("hbr"), "HbR"),
        ]
    return [({}, colour_of("bands").get(name, colour_of("text")), name)]


def _draw(ax, mean, sd, colour, label, style="-", hatched=False, second=False):
    """One curve and its band. Where there is no band (a single block), the area
    between the curve and zero is tinted instead, so the curve still reads as a
    rise or a fall.

    second: the curve something is compared with, drawn lighter (a thinner, paler
    line and a fainter band), so the first stays the one the eye follows."""
    ax.plot(
        mean.reltime,
        mean,
        color=colour,
        lw=1.5 if second else 2,
        ls=style,
        alpha=0.8 if second else 1,
        label=label,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if bool(np.isnan(sd).all()):
        if not hatched:
            ax.fill_between(
                mean.reltime, 0, mean, color=colour, alpha=0.06 if second else 0.12, lw=0
            )
    elif hatched:
        # a pale colour rather than transparency, which PDF viewers ignore for hatches
        pale = 0.25 * np.array(to_rgb(colour)) + 0.75
        ax.fill_between(
            mean.reltime, mean - sd, mean + sd, facecolor="none", edgecolor=pale, hatch="//", lw=0
        )
    else:
        ax.fill_between(
            mean.reltime, mean - sd, mean + sd, color=colour, alpha=0.08 if second else 0.15, lw=0
        )


def _rows(data):
    """The dimension a stage has one row per (wavelength or chromophore), and its
    levels; EEG has neither, so one row."""
    dim = next((d for d in ("chromo", "wavelength") if d in data.dims), None)
    return dim, (data[dim].values if dim else [None])


def _unit(data) -> str:
    """The unit a stage is in, as an axis names it: µM, V, µV; none for optical density."""
    units = data.attrs.get("units")
    if units is None and hasattr(data, "pint"):
        units = data.pint.units
    units = "" if units is None else str(units)
    return UNIT_NAMES.get(units, units)


def _row_label(dim, level, unit: str) -> str:
    """A row's y label, with its unit: "HbO (µM)", "735 nm (V)", "735 nm", "µV". Without
    a unit no more than the wavelength: optical density has none, but neither has raw
    light from a SNIRF file without a dataUnit; the title names the stage."""
    if dim == "chromo":
        return f"{level} ({unit})" if unit else f"{level}"
    if dim == "wavelength":
        return f"{int(level)} nm ({unit})" if unit else f"{int(level)} nm"
    return unit


def _stage_figure(
    n_rows: int,
    n_cols: int,
    title: str,
    lines,
    row_in: float = 2.0,
    legend: bool = True,
    width: float | None = None,
):
    """Rows × columns of plain axes under a title top left with grey lines, as the
    response figures have it. The margins are in inches, so the title, the legend row
    and the time axis sit the same whatever the number of rows."""
    lines = [line for line in lines if line]
    top_in = 0.64 + 0.17 * len(lines) + (0.3 if legend else 0.08)
    bottom_in, gap_in = 0.55, 0.24
    width = width or FIGURE_SIZE[0]
    height = top_in + n_rows * row_in + (n_rows - 1) * gap_in + bottom_in
    left = 0.95 / width
    fig, axes = plt.subplots(n_rows, n_cols, sharex=True, squeeze=False, figsize=(width, height))
    fig.subplots_adjust(
        left=left,
        right=1 - 0.2 / width,
        top=1 - top_in / height,
        bottom=bottom_in / height,
        hspace=gap_in / row_in,
        wspace=0.16,
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=colour_of("grid"), lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    _header(fig, title, lines, height, left=left)
    return fig, axes


def _legend(ax, **options):
    """The legend in a row above the axes, left-aligned under the title's lines."""
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(labels),
        fontsize=8.5,
        frameon=False,
        borderaxespad=0.15,
        handlelength=1.8,
        columnspacing=1.6,
        **options,
    )
    for line in legend.get_lines():
        line.set_linewidth(max(line.get_linewidth(), 1.6))  # thin traces stay visible


def _shade(ax, blocks):
    """The blocks, grey behind the traces."""
    if blocks is not None:
        for _, block in blocks.iterrows():
            ax.axvspan(
                block.onset,
                block.onset + block.duration,
                color=colour_of("block"),
                alpha=0.13,
                lw=0,
            )


def _shaded(stim, shade):
    """(blocks to shade, the grey line saying which) for a stim table and `shade`."""
    if stim is None:
        return None, None
    blocks = stim if shade is None else stim[stim["trial_type"].isin(shade)]
    return blocks, f"grey: the blocks of {', '.join(shade)}" if shade else "grey: every block"


@themed
def plot_stage(
    data,
    title,
    stim=None,
    shade: list[str] | None = None,
    n_channels: int = 4,
    channels: list[str] | None = None,
    lines=(),
):
    """Plot a few channels of any stage: for fNIRS one row per wavelength (or per
    chromophore), the channels overlaid, each named in the legend; for EEG one row per
    channel, stacked as EEG is read (see _plot_stacked).

    stim: a stim table; its blocks are shaded grey.
    shade: the trial_types to shade, e.g. only the task blocks; all of them if unset.
    channels: the channels to plot; the first `n_channels` if unset.
    lines: grey lines under the title, e.g. the steps applied.
    """
    dim, levels = _rows(data)
    chans = [str(c) for c in (data.channel.values[:n_channels] if channels is None else channels)]
    blocks, grey = _shaded(stim, shade)
    lines = [*lines, grey]
    if dim is None:
        return _plot_stacked(data, chans, title, blocks, lines)

    unit = _unit(data)
    fig, axes = _stage_figure(len(levels), 1, title, lines, legend=len(chans) <= 8)
    for ax, level in zip(axes[:, 0], levels):
        trace = _plain(data.sel({dim: level}).sel(channel=chans))
        for k, channel in enumerate(chans):
            ax.plot(
                data.time,
                trace.sel(channel=channel),
                lw=0.7,
                label=channel,
                color=colour_of("methods")[k % len(colour_of("methods"))],
            )
        _shade(ax, blocks)
        ax.set_ylabel(_row_label(dim, level, unit))
    axes[-1, 0].set_xlabel("time (s)")
    if len(chans) <= 8:
        _legend(axes[0, 0])
    fig.align_ylabels(axes[:, 0])
    plt.show()


def _plot_stacked(data, chans: list[str], title: str, blocks=None, lines=()):
    """EEG channels one under the other, each in its own row, as EEG viewers show them.

    Each row is centred on its channel's median, as EEG viewers do: amplifiers store a
    large, arbitrary offset per electrode (often thousands of µV), which would otherwise
    push the traces out of their rows. All rows share one amplitude scale, so channels
    can be compared by eye; it fits the bulk of the signal (the 99.5th percentile), so a
    few large deflections, such as blinks, run off their row rather than flattening
    every other channel. Slow drift is not removed: that is filter()'s job.
    """
    traces = _plain(data.sel(channel=chans)).transpose("channel", "time").values
    traces = traces - np.nanmedian(traces, axis=1, keepdims=True)
    lim = 1.1 * float(np.nanpercentile(np.abs(traces), 99.5))
    unit = _unit(data)
    lines = [line for line in lines if line]
    lines.append(f"each row: one channel, ±{lim:.0f} {unit} around its median")

    top_in, bottom_in = 0.72 + 0.17 * len(lines), 0.55  # title and lines; time axis
    width, height = FIGURE_SIZE[0], 0.55 * len(chans) + top_in + bottom_in
    left = 0.95 / width
    fig, axes = plt.subplots(
        len(chans),
        1,
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=(width, height),
        gridspec_kw=dict(hspace=0.06),
    )
    axes = axes[:, 0]
    for ax, channel, trace in zip(axes, chans, traces):
        ax.plot(data.time, trace, lw=0.6, color=colour_of("trace"))
        _shade(ax, blocks)
        ax.axhline(0, color=colour_of("text"), lw=0.4, alpha=0.4)
        ax.set_ylabel(channel, rotation=0, ha="right", va="center", fontsize=9)
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        ax.grid(color=colour_of("grid"), lw=0.6, axis="x")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", length=0)
    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].tick_params(labelsize=9)
    axes[-1].set_xlabel("time (s)")
    fig.subplots_adjust(
        left=left, right=1 - 0.2 / width, top=1 - top_in / height, bottom=bottom_in / height
    )
    _header(fig, title, lines, height, left=left)
    plt.show()


@themed
def plot_compare(
    before,
    after,
    title,
    channel: str | None = None,
    stim=None,
    shade: list[str] | None = None,
    time: tuple | None = None,
    between=None,
    labels: tuple = ("before", "after"),
    lines=(),
    dropped_title: str | None = None,
    failing: dict | None = None,
    failing_label: str | None = None,
    failing_counts: dict | None = None,
) -> str | None:
    """One channel of a stage before and after a step, overlaid; one row per
    wavelength (or chromophore; one row for EEG). Returns the channel plotted.

    Channels the step dropped are listed. Without an explicit `channel`, the one
    the step changed most is shown; if it only dropped channels, the first of those
    is shown. A dropped channel has no "after": it is shown alone, as it was before.

    title: what is compared; the channel is added to it.
    stim / shade: blocks to shade grey, as in plot_stage.
    time: (start, end) in seconds, to zoom in.
    between: an intermediate state, drawn as a third curve, e.g. after the first of
        two steps. `labels` then names all three: (before, between, after).
    lines: grey lines under the title.
    dropped_title: the title where a dropped channel is shown.
    failing: {channel: [(start, end), ...]}, the windows a quality step judged bad; a dropped
        channel is then drawn black with its windows shaded red, named by `failing_label`.
    failing_counts: {channel: [(check, failing, of, max_fraction, when), ...]}: each column's
        heading says how many windows fail against the limit, and a dashed red line marks
        `when` the share passed it (None: it did not).
    """
    unit = _unit(before)
    b, a = (x.pint.dequantify() if hasattr(x, "pint") else x for x in (before, after))
    kept_channels = [str(c) for c in a.channel.values]
    dropped = [str(c) for c in b.channel.values if str(c) not in kept_channels]
    if dropped:
        print(f"{len(dropped)} channel(s) not kept: {', '.join(dropped)}")

    if channel is None:
        b_common, a_common = xr.align(b, a, join="inner")
        change = abs(a_common - b_common.transpose(*a_common.dims)).max(
            [d for d in a_common.dims if d != "channel"]
        )
        if float(change.max()) > 0:
            channel = str(change.idxmax().item())
        elif dropped:
            channel = dropped[0]
        else:
            print("no change")
            return None

    # one column per channel: (heading, [(data, label, style), ...])
    if channel in dropped:
        title = dropped_title or f"{title}  ·  channel {channel}, dropped"
        stim = None  # a few seconds of signal quality: the blocks say nothing
        marked = bool(failing)
        if marked and failing_label:
            lines = [*lines, failing_label]
        colour = colour_of("text") if marked else colour_of("dropped")
        columns = [
            (
                f"{channel}, dropped",
                [(b.sel(channel=channel), "dropped", dict(color=colour, lw=1.0))],
                channel,
            )
        ]
    else:
        title = f"{title}  ·  channel {channel}"
        states = [(b, dict(color=colour_of("before"), lw=0.8))]
        if between is not None:
            states.append(
                (
                    between.pint.dequantify() if hasattr(between, "pint") else between,
                    dict(color=colour_of("between"), lw=1.0),
                )
            )
        states.append((a, dict(color=colour_of("compare"), lw=1.1)))
        columns = [
            (
                None,
                [
                    (data.sel(channel=channel), label, style)
                    for (data, style), label in zip(states, labels)
                ],
                None,
            )
        ]

    dim, levels = _rows(b)
    blocks, grey = _shaded(stim, shade)
    fig, axes = _stage_figure(len(levels), len(columns), title, [*lines, grey])
    for col, (heading, traces, shown) in enumerate(columns):
        for row, level in enumerate(levels):
            ax = axes[row, col]
            for data, label, style in traces:
                trace = data.sel({dim: level}) if dim else data
                if time is not None:
                    trace = trace.sel(time=slice(*time))
                ax.plot(trace.time, trace, label=label, **style)
            _shade(ax, blocks)
            for start, end in (failing or {}).get(shown, []) if shown else []:
                ax.axvspan(start, end, color=colour_of("dropped"), alpha=0.18, lw=0)
            if col == 0:
                ax.set_ylabel(_row_label(dim, level, unit))
        counted = (failing_counts or {}).get(shown, []) if shown else []
        for _, _, _, _, when in counted:
            if when is not None and (time is None or time[0] <= when <= time[1]):
                for ax in axes[:, col]:
                    ax.axvline(when, color=colour_of("dropped"), lw=1.2, ls="--")
        if heading and counted:
            heading += "  ·  " + ";  ".join(
                f"{check}: {n} of {total} windows fail ({n / total:.0%}), limit {limit:.0%}"
                for check, n, total, limit, _ in counted
            )
        if heading:
            axes[0, col].set_title(heading, loc="left", fontsize=10, fontweight="semibold", pad=6)
        else:
            _legend(axes[0, col])
        axes[-1, col].set_xlabel("time (s)")
    if time is not None:
        axes[0, 0].set_xlim(*time)  # the shaded blocks would widen it again
    fig.align_ylabels(axes[:, 0])
    plt.show()
    return channel


@themed
def plot_compare_many(
    before,
    others,
    labels,
    title,
    channel: str | None = None,
    stim=None,
    shade: list[str] | None = None,
    time: tuple | None = None,
    lines=(),
    start: str = "before",
) -> str:
    """One channel before and in several pipelines, all on one graph per row; `start`
    labels the curve they all started from.

    channel: must be kept by all of them; by default the one the first of `others` changed
    most, among those all of them kept. Returns the channel plotted.
    """
    unit = _unit(before)
    before, others = _plain(before), [_plain(data) for data in others]
    common = [
        str(c)
        for c in before.channel.values
        if all(c in set(data.channel.values) for data in others)
    ]
    if not common:
        raise ValueError("no channel is kept by all of these: compare fewer at a time")
    if channel is None:
        first = others[0].sel(channel=common)
        change = abs(first - before.sel(channel=common).transpose(*first.dims)).max(
            [d for d in first.dims if d != "channel"]
        )
        channel = str(change.idxmax().item())
    elif channel not in common:
        raise ValueError(
            f"{channel} is not kept by all of these (the GLM keeps long channels "
            f"only); these are, e.g. {common[:3]}"
        )
    dim, levels = _rows(before)
    blocks, grey = _shaded(stim, shade)
    fig, axes = _stage_figure(
        len(levels), 1, f"{title}  ·  channel {channel}", [*lines, grey], row_in=2.3
    )
    traces = [(before, start, dict(color=colour_of("before"), lw=0.7))]
    traces += [
        (data, label, dict(color=colour, lw=1.5))
        for data, label, colour in zip(others, labels, colour_of("methods"))
    ]
    for row, level in enumerate(levels):
        ax = axes[row, 0]
        for data, label, style in traces:
            trace = data.sel(channel=channel)
            trace = trace.sel({dim: level}) if dim else trace
            if time is not None:
                trace = trace.sel(time=slice(*time))
            ax.plot(trace.time, trace, label=label, **style)
        _shade(ax, blocks)
        ax.axhline(0, color=colour_of("axis"), lw=0.5)
        ax.set_ylabel(_row_label(dim, level, unit))
    _legend(axes[0, 0])
    axes[-1, 0].set_xlabel("time (s)")
    if time is not None:
        axes[0, 0].set_xlim(*time)  # the shaded blocks would widen it again
    fig.align_ylabels(axes[:, 0])
    plt.show()
    return channel


@themed
def plot_activation_compare(a, b, labels: tuple, title: str, unit: str = "µM"):
    """Every channel's activation in two analyses, one against the other.

    a, b: one value per channel (e.g. fNIRSPro.activation, or EEGPro.activation in
    dB), drawn as a on the x axis and b on the y axis. On the diagonal the two agree;
    the correlation says how far they rank the channels alike, the median change how
    much the values move.
    """
    common = [c for c in b.channel.values if c in set(a.channel.values)]  # kept by both
    a, b = a.sel(channel=common), b.sel(channel=common)
    r = float(np.corrcoef(a, b)[0, 1])
    change = float(abs(b - a).median())
    size = float(abs(a).median())
    digits = 3 if unit == "µM" else 1

    width, height = 5.6, 5.9
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(
        left=0.95 / width, right=1 - 0.2 / width, top=1 - 1.05 / height, bottom=0.6 / height
    )
    ax.scatter(
        a, b, s=22, color=colour_of("compare"), alpha=0.8, edgecolor=colour_of("background"), lw=0.5
    )
    lim = 1.08 * float(max(abs(a).max(), abs(b).max()))
    ax.plot([-lim, lim], [-lim, lim], color=colour_of("axis"), lw=0.8)
    ax.axhline(0, color=colour_of("guide"), lw=0.5)
    ax.axvline(0, color=colour_of("guide"), lw=0.5)
    ax.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        aspect="equal",
        xlabel=f"{labels[0]}  ({unit})",
        ylabel=f"{labels[1]}  ({unit})",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=colour_of("grid"), lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    _header(
        fig,
        title,
        [
            "each dot one channel; on the line the two agree",
            f"r = {r:.2f} across {a.sizes['channel']} channels; median change "
            f"{change:.{digits}f} {unit} (median size {size:.{digits}f} {unit})",
        ],
        height,
        left=0.95 / width,
        fontsize=11,
    )
    plt.show()
    return r


@themed
def plot_spectrum(
    power,
    title: str,
    compare=None,
    labels: tuple = ("", ""),
    bands: tuple = (),
    unit: str = "µV²/Hz",
    lines=(),
):
    """Power spectra per condition, one colour each; `compare` dashed in the same
    colours, e.g. the same recording before a step.

    power, compare: (trial_type, freq) in µV²/Hz, e.g. EEGPro's spectrum averaged
        over segments and channels.
    labels: names (power, compare) in the legend.
    bands: ((name, (lo, hi)), ...) named along the top (by its Greek letter where a
        band is too narrow for its name), their edges fine lines, alpha shaded.
    unit: the power's unit, e.g. "(mV/m²)²/Hz" after a current source density.
    lines: grey lines under the title.
    """
    fig, axes = _stage_figure(
        1, 1, title, lines, row_in=3.4, legend=False, width=FIGURE_SIZE[0] * 0.65
    )
    ax = axes[0, 0]
    for i, condition in enumerate(power.trial_type.values):
        colour = colour_of("conditions")[i % len(colour_of("conditions"))]
        for data, style, label in [(power, "-", labels[0]), (compare, "--", labels[1])]:
            if data is None or condition not in data.trial_type.values:
                continue
            curve = data.sel(trial_type=condition)
            ax.semilogy(
                curve.freq,
                curve,
                color=colour,
                ls=style,
                lw=1.8 if style == "-" else 1.3,
                label=f"{condition}, {label}" if compare is not None else str(condition),
            )
    lo_f, hi_f = float(power.freq[0]), float(power.freq[-1])
    for name, (lo, hi) in bands:
        if lo >= hi_f:
            continue
        if name == "alpha":
            ax.axvspan(lo, hi, color=colour_of("block"), alpha=0.14, lw=0)
        for edge in (lo, hi):
            if lo_f < edge < hi_f:
                ax.axvline(edge, color=colour_of("guide"), lw=0.6)
        lo, hi = max(lo, lo_f), min(hi, hi_f)
        narrow = (hi - lo) / (hi_f - lo_f) < 0.08  # no room for the name
        ax.text(
            (lo + hi) / 2,
            0.985,
            GREEK.get(name, name) if narrow else name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.5,
            color=colour_of("label"),
        )
    ax.set(xlabel="frequency (Hz)", ylabel=f"power ({unit})", xlim=(lo_f, hi_f))
    ax.grid(False, axis="x")  # the bands' edges divide the x axis
    ax.legend(fontsize=8.5, loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.93))
    plt.show()
    return fig
