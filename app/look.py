"""How the app looks: its style, the grey boxes it opens with, the status line, and a figure on
the page. Imports nothing slow: app.py lays the page out with it before optopro loads.
"""

import html
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

KEEP_SCROLL = st.components.v2.component(  # the page keeps its height while the app reruns
    "keep_scroll", js=Path(__file__).with_name("keep_scroll.js").read_text(), isolate_styles=False
)

STYLE = """<style>
/* Streamlit's running sign (sports figures, top right): a plain grey circle, and only until the
   status line is there (the first seconds of a start) */
[data-testid=stStatusWidgetRunningIcon] {background: none !important; width: 1rem; height: 1rem;
  border: 2px solid rgba(0, 0, 0, 0.12); border-top-color: rgba(0, 0, 0, 0.5); border-radius: 50%;
  animation: spin 0.8s linear infinite}
[data-testid=stStatusWidgetRunningIcon] > * {display: none}
[data-testid=stApp]:has(.st-key-status) [data-testid=stStatusWidget] {visibility: hidden}

/* the status line in the top panel: always as high, so nothing moves; its circle turns from the
   start of a computation to its end (after half a second: a quick change shows none), the step
   computed beside it, with the seconds since it began (working) */
.st-key-status {min-height: 1.6rem; position: relative; padding-left: 1.3rem; justify-content: center}
.st-key-status::before {content: ''; position: absolute; left: 0; top: calc(50% - 0.45rem + 1px);
  width: 0.9rem; height: 0.9rem; box-sizing: border-box; border-radius: 50%;
  border: 1.5px solid rgba(0, 0, 0, 0.1); border-top-color: rgba(0, 0, 0, 0.55);
  opacity: 0; visibility: hidden}
[data-test-script-state=running] .st-key-status::before {visibility: visible;
  animation: appear 0.2s 0.5s forwards, spin 0.8s linear infinite}
.st-key-status .working {font-size: 0.875rem; color: rgba(0, 0, 0, 0.6); opacity: 0;
  animation: appear 0.2s forwards}
/* the seconds, counted by the browser from the delay working() gives: the time already taken */
/* the integer type, its angle brackets escaped: st.html drops a style holding what looks like a
   tag */
@property --seconds {syntax: '\\3c integer\\3e'; inherits: false; initial-value: 0}
.st-key-status .clock {counter-reset: seconds var(--seconds); animation: tick 86400s linear forwards}
.st-key-status .clock::after {content: "(" counter(seconds) " s)"}
@keyframes tick {to {--seconds: 86400}}

/* grey shimmering boxes: where a part will be (when the app opens), and over what is out of
   date while it computes (after half a second); not over the top panel's controls */
.placeholder, [data-stale=true]::after {border-radius: 0.5rem; background: linear-gradient(90deg,
  rgba(0, 0, 0, 0.06) 25%, rgba(0, 0, 0, 0.025) 50%, rgba(0, 0, 0, 0.06) 75%) 0 0 / 200% 100%,
  white; animation: shimmer 1.4s linear infinite}
[data-stale=true] {opacity: 1 !important; position: relative}
[data-stale=true]::after {content: ''; position: absolute; inset: 0; z-index: 5; opacity: 0;
  animation: appear 0.2s 0.5s forwards, shimmer 1.4s linear infinite}
.st-key-top [data-stale=true]::after {content: none}

/* the top and bottom panels, held at the top and the bottom of the window (on their wrappers: a
   panel alone is as high as its wrapper, so has no room to stick); white and grid: the light
   scheme's (optopro.constants.SCHEMES), the app is light only; the bottom one shown last (order),
   wherever app.py puts it, and not at all while it is empty (a branch stopped) */
[data-testid=stLayoutWrapper]:has(> .st-key-top) {position: sticky; top: 3.75rem; z-index: 990;
  padding: 0.4rem 0 0.6rem; background: white; border-bottom: 1px solid #ebebeb}
[data-testid=stLayoutWrapper]:has(> .st-key-bottom) {position: sticky; bottom: 0; z-index: 990; order: 1;
  padding: 0.5rem 0; background: white; border-top: 1px solid #ebebeb}
[data-testid=stLayoutWrapper]:has(> .st-key-bottom):not(:has(details)) {display: none}
/* the page at least as high as the window (6rem: its top padding), the bottom panel at its end: it
   stays at the window's bottom while a view is still on its way too (the page short) */
[data-testid=stMainBlockContainer] > [data-testid=stVerticalBlock] {min-height: calc(100vh - 6rem)}
[data-testid=stLayoutWrapper]:has(> .st-key-bottom) {margin-top: auto}

/* the views, shown by the stage chosen (4th: brain, 5th: blocks; aria-checked) the moment it is
   clicked, not when the rerun ends: the heads (app.py), drawn in every view, are flat and unseen
   outside brain (max-height: their width and size kept; -1rem: the gap they leave), so they are
   there at once;
   in amp, od and conc with the task choice, and brain hides the other views' content at once */
body:not(:has(.st-key-stage button:nth-of-type(4)[aria-checked=true])) .st-key-brainheads,
body:has(.st-key-stage button:is(:nth-of-type(1), :nth-of-type(2), :nth-of-type(3))[aria-checked=true])
  .st-key-brainview {max-height: 0; overflow: hidden; margin-top: -1rem; pointer-events: none}
body:not(:has(.st-key-stage button:nth-of-type(4)[aria-checked=true])) .st-key-brainheads,
body:not(:has(.st-key-stage button:nth-of-type(4)[aria-checked=true])) .st-key-brainheads *,
body:has(.st-key-stage button:is(:nth-of-type(1), :nth-of-type(2), :nth-of-type(3))[aria-checked=true])
  :is(.st-key-brainview, .st-key-brainview *) {visibility: hidden !important}

/* the measurements: a row each, the name left-aligned, cut with … when long (whole on hover in
   the top panel) */
[class*=st-key-measurement-] {flex-wrap: nowrap; align-items: center}
[class*=st-key-measurement-] > [data-testid=stElementContainer]:first-child {flex: 1 1 0;
  min-width: 0}
[class*=st-key-measurement-] > [data-testid=stElementContainer]:not(:first-child),
[class*=st-key-measurement-] [data-testid=stCaptionContainer] {flex: none; width: fit-content;
  margin-right: 0.5rem}
[class*=st-key-measurement-] button:not([data-testid=stPopoverButton]) {width: 100%;
  justify-content: flex-start; min-height: 0; padding: 0.15rem 0.5rem}
[class*=st-key-measurement-] button > div, [class*=st-key-measurement-] button > div > span
  {justify-content: flex-start; min-width: 0}
[class*=st-key-measurement-] button p, .st-key-measurement p {overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap}
[class*=st-key-measurement-] [data-testid=stPopoverButton] > div > div:last-child {display: none}
[class*=st-key-measurement-] [data-testid=stPopoverButton] {min-height: 0; padding: 0.15rem}

/* the branches as small chips */
[class*=st-key-chip] {padding: 0 0.2rem; gap: 0}
[class*=st-key-chip] button {min-height: 0; padding: 0 0.25rem}

@keyframes spin {to {transform: rotate(360deg)}}
@keyframes appear {to {opacity: 1}}
@keyframes shimmer {to {background-position: -200% 0, 0 0}}
"""
# a clean change of stage: every view has a place of its own (app.py: view-amp, ...), the ones
# not chosen hidden the moment another stage is clicked (aria-checked), so the old one never
# flashes; the one chosen fades in as it is chosen (a measurement changed redraws it in place).
# In STYLE's one <style>: st.html keeps only the first
VIEWS = {  # the stages, then the brain and the block-averaged curves, each with its symbol
    "amp": ":material/light_mode:",  # light intensity
    "od": ":material/opacity:",  # optical density
    "conc": ":material/bloodtype:",  # haemoglobin concentration
    "brain": ":material/neurology:",
    "blocks": ":material/stacked_line_chart:",
}
# the heads' rules above count the buttons (brain: the 4th, the stages before it)
assert list(VIEWS)[:4] == ["amp", "od", "conc", "brain"], "update STYLE's nth-of-type rules"
STYLE += (
    "".join(
        f"body:has(.st-key-stage button:nth-of-type({i})[aria-checked=true])"
        f" [class*=st-key-view-]:not(.st-key-view-{v}) {{display: none}}\n"
        f"body:has(.st-key-stage button:nth-of-type({i})[aria-checked=true]) .st-key-view-{v}"
        " {animation: fade-in 0.35s ease-in}\n"
        for i, v in enumerate(VIEWS, 1)
    )
    + """body:has(.st-key-stage button:nth-of-type(4)[aria-checked=true]) .st-key-brainheads
  {animation: fade-in 0.35s ease-in}
/* the measurements or the groups (the sidebar's switch): the other's page hidden the moment it is
   clicked, its top panel controls too; what comes back fades in (shown again, the animation starts
   anew) */
body:has(.st-key-lists button:nth-of-type(2)[aria-checked=true]) :is(.st-key-stage, .st-key-shown,
  .st-key-channel-choice, .st-key-stops, .st-key-kept, .st-key-notes, .st-key-brainview, [class*=st-key-view-], .st-key-bottom)
  {display: none}
body:has(.st-key-lists button:nth-of-type(1)[aria-checked=true]) :is([class*=st-key-group-task],
  [class*=st-key-group-channel], .st-key-group-settings, .st-key-groupview) {display: none}
:is(.st-key-groupview, .st-key-notes, .st-key-brainview) {animation: fade-in 0.35s ease-in}
/* a figure updated stays shown: Streamlit hides a plotly chart (visibility) until it has measured
   its width again, a blink on every change of channel; its width is the column's anyway */
.stPlotlyChart .js-plotly-plot {visibility: visible !important}
@keyframes fade-in {from {opacity: 0}}
</style>"""
)


def page():
    """The page's title, icon, name ("exploratory", at the sidebar's top) and style."""
    st.set_page_config("optopro", page_icon=":material/explore:", layout="wide")
    st.sidebar.markdown("## EXPLORATORY")
    st.html(STYLE)


def skeleton() -> SimpleNamespace:
    """The page's places, laid out before anything is computed: the sidebar's measurements and
    branches, the top panel's four controls and its status line, the content. On a session's
    first run each is a grey box until its part takes its place."""
    first = "opened" not in st.session_state
    st.session_state["opened"] = True

    def place(where, height: str):
        if (
            not first
        ):  # the part goes straight in: an empty slot first would collapse it for a moment
            return where
        spot = where.empty()
        spot.html(f'<div class="placeholder" style="height: {height}"></div>')
        return spot

    measurements = st.sidebar.container()
    branches = place(st.sidebar, "26rem")
    panel = st.container(key="top")
    # the measurement's (or group's) name above the stage, branches compared, channel (wider: its
    # labels are long); top: the name, the stage, the branches, the channel
    columns = panel.columns([9.5, 3, 4], vertical_alignment="bottom")
    name, stage = columns[0].container(), columns[0].container()
    top = [
        place(name, "1.6rem"),
        *[place(c, "4.95rem") for c in (stage, *columns[1:])],  # as high as the channel control
    ]
    status = panel.container(key="status", gap=None)
    # never empty: Streamlit leaves an empty container out, its height too
    status.html("<span></span>")
    with status:
        KEEP_SCROLL(key="keep scroll")
    content = place(st.container(), "32rem")
    return SimpleNamespace(
        measurements=measurements, branches=branches, top=top, status=status, content=content
    )


# what is being computed, since when (time.time()): kept across the page's reruns, as a click
# reruns the page while a step computes and the new run waits for that same computation
STARTED = {}


# significant (q < 0.05): magenta, apart from the chosen channel's blue, a region's green and
# the brain maps' purple-orange
SIGNIFICANT = "#d6249f"


@contextmanager
def working(status, text: str):
    """What the app computes, in the status line beside its circle, with the time it has taken
    so far, from its start: a rerun while it computes (a click) goes on counting, not from 0.
    Shown after half a second, so a step already computed shows nothing; the seconds tick in the
    browser (STYLE's clock)."""
    elapsed = time.time() - STARTED.setdefault(text, time.time())
    with status:
        line = st.empty()
    line.html(
        f'<div class="working" style="animation-delay: {max(0.0, 0.5 - elapsed):.2f}s">'
        f'{html.escape(text)} <span class="clock" style="animation-delay: -{elapsed:.1f}s">'
        "</span></div>"
    )
    try:
        yield
    finally:
        STARTED.pop(text, None)
        line.empty()


def figure(key, draw):
    """The figure `draw()` draws, as SVG: sharp at any size (Streamlit shrinks a PNG to 1460
    pixels). Drawn once per `key`, everything the figure shows, so a view seen before shows at
    once."""
    svg = _svg(key, draw)
    if svg:
        st.image(svg, width="stretch")


@st.cache_data(max_entries=256, show_spinner=False)
def _svg(key, _draw) -> str | None:  # _draw: not hashed, `key` stands for it
    import io

    import matplotlib.pyplot as plt  # here: slow to import, and look.py is imported first

    _draw()
    svg = io.StringIO()
    if plt.gcf().axes:
        plt.gcf().savefig(svg, format="svg", bbox_inches="tight")
    plt.close("all")
    return svg.getvalue()[svg.getvalue().index("<svg") :] if svg.getvalue() else None
