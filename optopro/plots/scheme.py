"""Light and dark figures. @themed gives a plot function the argument scheme="light" or
"dark"; while it draws, colour_of() reads that scheme's colours (constants.SCHEMES) and
matplotlib draws with its background, text and grid, and saves at FIGURE_DPI:

    o.plot_stage("conc", scheme="dark")

A plot function called by another one draws in the caller's scheme unless given its own.
"""

import contextvars
import functools
import inspect

import matplotlib.pyplot as plt

from ..constants import FIGURE_DPI, SCHEMES

_scheme = contextvars.ContextVar("scheme", default="light")


def colour_of(role: str):
    """The current scheme's colour for `role`, e.g. colour_of("hbo"); see constants.SCHEMES."""
    return SCHEMES[_scheme.get()][role]


def themed(plot):
    """Add scheme= ("light" or "dark") to a plot function: see the module's docstring."""

    @functools.wraps(plot)
    def drawn(*args, scheme: str | None = None, **kwargs):
        scheme = scheme or _scheme.get()
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}, not {scheme!r}")
        c = SCHEMES[scheme]
        style = {
            "savefig.dpi": FIGURE_DPI,
            "figure.facecolor": c["background"],
            "axes.facecolor": c["background"],
            "savefig.facecolor": c["background"],
            "legend.facecolor": c["background"],
            "legend.edgecolor": c["guide"],
            "text.color": c["text"],
            "axes.labelcolor": c["text"],
            "axes.titlecolor": c["text"],
            "axes.edgecolor": c["label"],
            "xtick.color": c["label"],
            "ytick.color": c["label"],
            "xtick.labelcolor": c["text"],
            "ytick.labelcolor": c["text"],
            "grid.color": c["grid"],
        }
        token = _scheme.set(scheme)
        try:
            with plt.rc_context(style):
                return plot(*args, **kwargs)
        finally:
            _scheme.reset(token)

    signature = inspect.signature(plot)
    keyword = inspect.Parameter("scheme", inspect.Parameter.KEYWORD_ONLY, default="light")
    parameters = list(signature.parameters.values())
    at = next((i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD), len(parameters))
    drawn.__signature__ = signature.replace(
        parameters=parameters[:at] + [keyword] + parameters[at:]
    )
    return drawn
