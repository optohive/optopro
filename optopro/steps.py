"""What a pipeline did: its steps in order, and for each the function that did the work,
that library's installed version, and the parameters it ran with."""

import importlib.metadata

import pandas as pd


def version(package: str) -> str:
    """The installed version of `package`, or "?" if it cannot be found. cedalion is
    part of this package (optopro/_cedalion), so its version is the one included."""
    if package == "cedalion":
        return "25.1.0"
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "?"


def detail(function: str, libraries, **parameters) -> dict:
    """One step's record: the function that did the work, the libraries it comes from
    with their installed versions (e.g. "cedalion 25.1.0"), and its parameters."""
    libraries = [libraries] if isinstance(libraries, str) else list(libraries)
    return dict(
        function=function,
        library=", ".join(f"{name} {version(name)}" for name in libraries),
        parameters=", ".join(f"{key}={value}" for key, value in parameters.items()),
    )


class StepsTable(pd.DataFrame):
    """The table o.steps() returns: a pandas DataFrame, shown with every cell in full and
    left-aligned, since its function and parameter texts are long."""

    @property
    def _constructor(self):
        return StepsTable

    def _shown(self) -> pd.DataFrame:
        """The table as displayed: the step a column like the others, so all the column
        names sit on one row (a named index would get a row of its own)."""
        return pd.DataFrame(self).reset_index()

    def _repr_html_(self):  # Jupyter: a styled table, nothing cut
        return (
            self._shown()
            .style.hide(axis="index")
            .set_properties(**{"text-align": "left"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
            .to_html()
        )

    def __repr__(self):  # print(o.steps()) and the terminal
        with pd.option_context(
            "display.max_colwidth", None, "display.max_columns", None, "display.width", 1000
        ):
            shown = self._shown().astype(str)
            width = {c: max([len(c)] + [len(v) for v in shown[c]]) for c in shown}
            return shown.to_string(
                index=False,
                justify="left",
                formatters={c: (lambda v, w=w: f"{v:<{w}}") for c, w in width.items()},
            )


class Steps(list):
    """The applied steps, in order, as a list of their names, so these keep working:

        o.steps                  # ['backlight_correction', 'interpolate', 'snr', ...]
        "tddr" in o.steps

    Called, it gives a table of how each was done: its stage, the function that did the
    work, the library and its installed version, and the parameters:

        o.steps()
    """

    def __init__(self, names, rows):
        super().__init__(names)
        self._rows = rows

    def __call__(self) -> pd.DataFrame:
        table = StepsTable(self._rows)
        return table.set_index("step") if len(table) else table
