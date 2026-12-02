"""What every pipeline shares: steps that record themselves, the record of what was
applied (steps()), and the recipe to apply the same to another recording (run())."""

import copy
import functools
import inspect

from .steps import Steps, detail


def filter_name(arguments) -> str:
    """A filter step's name, for step(name=): its shape, the stage where the step names
    one, and the band, e.g. "band-pass conc 0.01-0.5 Hz" (fNIRS), "high-pass 1 Hz" (EEG)."""
    (fmin, fmax), stage = arguments["band"], arguments.get("stage")
    on = f"{stage} " if stage else ""
    if fmax == 0:  # fmax=0: no upper bound -> high-pass, single cutoff at fmin
        return f"high-pass {on}{fmin:g} Hz"
    if fmin == 0:  # fmin=0: no lower bound -> low-pass, which keeps the mean
        return f"low-pass {on}{fmax:g} Hz"
    return f"band-pass {on}{fmin:g}-{fmax:g} Hz"


def step(stage, uses, libraries, name=None):
    """Mark a method as a processing step of its pipeline.

    The method's body only does the step's work: it returns the new data for `stage`
    (or None where it keeps what it changed itself). The decorator does the rest:
    it skips a step already applied (and refuses it with other arguments), sets the
    stage, and records the call, so that
    o.steps() shows how it was done and o.recipe can repeat it.

    stage: the stage the step changes, e.g. "amp"; or a function of the call's
        arguments, for a step on any stage (filter).
    uses: the function doing the work, as o.steps() names it; or a function of the
        arguments, where they change it.
    libraries: the libraries it comes from, with their versions in o.steps().
    name: the step's name, a function of the arguments; the method's name if unset.
    """

    def wrap(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        def call(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            arguments = dict(list(bound.arguments.items())[1:])
            title = name(arguments) if name else method.__name__
            before = next((e for e in self._log if e["name"] == title), None)
            if before is not None:
                if repr(before["arguments"]) == repr(arguments):
                    print(f"{title} already applied; skipped")
                    return self
                was = ", ".join(
                    f"{k}={v!r}"
                    for k, v in before["arguments"].items()
                    if repr(v) != repr(arguments.get(k))
                )
                raise ValueError(
                    f"{title} was already applied with {was}, and a step is applied "
                    f"once. For other arguments start from the pipeline before it: a "
                    f"copy made earlier (o.copy()), or a new one"
                )
            target = stage(arguments) if callable(stage) else stage
            self._notes = {}
            result = method(self, **arguments)
            if result is not None:
                self._stepping = True  # so a stage's setter can tell a step from
                try:  # the user setting it directly
                    setattr(self, target, result)
                finally:
                    self._stepping = False
            self._log.append(
                dict(
                    name=title,
                    stage=target,
                    method=method.__name__,
                    arguments=arguments,
                    function=uses(arguments) if callable(uses) else uses,
                    libraries=libraries,
                    notes=self._notes,
                )
            )
            return self

        call.is_step = True
        call.uses = uses  # the function doing the work, as o.steps() names it
        call.stage = stage  # the stage it changes, or a function of the arguments (filter)
        return call

    return wrap


class Pipeline:
    """A recording and the steps applied to it, in order. Subclasses name their
    stages in STAGES; each step (see step) records itself in the log."""

    STAGES: tuple = ()

    def __init__(self):
        self._log = []  # the applied steps, as step() records them
        self._notes = {}  # what the step running now adds to its record
        self._shared = {}  # the same dict in every copy, e.g. for the head model
        self._stepping = False  # True while a step stores its result (see step)

    def _note(self, **notes):
        """Add to the running step's record what its arguments do not say, e.g. how
        many channels it used, or a default it resolved."""
        self._notes.update(notes)

    def _entries(self) -> list[dict]:
        """The log in the order the steps were applied."""
        return list(self._log)

    def _names(self) -> list[str]:
        return [e["name"] for e in self._entries()]

    def _conversions(self) -> dict:
        """{stage: row} of what builds each stage from the one before, for steps()."""
        return {}

    def _forget_after(self, stage: str):
        """Drop the steps on the stages after `stage`, which are recomputed without
        them, and say so."""
        later = self.STAGES[self.STAGES.index(stage) + 1 :]
        gone = [e["name"] for e in self._log if e["stage"] in later]
        if gone:
            print(f"{stage} changed, so {', '.join(later)} is recomputed without {', '.join(gone)}")
            self._log = [e for e in self._log if e["stage"] not in later]

    @property
    def steps(self) -> Steps:
        """The applied steps, in the order applied: a list of their names, and, called,
        o.steps(), a table of how each was done: its stage, the function that did the
        work, the library and its installed version, and the parameters; the conversion to
        a stage (e.g. "(optical density)") before the first step on it."""
        conversions, rows, reached = self._conversions(), [], 0

        def reach(stage: str):  # the conversions up to `stage`, each once
            nonlocal reached
            while reached < self.STAGES.index(stage):
                reached += 1
                s = self.STAGES[reached]
                if s in conversions:
                    rows.append(dict(step=f"({conversions[s][0]})", stage=s, **conversions[s][1]))

        for e in self._log:
            reach(e["stage"])
            rows.append(
                dict(
                    step=e["name"],
                    stage=e["stage"],
                    **detail(
                        e["function"], e["libraries"], **_shown({**e["arguments"], **e["notes"]})
                    ),
                )
            )
        reach(self.STAGES[-1])
        if len(self.STAGES) == 1:
            for row in rows:
                row.pop("stage")
        return Steps(self._names(), rows)

    @property
    def recipe(self) -> list[tuple[str, dict]]:
        """The steps applied, as the calls that applied them, in order: a list of
        (step, arguments), for run() on another recording:

            fNIRSPro(other_rec, o.params).run(o.recipe)
        """
        return [(e["method"], dict(e["arguments"])) for e in self._entries()]

    def run(self, recipe) -> "Pipeline":
        """Apply steps in order, from a recipe: a list of (step, arguments) pairs, or
        just step names, such as another pipeline's o.recipe:

            o = fNIRSPro(rec, PARAMS).run(["interpolate", "snr", "sci", "psp"])
            o.run([("filter", dict(stage="conc", band=(0.01, 0.5))), "scr"])
        """
        steps = [
            name for name in dir(type(self)) if getattr(getattr(type(self), name), "is_step", False)
        ]
        for entry in recipe:
            name, arguments = (entry, {}) if isinstance(entry, str) else entry
            if name not in steps:
                raise ValueError(
                    f"{name!r} is not a step of {type(self).__name__}; the "
                    f"steps are {', '.join(steps)}"
                )
            getattr(self, name)(**arguments)
        return self

    def copy(self):
        """An independent copy with the same steps applied, e.g. to compare methods.
        What is already computed is shared, not recomputed: no step changes data in
        place."""
        other = copy.copy(self)
        other._log = list(self._log)
        return other

    def _step_labels(self, other) -> tuple[list[str], list[str]]:
        """What differs between this pipeline and `other`: the steps only each has
        and, for a step both have, the arguments that differ, e.g. "tcca" against
        "no tcca", "threshold=0.7" against "threshold=0.5"."""

        def calls(pipeline):
            return {e["name"]: _shown(e["arguments"]) for e in pipeline._entries()}

        mine, theirs = calls(self), calls(other)

        def differing(a, b):
            out = []
            for name, arguments in a.items():
                if name not in b:
                    out.append(name)
                elif arguments != b[name]:
                    out += [
                        k if v is True else f"no {k}" if v is False else f"{k}={v}"
                        for k, v in arguments.items()
                        if b[name].get(k) != v
                    ]
            return out

        return differing(mine, theirs), differing(theirs, mine)


def _shown(arguments: dict) -> dict:
    """Arguments as o.steps() shows them: quantities short (5 s), objects by type."""
    shown = {}
    for key, value in arguments.items():
        if value is None:
            continue
        if hasattr(value, "units") and hasattr(value, "magnitude"):
            value = f"{value:~P}"
        elif not isinstance(value, (str, int, float, bool, tuple, list)):
            value = type(value).__name__
        shown[key] = value
    return shown
