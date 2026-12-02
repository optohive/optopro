"""What the app keeps on disk, in app_data/ (git-ignored): the measurements added in the browser,
and settings.json: the branches, the one edited, and each measurement's age and task blocks.
"""

import json
import os
import pickle
import shutil
import threading
from pathlib import Path

import streamlit as st

STORE = Path("app_data")  # in the folder the app runs from (in Docker: the clone)
SETTINGS = STORE / "settings.json"
CLONE = Path(__file__).parents[1]
EXAMPLES = [CLONE / "data/fnirs/finger_tapping_1.snirf"]  # the clone's: free to change
# what the example opens on: right-hand tapping and the channel over the left motor cortex that
# responds most clearly to it in PRESET_STEPS (HbO, t = 9.0, q < 0.001)
OPENS = {"task": "Tap right", "channel": "SL16DL12"}
# what a start without saved settings (app_data/ new) opens on, start_settings.json: one branch,
# A, the processing of tutorial_fNIRSPro (the quality checks, then the filter suggest_filter gives,
# SCR and the GLM) with TDDR after the checks
START = json.loads(Path(__file__).with_name("start_settings.json").read_text())
PRESET_STEPS = next(iter(START["branches"].values()))  # also what a new upload opens on


def read() -> dict:
    STORE.mkdir(exist_ok=True)
    settings = json.loads(SETTINGS.read_text() if SETTINGS.exists() else json.dumps(START))
    for branch in settings.get("branches", {}).values():  # one filter with a stage, as saved before
        if "filter" in branch:
            old = branch.pop("filter")
            branch[f"filter {old.pop('stage', 'conc')}"] = old
    return settings


def save(settings: dict, saved: dict):
    """Write the settings, if they changed: the next start begins where this one ended. Compared
    as written: a branch's steps in another order are a change (dicts alone compare equal)."""
    if json.dumps(settings) != json.dumps(saved):
        SETTINGS.write_text(json.dumps(settings, indent=1))


def add(uploads):
    """Keep the uploaded measurements. One already here under its name stays as it is, so what
    was computed from it stays true; another file under that name is said, not taken. Returns
    the names newly added."""
    new = []
    checked = st.session_state.setdefault("added", set())
    for upload in uploads or []:
        if upload.file_id in checked:  # once: a big file is not read again on every click
            continue
        checked.add(upload.file_id)
        path = STORE / Path(upload.name).name  # the name only, never a path from the browser
        if path.name in [e.name for e in EXAMPLES]:
            st.warning(f"{path.name} is an example's name: rename it to add it.")
        elif not path.exists():
            path.write_bytes(upload.getvalue())
            new.append(path.name)
        elif path.read_bytes() != upload.getvalue():
            st.warning(f"{path.name} is already here, with other content: rename it to add it.")
    return new


def measurements() -> list[Path]:
    """The measurements added here, then the examples (one here under an example's name: left
    out, add() takes none)."""
    names = [e.name for e in EXAMPLES]
    return [p for p in sorted(STORE.glob("*.snirf")) if p.name not in names] + EXAMPLES


def named(path: Path) -> str:
    return path.name + (" (example)" if path in EXAMPLES else "")


def _group(value) -> dict:
    """A group made here as saved: {"members": [...], "steps": {...}}; saved before steps were a
    group's own, a list of measurements (then PRESET_STEPS)."""
    return value if isinstance(value, dict) else {"members": value}


def groups(settings: dict) -> dict:
    """The groups made here, {name: their measurements} (settings["groups"], measurement names),
    each of whose measurements is still here."""
    here = {p.name: p for p in measurements()}
    return {
        name: [here[m] for m in _group(g)["members"] if m in here]
        for name, g in settings.get("groups", {}).items()
    }


def group_steps(settings: dict, name: str) -> dict:
    """A group's own steps, the same for every measurement in it and apart from the measurements'
    branches: those it was given (saved before groups had their own: PRESET_STEPS)."""
    return _group(settings.get("groups", {}).get(name, [])).get("steps", PRESET_STEPS)


def add_group(name: str, members: list[str], steps: dict = PRESET_STEPS):
    """Keep a group made here: its name, its measurements (at least two) by name, and its own
    copy of `steps` (a branch's, as it is now: changing the branch later leaves the group)."""
    name = name.strip()
    if not name or len(members) < 2:
        raise ValueError("A group needs a name of its own and at least two measurements.")
    settings = read()
    settings.setdefault("groups", {})[name] = {"members": list(members), "steps": dict(steps)}
    SETTINGS.write_text(json.dumps(settings, indent=1))


def set_group_steps(name: str, steps: dict):
    """Give a group made here other steps (a copy); its measurements' branches stay as they are."""
    settings = read()
    group = _group(settings["groups"][name])
    settings["groups"][name] = {**group, "steps": dict(steps)}
    SETTINGS.write_text(json.dumps(settings, indent=1))


def delete_group(name: str):
    """Delete a group, and its results; its measurements stay."""
    settings = read()
    settings.get("groups", {}).pop(name, None)
    SETTINGS.write_text(json.dumps(settings, indent=1))
    release(f"group {name}")


def delete(path: Path):
    """Delete a measurement added here (never an example), its age and task blocks, and its place
    in groups (a group left with one measurement goes), and its results."""
    if path.parent.resolve() != STORE.resolve():  # an example, or not one of ours
        raise ValueError(f"{path.name} was not added here: only those can be deleted.")
    path.unlink(missing_ok=True)
    shutil.rmtree(RESULTS / path.name, ignore_errors=True)
    settings = read()
    settings.get("measurements", {}).pop(path.name, None)
    for name, group in list(settings.get("groups", {}).items()):  # left with two at least
        group = _group(group)
        members = [m for m in group["members"] if m != path.name]
        if len(members) < 2:
            settings["groups"].pop(name)
        else:
            settings["groups"][name] = {**group, "members": members}
    SETTINGS.write_text(json.dumps(settings, indent=1))


def sensitivity_maps() -> list[str]:
    """The Monte Carlo sensitivity maps scr(sensitivity=) can take: the clone's (data/mc), then
    those added here."""
    found = [*(CLONE / "data/mc").glob("*.nc*"), *STORE.glob("*.nc"), *STORE.glob("*.nc.gz")]
    # relative to the folder the app runs from, so the saved settings hold wherever it runs
    return [os.path.relpath(p) for p in sorted(found)]


def add_sensitivity(upload):
    """Keep an uploaded sensitivity map, if it is one: a netCDF file that loads as optopro's
    Monte Carlo sensitivity (channel x vertex x wavelength, from head_sensitivity). Anything
    else is said and not kept."""
    from optopro.extras.sensitivity import _load_sensitivity

    path = STORE / Path(upload.name).name  # the name only, never a path from the browser
    if path.exists():
        return
    path.write_bytes(upload.getvalue())
    try:
        dims = set(_load_sensitivity(path).dims)
    except Exception:
        dims = set()
    if dims != {"channel", "vertex", "wavelength"}:
        path.unlink()
        st.error(
            f"{upload.name} is not a sensitivity map: one is made by"
            " optopro.extras.sensitivity.head_sensitivity (channel x vertex x wavelength)."
        )


RESULTS = STORE / "results"  # per measurement, what its branches and groups use now
for _old in RESULTS.glob("*.pickle"):  # kept before, all in one place: computed again
    _old.unlink(missing_ok=True)


def _file(measurement: str, key: str) -> Path:
    return RESULTS / measurement / f"{key}.pickle"


def has(measurement: str, key: str) -> bool:
    return _file(measurement, key).exists()


def kept(measurement: str, key: str):
    """A result of `measurement` kept under `key`, or None."""
    path = _file(measurement, key)
    if not path.exists():
        return None
    try:
        return pickle.loads(path.read_bytes())  # only what keep() wrote
    except Exception:  # unreadable (e.g. from another version of a library): computed again
        path.unlink(missing_ok=True)
        return None


def keep(measurement: str, key: str, value) -> bool:
    """Keep `value` under `key` in the measurement's folder (written whole, then renamed, so a
    half-written file is never read); claim() then decides how long. False if it cannot be kept
    (e.g. a full disk): that only costs time, the result is computed again."""
    try:
        data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        _file(measurement, key).parent.mkdir(parents=True, exist_ok=True)
        part = _file(measurement, key).with_suffix(".part")
        part.write_bytes(data)
        part.replace(_file(measurement, key))
    except Exception:
        return False
    return True


# one change of the slots at a time: the page's sessions and preload.py's thread change them alike,
# and two at once would lose one's slot, and with it delete the results it uses
SLOTS = threading.Lock()


def _slots(folder: Path) -> dict:
    """Which slot uses which of the folder's results; none if the index cannot be read."""
    try:
        return json.loads((folder / "slots.json").read_text())
    except (OSError, ValueError):
        return {}


def _tidy(folder: Path, slots: dict):
    """Write which slot uses which results (whole, then renamed: never read half-written), and
    delete the results none uses."""
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / "slots.json.part"
    part.write_text(json.dumps(slots, indent=1))
    part.replace(folder / "slots.json")
    used = {k for keys in slots.values() for k in keys}
    for path in folder.glob("*.pickle"):
        if path.stem not in used:
            path.unlink(missing_ok=True)


def claim(measurement: str, slot: str, keys: list):
    """What `slot` (a branch, "branch A", or a group, "group controls") uses of the measurement's
    results now: what it used before and no other slot uses is deleted, so a branch computed
    anew replaces its old results instead of adding to them."""
    folder = RESULTS / measurement
    with SLOTS:
        _tidy(folder, {**_slots(folder), slot: list(keys)})


def release(slot: str):
    """A branch or group deleted: its results go, in every measurement (others' stay)."""
    with SLOTS:
        for folder in RESULTS.glob("*/"):
            slots = _slots(folder)
            if slots.pop(slot, None) is not None:
                _tidy(folder, slots)
