"""The browser app (app/app.py) shows every view of the example recording without an error.
Skipped where Streamlit is not installed (the app's Docker image has it, the library not)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


EXAMPLE = APP.parents[1] / "data" / "fnirs" / "finger_tapping_1.snirf"


def opened(name: str = "finger_tapping_1.snirf") -> AppTest:
    """The app on a measurement, run once: by default the example, finger_tapping_1."""
    app = AppTest.from_file(str(APP), default_timeout=300)
    app.session_state["file"] = name
    return app.run()


def another(tmp_path, name: str, seed: int) -> Path:
    """The example as another person's recording, added here as `name`: a copy with 1 % noise
    of its own in the light, so a group of it and the example is not one recording twice."""
    import shutil

    import h5py
    import numpy as np

    path = tmp_path / "app_data" / name
    path.parent.mkdir(exist_ok=True)
    shutil.copy(EXAMPLE, path)
    with h5py.File(path, "r+") as f:
        light = f["nirs/data1/dataTimeSeries"]
        noise = np.random.default_rng(seed).standard_normal(light.shape)
        light[...] = light[...] * (1 + 0.01 * noise).astype(light.dtype)
    return path


def test_app_views(tmp_path, monkeypatch):
    """Branch A (the known results' steps) on the example, a long channel, each view in turn."""
    monkeypatch.chdir(tmp_path)  # its app_data/ here, not the clone's
    app = opened()
    assert not app.exception, app.exception
    figures = []  # the od view's figure for a channel, another, a region: each its own
    for choice in ("SL12DL13", "SR12DR13", "left central"):
        app.session_state["channel"] = choice
        app.session_state["stage"] = "od"
        figures.append(next(e for e in app.run().main if e.type == "plotly_chart").proto)
    assert len({str(f) for f in figures}) == 3
    app.session_state["channel"] = "SL12DL13"
    shows = {
        "amp": "plotly_chart",  # the channel, every check's windows, its motion
        "od": "plotly_chart",  # the choice as measured and in each branch, its motion below
        "conc": "plotly_chart",
        "blocks": "plotly_chart",  # the block averages, the motion averaged likewise
        "brain": "bidi_component",
    }
    for view, element in shows.items():  # each draws its figure, or the heads
        app.session_state["stage"] = view
        app.run()
        assert not app.exception, (view, app.exception)
        assert any(e.type == element for e in app.main), view
    app.session_state["stage"] = "blocks"  # HbR too, its curve and its test
    app.session_state["chromophore:finger_tapping_1.snirf"] = "HbR"
    app.run()
    assert not app.exception, app.exception
    assert any("HbR" in str(e.proto) for e in app.main if e.type == "plotly_chart")
    app.session_state["channel"] = "left central"  # a region: the mean of its channels
    for view, element in shows.items():
        app.session_state["stage"] = view
        app.run()
        assert not app.exception, (view, "region", app.exception)
    assert (tmp_path / "app_data" / "settings.json").exists()


def test_glm_branch_filter(tmp_path, monkeypatch):
    """A GLM branch's default filter is high-pass only: low-passed, the GLM's noise model loses
    the fast fluctuations and every t comes out near 0 (optopro then notes it)."""
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    steps = ["interpolate", "snr", "cv", "cardiac", "sci", "psp", "filter", "scr", "glm"]
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"branches": {"A": {s: {} for s in steps}}, "selected": "A"})
    )
    app = opened()
    assert not app.exception, app.exception
    assert not any("low-passed before the GLM" in c.value for c in app.caption)


def test_results_kept_on_disk(tmp_path, monkeypatch):
    """A change reruns only the steps from it on, while the app runs and after a restart (the
    steps before are kept in memory and on disk); a branch computed once is taken whole from
    disk on the next start; a branch computed anew replaces its results on disk."""
    import json

    import streamlit as st

    from optopro import fNIRSPro

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    branch = {s: {} for s in ["interpolate", "snr", "cv", "sci", "psp", "filter conc", "scr"]}
    branch["cv"] = {"threshold": 0.17}  # a recipe of its own: not in memory from another test
    settings = tmp_path / "app_data" / "settings.json"
    settings.write_text(json.dumps({"branches": {"A": branch}, "selected": "A"}))
    ran = []
    run = fNIRSPro.run

    def counted(self, recipe):
        ran.extend(step for step, _ in recipe)
        return run(self, recipe)

    monkeypatch.setattr(fNIRSPro, "run", counted)
    monkeypatch.syspath_prepend(str(APP.parent))
    import pipelines

    monkeypatch.setattr(pipelines, "SLOW_S", 0.0)  # every step on disk, however quick

    def start():
        ran.clear()
        app = opened()
        assert not app.exception, app.exception
        return app

    def kept():  # the measurement's results on disk
        return {p.name for p in (tmp_path / "app_data" / "results").rglob("*.pickle")}

    app = start()
    first = kept()
    assert ran and first  # in the measurement's folder (a step another test ran: in memory)
    for path in (tmp_path / "app_data" / "results").rglob("*.pickle"):
        path.unlink()  # deleted while still in memory (e.g. by another slot's tidying)
    assert not app.run().exception
    assert kept() == first  # written back by the next run
    next(n for n in app.sidebar.slider if n.key.endswith("sci:threshold")).set_value(0.6).run()
    ran.clear()
    next(b for b in app.sidebar.button if b.label == "Apply").click().run()
    assert ran == ["sci", "psp", "filter", "scr"]  # from the changed step on
    now = kept()  # the four steps from sci on replaced, not added
    assert len(now) == len(first) and len(first & now) == len(first) - 4
    st.cache_resource.clear()  # as after a restart: only the disk is left
    app = start()
    assert ran == []  # the branch taken whole from disk
    sci = next(n for n in app.sidebar.slider if n.key.endswith("sci:threshold"))
    sci.set_value(0.65).run()  # not 0.7, sci's default: that branch is on disk
    ran.clear()
    next(b for b in app.sidebar.button if b.label == "Apply").click().run()
    assert ran == ["sci", "psp", "filter", "scr"]  # the steps before the change: from disk
    steps = app.dataframe[-1].value  # the bottom panel: the branch's steps, as computed
    assert "threshold=0.6" in steps.to_string()  # sci's new threshold, the only one at 0.6


def test_step_settings(tmp_path, monkeypatch):
    """The sidebar's steps hold their settings: sci's threshold, a slider, saved with Apply and
    run (the amp view draws the channel without an error); "Take out" removes a step."""
    import json

    monkeypatch.chdir(tmp_path)
    app = opened()
    app.session_state["stage"] = "amp"
    app.run()
    assert not app.exception, app.exception
    threshold = next(n for n in app.sidebar.slider if n.key.endswith("sci:threshold"))
    assert threshold.value == 0.7  # sci's default
    threshold.set_value(0.9).run()
    next(b for b in app.sidebar.button if b.key.endswith("psp") and b.label == "Take out").click()
    app.run()
    next(b for b in app.sidebar.button if b.label == "Apply").click().run()
    assert not app.exception, app.exception
    saved = json.loads((tmp_path / "app_data" / "settings.json").read_text())["branches"]["A"]
    assert saved["sci"] == {"threshold": 0.9} and "psp" not in saved
    assert any(e.type == "plotly_chart" for e in app.main)


def test_step_order(tmp_path, monkeypatch):
    """The branch runs its steps in the sidebar's order: tddr moved before the quality checks is
    saved in that order with Apply, and the branch runs it so (the checks on the corrected light).
    A new step goes before the first one on a later stage; a step on amp or od after one on conc
    is refused."""
    import json
    import sys

    sys.path.insert(0, str(APP.parent))
    from pipelines import misplaced, placed

    assert list(placed({"snr": {}, "scr": {}}, "tddr", {})) == ["snr", "tddr", "scr"]
    assert misplaced(["snr", "tddr", "filter conc", "scr"]) is None
    assert "snr" in misplaced(["filter conc", "snr", "scr"])

    monkeypatch.chdir(tmp_path)
    app = opened()
    assert not app.exception, app.exception
    saved = json.loads((tmp_path / "app_data" / "settings.json").read_text())["branches"]["A"]
    order = [s for s in saved if s != "tddr"]  # branch A's tddr, moved
    order.insert(order.index("snr"), "tddr")  # 1. interpolate, 2. tddr (od), 3. snr (amp), ...
    app.session_state["order:A"] = {"from": list(saved), "order": order}
    app.run()
    next(b for b in app.sidebar.button if b.label == "Apply").click().run()
    assert not app.exception, app.exception
    saved = json.loads((tmp_path / "app_data" / "settings.json").read_text())["branches"]["A"]
    assert list(saved) == order
    steps = app.dataframe[-1].value.to_string()  # the bottom panel: the branch's steps, as run
    assert steps.index("tddr") < steps.index("snr ")


def test_stopped_branch(tmp_path, monkeypatch):
    """A branch that stops says why and what to do: tddr before interpolate on light the
    backlight correction took to zero or below stops at tddr, and the page and the dialog say
    to drag interpolate above it (the steps after it do not run until then)."""
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    # the example's backlight correction takes its light to zero or below
    branch = {"backlight_correction": {}, "tddr": {}, "psp": {}, "interpolate": {}, "scr": {}}
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"branches": {"A": branch}, "selected": "A"})
    )
    app = opened()
    assert not app.exception, app.exception
    said = " ".join(e.value for e in app.error)
    assert "stops at tddr" in said and "drag interpolate above tddr" in said
    app.session_state["stage"] = "amp"
    app.run()  # the dialog once only: a second run raises nothing
    assert not app.exception, app.exception
    # a check that drops every short channel: the page says to loosen it in the sidebar
    branch = {"interpolate": {}, "snr": {"threshold": 1000}, "scr": {}}
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"branches": {"A": branch}, "selected": "A"})
    )
    app = opened()
    said = " ".join(e.value for e in app.error)
    assert "stops at scr" in said and "loosen snr" in said and "o.sci(" not in said


def test_reorder_is_saved(tmp_path, monkeypatch):
    """A new order alone, nothing else changed, is saved with Apply (dicts in another order
    compare equal, so the settings are compared as written)."""
    import json

    monkeypatch.chdir(tmp_path)
    app = opened()
    saved = json.loads((tmp_path / "app_data" / "settings.json").read_text())["branches"]["A"]
    order = list(saved)
    order[0], order[1] = order[1], order[0]  # interpolate and snr swapped
    app.session_state["order:A"] = {"from": list(saved), "order": order}
    app.run()
    next(b for b in app.sidebar.button if b.label == "Apply").click().run()
    assert not app.exception, app.exception
    saved = json.loads((tmp_path / "app_data" / "settings.json").read_text())["branches"]["A"]
    assert list(saved) == order


def test_delete_measurement(tmp_path, monkeypatch):
    """A measurement added here is chosen with a click on its name and deleted with its age and
    task blocks; the example cannot be deleted, and is changed as any other."""
    import json
    import shutil

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    shutil.copy(EXAMPLE, tmp_path / "app_data" / "mine.snirf")
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"measurements": {"mine.snirf": {"age": 40, "tasks": ["Tap left"]}}})
    )
    app = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not app.exception, app.exception
    # it starts on the example, on its clearest channel and task
    assert app.session_state["file"] == "finger_tapping_1.snirf"
    assert app.session_state["channel"] == "SL16DL12"
    app.session_state["stage"] = "blocks"
    assert app.run().selectbox[0].value == "Tap right"
    next(b for b in app.sidebar.button if b.key == "open mine.snirf").click().run()
    assert app.session_state["file"] == "mine.snirf"
    assert not any(b.key == "delete finger_tapping_1.snirf" for b in app.sidebar.button)
    next(b for b in app.sidebar.button if b.key == "delete mine.snirf").click().run()
    assert not app.exception, app.exception
    assert not (tmp_path / "app_data" / "mine.snirf").exists()
    settings = json.loads((tmp_path / "app_data" / "settings.json").read_text())
    assert "mine.snirf" not in settings.get("measurements", {})
    assert app.session_state["file"] == "finger_tapping_1.snirf"
    # the example: its age, task blocks and steps to change, as any measurement's
    assert not app.sidebar.number_input[0].disabled and app.sidebar.number_input[0].value == 30
    blocks = next(m for m in app.sidebar.multiselect if m.label == "Task blocks")
    assert not blocks.disabled and blocks.value == ["Tap left", "Tap right"]
    assert any(b.label == "Apply" for b in app.sidebar.button)


def test_group(tmp_path, monkeypatch):
    """A group (the example and another recording): with none made, Groups says how to make
    one; then each one's block average and the mean at its channel, and optopro's group test of
    every channel; HbR too; back to a measurement."""
    import json

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP), default_timeout=600).run()
    app.session_state["lists"] = "Groups"  # none made yet
    assert not app.run().exception, app.exception
    assert any("No group yet" in i.value for i in app.info)
    another(tmp_path, "b.snirf", 1)
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"groups": {"pair": {"members": ["finger_tapping_1.snirf", "b.snirf"]}}})
    )
    app.session_state["group"] = "pair"  # the switch at Groups, as its click sets it
    app.run()
    assert app.session_state["lists"] == "Groups"
    assert not app.exception, app.exception
    figure = str(next(e for e in app.main if e.type == "plotly_chart").proto)
    assert all(n in figure for n in ("finger_tapping_1", "b", "mean"))
    table = app.dataframe[0].value
    assert "SL16DL12" in table.index and {"n", "t", "p", "q (FDR)"} <= set(table.columns)
    app.session_state["group chromo:pair"] = "HbR"
    assert not app.run().exception, app.exception
    assert "HbR" in str(next(e for e in app.main if e.type == "plotly_chart").proto)
    app.session_state["group"] = None  # the switch back at Measurements
    app.run()
    assert app.session_state["lists"] == "Measurements"
    next(b for b in app.sidebar.button if b.key == "open b.snirf").click().run()
    assert not app.exception and app.session_state["group"] is None


def test_style_kept(monkeypatch):
    """The page's style reaches it: st.html drops a style whose text holds what looks like a tag
    (e.g. a comment quoting "<integer>"), and with it every rule of the app."""
    import re

    monkeypatch.syspath_prepend(str(APP.parent))
    import look

    assert re.findall(r"<[^>]*>", look.STYLE) == ["<style>", "</style>"]


def test_crop_without_blocks(tmp_path, monkeypatch):
    """A branch cropped to where the task has no block: said, and every view still shows."""
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    branch = {"crop": {"start_s": 0.0, "end_s": 50.0}}  # within the rest before the first block
    branch |= {s: {} for s in ["interpolate", "filter conc", "scr"]}
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"branches": {"A": branch}, "selected": "A"})
    )
    app = opened()
    for view in ("conc", "amp", "od", "blocks", "brain"):
        app.session_state["stage"] = view
        assert not app.run().exception, (view, app.exception)
    assert any("keeps no" in c.value for c in app.caption)


def test_preload(tmp_path, monkeypatch):
    """preload.py fills what the page reads, called as the page calls it: after it, the
    example's blocks and brain open without computing a step, a block average or a test."""
    import streamlit as st

    from optopro import GroupPro, fNIRSPro

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(APP.parent))
    import pipelines
    import preload
    import store

    st.cache_data.clear()  # from nothing, not from what other tests left
    st.cache_resource.clear()
    settings = store.read()
    preload.measurement(store.EXAMPLES[0], settings)

    def refuse(*args, **kwargs):
        raise AssertionError("computed: preload.py missed it")

    for owner, name in [(fNIRSPro, "run"), (fNIRSPro, "statistics"), (fNIRSPro, "activation")]:
        monkeypatch.setattr(owner, name, refuse)
    monkeypatch.setattr(GroupPro, "statistics", refuse)
    monkeypatch.setattr(pipelines, "sides", refuse)
    app = opened("finger_tapping_1.snirf")
    for view in ("blocks", "brain"):
        app.session_state["stage"] = view
        assert not app.run().exception, (view, app.exception)
    # the picker marks what responds to Tap right against the baseline (q < 0.05) magenta: after
    # branch A's steps SL16DL12 does; the heads mark nothing
    styles = " ".join(str(e.proto) for e in app.get("html"))  # style only: Streamlit's event part
    assert "st-key-choose-SL16DL12" in styles, styles
    assert not any("magenta" in c.value and "µM" in c.value for c in app.caption)


def test_crop_branch(tmp_path, monkeypatch):
    """A branch cropped first (crop, at amp): its curves only over what it keeps, every view
    without an error."""
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app_data").mkdir()
    import base64

    import numpy as np

    branch = {"crop": {"start_s": 100.0, "end_s": 500.0}}
    branch |= {s: {} for s in ["interpolate", "sci", "filter conc", "scr"]}
    (tmp_path / "app_data" / "settings.json").write_text(
        json.dumps({"branches": {"A": branch}, "selected": "A"})
    )
    app = opened()
    for view in ("amp", "conc", "blocks", "brain"):
        app.session_state["stage"] = view
        assert not app.run().exception, (view, app.exception)
    app.session_state["stage"] = "amp"
    figure = next(e for e in app.run().main if e.type == "plotly_chart")
    curves = json.loads(figure.proto.spec)["data"]
    x = next(c for c in curves if c.get("name") == "branch A")["x"]  # plotly's binary form
    x = np.frombuffer(base64.b64decode(x["bdata"]), x["dtype"])
    assert 100 <= x.min() and x.max() <= 500
    shapes = json.loads(figure.proto.spec)["layout"]["shapes"]  # what crop left out, shaded
    assert any(s.get("label", {}).get("text") == "cropped" and s["x1"] <= 100.1 for s in shapes)


def test_make_group(tmp_path, monkeypatch):
    """A group made in the sidebar: a name, two measurements and its own steps (branch A's,
    copied); it opens, is compared with another group, and is deleted, its measurements kept; a
    measurement deleted leaves its groups (one left: gone)."""
    import json
    import shutil

    monkeypatch.chdir(tmp_path)
    another(tmp_path, "b.snirf", 1)
    another(tmp_path, "c.snirf", 2)
    settings = tmp_path / "app_data" / "settings.json"
    settings.write_text(
        json.dumps({"groups": {"other": {"members": ["finger_tapping_1.snirf", "c.snirf"]}}})
    )
    app = AppTest.from_file(str(APP), default_timeout=600)
    app.session_state["group"] = "other"  # Groups: the list with "New group"
    app.run()
    app.session_state["new group name"] = "mine"
    app.session_state["new group members"] = ["finger_tapping_1.snirf", "b.snirf"]
    next(b for b in app.sidebar.button if b.key == "make group").click().run()
    assert not app.exception, app.exception
    assert app.session_state["group"] == "mine"
    assert "SL16DL12" in app.dataframe[0].value.index
    saved = json.loads(settings.read_text())
    assert saved["groups"]["mine"]["members"] == ["finger_tapping_1.snirf", "b.snirf"]
    # its own steps, branch A's copied: alike for both, the measurements' branches untouched
    assert saved["groups"]["mine"]["steps"] == saved.get("branches", {}).get(
        "A", saved["groups"]["mine"]["steps"]
    )
    assert any(b.key == "group apply:mine" for b in app.main.button)  # taken anew from a branch
    app.session_state["group compare:mine"] = ["other"]  # compared, as branches are
    app.run()
    assert not app.exception, app.exception
    figure = str(next(e for e in app.main if e.type == "plotly_chart").proto)
    assert "mine" in figure and "other" in figure
    assert list(app.dataframe[1].value.index) == ["other against mine"]
    slots = tmp_path / "app_data" / "results" / "b.snirf" / "slots.json"
    assert "group mine" in json.loads(slots.read_text())  # its results, under its name
    next(b for b in app.sidebar.button if b.key == "delete group mine").click().run()
    assert "mine" not in json.loads(settings.read_text()).get("groups", {})
    assert "group mine" not in json.loads(slots.read_text())  # deleted with it

    monkeypatch.syspath_prepend(str(APP.parent))
    import store  # a measurement deleted: its groups keep two at least, else go

    for n in ("a", "d", "e"):
        shutil.copy(EXAMPLE, tmp_path / "app_data" / f"{n}.snirf")
    store.add_group("three", ["a.snirf", "d.snirf", "e.snirf"])
    store.add_group("two", ["a.snirf", "d.snirf"])
    store.delete(tmp_path / "app_data" / "a.snirf")
    left = json.loads(settings.read_text())["groups"]
    assert list(left) == ["other", "three"] and left["three"]["members"] == ["d.snirf", "e.snirf"]
