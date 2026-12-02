"""EEGPro on the public test EEG: alpha rises with the eyes closed, most at the back."""

import pytest


def test_alpha_back_of_head(eyes):
    alpha = eyes.activation("eyes_closed", "alpha", baseline="eyes_open")
    back = [c for c in alpha.channel.values if c.startswith(("O", "PO"))]
    front = [c for c in alpha.channel.values if c.startswith(("Fp", "AF"))]
    assert float(alpha.sel(channel=back).mean()) > 8  # dB; ~11 in the tutorial
    assert float(alpha.sel(channel=back).mean()) > float(alpha.sel(channel=front).mean())


def test_alpha_significant_occipital(eyes):
    from optopro import REGIONS

    table = eyes.statistics("eyes_closed", compare="eyes_open", band="alpha", regions=REGIONS)
    assert table.index[0] == "occipital"
    assert table.loc["occipital", "q (FDR)"] < 0.001


def test_design_is_checked(eyes):
    """A block design's task given to an event-related method stops with a message."""
    with pytest.raises(ValueError):
        eyes.plot_erp("O1", "eyes_closed")


def test_rejection_reaches_trials():
    """rejection() called after the trials were first built still applies to them."""
    import mne
    import numpy as np

    from conftest import DATA
    from optopro import EEGParams, EEGPro, read_eeg

    raw = read_eeg(DATA / "eeg/S001R01.edf", preload=True, report=False)
    raw.set_annotations(mne.Annotations(np.arange(2, 58, 1.5), 0, "cue"))
    e = EEGPro(raw, params=EEGParams(line_freq=60.0))
    e.filter((1, 45))
    before = len(e.trials)
    e.rejection(k=1)
    assert len(e.trials) < before


def _session(dated: bool):
    """A made-up session of two tasks, each sending its triggers as ANT Neuro names them."""
    import mne
    import numpy as np

    raw = mne.io.RawArray(
        np.random.default_rng(0).normal(size=(2, 40000)) * 1e-6,
        mne.create_info(["Cz", "Pz"], 100.0, "eeg"),
        verbose="error",
    )
    if dated:
        raw.set_meas_date(1700000000)
    names = {
        "A": [(60, "Experiment_START"), (70, "BLOCK_START"), (110, "BLOCK_START")],
        # started twice, and its last rest never ends
        "B": [
            (200, "Experiment_START"),
            (210, "RS_START"),
            (240, "Experiment_START"),
            (250, "RS_START"),
            (280, "RS_END"),
            (300, "RS_START"),
        ],
    }
    onsets, descriptions = zip(
        *[
            (t, f"0/{event}###{stream}")
            for stream, triggers in names.items()
            for t, event in triggers
        ]
    )
    raw.set_annotations(mne.Annotations(onsets, 0.0, descriptions, orig_time=raw.info["meas_date"]))
    return raw


@pytest.mark.parametrize("dated", [True, False])
def test_split_tasks(dated):
    """A session is cut into its tasks, the triggers made blocks at the right times, with or
    without a measurement date (MNE keeps a cropped recording's annotations differently)."""
    from optopro import EEGPro, eeg_triggers, split_tasks

    raw = _session(dated)
    triggers = eeg_triggers(raw)
    assert list(triggers["event"][:2]) == ["Experiment_START", "BLOCK_START"]
    assert set(triggers["stream"]) == {"A", "B"}
    parts = split_tasks(
        raw, report=False, blocks={"BLOCK_START": ("task", 20.0), "RS_START": ("rest", "RS_END")}
    )
    assert list(parts) == ["A", "B"]
    a, b = EEGPro(parts["A"]).blocks, EEGPro(parts["B"]).blocks
    # A is cut 10 s before its first trigger (60 s), B before its first (200 s)
    assert a["onset"].round(2).tolist() == [20.0, 60.0] and set(a["trial_type"]) == {"task"}
    assert a["duration"].round(2).tolist() == [20.0, 10.0]  # cut where the task's part ends
    # B: the last run's blocks only; the rest without an end is left out
    assert b["onset"].round(2).tolist() == [60.0] and b["duration"].round(2).tolist() == [30.0]
    e = EEGPro(parts["A"])
    assert 14 <= len(e.epochs["task"]) <= 15  # 30 s of blocks in 2 s segments
    cropped = raw.copy().crop(50, 150)  # read back and set again: unmoved
    assert EEGPro(cropped).events["onset"].round(2).tolist() == [10.0, 20.0, 60.0]


def test_align_markers():
    """Anonymous EEG markers are matched to a task's triggers at their offset and drift."""
    import numpy as np

    from optopro.eeg.events import align

    rng = np.random.default_rng(1)
    triggers = np.sort(rng.uniform(0, 600, 40))
    markers = np.sort(
        np.concatenate(
            [triggers * (1 + 2e-5) + 123.4 + rng.normal(0, 0.002, 40), rng.uniform(0, 800, 15)]
        )
    )  # and others' markers
    found = align(triggers, markers)
    assert len(found) >= 38 and abs(found.offset - 123.4) < 0.05
    assert align(triggers, np.array([])) is None
