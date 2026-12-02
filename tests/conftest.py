"""Shared fixtures: the test recordings, processed once per test run."""

import os
import warnings
from pathlib import Path

import pytest

os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def tapping():
    """The finger-tapping recording, through the quality checks and SCR."""
    from optopro import Params, fNIRSPro, read_snirf

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate().snr().cv().cardiac().sci().psp()
    return o.copy().filter("conc", (0.01, 0.5)).scr()


@pytest.fixture(scope="session")
def tapping_glm():
    """The finger-tapping recording through the quality checks, filtered as the design
    allows (suggest_filter), then SCR and the GLM on both hands."""
    from optopro import Params, fNIRSPro, read_snirf

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate().snr().cv().cardiac().sci().psp()
    tasks = ["Tap left", "Tap right"]
    return o.copy().filter("conc", o.suggest_filter(tasks)).scr().glm(tasks)


@pytest.fixture(scope="session")
def eyes():
    """The public EEG, eyes open then eyes closed, filtered, re-referenced and cleaned
    by ICA, as in tutorial_EEGPro."""
    import mne
    import pandas as pd

    from optopro import EEGParams, EEGPro, read_eeg

    mne.set_log_level("error")
    runs = [read_eeg(DATA / f"eeg/S001R0{i}.edf", preload=True, report=False) for i in (1, 2)]
    for run in runs:
        mne.datasets.eegbci.standardize(run)
    raw = mne.concatenate_raws([run.copy() for run in runs])
    open_s, closed_s = (run.times[-1] for run in runs)
    blocks = pd.DataFrame(
        {
            "onset": [0.0, open_s],
            "duration": [open_s, closed_s],
            "trial_type": ["eyes_open", "eyes_closed"],
        }
    )
    e = EEGPro(raw, stim=blocks, params=EEGParams(line_freq=60.0))
    e.filter((1, 45)).bad_channels().notch().reference()
    e.ica()
    return e
