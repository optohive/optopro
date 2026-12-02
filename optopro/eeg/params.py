"""EEGParams: the EEG processing parameters, as Params is for fNIRS."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EEGParams:
    """Processing parameters. Frozen, like Params, because EEGPro keeps what it
    computes: a value changed afterwards could not reach it.

    line_freq: mains frequency, for notch() (50 Hz in Europe, 60 in America)
    montage: standard electrode positions for recordings without their own; None
        for none. See mne.channels.get_builtin_montages().
    segment_s: blocks are cut into segments this long (see EEGPro.epochs)
    trial_s: the window cut around each event, in s from it (see EEGPro.trials); the
        part before 0 is each trial's baseline
    fmin, fmax: the spectrum's range in Hz
    bands: the frequency bands activation and plot_response can name, in Hz
    """

    line_freq: float = 50.0
    montage: str | None = "standard_1020"
    segment_s: float = 2.0
    trial_s: tuple = (-0.5, 1.0)
    fmin: float = 1.0
    fmax: float = 45.0
    bands: tuple = (
        ("delta", (1, 4)),
        ("theta", (4, 8)),
        ("alpha", (8, 13)),
        ("beta", (13, 30)),
        ("gamma", (30, 45)),
    )

    def band(self, name: str) -> tuple[float, float]:
        bands = dict(self.bands)
        if name not in bands:
            raise ValueError(f"band must be one of {list(bands)}, not {name!r}")
        return bands[name]
