from dataclasses import dataclass

from optopro._cedalion import units


@dataclass(frozen=True)
class Params:
    """Processing parameters.

    Frozen because fNIRSPro keeps every stage it builds: a parameter changed after
    that could not invalidate results already computed from the old value, so it
    would silently do nothing.

    subject_age: drives the differential pathlength factor
    interpolate_max_gap_s, interpolate_max_fraction: fNIRSPro.interpolate fills
        unusable samples (missing, or at or below zero) where no stretch is longer than
        interpolate_max_gap_s seconds and they are at most interpolate_max_fraction of
        the channel; it drops the channel otherwise.
    min/max_short, min/max_long: source-detector distance bands, in metres
    """

    subject_age: int = 30
    interpolate_max_gap_s: float = 1.0
    interpolate_max_fraction: float = 0.05
    min_short: float = 0.005
    max_short: float = 0.01
    min_long: float = 0.02
    max_long: float = 0.04

    @property
    def short_range(self):
        return [self.min_short, self.max_short] * units.m

    @property
    def long_range(self):
        return [self.min_long, self.max_long] * units.m
