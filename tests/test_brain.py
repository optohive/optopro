"""The standard head, the regions on it, and a brain map rendered off screen."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pyvista

from optopro import REGIONS
from optopro.regions import electrode_positions

pyvista.OFF_SCREEN = True


def test_standard_head():
    """The 10-10 positions of ICBM152, in mm: Cz on top, C3 left of it, C4 right."""
    positions = electrode_positions()
    assert {"CZ", "C3", "C4", "OZ", "FPZ"} <= set(positions)
    assert positions["C3"][0] < positions["CZ"][0] < positions["C4"][0]
    assert positions["CZ"][2] > positions["OZ"][2]


def test_channel_regions(tapping):
    """Every region the montage reaches holds channels within 30 mm of its electrode."""
    table = tapping.channel_regions(REGIONS)
    assert "left central" in set(table["region"])
    assert (table["distance (mm)"].dropna() <= 30).all()


def test_plot_response(tapping):
    tapping.plot_response("left central", "Tap left", regions=REGIONS)
    figure = plt.gcf()
    image = next(a for a in figure.axes if a.images).images[0].get_array()
    assert np.asarray(image).std() > 0  # the brain was drawn, not blank
    plt.close("all")


def test_dark_figures(tapping):
    """scheme="dark": a stage, a comparison and a response with its brain map, each drawn on
    the dark background."""
    from matplotlib.colors import to_hex

    from optopro.constants import SCHEMES

    plt.close("all")
    channel = str(tapping.activation("Tap left").channel.values[0])
    tapping.plot_stage("conc", scheme="dark")
    tapping.plot_compare([tapping], channel=channel, scheme="dark")
    tapping.plot_response(channel, "Tap left", scheme="dark")
    figures = [plt.figure(n) for n in plt.get_fignums()]
    assert len(figures) == 3
    assert {to_hex(f.get_facecolor()) for f in figures} == {SCHEMES["dark"]["background"]}
    plt.close("all")
