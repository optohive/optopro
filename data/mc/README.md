# Monte Carlo simulations

The light in the standard head (ICBM 152), simulated once so that the tutorials and tests
need no GPU. All belong to the cap of the finger-tapping recordings in [`../fnirs`](../fnirs), simulated with
two midline optodes (M2, M3) more than they use: every channel of the recordings is in them.

`motor_cortex_cap.sensitivity.nc.gz` is the Monte Carlo simulation of their cap
(`optopro.extras.sensitivity.head_sensitivity`, 10⁸ photons per light point and wavelength,
each of the three wavelengths with its own tissue properties), read by the experimental
tutorials (`tutorial_GroundTruth`, `tutorial_DOT`), so that they need no GPU. It is thinned out (values below 10⁻⁶ of
each channel's largest set to 0) and compressed, to about 2.6 MB. `SL16DL15.cross_section.npz` is one slice through the head
along that channel, at 850 nm, for `plot_cross_section` without a GPU.

`full_head.npz` and `full_head_shifted.npz` are the Monte Carlo simulations of
`tutorial_LayoutDesign.ipynb` (`optopro.extras.layout.simulate_positions`, 5·10⁷ photons per
position, 850 nm): 410 candidate positions about 15 mm apart over the whole head, with the brain
sensitivity of every pair up to 45 mm apart (6353 pairs), thinned (values below 10⁻³ of each
pair's largest set to 0) to about 20 MB each. The second is the same with every position 6 mm
towards the nose, the head a layout is tested on.

`cap_grid.npz` and `cap_grid_shifted.npz` are the same for OptoHive's 66 cap positions
(`layout.cap_grid`, named L1 to R31 and M1 to M4): the 16 optodes of the Motor Cortex cap (the
recordings fill 14 of them, all but M2 and M3) where
the brain maps put them (kind `today`), the other 50 estimated from the cap's layout diagram,
fitted onto the head by those 16 (kind `cap`). `layout.load` reads them with the candidates
as one simulation.

The simulation is computed on the ICBM 152 head; see
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
