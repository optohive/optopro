# fNIRS test data

Recordings made with the OptoHive fNIRS device, used by the tutorials. Each is a SNIRF
file with the light intensity at three wavelengths (735, 810, 850 nm), the optode
positions, the device's backlight reading (`amp_02`) and its accelerometer, gyroscope and
temperature (`aux`).

## Finger tapping

One person's finger tapping, with OptoHive's Motor Cortex cap (14 optodes), used by every
tutorial and the tests' known results: `finger_tapping_1.snirf`. The subject is anonymous: the
file names them `sub-01` (`SubjectID`).

64 channels (48 long), 13.7 Hz, about 11 minutes. The blocks are in the SNIRF file
(`rec.stim`), already in the form `fNIRSPro` takes:

| block | count | length |
|---|---|---|
| `Rest` | 11 | 60 s at the start, then about 30 s after each tapping block |
| `Tap left` | 5 | 30 s |
| `Tap right` | 5 | 30 s |

Tapping with one hand activates the motor cortex of the opposite hemisphere, so left against
right tapping shows up as opposite signs over the left and right motor cortex.

Its cap's Monte Carlo simulations are in [`../mc`](../mc).

## License

These recordings are © 2026 OptoHive, licensed under the Creative Commons Attribution 4.0
International License (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/>: you may
share and adapt them for any purpose, if you credit OptoHive and indicate any changes.
The code of this repository is under its own license, see [LICENSE](../../LICENSE).
