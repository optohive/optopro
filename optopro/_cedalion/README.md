# The included part of cedalion

The modules of [cedalion](https://github.com/ibs-lab/cedalion) 25.1.0 (MIT, see
THIRD_PARTY_NOTICES.md) that optopro uses. They are here because the cedalion package
pins some 35 scientific packages to exact versions, so that `pip install` would downgrade
them in an environment that already has them.

They are unchanged except for their import lines (`sim/synthetic_hrf.py` holds one function of
cedalion's file of that name, `build_spatial_activation`), which point here, the name of the data
package in `data/__init__.py`, and `physunits.py`, which lets the cedalion package be
imported next to optopro.
