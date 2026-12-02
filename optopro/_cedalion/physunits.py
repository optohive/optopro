"""Builds on pint_xarray's unit registry."""
import importlib.util
import warnings

import pint_xarray

# The registry is shared with the cedalion package, if that is installed too, and pint
# refuses a second definition of the same alias: let cedalion make its definitions first,
# so that importing it next to optopro works in either order. Both then register the
# same xarray accessors, which is harmless.
if importlib.util.find_spec("cedalion") is not None:
    warnings.filterwarnings("ignore", message="registration of accessor")
    try:
        import cedalion  # noqa: F401
    except Exception:
        pass

units = pint_xarray.unit_registry
Quantity = units.Quantity

# Aliases that we want to provide. FIXME: maybe a definition file is more convenient?
if "ADU" not in units:
    units.define("@alias deg = o")
    units.define("@alias degC = oC")
    units.define("@alias ohm = Ohm")

    # FIXME temporarily define ADU unit in WINGS snirf datasets to avoid an error
    units.define("ADU = 1")
