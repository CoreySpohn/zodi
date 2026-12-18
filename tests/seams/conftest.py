"""Collect each seam when its optional stack is installed."""

from importlib.util import find_spec


def _missing(*names):
    return any(find_spec(name) is None for name in names)


collect_ignore = []
if _missing("jax", "skyscapes", "optixstuff", "orbix"):
    collect_ignore.append("test_skyscapes_precision.py")
if _missing("EXOSIMS", "synphot"):
    collect_ignore.append("test_exosims_color_host.py")
