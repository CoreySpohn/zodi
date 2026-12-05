"""Collect each seam file only when its optional stack is installed.

A file whose stack is missing is dropped from collection rather than skipped,
because the quick tier fails on any skip.
"""

from importlib.util import find_spec


def _installed(*names):
    return all(find_spec(name) is not None for name in names)


collect_ignore = []
if not _installed("jax", "skyscapes", "optixstuff", "orbix"):
    collect_ignore.append("test_skyscapes_precision.py")
if not _installed("EXOSIMS", "synphot"):
    collect_ignore.append("test_exosims_pins.py")
if not _installed("pyEDITH"):
    collect_ignore.append("test_pyedith_pins.py")
