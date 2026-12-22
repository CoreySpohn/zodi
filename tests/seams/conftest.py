"""Collect each seam file only when its optional stack is installed.

A file whose stack is missing is dropped from collection rather than skipped,
because the quick tier fails on any skip. ``test_host_pin_values.py`` needs
neither host and always runs.

Running the host files needs, beyond the packages:

- EXOSIMS (tested at 3.7.0alpha, which carries the v3.6.6 convention of a
  1 AU exozodi value with no luminosity dependence), with ``synphot`` 1.7.0.
  EXOSIMS builds its Vega and Johnson V zero point from the public Synphot
  reference files (the Vega spectrum and the Johnson V bandpass); those must
  be in the Synphot cache (``PYSYN_CDBS``) before an offline run, because the
  module cache the tests create does not hold them.
- pyEDITH (tested at 1.7.2), in an environment where its ``yippy`` and
  ``hwoutils`` imports resolve together.

The hosts are not installed by CI, so these files run on a developer
machine only; the host-free file is the CI half.
"""

from importlib.util import find_spec


def _installed(*names):
    return all(find_spec(name) is not None for name in names)


collect_ignore = []
if not _installed("jax", "skyscapes", "optixstuff", "orbix"):
    collect_ignore.append("test_skyscapes_precision.py")
if not _installed("EXOSIMS", "synphot"):
    collect_ignore += ["test_exosims_pins.py", "test_exosims_color_host.py"]
if not _installed("pyEDITH"):
    collect_ignore.append("test_pyedith_pins.py")
