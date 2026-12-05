"""Regenerate ``src/zodi/_table19_splines.py`` from SciPy.

The quadratic and cubic Table 19 readings are the ``kind="quadratic"`` and
``kind="cubic"`` interpolants of ``scipy.interpolate.interp1d`` in
log10-log10 space (default end conditions). SciPy is a dependency of this
script and of the tests only; the library ships the resulting piecewise
polynomial coefficients as static data.

Each segment is stored in its local fraction ``t = (x - x_i) / w_i`` so the
runtime evaluator reuses the cell-fraction machinery of the linear reading.

Run from the workspace root, then format the output with ruff:
    uv run python libraries/zodi/scripts/generate_table19_splines.py
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import PPoly, make_interp_spline

from zodi import tables

ORDERS = {"quadratic": 2, "cubic": 3}
OUT = Path(__file__).resolve().parents[1] / "src" / "zodi" / "_table19_splines.py"

HEADER = '''"""Precomputed Table 19 spline coefficients (generated; do not edit).

Regenerate with ``scripts/generate_table19_splines.py``. Each reading is
the SciPy ``interp1d`` interpolant of the given kind through the 16 Table 19
points in log10(wavelength / um) against log10(radiance), default end
conditions. Segment ``i`` spans ``BREAKS[i]`` to ``BREAKS[i + 1]`` and is
``sum_j COEFFS[j][i] * t**(order - j)`` with ``t = (x - BREAKS[i]) /
(BREAKS[i + 1] - BREAKS[i])``.
"""
'''


def fraction_form(order):
    """Return segment breakpoints and fraction-form coefficients."""
    x = np.log10(tables.TABLE19_WAVELENGTH_UM)
    y = np.log10(tables.TABLE19_RADIANCE_W_M2_SR_UM)
    # interp1d(kind="quadratic" or "cubic") builds exactly this spline.
    spline = make_interp_spline(x, y, k=order, check_finite=False)
    pp = PPoly.from_spline(spline)
    start, stop = order, len(spline.t) - order
    breaks = spline.t[start:stop]
    coeffs = pp.c[:, start : stop - 1]
    widths = np.diff(breaks)
    powers = np.arange(order, -1, -1)[:, None]
    return breaks, coeffs * widths[None, :] ** powers


def literal(name, values):
    """Format a numpy array as a nested tuple literal assigned to ``name``."""
    rows = np.atleast_2d(values)
    body = ",\n".join(
        "    (" + ", ".join(repr(float(v)) for v in row) + ",)" for row in rows
    )
    return f"{name} = (\n{body},\n)\n"


def main():
    """Write the generated module."""
    parts = [HEADER]
    for kind, order in ORDERS.items():
        breaks, coeffs = fraction_form(order)
        tag = kind.upper()
        parts.append(
            f"\n{tag}_BREAKS = (\n    "
            + ", ".join(repr(float(b)) for b in breaks)
            + ",\n)\n"
        )
        parts.append(literal(f"{tag}_COEFFS", coeffs))
    OUT.write_text("".join(parts))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
