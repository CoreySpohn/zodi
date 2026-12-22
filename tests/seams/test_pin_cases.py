"""Case inputs and an independent reference for the host seam pins.

Shared by ``test_host_pin_values.py`` (no host needed) and the two host
comparison files, so the three suites cover the same argument tuples. NumPy,
SciPy and hwoutils constants only: no JAX, no host code, no zodi.

The reference below is a second, independent typing of the Leinert et al.
(1998) numbers the pins need: the Table 19 ordinates (wavelength and
radiance), the 135 degree row of Table 17, and four Table 17 cells. Table 19
readings use ``scipy.interpolate.interp1d`` in log10-log10 (the call both
host codes make for their splines, and the piecewise-linear reading for the
default). Position readings use ``numpy.interp`` or the bilinear and
triangulated blends written out below. The photon conversion uses the Planck
constant and speed of light from hwoutils and the steradian-to-arcsec2 factor
from hwoutils.
"""

import numpy as np
import pytest
from hwoutils import constants as const
from scipy.interpolate import interp1d

# Leinert et al. (1998) Table 19 at the reference geometry (wavelength in um,
# radiance in W m-2 sr-1 um-1).
TABLE19_UM = np.array(
    [
        0.2,
        0.3,
        0.4,
        0.5,
        0.7,
        0.9,
        1.0,
        1.2,
        2.2,
        3.5,
        4.8,
        12.0,
        25.0,
        60.0,
        100.0,
        140.0,
    ]
)
TABLE19_W = np.array(
    [2.5e-8, 5.3e-7, 2.2e-6, 2.6e-6, 2.0e-6, 1.3e-6, 1.2e-6, 8.1e-7,
     1.7e-7, 5.2e-8, 1.2e-7, 7.5e-7, 3.2e-7, 1.8e-8, 3.2e-9, 6.9e-10]
)  # fmt: skip

# Table 17 in units of 1e-8 W m-2 sr-1 um-1: the 135 degree longitude row by
# ecliptic latitude, and the (90, 0) reference cell.
TABLE17_UNIT = 1e-8
TABLE17_BETA = np.array(
    [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 45.0, 60.0, 75.0, 90.0]
)
TABLE17_ROW_135 = np.array(
    [179.0, 178.0, 166.0, 147.0, 134.0, 122.0, 110.0, 90.0, 77.0, 73.0, 77.0]
)
TABLE17_REFERENCE = 259.0

# Four-corner Table 17 cells, corners ordered (lon0 beta0, lon0 beta1,
# lon1 beta0, lon1 beta1), with the cell bounds and the point read.
CELL_100_52 = {
    "corners": (104.0, 86.0, 96.0, 82.0),
    "lon": (90.0, 105.0),
    "beta": (45.0, 60.0),
    "point": (100.0, 52.0),
}
CELL_CENTER = {
    "corners": (250.0, 166.0, 183.0, 134.0),
    "lon": (45.0, 60.0),
    "beta": (30.0, 45.0),
    "point": (52.5, 37.5),
}

# Johnson zero points as pyEDITH quotes them, ph s-1 cm-2 nm-1, by wavelength
# in nm. Each is asserted against the host in the pyEDITH file.
F0_PHOTONS_CM2 = {
    500.0: 12638.8367076876,
    550.0: 10374.9964895036,
    1000.0: 3814.8993028095356,
    1600.0: 1013.9871519470723,
}


def color(wavelength_nm, kind="linear"):
    """Table 19 power color relative to 500 nm, read with ``interp1d``."""
    read = interp1d(np.log10(TABLE19_UM), np.log10(TABLE19_W), kind=kind)
    value = 10.0 ** read(np.log10(np.asarray(wavelength_nm) / 1000.0))
    return value / 10.0 ** read(np.log10(0.5))


def _table19_w(wavelength_nm, kind):
    return color(wavelength_nm, kind) * 10.0 ** np.interp(
        np.log10(0.5), np.log10(TABLE19_UM), np.log10(TABLE19_W)
    )


def flux_ratio(beta, wavelength_nm, f0_m2, anchor, kind="linear"):
    """Local zodi flux ratio per arcsec2 at 135 degrees from the Sun.

    ``anchor="table17"`` multiplies the Table 17 value by the color;
    ``"table19"`` multiplies the Table 19 radiance by the position factor.
    """
    row = np.interp(beta, TABLE17_BETA, TABLE17_ROW_135)
    if anchor == "table17":
        power = row * TABLE17_UNIT * color(wavelength_nm, kind)
    else:
        power = _table19_w(wavelength_nm, kind) * row / TABLE17_REFERENCE
    photons = power * (wavelength_nm * const.nm2m) / (const.h * const.c)
    return photons / 1000.0 / const.rad2arcsec**2 / f0_m2


def f0_m2(wavelength_nm):
    """Johnson zero point in ph s-1 m-2 nm-1."""
    return F0_PHOTONS_CM2[wavelength_nm] * const.m22cm2


def bilinear(cell):
    """Table 17 bilinear read of a cell, W m-2 sr-1 um-1."""
    c00, c01, c10, c11 = cell["corners"]
    u, v = _fractions(cell)
    blend = (
        c00 * (1 - u) * (1 - v) + c01 * (1 - u) * v + c10 * u * (1 - v) + c11 * u * v
    )
    return blend * TABLE17_UNIT


def triangulated(cell):
    """Both linear-triangle reads of a cell, one per diagonal, W m-2 sr-1 um-1.

    A library triangulation of a rectangular grid may split a cell along
    either diagonal; the two values differ except on the diagonals.
    """
    c00, c01, c10, c11 = cell["corners"]
    u, v = _fractions(cell)
    if u >= v:
        main = c00 + u * (c10 - c00) + v * (c11 - c10)
    else:
        main = c00 + v * (c01 - c00) + u * (c11 - c01)
    if u + v <= 1:
        anti = c00 + u * (c10 - c00) + v * (c01 - c00)
    else:
        anti = c11 + (1 - u) * (c01 - c11) + (1 - v) * (c10 - c11)
    return main * TABLE17_UNIT, anti * TABLE17_UNIT


def _fractions(cell):
    (lon0, lon1), (b0, b1) = cell["lon"], cell["beta"]
    lon, beta = cell["point"]
    return (lon - lon0) / (lon1 - lon0), (beta - b0) / (b1 - b0)


def lindler2006(theta_deg):
    """Savransky et al. (2010) Eq. 16 polynomial, normalized to 1 at 0."""
    return (2.44 - 0.0403 * theta_deg + 0.000269 * theta_deg**2) / 2.44


def stark2014(theta_deg):
    """Stark et al. (2014) Eq. B4 latitudinal polynomial."""
    s = np.sin(np.deg2rad(theta_deg))
    return 1.02 - 0.566 * s - 0.884 * s**2 + 0.853 * s**3


def table17_latitudinal(theta_deg):
    """135 degree Table 17 row, linear in latitude, normalized to the ecliptic."""
    return np.interp(theta_deg, TABLE17_BETA, TABLE17_ROW_135) / TABLE17_ROW_135[0]


def exozodi_v_band(m_v_star, n_zodi=1.0):
    """Stark et al. (2014) V-band exozodi flux ratio at 1 AU (22 mag per zodi)."""
    return n_zodi * 10.0 ** (-0.4 * 22.0) * 10.0 ** (-0.4 * (m_v_star - 4.83))


# Table 19 color readings: (id, wavelength nm, interpolation keywords).
# ``{}`` leaves the public default (linear) in force.
COLOR_ROWS = [
    pytest.param(500.0, {}, id="color-500nm-default"),
    pytest.param(1000.0, {}, id="color-1000nm-default"),
    pytest.param(550.0, {}, id="color-550nm-default"),
    pytest.param(550.0, {"interpolation": "quadratic"}, id="color-550nm-quadratic"),
    pytest.param(550.0, {"interpolation": "cubic"}, id="color-550nm-cubic"),
    pytest.param(850.0, {"interpolation": "quadratic"}, id="color-850nm-quadratic"),
    pytest.param(1600.0, {"interpolation": "quadratic"}, id="color-1600nm-quadratic"),
]

# Local zodi through the Table 17 anchor at the (135, 30) degree node with a
# zero point of 1e8 ph s-1 m-2 nm-1, the geometry the EXOSIMS ``fZ`` pin uses.
# Tuples: wavelength nm, zodi keywords.
FZ_ROWS = [
    pytest.param(500.0, {}, id="fz-500nm-default"),
    pytest.param(565.0, {"interpolation": "quadratic"}, id="fz-565nm-quadratic"),
    pytest.param(565.0, {}, id="fz-565nm-default"),
    pytest.param(1000.0, {"interpolation": "cubic"}, id="fz-1000nm-cubic"),
]
FZ_F0_M2 = 1.0e8

# Local zodi through the Table 19 anchor, the pyEDITH convention. Tuples:
# ecliptic latitude deg, wavelength nm, zodi keywords. The shared reading
# keywords are passed on top of ``anchor="table19"``.
PYEDITH_ROWS = [
    pytest.param(30.0, 500.0, {}, id="30deg-500nm-default"),
    pytest.param(30.0, 1000.0, {}, id="30deg-1000nm-default"),
    pytest.param(30.0, 550.0, {}, id="30deg-550nm-default"),
    pytest.param(30.0, 550.0, {"interpolation": "cubic"}, id="30deg-550nm-cubic"),
    pytest.param(30.0, 1600.0, {"interpolation": "cubic"}, id="30deg-1600nm-cubic"),
    pytest.param(90.0, 500.0, {}, id="pole-500nm-default"),
    pytest.param(90.0, 550.0, {}, id="pole-550nm-default"),
    pytest.param(37.5, 500.0, {}, id="37.5deg-500nm-default"),
    pytest.param(52.5, 500.0, {}, id="52.5deg-500nm-default"),
    pytest.param(52.5, 1000.0, {}, id="52.5deg-1000nm-default"),
]

# Three-star exozodi set: absolute V magnitude, luminosity (solar), band
# color scale, 110 nm band, 3 zodi, planet-star distance (AU), inclination 60.
MV = np.array([3.5, 4.83, 6.2])
LUMINOSITY = np.array([2.5, 1.0, 0.4])
BAND_COLOR = np.array([0.8, 1.0, 1.3])
BANDWIDTH_NM = 110.0
DISTANCE_AU = np.array([1.2, 1.0, 0.7])
N_ZODI = 3.0
INCLINATION_DEG = 60.0
