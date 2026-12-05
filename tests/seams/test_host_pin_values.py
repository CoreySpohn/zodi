"""Zodi's half of every host cross-check pin, asserted without either host.

The host seam files (``test_exosims_pins.py`` and ``test_pyedith_pins.py``)
compare zodi against EXOSIMS and pyEDITH and are dropped from collection when
the host is not installed. The values here are the zodi side of those pins
as literals, so a machine without the hosts (CI) still fails when zodi moves
off the number the host agreement was established at. Each literal was read
off zodi in float64 and shown, in the host files, to equal the host value
(equality pins) or to sit at the documented ratio (difference pins).

Labels used in the ids: ``color`` is the Table 19 wavelength color relative
to 500 nm in power units; ``t17`` is the Table 17 specific intensity at
500 nm; ``fbeta`` is the latitudinal factor; ``jez`` is the exozodi
reference intensity in photons per second per square meter per square
arcsecond; ``flux-ratio`` is the dimensionless surface brightness per square
arcsecond relative to a band zero point. ``f0`` values are zero points
quoted in photons per second per square centimeter per nanometer, as the
hosts quote them.
"""

import ineedvalidation as vv
import numpy as np
import pytest
from hwoutils.testing import ulps

import zodi

# Rounding operations allowed in either precision lane. Basis: floating-point.
# Each value takes two table reads, a base-ten logarithm and power, and a unit
# conversion. The largest error observed over every case below is 8.2
# roundings in float32 (numpy and JAX) and 0.53 in float64; the bound is five
# times the float32 maximum.
N_ROUNDINGS = 40

# V-band zero point of the F0 convention quoted by pyEDITH (Johnson V at
# 550 nm) and the zero points at the other wavelengths used below.
F0_550_PHOTONS_CM2 = 10374.9964895036
F0_500_PHOTONS_CM2 = 12638.8367076876
F0_1000_PHOTONS_CM2 = 3814.8993028095356
F0_V_EXOSIMS_PHOTONS_M2 = 100049145.6598009

_TO_M2 = 1.0e4

COLOR_CASES = [
    pytest.param("linear", 500.0, 1.0, id="color-500nm-linear"),
    pytest.param("linear", 1000.0, 0.4615384615384616, id="color-1000nm-linear"),
    pytest.param("linear", 550.0, 0.9283763085798264, id="color-550nm-linear"),
    pytest.param("quadratic", 550.0, 0.9727748919933189, id="color-550nm-quadratic"),
    pytest.param("cubic", 550.0, 0.9723199731347693, id="color-550nm-cubic"),
    pytest.param("quadratic", 1600.0, 0.15609497737079486, id="color-1600nm-quadratic"),
]


@pytest.fixture
def read(xp, precision):
    """Return a converter from a Python float to an array of the lane dtype."""

    def make(value):
        return xp.asarray(value, dtype=precision)

    return make


def _assert_pinned(actual, expected, precision):
    """Compare each element at the roundoff bound of its own magnitude."""
    expected = np.atleast_1d(np.asarray(expected, dtype=precision))
    actual = np.atleast_1d(np.asarray(actual, dtype=precision))
    assert actual.shape == expected.shape
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=float(ulps(N_ROUNDINGS, want))
        )


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(("interpolation", "wavelength", "expected"), COLOR_CASES)
def test_table19_color_values(read, precision, interpolation, wavelength, expected):
    """Fails if the Table 19 color at a pinned wavelength moves.

    The 500 and 1000 nm rows are tabulated wavelengths, where all three
    readings agree. At 550 nm the readings differ by the documented 4.6
    percent (linear against quadratic) and 0.05 percent (quadratic against
    cubic); at 1600 nm linear and quadratic differ by 4.9 percent. Tolerance
    basis: floating-point, ``N_ROUNDINGS`` roundings of the value.
    """
    actual = zodi.color_correction(read(wavelength), interpolation=interpolation)
    _assert_pinned(actual, expected, precision)


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("dlon", "beta", "expected"),
    [
        pytest.param(135.0, 30.0, 1.1e-06, id="t17-node-135-30"),
        pytest.param(100.0, 52.0, 9.151111111111112e-07, id="t17-off-node-100-52"),
        pytest.param(52.5, 37.5, 1.8325e-06, id="t17-cell-center-52.5-37.5"),
    ],
)
def test_table17_position_values(read, precision, dlon, beta, expected):
    """Fails if the bilinear Table 17 read moves at a node or off a node.

    The node value is the tabulated 110 (units of 1e-8 W m-2 sr-1 um-1). The
    off-node value is the bilinear blend of four tabulated cells and the cell
    center is the mean of its four corners (250, 166, 183 and 134). Tolerance
    basis: floating-point, ``N_ROUNDINGS`` roundings of the value.
    """
    actual = zodi.specific_intensity_at_location(read(dlon), read(beta))
    _assert_pinned(actual, expected, precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("model", "theta", "expected"),
    [
        pytest.param("leinert", 30.0, 0.6145251396648045, id="fbeta-table17-30deg"),
        pytest.param("lindler2006", 30.0, 0.6037295081967212, id="fbeta-lindler-30deg"),
        pytest.param("stark2014", 30.0, 0.6226250000000001, id="fbeta-stark-30deg"),
        pytest.param("leinert", 37.5, 0.558659217877095, id="fbeta-table17-37.5deg"),
    ],
)
def test_latitudinal_factor_values(read, precision, model, theta, expected):
    """Fails if a latitudinal model moves from its pinned value.

    The 30 degree row is a Table 17 node (inclination 60 degrees); the 37.5
    degree row is a linear blend between the 30 and 45 degree nodes.
    Tolerance basis: floating-point, ``N_ROUNDINGS`` roundings of the value.
    """
    actual = zodi.latitudinal_factor(read(theta), model=model)
    _assert_pinned(actual, expected, precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
def test_exozodi_reference_intensity_values(read, precision):
    """Fails if ``jez0`` or the scaling chain moves from the pinned values.

    A solar twin in a 1 nm band with unit color has ``F0V * 10**-8.8``. The
    three-star set varies absolute magnitude, color and luminosity; the
    luminosity argument is 1 because the reference intensity is the 1 AU
    value. The end-to-end rows use 3 zodi, planet-star distances of 1.2, 1.0
    and 0.7 AU and the Table 17 factor at inclination 60 degrees; they
    reproduce with the true luminosity in both calls. Tolerance basis:
    floating-point, ``N_ROUNDINGS`` roundings of the value.
    """
    f0v = read(F0_V_EXOSIMS_PHOTONS_M2)
    twin = zodi.jez0(f0v, read(4.83), read(1.0), read(1.0), read(1.0))
    _assert_pinned(twin, F0_V_EXOSIMS_PHOTONS_M2 * 10.0**-8.8, precision)

    mv = read(np.array([3.5, 4.83, 6.2]))
    lum = read(np.array([2.5, 1.0, 0.4]))
    color = read(np.array([0.8, 1.0, 1.3]))
    one = read(1.0)
    reference = zodi.jez0(f0v, mv, one, color, read(110.0))
    _assert_pinned(
        reference, [47.5002676341827, 17.442393085454544, 6.420212782066514], precision
    )

    fbeta = zodi.latitudinal_factor(zodi.theta_from_inclination(read(60.0)))
    dist = read(np.array([1.2, 1.0, 0.7]))
    expected = [60.81272625419108, 32.15636714078212, 24.15540095863585]
    flat = zodi.scale_jez(reference, read(3.0), dist, fbeta, one)
    _assert_pinned(flat, expected, precision)
    true_lum = zodi.scale_jez(
        zodi.jez0(f0v, mv, lum, color, read(110.0)), read(3.0), dist, fbeta, lum
    )
    _assert_pinned(true_lum, expected, precision)


FLUX_RATIO_CASES = [
    pytest.param(
        135.0,
        30.0,
        500.0,
        1.0e8,
        "table17",
        "linear",
        6.507822375314122e-10,
        id="flux-ratio-node-500nm-table17-f0-1e8",
    ),
    pytest.param(
        135.0,
        30.0,
        500.0,
        F0_500_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        5.168948103157517e-10,
        id="flux-ratio-30deg-500nm-table19",
    ),
    pytest.param(
        135.0,
        30.0,
        1000.0,
        F0_1000_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        1.5807532722644748e-09,
        id="flux-ratio-30deg-1000nm-table19",
    ),
    pytest.param(
        135.0,
        30.0,
        550.0,
        F0_550_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        6.43040091241965e-10,
        id="flux-ratio-30deg-550nm-linear",
    ),
    pytest.param(
        135.0,
        30.0,
        550.0,
        F0_550_PHOTONS_CM2 * _TO_M2,
        "table19",
        "cubic",
        6.734776819083442e-10,
        id="flux-ratio-30deg-550nm-cubic",
    ),
    pytest.param(
        135.0,
        90.0,
        500.0,
        F0_500_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        3.6182636722102613e-10,
        id="flux-ratio-pole-500nm-table19",
    ),
    pytest.param(
        135.0,
        37.5,
        500.0,
        F0_500_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        4.699043730143196e-10,
        id="flux-ratio-37.5deg-500nm-table19",
    ),
    pytest.param(
        135.0,
        52.5,
        500.0,
        F0_500_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        3.9237015146695695e-10,
        id="flux-ratio-52.5deg-500nm-table19",
    ),
    pytest.param(
        135.0,
        52.5,
        1000.0,
        F0_1000_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        1.19993543849167e-09,
        id="flux-ratio-52.5deg-1000nm-table19",
    ),
    pytest.param(
        135.0,
        90.0,
        550.0,
        F0_550_PHOTONS_CM2 * _TO_M2,
        "table19",
        "linear",
        4.5012806386937556e-10,
        id="flux-ratio-pole-550nm-table19",
    ),
]


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("dlon", "beta", "wavelength", "f0", "anchor", "interpolation", "expected"),
    FLUX_RATIO_CASES,
)
def test_local_zodi_flux_ratio_values(
    read, precision, dlon, beta, wavelength, f0, anchor, interpolation, expected
):
    """Fails if the flux-ratio dialect of the local zodi moves.

    Covers the Table 17 anchor at a node with a round zero point, the
    Table 19 anchor at 500 and 1000 nm (tabulated wavelengths), at 550 nm
    with the linear and cubic readings, at the ecliptic pole, and at a
    latitude between nodes. Tolerance basis: floating-point,
    ``N_ROUNDINGS`` roundings of the value.
    """
    actual = zodi.zodi_flux_ratio(
        read(dlon),
        read(beta),
        read(wavelength),
        read(f0),
        anchor=anchor,
        interpolation=interpolation,
    )
    _assert_pinned(actual, expected, precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
def test_band_exozodi_values(read, precision):
    """Fails if the stellar-color exozodi or its radial scaling moves.

    A solar twin seen in V at one zodi is ``10**-8.8`` per square arcsecond.
    The colored star has absolute magnitude 5.2 at 10 pc (apparent 5.2) and a
    band magnitude 0.3 brighter than V. The radial rows apply
    ``1 / r**2`` with ``r`` in AU to the V-band chain and the color term
    ``10**(0.4 * 0.3)``. Tolerance basis: floating-point, ``N_ROUNDINGS``
    roundings of the value.
    """
    twin = zodi.exozodi_flux_ratio_band(read(1.0), read(4.83), read(4.83), read(4.83))
    _assert_pinned(twin, 10.0**-8.8, precision)

    band = zodi.exozodi_flux_ratio_band(read(3.0), read(5.2), read(5.2), read(4.9))
    _assert_pinned(band, 4.457806926861013e-09, precision)
    color = 10.0 ** (0.4 * 0.3)
    for radius, expected in (
        (1.0, 4.457806926861013e-09),
        (0.5, 1.783122770744405e-08),
    ):
        chain = zodi.exozodi_flux_ratio_v(read(3.0), read(5.2), read(radius)) * color
        _assert_pinned(chain, expected, precision)
