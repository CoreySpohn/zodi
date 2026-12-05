"""Seam pins between zodi and EXOSIMS, run against the installed EXOSIMS.

Dropped from collection by ``conftest.py`` when EXOSIMS is not installed.
The zodi side of every pin is also asserted against an independent
reference in ``test_host_pin_values.py``, which runs without the host; both
files draw their argument tuples from ``test_pin_cases.py``.

Two kinds of pin. An equality pin holds to ``rtol=1e-12`` in float64; it
shows that both codes compute the same leaf. A difference pin holds the
documented ratio zodi over EXOSIMS to an absolute 5e-4, so a silent change of
interpolation in either code trips it. Where a difference comes from the
Table 19 reading, a matching equality pin shows that zodi's
``interpolation="quadratic"`` reproduces EXOSIMS.

The EXOSIMS objects are the unmodified ``ZodiacalLight.Stark`` module, its
``calc_JEZ0`` and ``calc_fbeta``, and the prototype ``SimulatedUniverse.scale_JEZ``
and ``Stark.fZ`` methods. ``fZ`` needs an observatory orbit and a target
position only; the two small stand-ins below supply those, so the geometry,
the Table 17 lookup, the color and the photon conversion are EXOSIMS code.
"""

import astropy.units as u
import ineedvalidation as vv
import numpy as np
import pytest
from astropy.time import Time
from EXOSIMS.Prototypes.SimulatedUniverse import SimulatedUniverse
from EXOSIMS.ZodiacalLight.Stark import Stark
from test_pin_cases import (
    CELL_100_52,
    CELL_CENTER,
    F0_PHOTONS_CM2,
    FZ_F0_M2,
    FZ_ROWS,
    bilinear,
    color,
    triangulated,
)

import zodi

_FLOAT64 = pytest.mark.float64_only(reason="rtol 1e-12 against a float64 host")
_FLUX = u.ph / u.s / u.m**2 / u.arcsec**2
_POWER_INTENSITY = u.W / u.m**2 / u.sr / u.um
_RTOL = 1e-12
_RATIO_ATOL = 5e-4

# pyEDITH's Johnson V zero point at 550 nm, ph s-1 cm-2 nm-1 (the hosts quote
# zero points per square centimeter); test_pyedith_pins.py asserts it against
# the host.
_PYEDITH_V_ZERO_POINT_CM2 = F0_PHOTONS_CM2[550.0]


@pytest.fixture(scope="module")
def zl(tmp_path_factory):
    """EXOSIMS Stark zodiacal light module, built once with its own cache."""
    return Stark(cachedir=str(tmp_path_factory.mktemp("exosims_cache")), verbose=False)


def _host_color(zl, wavelength_nm):
    return float(zl.zodi_color_correction_factor(wavelength_nm * u.nm))


def _host_t17(zl, dlon, beta):
    value = zl.zodi_intensity_at_location(
        np.array([dlon]) * u.deg, np.array([beta]) * u.deg
    )
    return float(value.to_value(_POWER_INTENSITY)[0])


def _host_fbeta(zl, theta, model):
    return float(
        np.asarray(
            zl.zodi_latitudinal_correction_factor(
                np.array([theta]) * u.deg, model=model
            )
        )[0]
    )


@_FLOAT64
@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="floating-point",
)
@pytest.mark.parametrize(
    ("zodi_value", "host_value"),
    [
        pytest.param(
            lambda zl: float(zodi.color_correction(500.0)),
            lambda zl: _host_color(zl, 500.0),
            id="color-500nm",
        ),
        pytest.param(
            lambda zl: float(zodi.color_correction(1000.0)),
            lambda zl: _host_color(zl, 1000.0),
            id="color-1000nm",
        ),
        pytest.param(
            lambda zl: float(zodi.specific_intensity_at_location(135.0, 30.0)),
            lambda zl: _host_t17(zl, 135.0, 30.0),
            id="t17-node-135-30",
        ),
        pytest.param(
            lambda zl: float(zodi.latitudinal_factor(30.0, model="leinert")),
            lambda zl: _host_fbeta(zl, 30.0, "interp"),
            id="fbeta-table17-30deg",
        ),
        pytest.param(
            lambda zl: float(zodi.latitudinal_factor(30.0, model="lindler2006")),
            lambda zl: _host_fbeta(zl, 30.0, "Lindler2006"),
            id="fbeta-lindler-30deg",
        ),
        pytest.param(
            lambda zl: float(zodi.latitudinal_factor(30.0, model="stark2014")),
            lambda zl: _host_fbeta(zl, 30.0, "Stark2014"),
            id="fbeta-stark-30deg",
        ),
    ],
)
def test_equal_leaves_at_tabulated_points(zl, zodi_value, host_value):
    """Fails if zodi and EXOSIMS disagree where both read a tabulated value.

    Table 19 at 500 and 1000 nm (tabulated wavelengths), Table 17 at the
    (135, 30) degree node, and the three latitudinal models at 30 degrees
    (inclination 60 degrees). Observed agreement is below 4e-15 relative.
    Tolerance basis: floating-point, ``rtol=1e-12`` leaves more than 250 times
    the observed error.
    """
    np.testing.assert_allclose(zodi_value(zl), host_value(zl), rtol=_RTOL, atol=0)


@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="spike",
)
@pytest.mark.parametrize(
    ("zodi_value", "host_value", "ratio"),
    [
        pytest.param(
            lambda zl: float(zodi.color_correction(550.0)),
            lambda zl: _host_color(zl, 550.0),
            color(550.0, "linear") / color(550.0, "quadratic"),
            id="color-550nm-linear-against-quadratic",
        ),
        pytest.param(
            lambda zl: float(zodi.latitudinal_factor(37.5, model="leinert")),
            lambda zl: _host_fbeta(zl, 37.5, "interp"),
            1.022777,
            id="fbeta-table17-37.5deg",
        ),
    ],
)
def test_documented_convention_differences(zl, zodi_value, host_value, ratio):
    """Fails if a documented interpolation difference from EXOSIMS changes.

    Ratios are zodi over EXOSIMS. Table 19 at 550 nm: zodi is piecewise
    linear in log-log, EXOSIMS a quadratic spline; the ratio (0.954359) is
    derived from the independent readings, not frozen. Latitudinal factor at
    37.5 degrees: zodi is linear between nodes, EXOSIMS a cubic spline (the
    literal 1.022777 was recomputed independently from the Table 17 row and a
    cubic spline). The latitudinal factor scales only the exozodi
    (``scale_JEZ``); the local zodi ``fZ`` never uses it. Tolerance basis:
    spike, held to an absolute 5e-4.
    """
    np.testing.assert_allclose(
        zodi_value(zl) / host_value(zl), ratio, rtol=0, atol=_RATIO_ATOL
    )


@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="spike",
)
@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(CELL_100_52, id="t17-off-node-100-52"),
        pytest.param(CELL_CENTER, id="t17-cell-center-52.5-37.5"),
    ],
)
def test_table17_bilinear_against_triangulated_host(zl, cell):
    """Fails if zodi's bilinear Table 17 read or the host's triangulated one moves.

    EXOSIMS interpolates the table with a Delaunay triangulation of a
    rectangular grid, so inside a cell it uses one of the two linear triangle
    reads, and which diagonal is a library choice (ratios 0.993247 against
    1.007832 at (100, 52), 1.050143 against 0.954427 at (52.5, 37.5)). The
    ratio zodi over host must equal the bilinear value over either analytic
    triangle read, to an absolute 5e-4; the host value must itself be one of
    the two triangle reads; and a switch to a bilinear host would match
    neither. Tolerance basis: spike, 5e-4 absolute in the ratio.
    """
    lon, beta = cell["point"]
    mine = float(zodi.specific_intensity_at_location(lon, beta))
    host = _host_t17(zl, lon, beta)
    np.testing.assert_allclose(mine, bilinear(cell), rtol=_RTOL, atol=0)
    diagonals = triangulated(cell)
    assert any(abs(host / d - 1.0) < 1e-9 for d in diagonals)
    ratios = [mine / d for d in diagonals]
    assert any(abs(mine / host - r) < _RATIO_ATOL for r in ratios)
    assert abs(host / bilinear(cell) - 1.0) > 1e-3


@_FLOAT64
@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="floating-point",
)
@pytest.mark.parametrize("wavelength_nm", [550.0, 850.0, 1600.0])
def test_quadratic_color_equals_exosims(zl, wavelength_nm):
    """Fails if zodi's quadratic Table 19 reading stops reproducing EXOSIMS.

    These wavelengths lie between tabulated points, where the default linear
    reading differs by 4.6, 2.8 and 4.9 percent. Observed agreement is below
    1e-14 relative. The shared color rows also exercise the 500 and 1000 nm
    tabulated points. Tolerance basis: floating-point, ``rtol=1e-12`` leaves
    about 100 times the observed error.
    """
    np.testing.assert_allclose(
        float(zodi.color_correction(wavelength_nm, interpolation="quadratic")),
        _host_color(zl, wavelength_nm),
        rtol=_RTOL,
        atol=0,
    )


_MV = np.array([3.5, 4.83, 6.2])
_LUM = np.array([2.5, 1.0, 0.4])
_COLOR = np.array([0.8, 1.0, 1.3])
_BANDWIDTH_NM = 110.0


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="floating-point",
)
def test_reference_exozodi_intensity(zl):
    """Fails if ``jez0`` and ``calc_JEZ0`` disagree, or luminosity re-enters.

    ``calc_JEZ0`` is the 1 AU value (no luminosity dependence), so zodi is
    called with a luminosity of one. The solar twin in a 1 nm band with unit
    color must equal ``F0V * 10**-8.8``, computed here from the host's own
    ``F0V``. The three-star rows vary magnitude and color; the host result is
    identical for any luminosity. Observed agreement is exact to the last
    bit. Tolerance basis: floating-point, ``rtol=1e-12``.
    """
    f0v = zl.F0V.to_value(u.ph / u.s / u.m**2 / u.nm)
    twin = zl.calc_JEZ0(np.array([4.83]), np.array([1.0]), np.array([1.0]), 1.0 * u.nm)
    np.testing.assert_allclose(twin.to_value(_FLUX), f0v * 10.0**-8.8, rtol=_RTOL)
    np.testing.assert_allclose(
        twin.to_value(_FLUX), zodi.jez0(f0v, 4.83, 1.0, 1.0, 1.0), rtol=_RTOL
    )

    host = zl.calc_JEZ0(_MV, _LUM, _COLOR, _BANDWIDTH_NM * u.nm).to_value(_FLUX)
    ones = np.ones_like(_LUM)
    same = zl.calc_JEZ0(_MV, ones, _COLOR, _BANDWIDTH_NM * u.nm).to_value(_FLUX)
    np.testing.assert_array_equal(host, same)
    mine = zodi.jez0(f0v, _MV, 1.0, _COLOR, _BANDWIDTH_NM)
    np.testing.assert_allclose(mine, host, rtol=_RTOL)


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="floating-point",
)
@pytest.mark.parametrize("zodi_luminosity", ["unit", "true"])
def test_exozodi_chain_through_scale_jez(zl, zodi_luminosity):
    """Fails if the full exozodi chain disagrees with EXOSIMS ``scale_JEZ``.

    Host chain: ``calc_JEZ0``, ``calc_fbeta`` at inclination 60 degrees, and
    the prototype ``SimulatedUniverse.scale_JEZ`` with 3 zodi at planet-star
    distances of 1.2, 1.0 and 0.7 AU. The zodi chain uses a luminosity of one
    in both calls (the host convention) or the true luminosity in both calls
    (the luminosity multiplies back out); both reach the host values.
    Observed agreement is at round-off. Tolerance basis:
    floating-point, ``rtol=1e-12``.
    """
    n_stars = len(_MV)
    mode = {"hex": "chain"}
    jez0 = zl.calc_JEZ0(_MV, _LUM, _COLOR, _BANDWIDTH_NM * u.nm)
    fbeta = zl.calc_fbeta(np.full(n_stars, 60.0) * u.deg, model="interp")
    distance = np.array([1.2, 1.0, 0.7])
    universe = type("Universe", (), {})()
    universe.TargetList = type("TargetList", (), {})()
    universe.TargetList.JEZ0 = {"chain": jez0}
    universe.TargetList.system_fbeta = fbeta
    universe.plan2star = np.arange(n_stars)
    universe.nEZ = np.full(n_stars, 3.0)
    universe.d = distance * u.AU
    host = np.concatenate(
        [
            SimulatedUniverse.scale_JEZ(
                universe, i, mode, pInds=np.array([i])
            ).to_value(_FLUX)
            for i in range(n_stars)
        ]
    )

    f0v = zl.F0V.to_value(u.ph / u.s / u.m**2 / u.nm)
    theta = zodi.theta_from_inclination(60.0)
    fb = zodi.latitudinal_factor(theta)
    lum = np.ones(n_stars) if zodi_luminosity == "unit" else _LUM
    mine = zodi.scale_jez(
        zodi.jez0(f0v, _MV, lum, _COLOR, _BANDWIDTH_NM), 3.0, distance, fb, lum
    )
    np.testing.assert_allclose(mine, host, rtol=_RTOL)


class _Observatory:
    """Heliocentric position 1 AU along +y, as ``Stark.fZ`` reads it."""

    def orbit(self, time, eclip=False):
        assert eclip is True, "fZ must request ecliptic coordinates"
        return np.array([[0.0, 1.0, 0.0]]) * u.AU


class _Targets:
    """One star 10 pc from the observatory in a chosen sky direction."""

    def __init__(self, dlon_deg, beta_deg, observatory_lon_deg=90.0):
        # EXOSIMS folds (target longitude - sun longitude) onto [0, 180]; the
        # Sun lies opposite the observatory in longitude.
        longitude = np.deg2rad(observatory_lon_deg + 180.0 - dlon_deg)
        latitude = np.deg2rad(beta_deg)
        self.direction = np.array(
            [
                np.cos(latitude) * np.cos(longitude),
                np.cos(latitude) * np.sin(longitude),
                np.sin(latitude),
            ]
        )

    def starprop(self, sInds, time, eclip=False):
        assert eclip is True, "fZ must request ecliptic coordinates"
        observatory_pc = np.array([[0.0, 1.0, 0.0]]) * (1 * u.AU).to_value("pc")
        return (observatory_pc + 10.0 * self.direction[None, :]) * u.pc


def _host_fz(zl, dlon, beta, wavelength_nm):
    """``Stark.fZ`` for a zero point of 1e8 ph s-1 m-2 nm-1 in a 100 nm band."""
    mode = {
        "lam": wavelength_nm * u.nm,
        "hex": f"fz-{dlon}-{beta}-{wavelength_nm}",
        "F0": 1.0e6 * u.ph / u.s / u.cm**2,
        "deltaLam": 100.0 * u.nm,
    }
    value = zl.fZ(
        _Observatory(),
        _Targets(dlon, beta),
        np.array([0]),
        Time([60000.0], format="mjd", scale="tai"),
        mode,
    )
    return float(value.to_value(1 / u.arcsec**2)[0])


@_FLOAT64
@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="floating-point",
)
@pytest.mark.parametrize(
    ("wavelength_nm", "keywords"),
    [row for row in FZ_ROWS if row.id != "fz-565nm-default"],
)
def test_local_zodi_flux_ratio_equals_stark_fz(zl, wavelength_nm, keywords):
    """Fails if ``zodi_flux_ratio`` and ``Stark.fZ`` disagree at a Table 17 node.

    Pointing: 135 degrees from the Sun, 30 degrees ecliptic latitude (a
    tabulated node), through the real ``fZ`` geometry, color and photon
    conversion, with a band zero point of 1e8 ph s-1 m-2 nm-1. The call
    carries the shared row keywords (no ``anchor``, so the public default
    anchor is exercised). At 500 nm all readings agree; 565 and 1000 nm use
    the quadratic reading; 1000 nm is a tabulated point, where the cubic and
    quadratic readings agree. Observed agreement is 2e-15 to
    4e-15 relative (the unit conversions differ only in how the constants are
    typed). Tolerance basis: floating-point, ``rtol=1e-12`` leaves more than
    250 times the observed error.
    """
    mine = float(zodi.zodi_flux_ratio(135.0, 30.0, wavelength_nm, FZ_F0_M2, **keywords))
    np.testing.assert_allclose(
        mine, _host_fz(zl, 135.0, 30.0, wavelength_nm), rtol=_RTOL, atol=0
    )


@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="spike",
)
def test_local_zodi_flux_ratio_default_reading_differs_from_stark_fz(zl):
    """Fails if the default zodi color reading stops differing from ``Stark.fZ``.

    At 565 nm the default linear reading sits below the quadratic spline
    EXOSIMS applies, so the flux ratio equals the color ratio at that
    wavelength (about 0.94745), derived here from the independent readings.
    Tolerance basis: spike, an absolute 5e-4 in the ratio.
    """
    mine = float(zodi.zodi_flux_ratio(135.0, 30.0, 565.0, FZ_F0_M2))
    expected = color(565.0, "linear") / color(565.0, "quadratic")
    np.testing.assert_allclose(
        mine / _host_fz(zl, 135.0, 30.0, 565.0), expected, rtol=0, atol=_RATIO_ATOL
    )


@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="EXOSIMS",
    basis="spike",
)
def test_v_zero_point_difference_from_pyedith(zl):
    """Fails if the EXOSIMS V zero point or the pyEDITH one moves.

    The two codes differ in the V-band zero point that turns a flux ratio
    into photons: pyEDITH uses a tabulated Johnson V value at 550 nm,
    EXOSIMS integrates Vega through the Johnson V filter. The literal is the
    pyEDITH value, held against the host in ``test_pyedith_pins.py``. A flux
    ratio from one code is therefore scaled by this factor when the other
    code's zero point converts it. Ratio pyEDITH over EXOSIMS 1.0370.
    Tolerance basis: spike, an absolute 5e-4 in the ratio.
    """
    f0v = zl.F0V.to_value(u.ph / u.s / u.cm**2 / u.nm)
    np.testing.assert_allclose(
        _PYEDITH_V_ZERO_POINT_CM2 / f0v, 1.0370, rtol=0, atol=_RATIO_ATOL
    )
