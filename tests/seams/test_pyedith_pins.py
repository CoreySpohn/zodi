"""Seam pins between zodi and pyEDITH, run against the installed pyEDITH.

Dropped from collection by ``conftest.py`` when pyEDITH is not installed.
The zodi side of every pin is also held as a literal in
``test_host_pin_values.py``, which runs without the host.

An equality pin holds to ``rtol=1e-12`` in float64. A difference pin holds
the documented ratio zodi over pyEDITH to an absolute 5e-4, so a silent
change of interpolation in either code trips it. Where a difference comes
from the Table 19 reading, a matching equality pin shows that zodi's
``interpolation="cubic"`` reproduces pyEDITH.

pyEDITH's local zodi fixes the solar longitude difference at 135 degrees and
takes the absolute Table 19 radiance, so zodi is called with
``anchor="table19"``. Zero points are the host's own Johnson values.
"""

import logging

import astropy.units as u
import ineedvalidation as vv
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from hwoutils import constants as const
from pyEDITH.astrophysical_scene import (
    calc_exozodi_flux,
    calc_flux_zero_point,
    calc_zodi_flux,
)
from pyEDITH.exposure_time_calculator import calculate_CRbez
from pyEDITH.units import DIMENSIONLESS, INV_SQUARE_ARCSEC, PHOTON_FLUX_DENSITY, ZODI

import zodi

logging.disable(logging.CRITICAL)

_FLOAT64 = pytest.mark.float64_only(reason="rtol 1e-12 against a float64 host")
_RTOL = 1e-12
_RATIO_ATOL = 5e-4
_CM2_TO_M2 = 1.0e4


def _host_f0(wavelength_um):
    """Johnson zero point from pyEDITH, ph s-1 cm-2 nm-1."""
    return calc_flux_zero_point(
        np.array([wavelength_um]) * u.um, output_unit="pcgs", perlambd=True
    ).to(PHOTON_FLUX_DENSITY)


def _host_local_zodi(beta_deg, wavelength_um):
    """pyEDITH ``calc_zodi_flux`` at an ecliptic latitude (longitude is unused)."""
    sky = SkyCoord(
        lon=40 * u.deg, lat=beta_deg * u.deg, frame="barycentrictrueecliptic"
    ).icrs
    value = calc_zodi_flux(
        sky.dec, sky.ra, np.array([wavelength_um]) * u.um, _host_f0(wavelength_um)
    )
    return float(np.asarray(value.value)[0])


def _zodi_local_zodi(beta_deg, wavelength_um, interpolation="linear"):
    """zodi flux ratio with the host's zero point and its 135 degree convention."""
    f0 = float(_host_f0(wavelength_um).value[0]) * _CM2_TO_M2
    return float(
        zodi.zodi_flux_ratio(
            135.0,
            beta_deg,
            wavelength_um * 1000.0,
            f0,
            anchor="table19",
            interpolation=interpolation,
        )
    )


def _host_exozodi(abs_mag, v_mag, n_zodi, wavelength_um, band_mag):
    value = calc_exozodi_flux(
        abs_mag * u.mag,
        v_mag * u.mag,
        n_zodi * ZODI,
        np.array([wavelength_um]) * u.um,
        np.array([band_mag]) * u.mag,
    )
    return float(np.asarray(value.value).ravel()[0])


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="floating-point",
)
@pytest.mark.parametrize(
    ("abs_mag", "v_mag", "n_zodi", "wavelength_um", "band_mag"),
    [
        pytest.param(4.83, 4.83, 1.0, 0.55, 4.83, id="solar-twin-V-band"),
        pytest.param(5.2, 5.2, 3.0, 1.0, 4.9, id="colored-star-1um"),
    ],
)
def test_exozodi_equals_pyedith(abs_mag, v_mag, n_zodi, wavelength_um, band_mag):
    """Fails if the stellar-color exozodi disagrees with ``calc_exozodi_flux``.

    The solar twin at one zodi in V is ``10**-8.8`` per square arcsecond. The
    colored star has absolute magnitude 5.2, apparent magnitude 5.2 (10 pc),
    3 zodi and a band magnitude 0.3 brighter than V. Observed agreement is
    exact to the last bit. Tolerance basis: floating-point, ``rtol=1e-12``.
    """
    host = _host_exozodi(abs_mag, v_mag, n_zodi, wavelength_um, band_mag)
    mine = float(zodi.exozodi_flux_ratio_band(n_zodi, abs_mag, v_mag, band_mag))
    np.testing.assert_allclose(mine, host, rtol=_RTOL, atol=0)
    if n_zodi == 1.0:
        np.testing.assert_allclose(host, 10.0**-8.8, rtol=_RTOL, atol=0)


def _host_scaled_exozodi(flux_ratio, radius_au, distance_pc):
    """Exozodi flux ratio after ``calculate_CRbez`` applies its radial scaling.

    Unit zero point, area, throughput and transmission, a 1 nm band and a 1
    arcsec resolution element make the count rate the scaled flux ratio.
    """
    rate = calculate_CRbez(
        F0=1.0 * PHOTON_FLUX_DENSITY,
        Fexozodi=flux_ratio * INV_SQUARE_ARCSEC,
        lod_arcsec=1.0 * u.arcsec,
        skytrans=1.0 * DIMENSIONLESS,
        area=1.0 * u.cm**2,
        throughput=1.0 * u.electron / u.photon,
        dlambda=1.0e-3 * u.um,
        dist=distance_pc * u.pc,
        sp=(radius_au / distance_pc) * u.arcsec,
    )
    return float(rate.to_value(u.electron / u.s))


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="floating-point",
)
@pytest.mark.parametrize("radius_au", [1.0, 0.5])
def test_exozodi_radial_scaling_equals_pyedith(radius_au):
    """Fails if the ``1 / r**2`` scaling or its color term disagrees.

    The colored star of the exozodi pin (absolute magnitude 5.2 at 10 pc,
    3 zodi, band 0.3 mag brighter than V) at 1.0 and 0.5 AU (0.1 and 0.05
    arcsec). The host value is the real ``calculate_CRbez`` scaling; zodi is
    the V-band chain at the radius times the color term. Observed agreement is
    below 1e-15 relative. Tolerance basis: floating-point, ``rtol=1e-12``.
    """
    base = _host_exozodi(5.2, 5.2, 3.0, 1.0, 4.9)
    host = _host_scaled_exozodi(base, radius_au, 10.0)
    mine = float(zodi.exozodi_flux_ratio_v(3.0, 5.2, radius_au)) * 10.0 ** (0.4 * 0.3)
    np.testing.assert_allclose(mine, host, rtol=_RTOL, atol=0)


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="exact-algebra",
)
def test_exozodi_radius_is_projected_separation():
    """Fails if the exozodi radius convention of either code changes.

    pyEDITH scales the exozodi with the projected angular separation; zodi
    takes the radius from the caller, and a caller with the true planet-star
    distance gets a different answer whenever the planet is not in the sky
    plane. Here the true radius is 1.0 AU and the projected separation 0.5 AU
    (0.05 arcsec at 10 pc): pyEDITH equals zodi at the projected radius, and
    zodi at the true radius is smaller by the square of the ratio, a factor
    of four. Tolerance basis: exact-algebra (``1 / r**2``), ``rtol=1e-12``.
    """
    base = _host_exozodi(5.2, 5.2, 3.0, 1.0, 4.9)
    host = _host_scaled_exozodi(base, 0.5, 10.0)
    color = 10.0 ** (0.4 * 0.3)
    projected = float(zodi.exozodi_flux_ratio_v(3.0, 5.2, 0.5)) * color
    true = float(zodi.exozodi_flux_ratio_v(3.0, 5.2, 1.0)) * color
    np.testing.assert_allclose(host, projected, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(host / true, 4.0, rtol=_RTOL, atol=0)


@_FLOAT64
@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="floating-point",
)
@pytest.mark.parametrize(
    ("beta_deg", "wavelength_um", "interpolation"),
    [
        pytest.param(30.0, 0.5, "linear", id="30deg-500nm-tabulated"),
        pytest.param(30.0, 1.0, "linear", id="30deg-1000nm-tabulated"),
        pytest.param(30.0, 0.55, "cubic", id="30deg-550nm-cubic"),
        pytest.param(30.0, 1.6, "cubic", id="30deg-1600nm-cubic"),
    ],
)
def test_local_zodi_equals_pyedith(beta_deg, wavelength_um, interpolation):
    """Fails if zodi and ``calc_zodi_flux`` disagree where they should agree.

    Latitude 30 degrees is a Table 17 node, so position agrees. The 500 and
    1000 nm rows are tabulated wavelengths, where every reading agrees. The
    550 and 1600 nm rows lie between table points and use the cubic reading
    pyEDITH applies, where the default linear reading differs by 4.5 and 6.2
    percent. Observed agreement is 2e-15 to 1.1e-14 relative. Tolerance
    basis: floating-point, ``rtol=1e-12`` leaves about 100 times the observed
    error.
    """
    np.testing.assert_allclose(
        _zodi_local_zodi(beta_deg, wavelength_um, interpolation),
        _host_local_zodi(beta_deg, wavelength_um),
        rtol=_RTOL,
        atol=0,
    )


@vv.case(
    "local-zodi",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="spike",
)
@pytest.mark.parametrize(
    ("beta_deg", "wavelength_um", "ratio"),
    [
        pytest.param(30.0, 0.55, 0.954805, id="550nm-linear-against-cubic"),
        pytest.param(90.0, 0.5, 1.052602, id="ecliptic-pole"),
        pytest.param(90.0, 0.55, 1.005030, id="ecliptic-pole-550nm"),
        pytest.param(37.5, 0.5, 1.019568, id="latitude-between-nodes-37.5deg"),
        pytest.param(52.5, 0.5, 1.011334, id="latitude-between-nodes-52.5deg-500nm"),
        pytest.param(52.5, 1.0, 1.011334, id="latitude-between-nodes-52.5deg-1000nm"),
    ],
)
def test_documented_convention_differences(beta_deg, wavelength_um, ratio):
    """Fails if a documented difference from pyEDITH changes.

    Ratios are zodi over pyEDITH, with the default linear reading. At 550 nm
    zodi is linear in log-log and pyEDITH cubic. At the pole zodi reads the
    tabulated 90 degree column and pyEDITH extrapolates its cubic in
    sin(latitude) from the 75 degree row. At 37.5 degrees, between the 30 and
    45 degree nodes, zodi is linear in latitude and pyEDITH cubic in its
    sine; the reciprocal, pyEDITH over zodi, is 0.9808. The 52.5 degree
    row (between the 45 and 60 degree nodes) has the same ratio at 500 and
    1000 nm because the wavelength factor cancels at tabulated wavelengths,
    and the 550 nm pole row is the pole ratio times the 550 nm color ratio
    (1.052602 * 0.954805). Tolerance basis:
    spike, the ratios were measured before the test was written, held to an
    absolute 5e-4.
    """
    np.testing.assert_allclose(
        _zodi_local_zodi(beta_deg, wavelength_um)
        / _host_local_zodi(beta_deg, wavelength_um),
        ratio,
        rtol=0,
        atol=_RATIO_ATOL,
    )


@_FLOAT64
@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="floating-point",
)
@pytest.mark.parametrize(
    ("wavelength_um", "literal_cm2"),
    [
        pytest.param(0.5, 12638.8367076876, id="500nm"),
        pytest.param(0.55, 10374.9964895036, id="550nm"),
        pytest.param(1.0, 3814.8993028095356, id="1000nm"),
    ],
)
def test_johnson_zero_points_behind_the_literals(wavelength_um, literal_cm2):
    """Fails if pyEDITH's zero points move from the values the literals use.

    The host-free pin values and the EXOSIMS zero-point comparison quote
    these Johnson zero points, in ph s-1 cm-2 nm-1. Tolerance basis:
    floating-point, ``rtol=1e-12`` (the table is deterministic).
    """
    np.testing.assert_allclose(
        float(_host_f0(wavelength_um).value[0]), literal_cm2, rtol=_RTOL, atol=0
    )


@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    reference_code="pyEDITH",
    basis="spike",
)
def test_v_zero_point_against_hwoutils_johnson_v():
    """Fails if pyEDITH's V zero point or the hwoutils constant moves.

    The hwoutils Johnson V Vega zero point (3636 Jy) converted to photons per
    nanometer at 550 nm is 3.9 percent below pyEDITH's tabulated value, so a
    flux ratio quoted against one is scaled by this factor when the other
    converts it to photons. Ratio pyEDITH over hwoutils 1.0399 (the same
    ratio against the EXOSIMS Vega integration is 1.0370). Tolerance basis:
    spike, an absolute 5e-4 in the ratio.
    """
    wavelength_m = 550.0e-9
    photons_m2_nm = (
        const.JOHNSON_V_VEGA_ZERO_POINT_JY * 1.0e-26 / (const.h * wavelength_m) * 1.0e-9
    )
    host = float(_host_f0(0.55).value[0]) * _CM2_TO_M2
    np.testing.assert_allclose(host / photons_m2_nm, 1.0399, rtol=0, atol=_RATIO_ATOL)
