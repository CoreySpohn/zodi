"""Local zodi model: table reproduction, conventions, and invariants."""

import numpy as np
import pytest
from hwoutils import constants as const

from zodi import tables, units, zodi


def test_position_factor_reference_is_one():
    np.testing.assert_allclose(zodi.position_factor(90.0, 0.0), 1.0, rtol=1e-14)


def test_position_factor_tabulated_nodes():
    np.testing.assert_allclose(
        zodi.position_factor(60.0, 0.0), 505.0 / 259.0, rtol=1e-14
    )
    np.testing.assert_allclose(
        zodi.position_factor(135.0, 45.0), 90.0 / 259.0, rtol=1e-14
    )


def test_position_factor_symmetry_and_latitude_clamping():
    np.testing.assert_allclose(
        zodi.position_factor(-60.0, 30.0), zodi.position_factor(60.0, 30.0)
    )
    np.testing.assert_allclose(
        zodi.position_factor(60.0, -30.0), zodi.position_factor(60.0, 30.0)
    )


def test_position_factor_wraps_longitude():
    """A longitude difference is an angle: -262 deg is the same as 98 deg.

    The expected value is the linear blend of the raw Table 17 rows at 90
    and 105 deg (98 deg is 8/15 of the way), so a clamp or a missing
    wrap fails it: clamping -262 to 180 deg gives 0.8880. Tolerance basis:
    exact-algebra (bilinear interpolation along longitude at beta = 0).
    """
    lon = list(tables.LON_GRID_DEG)
    col = list(tables.BETA_GRID_DEG).index(0.0)
    raw = tables.TABLE17_RAW
    blend = (7.0 * raw[lon.index(90.0), col] + 8.0 * raw[lon.index(105.0), col]) / 15.0
    expected = blend / tables.TABLE17_REFERENCE
    for dlon in (98.0, -98.0, -262.0, 458.0, 818.0):
        np.testing.assert_allclose(
            zodi.position_factor(dlon, 0.0), expected, rtol=1e-12
        )
        np.testing.assert_allclose(
            zodi.specific_intensity_at_location(dlon, 0.0),
            blend * tables.TABLE17_UNIT_W_M2_SR_UM,
            rtol=1e-12,
        )
    np.testing.assert_allclose(expected, 0.903218, atol=5e-7)


def test_clamp_contract_matches_nearest_tabulated_cell():
    """Out-of-grid queries return the nearest tabulated cell.

    Expected values come from the raw Table 17 and Table 19 arrays, not
    from the interpolator. Tolerance basis: exact-algebra (a clamped
    bilinear query on a node reproduces the node).
    """
    lon = list(tables.LON_GRID_DEG)
    beta = list(tables.BETA_GRID_DEG)
    ref = tables.TABLE17_REFERENCE
    # latitude beyond the pole clamps to 90 deg
    np.testing.assert_allclose(
        zodi.position_factor(60.0, 95.0),
        tables.TABLE17_RAW[lon.index(60.0), beta.index(90.0)] / ref,
        rtol=1e-14,
    )
    # longitude difference beyond 180 deg wraps (195 deg is 165 deg)
    np.testing.assert_allclose(
        zodi.position_factor(195.0, 30.0),
        tables.TABLE17_RAW[lon.index(165.0), beta.index(30.0)] / ref,
        rtol=1e-14,
    )
    # near-Sun exclusion cell takes the first valid entry along its row
    row = tables.TABLE17_RAW[lon.index(5.0)]
    first_valid = row[np.isfinite(row)][0]
    np.testing.assert_allclose(
        zodi.position_factor(5.0, 0.0), first_valid / ref, rtol=1e-14
    )
    # wavelengths outside Table 19 clamp to the end knots (0.2 and 140 um)
    np.testing.assert_allclose(
        zodi.color_correction(100.0), zodi.color_correction(200.0), rtol=1e-14
    )
    np.testing.assert_allclose(
        zodi.color_correction(2.0e5), zodi.color_correction(1.4e5), rtol=1e-14
    )


def test_specific_intensity_at_location_absolute_units():
    got = zodi.specific_intensity_at_location(90.0, 0.0)
    np.testing.assert_allclose(got, 259e-8, rtol=1e-14)
    photon = zodi.specific_intensity_at_location(90.0, 0.0, photon_units=True)
    np.testing.assert_allclose(
        photon, units.power_to_photon_intensity(259e-8, 500.0), rtol=1e-14
    )


def test_color_correction_at_knots():
    np.testing.assert_allclose(zodi.color_correction(500.0), 1.0, rtol=1e-14)
    np.testing.assert_allclose(
        zodi.color_correction(1200.0), 8.1e-7 / 2.6e-6, rtol=1e-12
    )
    np.testing.assert_allclose(
        zodi.color_correction(2200.0), 1.7e-7 / 2.6e-6, rtol=1e-12
    )


def test_color_correction_photon_units_factor():
    power = zodi.color_correction(1200.0)
    photon = zodi.color_correction(1200.0, photon_units=True)
    np.testing.assert_allclose(photon / power, 1200.0 / 500.0, rtol=1e-14)


def test_anchor_conventions_differ_by_constant_ratio():
    expected = 2.6e-6 / (tables.TABLE17_REFERENCE * tables.TABLE17_UNIT_W_M2_SR_UM)
    for dlon, beta, lam in [(60.0, 0.0, 700.0), (135.0, 30.0, 1250.0)]:
        t17 = zodi.specific_intensity(dlon, beta, lam, anchor="table17")
        t19 = zodi.specific_intensity(dlon, beta, lam, anchor="table19")
        np.testing.assert_allclose(t19 / t17, expected, rtol=1e-12)


def test_specific_intensity_table19_anchor_reproduces_reference_spectrum():
    # at the reference geometry the table19 anchor IS Table 19
    got = zodi.specific_intensity(90.0, 0.0, 1200.0, anchor="table19")
    np.testing.assert_allclose(got, 8.1e-7, rtol=1e-12)


@pytest.mark.float64_only(reason="Skyscapes Leinert cross-code reference values")
def test_pinned_against_skyscapes_leinert_x64():
    # References computed from skyscapes.background.leinert under jax x64
    # (same tables, same linear log-log interpolation, same AB zero point):
    #   leinert_zodi_mag(550, 0, 135)  = 22.406737315862767
    #   leinert_zodi_mag(550, 30, 90)  = 22.737435065297873
    #   leinert_zodi_spectral_radiance(1250, 0, 60) = 1.4217142030965463e-6
    got = zodi.surface_brightness_ab_mag(135.0, 0.0, 550.0, anchor="table19")
    np.testing.assert_allclose(got, 22.406737315862767, rtol=1e-9)
    got = zodi.surface_brightness_ab_mag(90.0, 30.0, 550.0, anchor="table19")
    np.testing.assert_allclose(got, 22.737435065297873, rtol=1e-9)
    got = zodi.specific_intensity(60.0, 0.0, 1250.0, anchor="table19")
    np.testing.assert_allclose(got, 1.4217142030965463e-06, rtol=1e-9)


def test_zodi_flux_ratio_composition():
    f0 = 1.0e10
    intensity_photon = zodi.specific_intensity(90.0, 0.0, 550.0, photon_units=True)
    expected = intensity_photon / const.rad2arcsec**2 / 1000.0 / f0
    got = zodi.zodi_flux_ratio(90.0, 0.0, 550.0, f0)
    np.testing.assert_allclose(got, expected, rtol=1e-14)


def test_backend_parity():
    """At these position knots, only table rounding and scaling remain.

    In each spectral interpolation four weighted-sum roundings act on
    abs(ln(I)) < 16 at these knots. Two radiances enter the color ratio;
    allow their propagated errors plus the ratio and intensity scaling.
    Conversion to magnitude scales relative flux error by 2.5/ln(10);
    the final log and multiplication contribute two relative roundings.
    """
    jnp = pytest.importorskip("jax.numpy")
    from hwoutils.numerics import eps

    dlon = np.array([60.0, 90.0, 135.0, 200.0])
    beta = np.array([0.0, 15.0, 45.0, 95.0])
    lam = np.array([500.0, 700.0, 1250.0, 2200.0])
    color_bound = 2 * 4 * 16 + 1
    for fn, args, bound in [
        (zodi.position_factor, (dlon, beta), 2),
        (zodi.specific_intensity_at_location, (dlon, beta), 4),
        (zodi.color_correction, (lam,), color_bound),
        (zodi.specific_intensity, (dlon, beta, lam), color_bound + 5),
    ]:
        a = fn(*args)
        b = fn(*(jnp.asarray(x) for x in args))
        np.testing.assert_allclose(b, a, rtol=bound * eps(b.dtype), atol=0)

    mag = zodi.surface_brightness_ab_mag(dlon, beta, lam)
    actual = zodi.surface_brightness_ab_mag(
        *(jnp.asarray(x) for x in (dlon, beta, lam))
    )
    epsilon = eps(actual.dtype)
    np.testing.assert_allclose(
        actual,
        mag,
        rtol=2 * epsilon,
        atol=2.5 / np.log(10) * (color_bound + 16) * epsilon,
    )


@pytest.mark.parametrize("wavelength_nm", [400.0, 500.0, 910.0, 1200.0])
def test_ayo_default_color_matches_leinert_path_color(wavelength_nm):
    """The AYO default and the position-dependent path share one color.

    Both are AB magnitudes, so the magnitude difference between a
    wavelength and V must agree whichever route produced it. A Table 19
    color applied without the lambda**2 conversion to F_nu fails this by
    2.5 * log10((lambda / 550)**2), 1.09 mag at 910 nm. Tolerance basis:
    exact algebra, both routes share the same tables.
    """
    lam = wavelength_nm
    ayo = zodi.ayo_default_ab_mag(lam) - zodi.ayo_default_ab_mag(550.0)
    path = zodi.surface_brightness_ab_mag(
        135.0, 0.0, lam, anchor="table19"
    ) - zodi.surface_brightness_ab_mag(135.0, 0.0, 550.0, anchor="table19")
    np.testing.assert_allclose(ayo, path, atol=1e-12)


def test_ayo_default_reference_wavelength_returns_reference_mag():
    np.testing.assert_allclose(zodi.ayo_default_ab_mag(550.0), 22.0, atol=1e-14)
    np.testing.assert_allclose(
        zodi.ayo_default_ab_mag(550.0, mag_v=21.5), 21.5, atol=1e-14
    )


def test_ab_color_correction_is_flambda_color_times_lambda_squared():
    lam, ref = 910.0, 550.0
    expected = zodi.color_correction(lam, ref) * (lam / ref) ** 2
    np.testing.assert_allclose(zodi.ab_color_correction(lam, ref), expected, rtol=1e-14)
    np.testing.assert_allclose(zodi.ab_color_correction(ref, ref), 1.0, rtol=1e-14)


def test_ayo_default_ab_mag_backends(xp):
    """Allow eight magnitude ULPs for log-color interpolation and AB scaling.

    Each of two interpolated log10 radiances is smaller than 6 in
    magnitude. Four weighted-sum roundings each, times 2.5, cost at most
    120 eps in magnitudes. At mag 22 one ULP is 16 eps, leaving rounding
    room for the wavelength ratio and final subtraction.
    """
    lam = xp.asarray([500.0, 910.0])
    out = zodi.ayo_default_ab_mag(lam)
    assert out.shape == (2,)
    expected = zodi.ayo_default_ab_mag(np.array([500.0, 910.0]))
    np.testing.assert_array_max_ulp(np.asarray(out), expected.astype(out.dtype), 8)
