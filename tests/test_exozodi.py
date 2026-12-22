"""Exozodi chain: magnitude scalings, latitudinal models, grey-scatter fit."""

from functools import partial

import ineedvalidation as vv
import numpy as np
import pytest

from zodi import exozodi, reddening_factor


class TestFluxRatioV:
    def test_solar_twin_at_one_zodi_is_the_definition(self):
        got = exozodi.exozodi_flux_ratio_v(1.0, 4.83, 1.0)
        np.testing.assert_allclose(got, 10.0**-8.8, rtol=1e-12)

    def test_magnitude_radius_and_zodi_scalings(self):
        base = exozodi.exozodi_flux_ratio_v(1.0, 4.83, 1.0)
        np.testing.assert_allclose(
            exozodi.exozodi_flux_ratio_v(1.0, 7.33, 1.0), base / 10.0, rtol=1e-12
        )
        np.testing.assert_allclose(
            exozodi.exozodi_flux_ratio_v(1.0, 4.83, 2.0), base / 4.0, rtol=1e-12
        )
        np.testing.assert_allclose(
            exozodi.exozodi_flux_ratio_v(3.0, 4.83, 1.0), 3.0 * base, rtol=1e-12
        )

    @vv.case(
        "exozodi-conventions",
        "code-verification",
        srq="exozodi surface brightness versus stellar type and separation",
    )
    def test_reduces_to_stark_c4_at_the_eeid(self):
        """Stark et al. (2014) Eq. C4 at the EEID.

        At r = sqrt(L) AU the surface brightness is
        10**(-0.4 dMV) * (1/L) * 10**(-0.4 x), typed here from the paper.
        Tolerance basis: exact-algebra (the two sides differ only by
        floating-point evaluation order).
        """
        mv = np.array([3.5, 4.83, 6.2, 10.4])
        lum = np.array([3.0, 1.0, 0.3, 0.02])
        c4 = 10.0 ** (-0.4 * (mv - 4.83)) * 10.0**-8.8 / lum
        got = exozodi.exozodi_flux_ratio_v(1.0, mv, np.sqrt(lum))
        np.testing.assert_allclose(got, c4, rtol=1e-12)

    def test_legacy_positional_luminosity_call_is_rejected(self):
        # The removed l_star_lsun argument must not be silently read as r_au.
        with pytest.raises(TypeError):
            exozodi.exozodi_flux_ratio_v(1.0, 4.83, 1.0, 1.0)


class TestFluxRatioBand:
    def test_v_band_recovers_v_form(self):
        got = exozodi.exozodi_flux_ratio_band(1.0, 4.83, 5.0, 5.0)
        np.testing.assert_allclose(got, 10.0**-8.8, rtol=1e-12)

    def test_stellar_color_scaling_is_grey_scattering(self):
        # a star 2.5 mag brighter in the band scatters 10x more exozodi
        base = exozodi.exozodi_flux_ratio_band(1.0, 4.83, 5.0, 5.0)
        brighter = exozodi.exozodi_flux_ratio_band(1.0, 4.83, 5.0, 2.5)
        np.testing.assert_allclose(brighter, 10.0 * base, rtol=1e-12)


class TestInclinationFolding:
    def test_folding_matches_exosims_convention(self):
        np.testing.assert_allclose(exozodi.theta_from_inclination(0.0), 90.0)
        np.testing.assert_allclose(exozodi.theta_from_inclination(90.0), 0.0)
        np.testing.assert_allclose(exozodi.theta_from_inclination(135.0), 45.0)
        np.testing.assert_allclose(exozodi.theta_from_inclination(270.0), 0.0)

    def test_symmetry_about_edge_on(self):
        inc = np.array([30.0, 150.0])
        theta = exozodi.theta_from_inclination(inc)
        np.testing.assert_allclose(theta[0], theta[1])


class TestLatitudinalFactor:
    def test_lindler_normalized_at_zero(self):
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(0.0, model="lindler2006"), 1.0, rtol=1e-12
        )

    def test_stark2014_polynomial_values(self):
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(0.0, model="stark2014"), 1.02, rtol=1e-12
        )
        theta = 30.0
        s = np.sin(np.deg2rad(theta))
        expected = 1.02 - 0.566 * s - 0.884 * s**2 + 0.853 * s**3
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(theta, model="stark2014"), expected, rtol=1e-12
        )

    def test_leinert_profile_at_tabulated_latitudes(self):
        # lon 135 row of Table 17: beta 0 -> 179, beta 90 -> 77
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(0.0, model="leinert"), 1.0, rtol=1e-14
        )
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(90.0, model="leinert"), 77.0 / 179.0, rtol=1e-12
        )
        np.testing.assert_allclose(
            exozodi.latitudinal_factor(45.0, model="leinert"), 90.0 / 179.0, rtol=1e-12
        )

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError):
            exozodi.latitudinal_factor(0.0, model="nope")

    @vv.case("exozodi-conventions", "code-verification", basis="exact-algebra")
    def test_plane_reference_is_the_published_normalization(self, xp):
        """Fails if naming the default reference changes any value."""
        theta = xp.asarray(np.array([0.0, 12.5, 30.0, 61.0, 90.0]))
        for model in ("leinert", "lindler2006", "stark2014"):
            np.testing.assert_array_equal(
                np.asarray(
                    exozodi.latitudinal_factor(theta, model=model, reference="plane")
                ),
                np.asarray(exozodi.latitudinal_factor(theta, model=model)),
            )

    @vv.case(
        "exozodi-conventions",
        "code-verification",
        srq="exozodi surface brightness versus stellar type and separation",
    )
    def test_reference_constants_match_their_closed_forms(self):
        """Fails if a reference divides by the wrong constant.

        Face-on divides by the factor at theta = 90 deg. Isotropic divides
        by the mean over uniform cos(i), the integral of f(theta) cos(theta)
        over theta, which has a closed form for each model: term by term
        for the two polynomials and segment by segment for the piecewise
        linear table profile. The quadrature inside the library is a
        trapezoid rule at 0.05 deg, converged to 2e-8 (measured against a
        grid 100 times finer); the bound is 1e-7.
        """
        from zodi import tables

        deg = 180.0 / np.pi
        row = int(np.argmin(np.abs(tables.LON_GRID_DEG - 135.0)))
        profile = tables.TABLE17_FILLED[row] / tables.TABLE17_FILLED[row][0]
        beta = np.deg2rad(tables.BETA_GRID_DEG)
        slope = np.diff(profile) / np.diff(beta)
        leinert_mean = np.sum(
            profile[1:] * np.sin(beta[1:])
            - profile[:-1] * np.sin(beta[:-1])
            + slope * np.diff(np.cos(beta))
        )
        lindler_mean = (
            2.44
            - 0.0403 * deg * (np.pi / 2 - 1.0)
            + 0.000269 * deg**2 * (np.pi**2 / 4 - 2.0)
        ) / 2.44
        stark_mean = 1.02 - 0.566 / 2 - 0.884 / 3 + 0.853 / 4
        expected = {
            "leinert": (77.0 / 179.0, leinert_mean, 0.4302, 0.6643),
            "lindler2006": (0.9919 / 2.44, lindler_mean, 0.4065, 0.6290),
            "stark2014": (0.423, stark_mean, 0.4230, 0.6556),
        }
        theta = np.array([0.0, 20.0, 45.0, 90.0])
        for model, (face_on, mean, face_on_4, mean_4) in expected.items():
            plane = exozodi.latitudinal_factor(theta, model=model)
            np.testing.assert_allclose(
                plane / exozodi.latitudinal_factor(theta, model, reference="face_on"),
                face_on,
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                plane / exozodi.latitudinal_factor(theta, model, reference="isotropic"),
                mean,
                rtol=1e-7,
            )
            np.testing.assert_allclose([face_on, mean], [face_on_4, mean_4], atol=5e-5)

    def test_face_on_reference_is_one_face_on_on_both_backends(self, xp):
        """Fails if the reference constant is lost or recast on a backend."""
        for model in ("leinert", "lindler2006", "stark2014"):
            got = exozodi.latitudinal_factor(
                xp.asarray(90.0), model=model, reference="face_on"
            )
            eps = np.finfo(np.asarray(got).dtype).eps
            np.testing.assert_allclose(got, 1.0, rtol=8 * eps, atol=0)

    def test_unknown_reference_raises(self):
        with pytest.raises(ValueError, match="reference must be"):
            exozodi.latitudinal_factor(0.0, reference="nope")


class TestBlackbody:
    def test_wien_peak_location(self):
        # Wien: lambda_max = 2898 um K / T = 11.08 um at 261.5 K
        peak = 2898.0 / 261.5
        b = exozodi.blackbody_spectral_radiance
        assert b(peak, 261.5) > b(peak - 3.0, 261.5)
        assert b(peak, 261.5) > b(peak + 3.0, 261.5)

    def test_pinned_value_at_10um(self):
        # Planck B_lambda(10 um, 261.5 K) with exact SI constants:
        # x = h c / (lambda k T) = 5.5019, B = 2 h c^2 / lambda^5 / expm1(x)
        # = 4.877616640635079 W m-2 sr-1 um-1
        got = exozodi.blackbody_spectral_radiance(10.0, 261.5)
        np.testing.assert_allclose(got, 4.877616640635079, rtol=1e-9)


class TestGreyScatterFit:
    @pytest.mark.float64_only(reason="recovery of fitted grey-scatter coefficients")
    def test_closed_form_fit_recovers_synthetic_constants(self):
        lam = np.geomspace(0.2, 100.0, 40)
        star = 1e3 * lam**-2
        f_star, f_thermal = 2.5e-3, 1.7
        target = exozodi.grey_scatter_intensity(lam, star, f_star, f_thermal)
        got_star, got_thermal = exozodi.fit_grey_scatter_constants(lam, star, target)
        np.testing.assert_allclose(got_star, f_star, rtol=1e-10)
        np.testing.assert_allclose(got_thermal, f_thermal, rtol=1e-10)

    @vv.case("exozodi-conventions", "code-verification")
    def test_scatter_cutoff_excludes_long_wavelengths(self, xp):
        """Fails if backend conversion changes membership on either decision grid.

        With unit stellar flux, the masked stellar column is also the target.
        The normal equations reuse identical reductions, leaving only the
        final products, subtraction, and division. The determinant retains
        over one third of its leading product on either grid, so eight
        spacings at one bound these errors.
        """
        first_above_float32 = np.nextafter(np.float32(10.0), np.float32(11.0))
        lam = np.array(
            [10.0, np.nextafter(10.0, 11.0), 10.0 + 1e-9, first_above_float32, 11.0]
        )
        star = xp.ones(lam.size)
        host_target = xp.asarray([1.0, 0.0, 0.0, 0.0, 0.0])

        def evaluate(wavelength, flux, target):
            intensity = exozodi.grey_scatter_intensity(wavelength, flux, 1.0, 0.0)
            constants = exozodi.fit_grey_scatter_constants(wavelength, flux, target)
            return intensity, constants

        def check(result, target):
            intensity, constants = result
            np.testing.assert_array_equal(intensity, target)
            np.testing.assert_allclose(
                constants, [1.0, 0.0], rtol=0, atol=8 * np.spacing(star.dtype.type(1))
            )

        check(evaluate(lam, star, host_target), host_target)
        if xp is not np:
            jax = pytest.importorskip("jax")
            check(jax.jit(partial(evaluate, lam))(star, host_target), host_target)

            # Both wavelengths just above 10 um round to 10 on the decision grid.
            device_target = xp.asarray([1.0, 1.0, 1.0, 0.0, 0.0])
            device_lam = xp.asarray(lam)
            check(evaluate(device_lam, star, device_target), device_target)
            check(jax.jit(evaluate)(device_lam, star, device_target), device_target)

    @pytest.mark.float64_only(reason="grey-scatter calibration to Leinert Table 19")
    def test_table19_calibration_with_blackbody_sun_proxy(self):
        # reproduces the EXOSIMS calibration procedure with a 5772 K
        # blackbody standing in for the solar spectrum; the real-spectrum
        # calibration lives in the validation scripts. The UV points
        # (0.2-0.3 um) are excluded: a blackbody badly overpredicts solar
        # UV. In the optical (0.4-0.9 um), where grey scattering
        # dominates, the fit tracks Table 19 to a few percent; the known
        # worst region is the 3.5 um dip between the scattered and
        # thermal components (ratio ~0.5, visible in the EXOSIMS
        # documentation fit figure too).
        from zodi import tables

        lam = tables.TABLE19_WAVELENGTH_UM
        sun_proxy = exozodi.blackbody_spectral_radiance(lam, 5772.0)
        f_star, f_thermal = exozodi.fit_grey_scatter_constants(
            lam, sun_proxy, tables.TABLE19_RADIANCE_W_M2_SR_UM
        )
        assert f_star > 0 and f_thermal > 0
        model = exozodi.grey_scatter_intensity(lam, sun_proxy, f_star, f_thermal)
        ratio = model / tables.TABLE19_RADIANCE_W_M2_SR_UM
        optical = (lam >= 0.4) & (lam <= 0.9)
        np.testing.assert_allclose(ratio[optical], 1.0, atol=0.06)
        beyond_uv = lam >= 0.4
        assert np.all(ratio[beyond_uv] > 0.45)
        assert np.all(ratio[beyond_uv] < 1.3)


class TestWavelengthUnitGuard:
    def test_host_wavelength_above_um_limit_raises(self, xp):
        """Fails if a JAX argument bypasses the host wavelength limit."""
        lam = np.array([np.nextafter(200.0, np.inf)])
        flux = xp.ones(lam.size)
        cases = (
            (exozodi.blackbody_spectral_radiance, (xp.asarray(261.5),)),
            (exozodi.grey_scatter_intensity, (flux, 1.0, 0.0)),
            (exozodi.fit_grey_scatter_constants, (flux, flux)),
        )
        jax = pytest.importorskip("jax") if xp is not np else None
        for evaluate, args in cases:
            with pytest.raises(ValueError, match="wavelength_um exceeds"):
                evaluate(lam, *args)
            if jax is not None:
                with pytest.raises(ValueError, match="wavelength_um exceeds"):
                    jax.jit(partial(evaluate, lam))(*args)


class TestJez:
    def test_jez0_composition(self):
        got = exozodi.jez0(1e10, 4.83, 1.0, 1.0, 100.0)
        np.testing.assert_allclose(got, 1e10 * 10.0**-8.8 * 100.0, rtol=1e-12)

    def test_scale_jez(self):
        np.testing.assert_allclose(
            exozodi.scale_jez(5.0, 3.0, 2.0, 0.5, 4.0),
            5.0 * 3.0 * 0.5 * 4.0 / 4.0,
            rtol=1e-14,
        )

    def test_scale_jez_at_the_eeid_returns_the_reference_value(self):
        lum = np.array([3.0, 1.0, 0.3, 0.02])
        ref = exozodi.jez0(1e10, 4.83, lum, 1.0, 100.0)
        got = exozodi.scale_jez(ref, 2.0, np.sqrt(lum), 0.7, lum)
        np.testing.assert_allclose(got, ref * 2.0 * 0.7, rtol=1e-12)

    @vv.case(
        "exozodi-conventions",
        "code-verification",
        srq="exozodi surface brightness versus stellar type and separation",
    )
    def test_chain_matches_flux_ratio_and_is_luminosity_free(self):
        """The cached-intensity chain equals the general-radius chain.

        jez0 -> scale_jez must equal the V-band flux ratio times
        F0 * f_lambda * bandwidth * fbeta for any bolometric luminosity,
        i.e. the 1/L in jez0 cancels against (EEID / r)**2. A chain that
        double counts the luminosity fails by a factor L (0.02 to 3 here).
        Tolerance basis: exact-algebra.
        """
        f0, flam, bw, fbeta, nz = 1e10, 1.3, 100.0, 0.6, 3.0
        mv = np.array([3.5, 6.2, 10.4])
        lum = np.array([3.0, 0.3, 0.02])
        r = np.array([0.5, 1.0, 2.5])
        chain = exozodi.scale_jez(
            exozodi.jez0(f0, mv, lum, flam, bw), nz, r, fbeta, lum
        )
        direct = f0 * flam * bw * fbeta * exozodi.exozodi_flux_ratio_v(nz, mv, r)
        np.testing.assert_allclose(chain, direct, rtol=1e-12)


def _top_hat(lam, low, high):
    return ((lam >= low) & (lam <= high)).astype(np.float64)


class TestBandColor:
    LAM = np.linspace(0.4, 1.9, 61)
    V = _top_hat(LAM, 0.5, 0.6)
    BAND = _top_hat(LAM, 1.4, 1.8)

    @vv.case("exozodi-conventions", "code-verification", basis="floating-point")
    def test_reference_band_and_photon_flat_spectrum_return_one(self, xp):
        """Fails if the two band means use different weights or drop the photon weight.

        The same response in both slots divides a number by itself. An
        energy spectrum proportional to 1/lambda is flat in photons, so each
        band mean is that constant: one rounding per product and one per
        term of the four sums, at most 16 nonzero terms each.
        """
        star = xp.asarray(1e3 * self.LAM**-2)
        v, band = xp.asarray(self.V), xp.asarray(self.BAND)
        assert float(exozodi.band_color_factor(self.LAM, star, v, v)) == 1.0
        flat = xp.asarray(1.0 / self.LAM)
        got = np.asarray(exozodi.band_color_factor(self.LAM, flat, band, v))
        np.testing.assert_allclose(got, 1.0, rtol=0, atol=80 * np.finfo(got.dtype).eps)

    @vv.case(
        "exozodi-conventions",
        "code-verification",
        srq="exozodi band color factor of a host spectrum",
    )
    def test_power_law_matches_the_closed_form(self):
        """Fails if the photon weight is missing or doubled, or the ratio is inverted.

        The mean of lam**q over [a, b] is
        (b**(q + 1) - a**(q + 1)) / ((q + 1) (b - a)). An energy spectrum
        lam**-3 has q = -2 in photons and q = -3 in energy. On a grid that
        spans exactly one band the trapezoid error is h**2 q (q - 1) / 12
        lam**2, below 3e-7 for h = 1e-4 um at 0.5 um. A top hat sampled as
        a step on a wider grid adds a half-sample ramp at each edge, which
        moves the band mean by less than h / width (1e-3 here); the factor
        of about 0.11 differs from the energy form (0.04) and from its
        inverse by far more.
        """

        def mean(q, a, b):
            return (b ** (q + 1) - a ** (q + 1)) / ((q + 1) * (b - a))

        h = 1e-4
        for a, b in ((0.5, 0.6), (1.4, 1.8)):
            lam = np.linspace(a, b, round((b - a) / h) + 1)
            got = exozodi.band_average(lam, lam**-2, np.ones_like(lam))
            np.testing.assert_allclose(got, mean(-2, a, b), rtol=3e-7)

        lam = np.linspace(0.4, 1.9, 15001)
        star = lam**-3
        v, band = _top_hat(lam, 0.5, 0.6), _top_hat(lam, 1.4, 1.8)
        for photon_units, q in ((True, -2), (False, -3)):
            got = exozodi.band_color_factor(
                lam, star, band, v, photon_units=photon_units
            )
            expected = mean(q, 1.4, 1.8) / mean(q, 0.5, 0.6)
            np.testing.assert_allclose(got, expected, rtol=2e-3)

    @vv.case("exozodi-conventions", "code-verification", basis="floating-point")
    def test_scattered_only_factor_ignores_the_scattering_constant(self, xp):
        """Fails if the scattering constant survives the ratio of band means.

        The constant multiplies every term of both sums: one rounding per
        product, at most 16 nonzero terms per sum.
        """
        star = xp.asarray(1e3 * self.LAM**-2)
        v, band = xp.asarray(self.V), xp.asarray(self.BAND)
        base = np.asarray(exozodi.band_color_factor(self.LAM, star, band, v))
        for f_star in (1.4e-7, 3.0):
            dust = exozodi.grey_scatter_intensity(self.LAM, star, f_star, 0.0)
            got = exozodi.band_color_factor(self.LAM, dust, band, v)
            np.testing.assert_allclose(
                got, base, rtol=80 * np.finfo(base.dtype).eps, atol=0
            )

    @vv.case("exozodi-conventions", "code-verification")
    def test_thermal_term_matters_only_in_the_infrared(self):
        """Fails if the thermal term leaks below 2 um or is lost beyond it.

        Constants are the Table 19 fit with a 5772 K blackbody as the solar
        proxy. At 261.5 K the Wien tail is exp(-34) at 1.6 um, so the
        factor moves by less than 1e-6 there. The fit crosses near 3.5 um,
        so the thermal term carries most of a 4 to 5 um band. Beyond the
        10 um scattering cutoff the scattered-only factor is exactly zero
        and the full factor is not.
        """
        from zodi import tables

        table_lam = tables.TABLE19_WAVELENGTH_UM
        f_star, f_thermal = exozodi.fit_grey_scatter_constants(
            table_lam,
            exozodi.blackbody_spectral_radiance(table_lam, 5772.0),
            tables.TABLE19_RADIANCE_W_M2_SR_UM,
        )
        lam = np.geomspace(0.4, 30.0, 4001)
        star = exozodi.blackbody_spectral_radiance(lam, 5772.0)
        v = _top_hat(lam, 0.5, 0.6)

        def factors(low, high):
            band = _top_hat(lam, low, high)
            return tuple(
                exozodi.band_color_factor(
                    lam,
                    exozodi.grey_scatter_intensity(lam, star, f_star, thermal),
                    band,
                    v,
                )
                for thermal in (f_thermal, 0.0)
            )

        full, scattered = factors(1.44, 1.76)
        np.testing.assert_allclose(full, scattered, rtol=1e-6)
        full, scattered = factors(4.0, 5.0)
        assert full > 2.0 * scattered
        full, scattered = factors(20.0, 30.0)
        assert scattered == 0.0
        assert full > 0.0

    def test_jax_matches_numpy_on_a_narrow_host_grid(self):
        """Fails if grid steps are differenced on device, or jit or vmap changes it.

        Steps of 1e-5 um at 1.6 um are 84 float32 spacings, so steps
        differenced after staging would be wrong by about one percent each,
        and the mean of these ramps by about 1e-4. Differenced on the host,
        the float32 result carries one rounding per product and per term of
        four sums of 64 terms. The leading axis of the spectra is a batch.
        """
        jax = pytest.importorskip("jax")
        jnp = jax.numpy
        lam = 1.6 + 1e-5 * np.arange(64)
        ramp = np.linspace(0.0, 1.0, 64)
        spectra = np.stack([1.0 + ramp, 2.0 - ramp, 1.0 + ramp**2])
        band, reference = ramp, 1.0 - ramp
        expected = exozodi.band_color_factor(lam, spectra, band, reference)
        assert expected.shape == (3,)

        def one(spectrum):
            return exozodi.band_color_factor(
                lam, spectrum, jnp.asarray(band), jnp.asarray(reference)
            )

        got = jax.jit(jax.vmap(one))(jnp.asarray(spectra))
        tolerance = 4 * 64 * np.finfo(got.dtype).eps
        np.testing.assert_allclose(got, expected, rtol=tolerance, atol=0)
        np.testing.assert_allclose(
            exozodi.band_color_factor(lam, jnp.asarray(spectra), band, reference),
            expected,
            rtol=tolerance,
            atol=0,
        )

    @vv.case("exozodi-conventions", "code-verification", basis="floating-point")
    def test_stack_of_responses_matches_one_band_at_a_time(self, xp):
        """Fails if a stack of responses mixes bands or loses the band axis.

        Spectra of shape (3, n) against responses of shape (2, n) give
        (3, 2), and each column is the single-response result: the same
        sums of products in another order, one rounding per product and per
        term of two sums of 61 terms.
        """
        ramp = np.linspace(0.0, 1.0, self.LAM.size)
        spectra = xp.asarray(np.stack([1.0 + ramp, 2.0 - ramp, 1.0 + ramp**2]))
        bands = np.stack([self.BAND, 0.2 + ramp])
        v = xp.asarray(self.V)
        mean = np.asarray(exozodi.band_average(self.LAM, spectra, xp.asarray(bands)))
        factor = np.asarray(
            exozodi.band_color_factor(self.LAM, spectra, xp.asarray(bands), v)
        )
        assert mean.shape == factor.shape == (3, 2)
        tolerance = 4 * 61 * np.finfo(mean.dtype).eps
        for k, band in enumerate(bands):
            one = xp.asarray(band)
            np.testing.assert_allclose(
                mean[:, k],
                exozodi.band_average(self.LAM, spectra, one),
                rtol=tolerance,
                atol=0,
            )
            np.testing.assert_allclose(
                factor[:, k],
                exozodi.band_color_factor(self.LAM, spectra, one, v),
                rtol=2 * tolerance,
                atol=0,
            )

    @pytest.mark.float64_only(reason="finite differences at eps=1e-4")
    def test_gradients_through_spectrum_and_response(self):
        """Fails if a derivative through either band mean is wrong or stopped."""
        jax = pytest.importorskip("jax")
        from jax.test_util import check_grads

        jnp = jax.numpy
        lam = np.linspace(0.4, 1.9, 13)
        spectrum = jnp.asarray(1.0 + 0.5 * np.sin(3.0 * lam))
        band = jnp.asarray(0.2 + np.exp(-((lam - 1.5) ** 2) / 0.02))
        reference = jnp.asarray(0.2 + np.exp(-((lam - 0.6) ** 2) / 0.02))
        check_grads(
            partial(exozodi.band_color_factor, lam),
            (spectrum, band, reference),
            order=2,
            modes=("fwd", "rev"),
            eps=1e-4,
            atol=1e-4,
            rtol=1e-4,
        )

    def test_star_spectrum_needs_the_normalization_of_the_fit(self):
        """Fails if the documented cost of a wrong normalization goes stale.

        Only the scattered term scales with the star, so dividing the star
        by ten multiplies the excess over the stellar color by ten. Constants
        fitted to a 5772 K radiance with that star at its V = 5 flux at Earth
        (3.6e-10 W m-2 um-1 at 0.55 um) give 21 times the stellar color in a
        20 percent band at 1.0 um. The matched spectrum gives 1.
        """
        from zodi import tables

        table_lam = tables.TABLE19_WAVELENGTH_UM
        constants = exozodi.fit_grey_scatter_constants(
            table_lam,
            exozodi.blackbody_spectral_radiance(table_lam, 5772.0),
            tables.TABLE19_RADIANCE_W_M2_SR_UM,
        )
        lam = np.linspace(0.4, 1.9, 1501)
        star = exozodi.blackbody_spectral_radiance(lam, 5772.0)
        at_earth = 3.6e-10 / float(exozodi.blackbody_spectral_radiance(0.55, 5772.0))
        band, v = _top_hat(lam, 0.9, 1.1), _top_hat(lam, 0.5, 0.6)
        stellar = exozodi.band_color_factor(lam, star, band, v)

        def excess(scale):
            dust = exozodi.grey_scatter_intensity(lam, scale * star, *constants)
            return exozodi.band_color_factor(lam, dust, band, v) / stellar - 1.0

        np.testing.assert_allclose(excess(1.0), 0.0, atol=1e-12)
        np.testing.assert_allclose(excess(at_earth), 20.0, rtol=0.05)
        np.testing.assert_allclose(
            excess(0.1 * at_earth), 10.0 * excess(at_earth), rtol=1e-6
        )

    def test_band_off_the_grid_raises(self, xp):
        """Fails if a band with no response on the grid returns NaN.

        A response sampled outside its own support is zero everywhere, and
        its band mean would be zero over zero.
        """
        lam = np.linspace(0.4, 1.0, 61)
        values = xp.asarray(lam)
        inside, outside = _top_hat(lam, 0.5, 0.6), _top_hat(lam, 1.4, 1.8)
        for response in (outside, np.stack([inside, outside])):
            with pytest.raises(ValueError, match="zero everywhere"):
                exozodi.band_average(lam, values, response)
        with pytest.raises(ValueError, match="zero everywhere"):
            exozodi.band_color_factor(lam, values, outside, inside)


class TestDustColor:
    LAM = np.linspace(0.3, 2.5, 2201)
    V = _top_hat(LAM, 0.5, 0.6)

    @vv.case("exozodi-conventions", "code-verification", basis="exact-algebra")
    def test_normalized_at_half_a_micron(self, xp):
        """Fails if a curve is not 1 at 0.5 um or a branch of the law is swapped.

        log10(1) is exactly zero, so both curves are exactly 1 at 0.5 um.
        Away from it the law is 0.9 per decade below 0.5 um and 0.6 above;
        the float32 lane rounds the ratio, the logarithm, the product and
        the sum.
        """
        for kind in ("grey", "local_zodi"):
            assert float(exozodi.dust_color(xp.asarray(0.5), kind)) == 1.0
        lam = np.array([0.25, 0.5, 1.0, 2.0])
        got = np.asarray(exozodi.dust_color(xp.asarray(lam), "local_zodi"))
        slope = np.array([0.9, 0.6, 0.6, 0.6])
        np.testing.assert_allclose(
            got,
            1.0 + slope * np.log10(lam / 0.5),
            rtol=8 * np.finfo(got.dtype).eps,
            atol=0,
        )
        grey = np.asarray(exozodi.dust_color(xp.asarray(lam)))
        np.testing.assert_array_equal(grey, np.ones(4))

    @vv.case("exozodi-conventions", "code-verification", basis="exact-algebra")
    def test_grey_leaves_the_factor_unchanged(self, xp):
        """Fails if the grey dust color changes a band color factor.

        The grey keyword skips the product and a color of ones multiplies
        every sample by exactly 1, so all three results are bitwise equal.
        """
        star = xp.asarray(1e3 * self.LAM**-2)
        v, band = xp.asarray(self.V), xp.asarray(_top_hat(self.LAM, 1.4, 1.8))
        base = np.asarray(exozodi.band_color_factor(self.LAM, star, band, v))
        for color in ("grey", exozodi.dust_color(self.LAM), xp.ones(self.LAM.size)):
            got = exozodi.band_color_factor(self.LAM, star, band, v, dust_color=color)
            np.testing.assert_array_equal(np.asarray(got), base)

    @vv.case(
        "exozodi-conventions",
        "code-verification",
        srq="exozodi band color factor of a host spectrum",
    )
    @pytest.mark.parametrize("temperature_k", [5772.0, 3600.0])
    def test_local_zodi_factor_separates_from_the_host_color(self, xp, temperature_k):
        """Fails if the dust color enters one band mean only, or at the wrong band.

        Across a 20 percent band the dust color is nearly linear in
        wavelength, so the factor over the grey factor is the dust color at
        the band center over that at the V center. Measured departure for
        blackbody hosts: 0.07 to 0.18 percent at 5772 K and 0.10 to 0.32
        percent at 3600 K for bands at 0.7, 1.0 and 1.6 um; the bound is
        0.5 percent. A color applied to one band mean only is off by 2 to
        27 percent. The named curve and its samples on the grid agree to
        float32 rounding of two sums.
        """
        star = xp.asarray(exozodi.blackbody_spectral_radiance(self.LAM, temperature_k))
        v = xp.asarray(self.V)
        samples = xp.asarray(exozodi.dust_color(self.LAM, "local_zodi"))
        for center in (0.7, 1.0, 1.6):
            band = xp.asarray(_top_hat(self.LAM, 0.9 * center, 1.1 * center))
            grey = np.asarray(exozodi.band_color_factor(self.LAM, star, band, v))
            red = np.asarray(
                exozodi.band_color_factor(
                    self.LAM, star, band, v, dust_color="local_zodi"
                )
            )
            expected = exozodi.dust_color(center, "local_zodi") / exozodi.dust_color(
                0.55, "local_zodi"
            )
            np.testing.assert_allclose(red / grey, expected, rtol=5e-3, atol=0)
            from_samples = exozodi.band_color_factor(
                self.LAM, star, band, v, dust_color=samples
            )
            np.testing.assert_allclose(from_samples, red, rtol=1e-4, atol=0)

    def test_local_zodi_is_the_leinert_reddening_at_90_deg(self, xp):
        """Fails if the named curve and ``reddening_factor`` drift apart.

        Both are Leinert et al. (1998) Eq. 22, one in um and one in nm. The
        samples cover both slopes, the ends of the stated range, and a
        wavelength beyond each end, where both hold the end value. The bound
        is the rounding of the unit conversion and the logarithm.
        """
        lam_um = np.array([0.1, 0.22, 0.4, 0.5, 0.9, 1.6, 2.5, 4.0])
        got = np.asarray(exozodi.dust_color(xp.asarray(lam_um), "local_zodi"))
        expected = reddening_factor(1000.0 * lam_um, 90.0)
        np.testing.assert_allclose(
            got, expected, rtol=8 * np.finfo(got.dtype).eps, atol=0
        )
        assert got[0] == got[1]
        assert got[-1] == got[-2]

    def test_unknown_curve_name_raises(self):
        """Fails if a misspelled curve name passes."""
        with pytest.raises(ValueError, match="kind must be"):
            exozodi.dust_color(0.5, "blue")

    def test_local_zodi_band_must_lie_inside_the_stated_range(self, xp):
        """Fails if a band outside 0.22 to 2.5 um is given a held edge color.

        Eq. 22 is stated for that range only. The band that crosses an end
        is rejected in either role and inside a stack.
        """
        lam = np.linspace(0.1, 4.0, 391)
        star = xp.asarray(lam**-2)
        v = _top_hat(lam, 0.5, 0.6)
        inside, long, short = (
            _top_hat(lam, 1.4, 1.8),
            _top_hat(lam, 2.3, 2.7),
            _top_hat(lam, 0.15, 0.3),
        )
        for band, reference in (
            (long, v),
            (short, v),
            (v, long),
            (np.stack([inside, long]), v),
        ):
            with pytest.raises(ValueError, match=r"0\.22 to 2\.5 um"):
                exozodi.band_color_factor(
                    lam, star, band, reference, dust_color="local_zodi"
                )

    def test_a_float32_band_may_start_at_the_edge_of_the_range(self):
        """Fails if rounding 0.22 or 2.5 um to float32 puts a band outside.

        float32(0.22) is below 0.22, so a float64 comparison would reject a
        band that starts at the stated limit.
        """
        lam = np.linspace(0.22, 2.5, 229, dtype=np.float32)
        star = np.ones_like(lam)
        factor = exozodi.band_color_factor(
            lam, star, star, _top_hat(lam, 0.5, 0.6), dust_color="local_zodi"
        )
        assert np.isfinite(factor)

    def test_grid_may_extend_past_the_range_of_the_curve(self, xp):
        """Fails if samples with no response change or block the factor.

        The long grid holds the short grid as its first samples. Both bands
        vanish on the added samples, so every term added to a sum is zero.
        The sums differ only by their order of addition.
        """
        long = np.linspace(0.3, 4.0, 3701)
        short = long[:2101]
        factors = []
        for lam in (short, long):
            star = xp.asarray(exozodi.blackbody_spectral_radiance(lam, 5772.0))
            got = exozodi.band_color_factor(
                lam,
                star,
                xp.asarray(_top_hat(lam, 1.44, 1.76)),
                xp.asarray(_top_hat(lam, 0.5, 0.6)),
                dust_color="local_zodi",
            )
            factors.append(np.asarray(got))
        eps = np.finfo(factors[0].dtype).eps
        np.testing.assert_allclose(factors[1], factors[0], rtol=64 * eps, atol=0)


def test_backend_parity():
    """Check the geometry, magnitude chain, and grey spectrum against float64.

    The V chain allows 12 eps for casting, magnitude subtraction and power,
    products, and division. Folding these integer angles is exact. The
    normalized latitude table uses eight roundings; the signed cubic uses
    16 relative eps for the angle, sine, powers, products, and additions.
    Thermal error counts 12 amplitude and conversion roundings and six in
    the exponent, amplified by x/(1-exp(-x)). The positive grey spectrum
    adds twice the thermal error plus three product and sum roundings.
    """
    jnp = pytest.importorskip("jax.numpy")
    from hwoutils.numerics import eps

    lam = np.geomspace(0.3, 50.0, 12)
    star = 1e3 * lam**-2
    inc = np.array([0.0, 45.0, 135.0])
    cases = [
        (
            exozodi.exozodi_flux_ratio_v,
            (
                np.array([1.0, 3.0]),
                np.array([4.0, 5.0]),
                np.array([1.0, 1.5]),
            ),
            12,
        ),
        (exozodi.theta_from_inclination, (inc,), 0),
        (lambda t: exozodi.latitudinal_factor(t, model="leinert"), (inc,), 8),
        (lambda t: exozodi.latitudinal_factor(t, model="stark2014"), (inc,), 16),
    ]
    for fn, args, n_ops in cases:
        expected = fn(*args)
        actual = fn(*(jnp.asarray(x) for x in args))
        np.testing.assert_allclose(
            actual, expected, rtol=n_ops * eps(actual.dtype), atol=0
        )

    thermal = exozodi.blackbody_spectral_radiance(lam, 261.5)
    spectrum = exozodi.grey_scatter_intensity(lam, star, 1e-3, 2.0)
    jlam = jnp.asarray(lam)
    thermal_bound = _planck_error(lam, 261.5, thermal, jlam.dtype)
    actual = exozodi.blackbody_spectral_radiance(jlam, 261.5)
    np.testing.assert_array_less(abs(np.asarray(actual) - thermal), thermal_bound)
    actual = exozodi.grey_scatter_intensity(jlam, jnp.asarray(star), 1e-3, 2.0)
    bound = 2 * thermal_bound + 3 * eps(actual.dtype) * spectrum
    np.testing.assert_array_less(abs(np.asarray(actual) - spectrum), bound)


def test_grad_through_grey_scatter_fit():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    lam = np.geomspace(0.3, 50.0, 12)
    star = 1e3 * lam**-2
    target = exozodi.grey_scatter_intensity(lam, star, 2e-3, 1.5)

    def loss(scale):
        f_star, f_thermal = exozodi.fit_grey_scatter_constants(
            lam, jnp.asarray(star) * scale, jnp.asarray(target)
        )
        return f_star * 1e3 + f_thermal

    g = jax.grad(loss)(jnp.asarray(1.0))
    assert np.isfinite(float(g))


def _planck_error(lam_um, temperature, radiance, dtype):
    """Absolute energy-radiance error at the local Planck condition number."""
    from hwoutils.constants import c, h, k_B, um2m
    from hwoutils.numerics import eps

    x = (h * c / (k_B * um2m)) / (lam_um * temperature)
    sensitivity = x / -np.expm1(-x)
    roundoff = (12 + 6 * sensitivity) * eps(dtype) * radiance
    tiny = np.finfo(dtype).tiny
    return np.where(radiance < tiny, tiny, roundoff)


def test_blackbody_agrees_with_hwoutils(xp, precision):
    """Compare energy radiance to the photon law and the float64 Planck law.

    The logarithmic sensitivity to exponent error is x/(1-exp(-x)). Six
    roundings cover constants, input casts, nm to um, product and quotient.
    Twelve more cover lambda**-5, the occupation factor, and unit conversion.
    Below the smallest normal radiance the backend may flush to zero.
    All float64-reference values in the normal range must remain positive.
    """
    pytest.importorskip("jax")
    from hwoutils.constants import c, h, k_B, nm2m, nm2um, um2m, um2nm
    from hwoutils.conversions import photons_per_nm_per_m2_to_w_per_nm_per_m2
    from hwoutils.planck import planck_photon_radiance

    nm = np.geomspace(300.0, 30000.0, 31)[:, None]
    temp = np.geomspace(100.0, 6000.0, 13)[None, :]
    meters = nm * nm2m
    reference = (2 * h * c**2 * um2m / meters**5) / np.expm1(
        (h * c / k_B) / (meters * temp)
    )
    wavelength_nm = xp.asarray(nm, dtype=precision)
    temperature = xp.asarray(temp, dtype=precision)
    actual = np.asarray(
        exozodi.blackbody_spectral_radiance(wavelength_nm * nm2um, temperature)
    )
    assert actual.dtype == precision
    normal = reference >= np.finfo(precision).tiny
    assert np.all(actual[normal] > 0)
    bound = _planck_error(nm * nm2um, temp, reference, precision)
    np.testing.assert_array_less(abs(actual - reference), bound)

    photons = planck_photon_radiance(wavelength_nm, temperature)
    # Convert on the host so a per-nm intermediate cannot flush a normal
    # per-um result. Each independent law gets its own roundoff allowance.
    energy = (
        photons_per_nm_per_m2_to_w_per_nm_per_m2(
            np.asarray(photons, dtype=np.float64), nm
        )
        * um2nm
    )
    np.testing.assert_array_less(abs(actual - energy), 2 * bound)


@pytest.mark.float64_only(reason="mixed-precision comparison to a float64 forward")
def test_blackbody_float32_inside_float64():
    """No wide intermediates; the relative Wien error scales with x.

    At 0.4 um and 400 K the exponent exceeds the float32 exp overflow
    threshold while the radiance is normal. Use the same conditioned
    bound as the full grid, relative to each individual radiance.
    """
    jnp = pytest.importorskip("jax.numpy")
    from hwoutils.testing import assert_precision_closed, precision_pair

    law = exozodi.blackbody_spectral_radiance
    wave = jnp.asarray([0.4, 10.0, 100.0])
    temperature = jnp.asarray(400.0)
    assert_precision_closed(
        law, wave.astype(jnp.float32), temperature.astype(jnp.float32)
    )
    bound = _planck_error(0.4, 400, 1.0, np.dtype("float32"))
    precision_pair(law, (wave, temperature), bound=bound, scale=0)
