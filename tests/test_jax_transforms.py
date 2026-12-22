"""jit, vmap, and grad through the shared interpolation (jax leg only)."""

import numpy as np
import pytest

from zodi._interp import interp2d_bilinear_clamped
from zodi.zodi import ab_color_correction, ayo_default_ab_mag, color_correction

jax = pytest.importorskip("jax")
jnp = jax.numpy

XG = np.linspace(0.0, 180.0, 19)
YG = np.linspace(0.0, 90.0, 10)
TABLE = (
    1e-7
    * (1.0 + np.cos(np.deg2rad(XG))[:, None] ** 2)
    * (1.0 + 0.5 * np.sin(np.deg2rad(YG))[None, :])
)
X = np.array([12.3, 88.0, 179.9, 250.0])  # last one clamps
Y = np.array([5.0, 42.0, 89.0, 95.0])


def _f(x, y):
    # numpy-static grids + traced queries: the tabulated-physics pattern
    return interp2d_bilinear_clamped(XG, YG, TABLE, x, y)


def test_jit_matches_eager_exactly():
    eager = _f(jnp.asarray(X), jnp.asarray(Y))
    jitted = jax.jit(_f)(jnp.asarray(X), jnp.asarray(Y))
    np.testing.assert_allclose(
        np.asarray(eager), np.asarray(jitted), rtol=1e-13, atol=0.0
    )


def test_jit_with_static_numpy_tables_matches_numpy():
    """Allow 12 eps of the largest ordinate at identical query coordinates.

    This covers rounding the table, forming the fractions and complementary
    weights, multiplying each corner by its weights, and three additions.
    """
    from hwoutils.testing import ulps

    x, y = jnp.asarray(X), jnp.asarray(Y)
    plain = _f(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    jitted = jax.jit(_f)(x, y)
    scale = jnp.asarray(TABLE.max(), dtype=jitted.dtype)
    np.testing.assert_allclose(jitted, plain, rtol=0, atol=float(ulps(12, scale)))


def test_vmap_matches_eager_exactly():
    eager = _f(jnp.asarray(X), jnp.asarray(Y))
    mapped = jax.vmap(_f)(jnp.asarray(X), jnp.asarray(Y))
    np.testing.assert_allclose(
        np.asarray(eager), np.asarray(mapped), rtol=1e-13, atol=0.0
    )


def test_grad_matches_central_difference():
    g = jax.grad(lambda x: _f(x, jnp.asarray(42.0)))(jnp.asarray(55.0))
    eps = 1e-6
    fd = (_f(55.0 + eps, 42.0) - _f(55.0 - eps, 42.0)) / (2 * eps)
    assert abs(float(g) - float(fd)) / abs(float(fd)) < 1e-6


def test_core_color_traces_reference_wavelength_with_scalar_target():
    """Compare traced colors, slopes and magnitudes to float64 power laws.

    Four weighted-sum roundings on each of two log intensities propagate
    through exp at the log-intensity scale. Allow eight more eps for ratios
    and powers. The derivative also differences nearby logs to form a slope:
    its relative condition number is the sum of their magnitudes divided
    by their difference. AB magnitude propagates color error through log10.

    Table 19 gives I(500)=2.6e-6 and I(700)=2.0e-6. Between them,
    I(ref)=I(500)*(ref/500)**s, s=log(2.0/2.6)/log(700/500).
    The target/reference power color is (700/ref)**s and AB color adds
    (700/ref)**2. Their reference derivatives are -s*color/ref and
    -(s+2)*color/ref. This exercises the scalar-target dispatch boundary.
    """
    from hwoutils.numerics import eps

    ref64 = np.array([540.0, 610.0])
    reference = jnp.asarray(ref64)
    epsilon = eps(reference.dtype)
    log_i = np.log([2.6e-6, 2.0e-6])
    color_rtol = (8 * abs(log_i).max() + 8) * epsilon
    slope_rtol = 4 * abs(log_i).sum() / abs(log_i[1] - log_i[0]) * epsilon
    slope = np.log(2.0 / 2.6) / np.log(700.0 / 500.0)
    for function, exponent in [
        (color_correction, slope),
        (ab_color_correction, slope + 2),
    ]:
        traced = lambda ref, function=function: function(700.0, ref)  # noqa: E731
        expected = (700.0 / ref64) ** exponent
        np.testing.assert_allclose(
            jax.jit(traced)(reference), expected, rtol=color_rtol, atol=0
        )
        grad = jax.jit(jax.vmap(jax.grad(traced)))(reference)
        np.testing.assert_allclose(
            grad, -exponent * expected / ref64, rtol=color_rtol + slope_rtol, atol=0
        )
    expected_mag = 22.0 - 2.5 * (slope + 2) * np.log10(700.0 / ref64)
    np.testing.assert_allclose(
        jax.jit(lambda ref: ayo_default_ab_mag(700.0, reference_wavelength_nm=ref))(
            reference
        ),
        expected_mag,
        atol=2.5 / np.log(10) * color_rtol,
        rtol=2 * epsilon,
    )


@pytest.mark.parametrize("kind", ["quadratic", "cubic"])
def test_table19_spline_modes_jit_and_grad_match_scipy(kind):
    """Spline readings trace under jit and differentiate through the table.

    Truth source: SciPy's ``make_interp_spline`` in log10-log10 space (the
    ``interp1d`` interpolant) and its analytic derivative, with the color
    derivative ``color * f'(x) / lambda`` for ``x = log10(lambda / um)``.
    Tolerance basis: float32 evaluation of four Horner terms, the fraction
    and the log; the measured error is about 5e-6, and 1e-4 relative
    (roughly 800 float32 epsilons) leaves margin for the derivative, which
    forms weights and widths a second time. Queries are interior so no
    clamp sits on the differentiated path.
    """
    interpolate = pytest.importorskip("scipy.interpolate")
    from zodi import tables

    x = np.log10(tables.TABLE19_WAVELENGTH_UM)
    y = np.log10(tables.TABLE19_RADIANCE_W_M2_SR_UM)
    spline = interpolate.make_interp_spline(x, y, k={"quadratic": 2, "cubic": 3}[kind])
    wave = np.geomspace(250.0, 1.2e5, 61)
    log_um = np.log10(wave / 1000.0)
    expected = 10.0 ** (spline(log_um) - spline(np.log10(0.5)))
    expected_grad = expected * spline.derivative()(log_um) / wave

    def color(lam):
        return color_correction(lam, interpolation=kind)

    lam = jnp.asarray(wave)
    np.testing.assert_allclose(jax.jit(color)(lam), expected, rtol=1e-4, atol=0)
    grad = jax.jit(jax.vmap(jax.grad(color)))(lam)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-4, atol=0)
