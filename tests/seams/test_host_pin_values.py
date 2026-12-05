"""Zodi's half of every host cross-check pin, asserted without either host.

The host seam files (``test_exosims_pins.py`` and ``test_pyedith_pins.py``)
compare zodi against EXOSIMS and pyEDITH and are dropped from collection when
the host is not installed. These tests run the same argument tuples (shared
through ``test_pin_cases.py``) against an independent reference, so a machine
without the hosts, such as CI, still fails when zodi moves off the value the
host agreement was established at. They need NumPy and SciPy only; the array
backends come from the ``xp`` fixture.

Each test names its reference: the Leinert tables typed a second time with
``scipy.interpolate.interp1d`` or ``numpy.interp`` readings, the Stark et al.
(2014) exozodi relation written out, or the published latitudinal
polynomials. Values that equal a host result are also compared with the live
host in the host files, which is how the host agreement was shown.

Labels in the ids: ``color`` is the Table 19 wavelength color relative to
500 nm in power units; ``fz`` is the local zodi flux ratio through the
Table 17 anchor at the (135, 30) degree node with a zero point of 1e8
photons per second per square meter per nanometer; the degree and ``pole``
ids are the Table 19 anchor at that ecliptic latitude with the pyEDITH
Johnson zero point.
"""

import ineedvalidation as vv
import numpy as np
import pytest
from test_pin_cases import (
    BAND_COLOR,
    BANDWIDTH_NM,
    CELL_100_52,
    CELL_CENTER,
    COLOR_ROWS,
    DISTANCE_AU,
    FZ_F0_M2,
    FZ_ROWS,
    INCLINATION_DEG,
    LUMINOSITY,
    MV,
    N_ZODI,
    PYEDITH_ROWS,
    TABLE17_BETA,
    TABLE17_ROW_135,
    TABLE17_UNIT,
    bilinear,
    color,
    exozodi_v_band,
    f0_m2,
    flux_ratio,
    lindler2006,
    stark2014,
    table17_latitudinal,
)

import zodi

# Rounding operations allowed in either precision lane, as a multiple of the
# dtype epsilon times the value. Basis: floating-point. Each value takes two
# table reads, a base-ten logarithm and power, and a unit conversion, and the
# SciPy reference carries its own rounding. The largest float64 deviation from
# the reference over the color and flux-ratio rows is 28 epsilons; the bound is
# three and a half times that. In float32 the bound is 1.2e-5 of the value,
# far below the 1 percent shift any real change in these readings produces.
ROUNDINGS = 100

# EXOSIMS V-band zero point, ph s-1 m-2 nm-1: Vega integrated through the
# Johnson V filter, an independently computed host value (see the EXOSIMS
# file, which asserts it against the host).
F0V_EXOSIMS_PHOTONS_M2 = 100049145.6598009


@pytest.fixture
def read(xp, precision):
    """Return a converter from a Python float to an array of the lane dtype."""

    def make(value):
        return xp.asarray(value, dtype=precision)

    return make


def _assert_pinned(actual, expected, precision):
    """Compare each element at ``ROUNDINGS`` epsilons of its own magnitude."""
    expected = np.atleast_1d(np.asarray(expected, dtype=precision))
    actual = np.atleast_1d(np.asarray(actual, dtype=precision))
    assert actual.shape == expected.shape
    eps = np.finfo(precision).eps
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=ROUNDINGS * eps * abs(float(want))
        )


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(("wavelength", "keywords"), COLOR_ROWS)
def test_table19_color_values(read, precision, wavelength, keywords):
    """Fails if the Table 19 color at a pinned wavelength moves.

    Reference: ``interp1d`` of the typed Table 19 ordinates in log10-log10,
    with the kind named by the keywords (linear when none is passed, which
    pins the public default). The 500 and 1000 nm rows are tabulated points,
    where all readings agree; at 550 nm the readings differ by 4.6 percent
    (linear against quadratic) and 0.05 percent (quadratic against cubic).
    Tolerance basis: floating-point, ``ROUNDINGS`` epsilons of the value.
    """
    kind = keywords.get("interpolation", "linear")
    actual = zodi.color_correction(read(wavelength), **keywords)
    _assert_pinned(actual, color(wavelength, kind), precision)


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("point", "expected"),
    [
        pytest.param(
            (135.0, 30.0),
            float(np.interp(30.0, TABLE17_BETA, TABLE17_ROW_135)) * TABLE17_UNIT,
            id="t17-node-135-30",
        ),
        pytest.param(
            CELL_100_52["point"], bilinear(CELL_100_52), id="t17-off-node-100-52"
        ),
        pytest.param(
            CELL_CENTER["point"], bilinear(CELL_CENTER), id="t17-cell-center-52.5-37.5"
        ),
    ],
)
def test_table17_position_values(read, precision, point, expected):
    """Fails if the bilinear Table 17 read moves at a node or off a node.

    Reference: the tabulated cell values (110 at the node; the four corners
    of the cell for the others) blended bilinearly by hand. Tolerance basis:
    floating-point, ``ROUNDINGS`` epsilons of the value.
    """
    actual = zodi.specific_intensity_at_location(read(point[0]), read(point[1]))
    _assert_pinned(actual, expected, precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("model", "theta", "reference"),
    [
        pytest.param("leinert", 30.0, table17_latitudinal, id="fbeta-table17-30deg"),
        pytest.param("leinert", 37.5, table17_latitudinal, id="fbeta-table17-37.5deg"),
        pytest.param("lindler2006", 30.0, lindler2006, id="fbeta-lindler-30deg"),
        pytest.param("stark2014", 30.0, stark2014, id="fbeta-stark-30deg"),
    ],
)
def test_latitudinal_factor_values(read, precision, model, theta, reference):
    """Fails if a latitudinal model moves from its published definition.

    Reference: the 135 degree Table 17 row divided by its ecliptic value
    (linear in latitude, so 37.5 degrees is the mean of the 30 and 45 degree
    nodes), the Savransky et al. (2010) polynomial and the Stark et al.
    (2014) polynomial, each written out. Tolerance basis: floating-point,
    ``ROUNDINGS`` epsilons of the value.
    """
    actual = zodi.latitudinal_factor(read(theta), model=model)
    _assert_pinned(actual, reference(theta), precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
def test_exozodi_reference_intensity_values(read, precision):
    """Fails if ``jez0`` or the scaling chain moves from the Stark relation.

    Reference: the Stark et al. (2014) V-band relation written out,
    ``F0V * 10**(-0.4 (MV - 4.83)) * 10**(-0.4 * 22) * color * bandwidth``
    for the 1 AU value (no luminosity dependence), scaled by
    ``n * f(theta) / r**2`` with the independent Table 17 latitudinal factor
    at inclination 60 degrees (theta 30). A solar twin in a 1 nm band with
    unit color is ``F0V * 10**-8.8``. The chain also reproduces with the true
    luminosity in both ``jez0`` and ``scale_jez``. Tolerance basis:
    floating-point, ``ROUNDINGS`` epsilons of the value.
    """
    f0v = read(F0V_EXOSIMS_PHOTONS_M2)
    one = read(1.0)
    twin = zodi.jez0(f0v, read(4.83), one, one, one)
    _assert_pinned(twin, F0V_EXOSIMS_PHOTONS_M2 * 10.0**-8.8, precision)

    reference = F0V_EXOSIMS_PHOTONS_M2 * exozodi_v_band(MV) * BAND_COLOR * BANDWIDTH_NM
    mv, lum, band_color = read(MV), read(LUMINOSITY), read(BAND_COLOR)
    bandwidth = read(BANDWIDTH_NM)
    _assert_pinned(zodi.jez0(f0v, mv, one, band_color, bandwidth), reference, precision)

    fbeta_ref = table17_latitudinal(90.0 - INCLINATION_DEG)
    expected = reference * N_ZODI * fbeta_ref / DISTANCE_AU**2
    fbeta = zodi.latitudinal_factor(zodi.theta_from_inclination(read(INCLINATION_DEG)))
    distance, n_zodi = read(DISTANCE_AU), read(N_ZODI)
    flat = zodi.scale_jez(
        zodi.jez0(f0v, mv, one, band_color, bandwidth), n_zodi, distance, fbeta, one
    )
    _assert_pinned(flat, expected, precision)
    true_lum = zodi.scale_jez(
        zodi.jez0(f0v, mv, lum, band_color, bandwidth), n_zodi, distance, fbeta, lum
    )
    _assert_pinned(true_lum, expected, precision)


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(("wavelength", "keywords"), FZ_ROWS)
def test_local_zodi_flux_ratio_table17_anchor(read, precision, wavelength, keywords):
    """Fails if the default Table 17 anchored flux ratio moves.

    The call passes no ``anchor`` (the public default) and, where the row
    has none, no ``interpolation``. Reference: the 135 degree Table 17 value
    at 30 degrees times the independent color, converted to photons per
    arcsecond squared per nanometer with the hwoutils Planck constant, speed
    of light and steradian conversion, over the zero point. Tolerance basis:
    floating-point, ``ROUNDINGS`` epsilons of the value.
    """
    kind = keywords.get("interpolation", "linear")
    actual = zodi.zodi_flux_ratio(
        read(135.0), read(30.0), read(wavelength), read(FZ_F0_M2), **keywords
    )
    expected = flux_ratio(30.0, wavelength, FZ_F0_M2, "table17", kind)
    _assert_pinned(actual, expected, precision)


@vv.case("local-zodi", "code-verification", basis="floating-point")
@pytest.mark.parametrize(("beta", "wavelength", "keywords"), PYEDITH_ROWS)
def test_local_zodi_flux_ratio_table19_anchor(
    read, precision, beta, wavelength, keywords
):
    """Fails if the Table 19 anchored flux ratio moves.

    The call passes ``anchor="table19"`` (the pyEDITH convention) and, where
    the row has none, no ``interpolation``. Reference: the Table 19 radiance
    read with ``interp1d`` times the 135 degree Table 17 row (linear in
    latitude) over its (90, 0) reference cell, converted to photons per
    arcsecond squared per nanometer over the Johnson zero point. Tolerance
    basis: floating-point, ``ROUNDINGS`` epsilons of the value.
    """
    kind = keywords.get("interpolation", "linear")
    f0 = f0_m2(wavelength)
    actual = zodi.zodi_flux_ratio(
        read(135.0),
        read(beta),
        read(wavelength),
        read(f0),
        anchor="table19",
        **keywords,
    )
    _assert_pinned(actual, flux_ratio(beta, wavelength, f0, "table19", kind), precision)


@vv.case("exozodi-conventions", "code-verification", basis="floating-point")
def test_band_exozodi_values(read, precision):
    """Fails if the stellar-color exozodi or its radial scaling moves.

    Reference: the Stark et al. (2014) relation written out. A solar twin
    seen in V at one zodi is ``10**-8.8`` per square arcsecond. The colored
    star has absolute magnitude 5.2, apparent magnitude 5.2 (10 pc), 3 zodi
    and a band magnitude 0.3 brighter than V; the radial rows divide the V
    chain by ``r**2`` with ``r`` in AU. Tolerance basis: floating-point,
    ``ROUNDINGS`` epsilons of the value.
    """
    twin = zodi.exozodi_flux_ratio_band(read(1.0), read(4.83), read(4.83), read(4.83))
    _assert_pinned(twin, 10.0**-8.8, precision)

    band = zodi.exozodi_flux_ratio_band(read(3.0), read(5.2), read(5.2), read(4.9))
    colored = exozodi_v_band(5.2, 3.0) * 10.0 ** (-0.4 * (4.9 - 5.2))
    _assert_pinned(band, colored, precision)
    for radius in (1.0, 0.5):
        chain = zodi.exozodi_flux_ratio_v(read(3.0), read(5.2), read(radius))
        _assert_pinned(chain, exozodi_v_band(5.2, 3.0) / radius**2, precision)
