"""Exozodiacal light conventions of Stark et al. (2014), EXOSIMS, and pyEDITH.

One zodi of exozodiacal dust has the optical depth of the solar zodiacal
cloud at 1 AU, placed at the Earth-equivalent instellation distance
(EEID, ``sqrt(L)`` AU) of the target star, where it receives the same
bolometric insolation. For a solar twin its V-band surface brightness
there is ``x = 22`` mag arcsec-2. Stark et al. (2014, Eq. C4) give the
surface brightness at the EEID, which they apply at every planet position,

    I_EZ(EEID) = n_EZ * F0V * 10**(-0.4 (MV - MV_sun)) * 10**(-0.4 x) / L

The dependence on radius is the extension that EXOSIMS and pyEDITH make.
For a radially flat optical depth, the surface brightness at any other
radius follows the ``1/r**2`` illumination falloff measured from the EEID,
``I_EZ(r) = I_EZ(EEID) * (EEID / r)**2``. Because ``EEID**2 = L``, the
luminosity cancels:

    I_EZ(r) = n_EZ * F0V * 10**(-0.4 (MV - MV_sun)) * 10**(-0.4 x)
              * f_lambda * f(theta) / r**2

with ``r`` in AU, ``L`` in solar luminosities, and ``MV_sun = 4.83``.
The stellar V-band luminosity enters through the magnitude term; the
bolometric luminosity only sets where the EEID lies. (For a radial
profile ``tau ~ r**-gamma`` the exponent becomes ``2 + gamma``; this
module adopts the flat profile.)

The chain can store its reference value at either radius. This module
stores the value at the EEID (:func:`jez0`, with the ``1/L`` of Eq. C4)
and :func:`scale_jez` multiplies by ``L / r**2``. EXOSIMS (version 3.6.6
and later) stores the value at 1 AU (``calc_JEZ0``, without the ``1/L``)
and ``SimulatedUniverse.scale_JEZ`` multiplies by ``1 / r**2``. The two
reference values differ by the factor ``L`` and the scaled intensities
are the same.

The band correction ``f_lambda`` rests on one physical assumption: the
dust is a GREY SCATTERER, so the scattered component of the exozodi
spectrum is proportional to the spectrum of the illuminating star. Two
flavors of the same assumption are in production use:

- pyEDITH scales by the star's apparent color directly,
  ``10**(-0.4 (m_band - m_V))`` (scattered light only). This is a ratio
  in units of the observing band's zero-point flux; multiplied by the
  band zero point in the count rate it becomes the physical photon color.
  To use it here as ``f_lambda`` (a ratio of physical photon fluxes)
  multiply by ``F0_band / F0_V`` of the same photometric system.
- EXOSIMS adds the dust's thermal emission: the exozodi spectrum is
  modeled as ``F_star(lam) * f_star + B_lam(261.5 K) * f_thermal`` with
  the scattered term truncated beyond 10 um, the two constants calibrated
  once against the local zodi wavelength dependence (Leinert Table 19),
  and ``f_lambda`` computed as the ratio of bandpass-averaged intensities
  between the observing band and V. EXOSIMS writes the thermal term with
  synphot's normalized ``BlackBodyNorm1D`` and fits photon intensities, so
  its two constants are not interchangeable with the ones fitted here.

This module implements both flavors. Because the calibration model is
linear in ``(f_star, f_thermal)``, the fit is a closed-form least-squares
solve (:func:`fit_grey_scatter_constants`); the constants therefore adapt
to the normalization of the caller's star spectrum, which has to be an
energy density per unit wavelength.

Both flavors reach an observing band through the same step,
:func:`band_color_factor`: the ratio of the response-weighted mean photon
intensity of the dust spectrum in the observing band to that in the
reference (V) band, on the caller's star spectrum and bandpass samples.
The dust spectrum is the star spectrum itself for the stellar-color
flavor and :func:`grey_scatter_intensity` for the scattered-plus-thermal
flavor. This is the ``f_lambda`` that :func:`jez0` takes.

Inclination handling follows the EXOSIMS convention: the latitudinal
factor is evaluated at ``theta = 90 deg - inclination`` after folding the
inclination into [0, 90] deg, with three published models available (see
:func:`latitudinal_factor`).

Wavelengths in this module are in um. The functions that take one raise a
ValueError for a host value above 200 um, which is almost certainly in nm.
A JAX value is not checked.
"""

import functools
import math

import numpy as np
from hwoutils import constants as const

from zodi import tables
from zodi._interp import interp1d_clamped
from zodi._xp import _working_inputs, _working_namespace, array_namespace
from zodi.zodi import _REDDENING_MAX_NM, _REDDENING_MIN_NM, reddening_factor

__all__ = [
    "MAG_1ZODI_V_ARCSEC2",
    "MAX_WAVELENGTH_UM",
    "MV_SUN",
    "T_DUST_K",
    "band_average",
    "band_color_factor",
    "blackbody_spectral_radiance",
    "dust_color",
    "exozodi_flux_ratio_band",
    "exozodi_flux_ratio_v",
    "fit_grey_scatter_constants",
    "grey_scatter_intensity",
    "jez0",
    "latitudinal_factor",
    "scale_jez",
    "theta_from_inclination",
]

# Absolute V magnitude of the Sun adopted by Stark et al. (2014) and EXOSIMS.
MV_SUN = 4.83
# V-band surface brightness of 1 zodi at the EEID (Stark et al. 2014).
MAG_1ZODI_V_ARCSEC2 = 22.0
# Local zodi dust temperature reported by Leinert et al. (1998).
T_DUST_K = 261.5

# B_lambda per um, evaluated with wavelength in um throughout.
_PLANCK_UM_K = const.h * const.c / (const.k_B * const.um2m)
_SQRT_PLANCK_PREFACTOR = math.sqrt(2 * const.h * const.c**2 / const.um2m**4)

# Wavelength arguments in this module are in um. A value above this bound is
# almost certainly a nm value passed by mistake (the functions of zodi.zodi
# take nm), since the Leinert Table 19 spectrum ends at 140 um.
MAX_WAVELENGTH_UM = 200.0

_NM_PER_UM = 1000.0


def _check_wavelength_um(wavelength_um):
    """Reject a um wavelength argument that looks like nm.

    Check host wavelengths before backend conversion, including when
    another argument is a JAX array.
    """
    if array_namespace(wavelength_um) is not array_namespace():
        return
    if np.nanmax(np.asarray(wavelength_um, dtype=np.float64)) > MAX_WAVELENGTH_UM:
        raise ValueError(
            f"wavelength_um exceeds {MAX_WAVELENGTH_UM} um; exozodi functions take "
            "um (the functions of zodi.zodi take nm)"
        )


def _scatter_mask(wavelength_um, scatter_cutoff_um):
    """Compare host values in float64 and dynamic values on a float32 grid."""
    xp = array_namespace(wavelength_um, scatter_cutoff_um)
    dtype = np.float64 if xp is array_namespace() else np.float32
    return xp.asarray(wavelength_um, dtype=dtype) <= xp.asarray(
        scatter_cutoff_um, dtype=dtype
    )


def _magnitude_difference(xp, dtype, magnitude, reference):
    """Difference host magnitudes before staging the color on device."""
    if dtype is None:
        return xp.asarray(magnitude) - reference
    if array_namespace(magnitude, reference) is array_namespace():
        difference = np.asarray(magnitude) - np.asarray(reference)
        return xp.asarray(difference, dtype=dtype)
    return xp.asarray(magnitude, dtype=dtype) - xp.asarray(reference, dtype=dtype)


def _calibration_flux_scale(xp, dtype, magnitude):
    """Compute a host calibration before rounding its flux scale."""
    if dtype is None:
        return 10.0 ** (-0.4 * magnitude)
    if array_namespace(magnitude) is not array_namespace():
        magnitude = xp.asarray(magnitude, dtype=dtype)
    return xp.asarray(10.0 ** (-0.4 * magnitude), dtype=dtype)


def exozodi_flux_ratio_v(
    nzodi, mv_star, r_au, *, mag_1zodi=MAG_1ZODI_V_ARCSEC2, mv_sun=MV_SUN
):
    """V-band exozodi surface brightness in the flux-ratio dialect.

    The Stark et al. (2014) chain before band and inclination corrections,
    ``n * 10**(-0.4 (MV - MV_sun)) * 10**(-0.4 x) / r**2``, dimensionless
    per square arcsecond relative to the V-band zero-magnitude flux
    density. It depends on the star only through its V-band luminosity.
    Evaluating at the EEID, ``r_au = sqrt(L)``, recovers Stark et al.
    (2014) Eq. C4.

    Args:
        nzodi: Exozodi level in zodis.
        mv_star: Absolute V magnitude of the star.
        r_au: Circumstellar radius in AU at which to evaluate.
        mag_1zodi: V surface brightness of one zodi at the EEID in
            mag arcsec-2.
        mv_sun: Absolute V magnitude of the Sun.

    Returns:
        Flux ratio per square arcsecond.
    """
    xp, dtype = _working_namespace(nzodi, mv_star, r_au, mag_1zodi, mv_sun)
    delta_v = _magnitude_difference(xp, dtype, mv_star, mv_sun)
    return (
        xp.asarray(nzodi, dtype=dtype)
        * 10.0 ** (-0.4 * delta_v)
        * _calibration_flux_scale(xp, dtype, mag_1zodi)
        / xp.asarray(r_au, dtype=dtype) ** 2
    )


def exozodi_flux_ratio_band(
    nzodi,
    mv_star,
    vmag_star,
    band_mag_star,
    mag_1zodi=MAG_1ZODI_V_ARCSEC2,
    mv_sun=MV_SUN,
):
    """Exozodi flux ratio in an arbitrary band via the stellar apparent color.

    The pyEDITH formulation of the grey-scatterer assumption: the V-band
    surface brightness is scaled by the target star's color,
    ``10**(-0.4 (m_band - m_V))``, so the exozodi spectrum follows the
    stellar spectrum exactly (no thermal term). There is no explicit
    luminosity or radius scaling, matching
    ``pyEDITH.astrophysical_scene.calc_exozodi_flux``: the V-band factor
    equals :func:`exozodi_flux_ratio_v` at ``r = 1`` AU. pyEDITH applies
    the ``r**-2`` falloff afterwards, in ``calculate_CRbez``. The Stark
    et al. (2014) Eq. C4 value at the EEID is this divided by the
    bolometric luminosity in solar units.

    Args:
        nzodi: Exozodi level in zodis.
        mv_star: Absolute V magnitude of the star.
        vmag_star: Apparent V magnitude of the star.
        band_mag_star: Apparent magnitude of the star in the observing
            band (same photometric system as ``vmag_star``).
        mag_1zodi: V surface brightness of one zodi in mag arcsec-2.
        mv_sun: Absolute V magnitude of the Sun.

    Returns:
        Flux ratio per square arcsecond, relative to the observing band's
        zero-magnitude flux density.
    """
    xp, dtype = _working_namespace(
        nzodi, mv_star, vmag_star, band_mag_star, mag_1zodi, mv_sun
    )
    delta_v = _magnitude_difference(xp, dtype, mv_star, mv_sun)
    if dtype is None:
        vmag_star = xp.asarray(vmag_star)
    color = _magnitude_difference(xp, dtype, band_mag_star, vmag_star)
    return (
        xp.asarray(nzodi, dtype=dtype)
        * _calibration_flux_scale(xp, dtype, mag_1zodi)
        * 10.0 ** (-0.4 * delta_v)
        * 10.0 ** (-0.4 * color)
    )


def theta_from_inclination(inclination_deg):
    """Fold an orbital inclination into the latitudinal-model angle.

    Follows ``EXOSIMS.ZodiacalLight.calc_fbeta``: inclinations above
    180 deg wrap, values above 90 deg reflect (the dust disk is symmetric),
    and the model angle is ``theta = 90 deg - inclination`` so a face-on
    system (inclination 0) looks through the dust pole (theta 90 deg) and
    an edge-on system (90 deg) looks along the midplane (theta 0).

    Args:
        inclination_deg: Orbital inclination(s) in degrees, in [0, 360].
            Negative and larger angles are not folded and give an angle
            outside [0, 90].

    Returns:
        Model angle theta in degrees, in [0, 90] for inclinations in
        [0, 360].
    """
    xp = array_namespace(inclination_deg)
    beta = xp.asarray(inclination_deg)
    beta = xp.where(beta > 180.0, beta - 180.0, beta)
    beta = xp.where(beta > 90.0, 180.0 - beta, beta)
    return 90.0 - beta


@functools.cache
def _latitudinal_reference(model, interp_lon_deg, reference):
    """In-plane-normalized factor at the viewing geometry that defines one zodi."""
    if reference == "face_on":
        return float(latitudinal_factor(90.0, model, interp_lon_deg))
    if reference == "isotropic":
        # mean over uniform cos(i) with theta = 90 deg - i, so the weight is
        # cos(theta) d(theta); the 0.05 deg grid holds every table latitude
        theta = np.linspace(0.0, 90.0, 1801)
        radians = np.deg2rad(theta)
        integrand = latitudinal_factor(theta, model, interp_lon_deg) * np.cos(radians)
        steps = np.diff(radians)
        return float(0.5 * np.sum(steps * (integrand[1:] + integrand[:-1])))
    raise ValueError("reference must be 'plane', 'face_on', or 'isotropic'")


def latitudinal_factor(
    theta_deg, model="leinert", interp_lon_deg=135.0, *, reference="plane"
):
    """Latitudinal brightness factor of the dust disk.

    Three published models (see the EXOSIMS Fundamental Concepts
    documentation for their comparison figure):

    - ``"leinert"``: the Leinert Table 17 latitude profile at a fixed
      helio-ecliptic longitude (default 135 deg, near the local zodi
      minimum), normalized to its in-plane value. EXOSIMS interpolates
      this profile with a cubic spline; this implementation is piecewise
      linear, which agrees at every tabulated latitude and differs by
      up to 2.3 percent between nodes.
    - ``"lindler2006"``: the polynomial of Lindler (Savransky et al.
      2010, eq. 16), renormalized to 1 at theta = 0:
      ``(2.44 - 0.0403 theta + 0.000269 theta**2) / 2.44``.
    - ``"stark2014"``: Stark et al. (2014), eq. B4:
      ``1.02 - 0.566 sin(theta) - 0.884 sin(theta)**2
      + 0.853 sin(theta)**3`` (note this is 1.02, not 1, at theta = 0).

    Args:
        theta_deg: Latitudinal angle in degrees (for local zodi, the
            absolute ecliptic latitude; for exozodi, use
            :func:`theta_from_inclination`), in [0, 90]. Outside that range
            ``"leinert"`` holds the edge value and the two polynomials
            extrapolate.
        model: ``"leinert"``, ``"lindler2006"``, or ``"stark2014"``.
        interp_lon_deg: Table 17 longitude of the ``"leinert"`` profile;
            static configuration, snapped to the nearest tabulated
            longitude. It is not wrapped, so pass a value in [0, 180].
        reference: Viewing geometry at which one zodi has its reference
            surface brightness. ``"plane"`` (the default) is each model's
            published normalization, 1 in the plane of the disk and 1.02
            for ``"stark2014"``. The other two set the factor to 1:
            ``"face_on"`` divides by the factor at theta = 90 deg.
            ``"isotropic"`` divides by the mean of the factor over randomly
            oriented disks (uniform ``cos(inclination)``).

    Returns:
        Dimensionless latitudinal factor.
    """
    xp = array_namespace(theta_deg)
    theta = xp.asarray(theta_deg)
    if model == "lindler2006":
        factor = (2.44 - 0.0403 * theta + 0.000269 * theta**2) / 2.44
    elif model == "stark2014":
        s = xp.sin(theta * (np.pi / 180.0))
        factor = 1.02 - 0.566 * s - 0.884 * s**2 + 0.853 * s**3
    elif model == "leinert":
        row = int(np.argmin(np.abs(tables.LON_GRID_DEG - float(interp_lon_deg))))
        profile = tables.TABLE17_FILLED[row]
        profile = profile / profile[0]
        factor = interp1d_clamped(tables.BETA_GRID_DEG, profile, theta)
    else:
        raise ValueError("model must be 'leinert', 'lindler2006', or 'stark2014'")
    if reference == "plane":
        return factor
    return factor / _latitudinal_reference(model, float(interp_lon_deg), reference)


def blackbody_spectral_radiance(wavelength_um, temperature_k):
    """Planck spectral radiance ``B_lambda`` in W m-2 sr-1 um-1.

    Args:
        wavelength_um: Wavelength(s) in um.
        temperature_k: Blackbody temperature in K.

    Returns:
        Spectral radiance in W m-2 sr-1 um-1.
    """
    _check_wavelength_um(wavelength_um)
    xp, (wavelength_um, temperature_k) = _working_inputs(wavelength_um, temperature_k)
    lam = xp.asarray(wavelength_um)
    exponent = _PLANCK_UM_K / lam / xp.asarray(temperature_k)
    # Scale both half-exponentials before multiplying to retain the Wien tail.
    # -expm1(-x) retains the Rayleigh-Jeans limit for small x.
    amplitude = _SQRT_PLANCK_PREFACTOR * xp.exp(-0.5 * exponent)
    amplitude = amplitude / lam / lam
    return amplitude * (amplitude / lam) / -xp.expm1(-exponent)


def grey_scatter_intensity(
    wavelength_um,
    star_flux,
    f_star,
    f_thermal,
    t_dust_k=T_DUST_K,
    scatter_cutoff_um=10.0,
):
    """Exozodi spectrum model: grey-scattered starlight plus thermal dust.

    ``I(lam) = f_star * F_star(lam) * [lam <= cutoff]
    + f_thermal * B_lambda(lam, T_dust)``, the model fit to the local
    zodi wavelength dependence in the EXOSIMS Fundamental Concepts
    documentation. The scattered term is truncated beyond the cutoff
    (10 um by default), where scattering no longer contributes.
    Host wavelengths and cutoff are compared in float64. When either is
    a JAX value, both are compared on the float32 grid in either lane.

    Args:
        wavelength_um: Wavelength grid in um.
        star_flux: Stellar spectral flux density per unit wavelength,
            in energy units (for example W m-2 um-1), sampled on
            ``wavelength_um``. A photon density cannot be used, even with
            refitted constants, because the thermal term is an energy
            radiance. The spectrum must have the normalization of the
            spectrum that the constants were fitted with, because only the
            scattered term scales with it. A star at its flux at Earth with
            constants fitted to a radiance makes the thermal term dominate
            even in the optical.
        f_star: Scattering constant converting stellar flux to surface
            brightness (from :func:`fit_grey_scatter_constants`).
        f_thermal: Thermal constant converting ``B_lambda`` to surface
            brightness (same source).
        t_dust_k: Dust temperature in K.
        scatter_cutoff_um: Wavelength beyond which the scattered term is
            zero.

    Returns:
        Model exozodi specific intensity on ``wavelength_um``, in the
        units set by the calibration of the two constants.
    """
    _check_wavelength_um(wavelength_um)
    scatter_mask = _scatter_mask(wavelength_um, scatter_cutoff_um)
    xp, (wavelength_um, star_flux, f_star, f_thermal, t_dust_k, _) = _working_inputs(
        wavelength_um, star_flux, f_star, f_thermal, t_dust_k, scatter_cutoff_um
    )
    if xp is array_namespace():
        scatter_mask = xp.where(scatter_mask, 1.0, 0.0)
    scattered = xp.asarray(star_flux) * scatter_mask
    thermal = blackbody_spectral_radiance(wavelength_um, t_dust_k)
    return f_star * scattered + f_thermal * thermal


def fit_grey_scatter_constants(
    wavelength_um,
    star_flux,
    target_intensity,
    t_dust_k=T_DUST_K,
    scatter_cutoff_um=10.0,
):
    """Calibrate ``(f_star, f_thermal)`` against a target spectrum.

    The model is linear in the two constants, so the least-squares fit is
    the closed-form solution of the 2x2 normal equations; no iterative
    optimizer is involved. Calibrating with a solar spectrum against the
    Leinert Table 19 local zodi spectrum follows the EXOSIMS calibration
    with one difference: EXOSIMS fits photon intensities and this function
    fits energy intensities, so the relative weights of the wavelengths and
    the constants differ. The constants are valid for any star spectrum
    supplied as an energy density per unit wavelength with the same
    normalization.
    The cutoff uses the same decision precision as :func:`grey_scatter_intensity`.

    Args:
        wavelength_um: Wavelength grid in um.
        star_flux: Illuminating-star spectral flux density on the grid
            (the Sun, for the Table 19 calibration).
        target_intensity: Observed dust specific intensity on the grid
            (Table 19 values for the local zodi).
        t_dust_k: Dust temperature in K.
        scatter_cutoff_um: Scattered-term cutoff in um.

    Returns:
        Tuple ``(f_star, f_thermal)``.
    """
    xp = array_namespace(wavelength_um, star_flux, target_intensity, scatter_cutoff_um)
    _check_wavelength_um(wavelength_um)
    scatter_mask = _scatter_mask(wavelength_um, scatter_cutoff_um)
    lam = xp.asarray(wavelength_um)
    s = xp.asarray(star_flux) * xp.where(scatter_mask, 1.0, 0.0)
    b = blackbody_spectral_radiance(lam, t_dust_k)
    y = xp.asarray(target_intensity)

    ss = xp.sum(s * s)
    sb = xp.sum(s * b)
    bb = xp.sum(b * b)
    sy = xp.sum(s * y)
    by = xp.sum(b * y)
    det = ss * bb - sb * sb
    f_star = (bb * sy - sb * by) / det
    f_thermal = (ss * by - sb * sy) / det
    return f_star, f_thermal


def _trapezoid_weights(xp, dtype, wavelength_um):
    """Trapezoid node weights of a grid, differenced on the host when possible.

    The trapezoid rule on samples ``y`` is ``sum(weights * y)``: each node
    carries half the width of the interval on either side of it.
    """
    if dtype is not None and array_namespace(wavelength_um) is array_namespace():
        steps = np.diff(np.asarray(wavelength_um, dtype=np.float64))
        nodes = np.zeros(steps.size + 1)
        nodes[:-1] += steps
        nodes[1:] += steps
        return xp.asarray(0.5 * nodes, dtype=dtype)
    lam = xp.asarray(wavelength_um)
    steps = lam[1:] - lam[:-1]
    zero = xp.zeros_like(lam[:1])
    return 0.5 * (xp.concat([steps, zero]) + xp.concat([zero, steps]))


def band_average(wavelength_um, values, response):
    """Response-weighted mean of a spectrum over a bandpass.

    ``integral(values * response dlam) / integral(response dlam)``, both by
    the trapezoid rule on the caller's grid, so the result has the units of
    ``values``. The pointwise product is integrated as sampled: a caller
    who needs a finer quadrature resamples the spectrum and the response
    first. This is the specific intensity that synphot-based codes form as
    ``Observation(spectrum, bandpass).integrate() / bandpass.equivwidth()``
    when the samples are taken on the observation's own wavelength set.

    The trapezoid weights are folded into the response, so the mean is one
    matrix product of the spectra with the normalized band weights: a
    stack of ``m`` responses is applied to every spectrum at once.

    Args:
        wavelength_um: Increasing wavelength grid in um, shape ``(n,)``.
        values: Spectrum sampled on the grid, wavelength on the last axis;
            leading axes are batch axes.
        response: Bandpass response (throughput) on the same grid, in any
            normalization, nonzero somewhere on the grid. Shape ``(n,)``
            for one band or ``(m, n)`` for a stack of ``m`` bands.

    Returns:
        Band mean of ``values``, without the wavelength axis. A stack of
        responses adds a trailing band axis: spectra of shape ``(..., n)``
        and responses of shape ``(m, n)`` give ``(..., m)``.

    Raises:
        ValueError: If a host response is zero everywhere on the grid, as
            for a band that lies off it. JAX responses are not checked and
            give NaN.
    """
    _check_wavelength_um(wavelength_um)
    if array_namespace(response) is array_namespace() and not np.all(
        np.any(np.asarray(response) != 0, axis=-1)
    ):
        raise ValueError("a band response is zero everywhere on the wavelength grid")
    xp, dtype = _working_namespace(wavelength_um, values, response)
    weight = xp.asarray(response, dtype=dtype) * _trapezoid_weights(
        xp, dtype, wavelength_um
    )
    total = xp.tensordot(xp.asarray(values, dtype=dtype), weight, axes=((-1,), (-1,)))
    return total / xp.sum(weight, axis=-1)


def dust_color(wavelength_um, kind="grey"):
    """Color of the dust relative to the illuminating spectrum.

    The dimensionless factor ``rho(lam)`` that multiplies the star
    spectrum to give the scattered spectrum of the dust, normalized to 1 at
    0.5 um. Being a ratio of two spectra at one wavelength, it is the same
    in power and photon units.

    - ``"grey"``: ``rho = 1``; the dust scatters every wavelength alike and
      the exozodi has the color of its star.
    - ``"local_zodi"``: the reddening of the zodiacal light relative to the
      Sun at elongations of 90 deg and beyond (Leinert et al. 1998,
      Eq. 22), which is :func:`zodi.reddening_factor` with wavelength in
      um. Eq. 22 is stated for 0.22 to 2.5 um, and the end values are held
      outside. Applying it to another star assumes that its dust has the
      color of the solar zodiacal cloud, which is a convention and not a
      measurement.

    Args:
        wavelength_um: Wavelength in um.
        kind: ``"grey"`` or ``"local_zodi"``.

    Returns:
        Dust color factor with the shape of ``wavelength_um``.

    Raises:
        ValueError: If ``kind`` is unknown, or if a host wavelength looks
            like nm.
    """
    _check_wavelength_um(wavelength_um)
    xp = array_namespace(wavelength_um)
    lam = xp.asarray(wavelength_um) * 1.0
    if kind == "grey":
        return xp.ones_like(lam)
    if kind == "local_zodi":
        return reddening_factor(lam * _NM_PER_UM)
    raise ValueError("kind must be 'grey' or 'local_zodi'")


def _check_local_zodi_bands(wavelength_um, *responses):
    """Reject a host band with response outside the range of Leinert Eq. 22."""
    if array_namespace(wavelength_um) is not array_namespace():
        return
    # the limits are rounded to the grid's precision, so a grid may start on one
    lam = np.asarray(wavelength_um) * 1.0
    low = lam.dtype.type(_REDDENING_MIN_NM / _NM_PER_UM)
    high = lam.dtype.type(_REDDENING_MAX_NM / _NM_PER_UM)
    outside = (lam < low) | (lam > high)
    for response in responses:
        if array_namespace(response) is not array_namespace():
            continue
        if np.any((np.asarray(response) != 0) & outside):
            raise ValueError(
                "the 'local_zodi' dust color is stated for 0.22 to 2.5 um, and a "
                "band has response outside that range"
            )


def _dust_color_samples(xp, dtype, wavelength_um, color):
    """Dust color on the grid from a named curve or the caller's samples.

    A named curve on a host grid is evaluated on the host in float64
    before it is staged at the working precision.
    """
    if not isinstance(color, str):
        return xp.asarray(color, dtype=dtype)
    if array_namespace(wavelength_um) is array_namespace():
        host = np.asarray(wavelength_um, dtype=np.float64)
        return xp.asarray(dust_color(host, color), dtype=dtype)
    return dust_color(wavelength_um, color)


def band_color_factor(
    wavelength_um,
    intensity,
    response,
    reference_response,
    *,
    photon_units=True,
    dust_color="grey",
):
    """Band color factor ``f_lambda`` of a dust spectrum relative to V.

    The ratio of the band-mean intensity in the observing band to the
    band-mean intensity in the reference band, each a
    :func:`band_average` of the same spectrum. With ``photon_units`` the
    means are photon rates per unit wavelength, which is the dialect of
    :func:`jez0`: ``F0V * f_lambda`` is then the band's photon flux density
    for a V-band value of ``F0V``. The two production flavors of the
    grey-scatterer assumption differ only in the spectrum passed in:

    - stellar color (scattered light only): ``intensity`` is the star's
      spectral flux density. The result is the star's own color between
      the two bands, and no calibration constant enters.
    - scattered plus thermal: ``intensity`` is
      :func:`grey_scatter_intensity` for that star, which adds the dust's
      thermal emission. This is the EXOSIMS ``starColorFactor``.

    The stellar-color factor and the magnitude rule of
    :func:`exozodi_flux_ratio_band` describe the same spectrum in two
    dialects. For magnitudes defined through the same two responses,

        f_lambda = 10**(-0.4 (m_band - m_V)) * F0_band / F0_V

    where ``F0`` is the band mean of the zero-magnitude spectrum in the
    same units: the magnitude rule is relative to each band's own zero
    point, and this factor is relative to the V-band value.

    A dust color other than grey multiplies the spectrum inside both band
    means (see :func:`dust_color`). For smooth bands the result is the
    grey factor times the dust color at the band center over that at the
    reference band center.

    Args:
        wavelength_um: Increasing wavelength grid in um covering both
            bands, shape ``(n,)``.
        intensity: Dust or star spectrum on the grid, per unit wavelength
            in energy units (any normalization), wavelength on the last
            axis.
        response: Observing bandpass response on the grid, shape ``(n,)``
            or ``(m, n)`` for a stack of bands.
        reference_response: Reference (V) bandpass response on the grid,
            shape ``(n,)`` or ``(m, n)``. Two stacks pair band by band.
        photon_units: Weight the spectrum by wavelength so the means are
            photon rates. Pass False for an energy-unit ratio, or for a
            spectrum that is already in photon units.
        dust_color: Color of the dust relative to ``intensity``: ``"grey"``
            (the default, no change), ``"local_zodi"``, or samples of the
            color factor on the grid. It multiplies all of ``intensity``,
            a thermal term included.

    Returns:
        Dimensionless band color factor, 1 when the two responses are the
        same. A stack of responses adds a trailing band axis, as in
        :func:`band_average`.

    Raises:
        ValueError: If a host response is zero everywhere on the grid, or,
            with ``"local_zodi"``, nonzero outside 0.22 to 2.5 um. The grid
            itself may extend further. JAX responses are not checked, and
            the range is checked only when the wavelength grid is a host
            array too.
    """
    _check_wavelength_um(wavelength_um)
    if isinstance(dust_color, str) and dust_color == "local_zodi":
        _check_local_zodi_bands(wavelength_um, response, reference_response)
    xp, dtype = _working_namespace(
        wavelength_um, intensity, response, reference_response, dust_color
    )
    spectrum = xp.asarray(intensity, dtype=dtype)
    if photon_units:
        spectrum = spectrum * xp.asarray(wavelength_um, dtype=dtype)
    if not (isinstance(dust_color, str) and dust_color == "grey"):
        spectrum = spectrum * _dust_color_samples(xp, dtype, wavelength_um, dust_color)
    band = band_average(wavelength_um, spectrum, response)
    reference = band_average(wavelength_um, spectrum, reference_response)
    # one reference band for a stack of observing bands, or the reverse
    if np.ndim(response) > np.ndim(reference_response):
        reference = reference[..., None]
    elif np.ndim(reference_response) > np.ndim(response):
        band = band[..., None]
    return band / reference


def jez0(
    f0v_ph_s_m2,
    mv_star,
    l_star_lsun,
    flambda,
    bandwidth_nm,
    mag_1zodi=MAG_1ZODI_V_ARCSEC2,
    mv_sun=MV_SUN,
):
    """Reference exozodi intensity at the EEID for 1 zodi.

    ``JEZ0 = F0V * 10**(-0.4 (MV - MV_sun)) * 10**(-0.4 x) * f_lambda
    * bandwidth / L`` in ph s-1 m-2 arcsec-2 when ``F0V`` is in
    ph s-1 m-2 nm-1 and the bandwidth in nm. This is Stark et al. (2014)
    Eq. C4 in the observing band, i.e. the value at the EEID
    (``sqrt(L)`` AU), not at 1 AU. Scale to an epoch with
    :func:`scale_jez`.

    EXOSIMS ``calc_JEZ0`` (version 3.6.6 and later) is the same chain
    evaluated at 1 AU, without the division by ``L``: this function's
    value equals the EXOSIMS value divided by ``L``, this function with
    ``l_star_lsun=1`` equals the EXOSIMS value, and the scaled
    intensities agree (see :func:`scale_jez`).

    Args:
        f0v_ph_s_m2: V-band zero-magnitude flux density in
            ph s-1 m-2 nm-1 (the caller's photometric system).
        mv_star: Absolute V magnitude of the star.
        l_star_lsun: Bolometric luminosity in solar units.
        flambda: Band color scale factor (1 for V) from
            :func:`band_color_factor`, with :func:`grey_scatter_intensity`
            as the spectrum for the scattered-plus-thermal flavor or the
            star spectrum for the scattered-only flavor. It is a ratio of
            physical photon fluxes, observing band over V. A color built
            from magnitudes needs the zero-point ratio ``F0_band / F0_V``
            included.
        bandwidth_nm: Bandpass equivalent width in nm.
        mag_1zodi: V surface brightness of one zodi in mag arcsec-2.
        mv_sun: Absolute V magnitude of the Sun.

    Returns:
        Reference exozodi intensity in ph s-1 m-2 arcsec-2.
    """
    xp, dtype = _working_namespace(
        f0v_ph_s_m2,
        mv_star,
        l_star_lsun,
        flambda,
        bandwidth_nm,
        mag_1zodi,
        mv_sun,
    )
    delta_v = _magnitude_difference(xp, dtype, mv_star, mv_sun)
    return (
        xp.asarray(f0v_ph_s_m2, dtype=dtype)
        * 10.0 ** (-0.4 * delta_v)
        * _calibration_flux_scale(xp, dtype, mag_1zodi)
        * xp.asarray(flambda, dtype=dtype)
        * xp.asarray(bandwidth_nm, dtype=dtype)
        / xp.asarray(l_star_lsun, dtype=dtype)
    )


def scale_jez(jez0_value, nzodi, r_au, fbeta, l_star_lsun):
    """Scale the EEID reference intensity to an epoch's geometry.

    ``JEZ = JEZ0 * n_EZ * f(theta) * (EEID / r)**2`` with
    ``EEID**2 = L``, i.e. ``JEZ0 * n_EZ * f(theta) * L / r**2``. The
    ``1/r**2`` illumination falloff is measured from the EEID, where
    :func:`jez0` is evaluated, so the luminosity in ``JEZ0`` cancels and
    the result depends on the star only through its V-band luminosity and
    color.

    EXOSIMS (version 3.6.6 and later) carries the luminosity in the other
    place: its ``calc_JEZ0`` is the value at 1 AU, without the ``1/L``,
    and ``SimulatedUniverse.scale_JEZ`` applies ``n_EZ * f(theta) / r**2``
    to it. The two reference values differ by the factor ``L``, and for
    the same inputs ``scale_jez(jez0(...), ...)`` equals the EXOSIMS
    scaled intensity.

    Args:
        jez0_value: Reference intensity at the EEID from :func:`jez0`.
        nzodi: Exozodi level in zodis.
        r_au: Planet-star (or evaluation) radius in AU.
        fbeta: Latitudinal factor from :func:`latitudinal_factor`.
        l_star_lsun: Bolometric luminosity in solar units (the same value
            passed to :func:`jez0`).

    Returns:
        Exozodi intensity at the epoch, same units as ``jez0_value``.
    """
    xp, (jez0_value, nzodi, r_au, fbeta, l_star_lsun) = _working_inputs(
        jez0_value, nzodi, r_au, fbeta, l_star_lsun
    )
    return (
        xp.asarray(jez0_value)
        * xp.asarray(nzodi)
        * xp.asarray(fbeta)
        * xp.asarray(l_star_lsun)
        / xp.asarray(r_au) ** 2
    )
