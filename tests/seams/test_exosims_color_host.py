"""Exozodi band color factor against the installed EXOSIMS.

EXOSIMS's own ``TargetList.starColorFactor`` and
``TargetList.get_exozodi_spectrum`` run unmodified on a stand-in target list
holding the synthetic case of ``test_exosims_color_pins``: no star catalog
and no downloaded data. The same spectra and bandpasses then go through
``zodi.band_average``.
"""

from types import MethodType, SimpleNamespace

import astropy.units as u
import ineedvalidation as vv
import numpy as np
import pytest
from EXOSIMS.Prototypes.TargetList import TargetList
from synphot import Observation, SourceSpectrum, SpectralElement
from synphot.models import BlackBodyNorm1D, Box1D, Empirical1D
from synphot.units import FLAM, PHOTLAM
from test_exosims_color_pins import (
    BANDWIDTH,
    EXOSIMS_COLOR_FACTORS,
    F_DUST,
    F_STAR,
    MODES_NM,
    STAR_SCALE,
    STAR_TEMPERATURES_K,
    STEP_AA,
    TEMPLATE_AA,
    V_POINTS_AA,
    V_RESPONSE,
)

import zodi

pytestmark = pytest.mark.float64_only(reason="1e-12 equality with a float64 host")


def _template(temperature_k):
    shape = SourceSpectrum(BlackBodyNorm1D, temperature=temperature_k)
    samples = STAR_SCALE * shape(TEMPLATE_AA * u.AA, flux_unit=PHOTLAM)
    return SourceSpectrum(Empirical1D, points=TEMPLATE_AA, lookup_table=samples)


def exosims_case(cachedir):
    """Run EXOSIMS's color factor on the synthetic case; keep its inputs."""
    templates = [_template(t) for t in STAR_TEMPERATURES_K]
    target_list = SimpleNamespace(
        StarCatalogHex="synthetic",
        nStars=len(templates),
        cachedir=str(cachedir),
        vprint=lambda *args, **kwargs: None,
        Spec=np.array([f"T{t:.0f}" for t in STAR_TEMPERATURES_K]),
        standard_bands={
            "V": SpectralElement(
                Empirical1D, points=V_POINTS_AA, lookup_table=V_RESPONSE
            )
        },
        get_spectral_template=lambda s_ind, mode, Vband=False: templates[s_ind],
    )
    target_list.get_exozodi_spectrum = MethodType(
        TargetList.get_exozodi_spectrum, target_list
    )
    modes = [
        {
            "hex": f"box{lam_nm:.0f}",
            "bandpass": SpectralElement(
                Box1D,
                x_0=lam_nm * u.nm,
                width=BANDWIDTH * lam_nm * u.nm,
                step=STEP_AA,
            ),
        }
        for lam_nm in MODES_NM
    ]
    factors = {
        (t, lam_nm): float(value)
        for lam_nm, mode in zip(MODES_NM, modes, strict=True)
        for t, value in zip(
            STAR_TEMPERATURES_K,
            TargetList.starColorFactor(target_list, mode),
            strict=True,
        )
    }
    return target_list, templates, modes, factors


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    return exosims_case(tmp_path_factory.mktemp("exosims_color"))


@vv.case("exozodi-conventions", "cross-code-benchmark", basis="floating-point")
def test_installed_exosims_matches_the_recorded_values(case):
    """Fails if EXOSIMS's color factor drifts from the values the pins record."""
    factors = case[3]
    assert factors.keys() == EXOSIMS_COLOR_FACTORS.keys()
    for key, recorded in EXOSIMS_COLOR_FACTORS.items():
        np.testing.assert_allclose(factors[key], recorded, rtol=1e-12, atol=0)


def _samples(dust, band, star):
    """EXOSIMS's wavelength set for one band, and what it integrates there."""
    wave = Observation(dust, band, force="taper").waveset
    response = band(wave).value
    # EXOSIMS divides by the equivalent width on the bandpass's own set
    edge = np.trapezoid(response, wave.value) / band.equivwidth().value
    return wave.to_value(u.um), star(wave, flux_unit=FLAM).value, response, edge


@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    basis="floating-point",
    srq="exozodi band color factor of a host spectrum",
)
def test_zodi_reproduces_exosims_on_its_wavelength_sets(case):
    """Fails if zodi's band mean, photon weight or thermal units differ from EXOSIMS.

    On the wavelength set EXOSIMS integrates each band on, the zodi band
    means times the ratio of the two response integrals EXOSIMS mixes (the
    observation's set over the bandpass's own) are the same sums in another
    order: 1e-12 covers a few thousand float64 terms. The thermal constant
    is EXOSIMS's times the ratio of synphot's normalized blackbody to the
    Planck radiance, a pure unit factor.
    """
    target_list, templates, modes, factors = case
    probe = np.array([1.0, 5.0, 20.0])
    host = SourceSpectrum(BlackBodyNorm1D, temperature=zodi.T_DUST_K)
    unit = host(probe * u.um, flux_unit=FLAM).value / zodi.blackbody_spectral_radiance(
        probe, zodi.T_DUST_K
    )
    np.testing.assert_allclose(unit, unit[0], rtol=1e-12, atol=0)
    f_thermal = F_DUST * unit[0]

    def mean_photons(lam_um, flux, response):
        dust = zodi.grey_scatter_intensity(lam_um, flux, F_STAR, f_thermal)
        return zodi.band_average(lam_um, dust * lam_um, response)

    v_band = target_list.standard_bands["V"]
    for s_ind, temperature_k in enumerate(STAR_TEMPERATURES_K):
        dust = target_list.get_exozodi_spectrum(s_ind)
        lam_v, flux_v, response_v, edge_v = _samples(dust, v_band, templates[s_ind])
        mean_v = mean_photons(lam_v, flux_v, response_v)
        for lam_nm, mode in zip(MODES_NM, modes, strict=True):
            lam_m, flux_m, response_m, edge_m = _samples(
                dust, mode["bandpass"], templates[s_ind]
            )
            got = mean_photons(lam_m, flux_m, response_m) / mean_v * edge_m / edge_v
            np.testing.assert_allclose(
                got, factors[(temperature_k, lam_nm)], rtol=1e-12, atol=0
            )
