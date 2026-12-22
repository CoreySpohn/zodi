"""Exozodi band color factor against recorded EXOSIMS values, without EXOSIMS.

One synthetic case serves this file and the host file beside it: blackbody
stars tabulated every 5 angstrom and scaled to a solar twin at 10 pc, a
tabulated V-like response, and 20 percent box modes sampled every angstrom
the way EXOSIMS builds them. The recorded numbers are what EXOSIMS's
``TargetList.starColorFactor`` returned for that case (EXOSIMS 3.7.0alpha at
commit 11b1a1e9, synphot 1.7.0); the host file reruns them against the
installed EXOSIMS.
"""

import ineedvalidation as vv
import numpy as np

import zodi

STAR_TEMPERATURES_K = (6500.0, 5772.0, 4900.0, 3600.0)
MODES_NM = (550.0, 1000.0, 1600.0, 4500.0)
BANDWIDTH = 0.2
STEP_AA = 1.0
# star scale relative to one solar radius at 1 kpc: a solar twin at 10 pc
STAR_SCALE = 1.0e4
# EXOSIMS get_exozodi_spectrum defaults (scattering and thermal constants)
F_STAR = 1.4410428396711273e-07
F_DUST = 2490.237961531367
TEMPLATE_AA = np.arange(1000.0, 60000.5, 5.0)
V_POINTS_AA = np.arange(4700.0, 7000.5, 50.0)
V_RESPONSE = np.exp(-0.5 * ((V_POINTS_AA - 5500.0) / 400.0) ** 2)
V_RESPONSE[[0, -1]] = 0.0

# (star temperature in K, mode wavelength in nm): EXOSIMS starColorFactor
EXOSIMS_COLOR_FACTORS = {
    (6500.0, 550.0): 1.0009162425429088,
    (5772.0, 550.0): 0.9991713440162822,
    (4900.0, 550.0): 0.9957847832482535,
    (3600.0, 550.0): 0.9846869314695865,
    (6500.0, 1000.0): 0.6242868107934584,
    (5772.0, 1000.0): 0.765299263498757,
    (4900.0, 1000.0): 1.065723169165914,
    (3600.0, 1000.0): 2.399199414844999,
    (6500.0, 1600.0): 0.2613867356553361,
    (5772.0, 1600.0): 0.34800601700480055,
    (4900.0, 1600.0): 0.5553501597298044,
    (3600.0, 1600.0): 1.7664257498963205,
    (6500.0, 4500.0): 0.13263258298316044,
    (5772.0, 4500.0): 0.21712493520637763,
    (4900.0, 4500.0): 0.4752395426903151,
    (3600.0, 4500.0): 3.0937847901366555,
}


def box_edges_aa(mode_nm):
    """Lower and upper edge of a mode's box bandpass in angstrom."""
    center = 10.0 * mode_nm
    half = 0.5 * BANDWIDTH * center
    return center - half, center + half


def zodi_color_factor(temperature_k, mode_nm):
    """Scattered-plus-thermal factor on one grid, from numpy inputs only."""
    low, high = box_edges_aa(mode_nm)
    box_aa = np.arange(low - STEP_AA, high + 1.5 * STEP_AA, STEP_AA)
    lam_aa = np.union1d(np.union1d(TEMPLATE_AA, V_POINTS_AA), box_aa)
    lam_um = 1e-4 * lam_aa
    star = STAR_SCALE * zodi.blackbody_spectral_radiance(lam_um, temperature_k)
    dust = zodi.grey_scatter_intensity(lam_um, star, F_STAR, F_DUST)
    box = ((lam_aa >= low) & (lam_aa <= high)).astype(np.float64)
    v_band = np.interp(lam_aa, V_POINTS_AA, V_RESPONSE, left=0.0, right=0.0)
    return zodi.band_color_factor(lam_um, dust, box, v_band)


@vv.case(
    "exozodi-conventions",
    "cross-code-benchmark",
    srq="exozodi band color factor of a host spectrum",
)
def test_zodi_tracks_recorded_exosims_color_factors():
    """Fails if the factor leaves the EXOSIMS dialect or the thermal term is lost.

    Tolerance basis: model-form. EXOSIMS integrates the dust spectrum on the
    observation's merged wavelength set and divides by the bandpass
    equivalent width, integrated on the bandpass's own set. For a box
    sampled as a step, a template node at a band edge removes up to one
    edge sample of the integrand from the first integral and not from the
    second. One sample over the width is 9.1e-4 for the narrowest band; the
    edge value is at most 1.33 times the band mean for these stars, so the
    bound is 1.5 samples over the width (largest observed: 1.20e-3 against
    1.36e-3). The host file closes the same comparison to 1e-12. The
    4500 nm mode is 85 to 93 percent thermal emission, so a dropped or
    rescaled thermal term fails there.
    """
    assert len(EXOSIMS_COLOR_FACTORS) == len(STAR_TEMPERATURES_K) * len(MODES_NM)
    for (temperature_k, mode_nm), recorded in EXOSIMS_COLOR_FACTORS.items():
        low, high = box_edges_aa(mode_nm)
        got = zodi_color_factor(temperature_k, mode_nm)
        np.testing.assert_allclose(
            got, recorded, rtol=1.5 * STEP_AA / (high - low), atol=0
        )
