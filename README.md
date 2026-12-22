# zodi

<p align="center">
  <a href="https://pypi.org/project/zodi/"><img src="https://img.shields.io/pypi/v/zodi.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://zodi.readthedocs.io"><img src="https://readthedocs.org/projects/zodi/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/zodi/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/zodi/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/zodi/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/zodi/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

Zodiacal and exozodiacal light brightness conventions for exoplanet imaging,
from a single source that runs on numpy and JAX.

zodi is experimental: its API may change between major versions.

## What it owns

- Local zodiacal light surface brightness: the Leinert et al. (1998)
  Table 17 position dependence and Table 19 wavelength dependence, with the
  interpolation, anchoring, and near-Sun conventions of the production
  codes stated explicitly (`zodi.specific_intensity`, `zodi.zodi_flux_ratio`).
- The V-band exozodi surface brightness of Stark et al. (2014) at the EEID,
  extended with a $1/r^2$ radial scaling measured from the EEID, which gives
  the same scaled intensity as the EXOSIMS chain anchored at 1 AU
  (`zodi.exozodi_flux_ratio_v`, `zodi.jez0`,
  `zodi.scale_jez`), the three published latitudinal models
  (`zodi.latitudinal_factor`), and the
  grey-scatterer band correction in both production flavors: the
  stellar-color scaling used by pyEDITH (`zodi.exozodi_flux_ratio_band`)
  and the scattered-plus-thermal spectrum model used by EXOSIMS, with its
  calibration as a closed-form least-squares fit
  (`zodi.fit_grey_scatter_constants`). Either flavor reaches a band from a
  host spectrum and a bandpass through `zodi.band_color_factor`.
- Unit conversions between the dialects in common use: magnitudes per
  square arcsecond, flux ratio per square arcsecond, spectral radiance,
  photon rates, and MJy per steradian (`zodi.units`).

## Documentation and evidence

Documentation is at [zodi.readthedocs.io](https://zodi.readthedocs.io).
`docs/conventions.md` states every model, constant, and known cross-code
difference with sources and measured deltas; `docs/evidence.md` lists the
main executable checks and their kind of evidence. Comparison scripts for
EXOSIMS, skyscapes, and zodipy live in `scripts/` and are runnable by
anyone with those packages installed. Current results: agreement to
round-off with the EXOSIMS closed-form models and magnitude chain, and
brightness ratios of 0.95-1.23 against the Kelsall et al. (1998) model at
1.25 um. The skyscapes script checks a wrapper around this library and is
not an independent comparison.

## Design

One implementation serves both backends through the array API standard.
Functions compute in the namespace of their array inputs (via
`array-api-compat`), so numpy callers get numpy in and numpy out with no JAX
anywhere in their dependency tree, while JAX callers get functions that jit,
vmap, and differentiate natively. Hard dependencies are `numpy`,
`array-api-compat` and the NumPy-only core of `hwoutils>=3` (constants). Importing
`zodi` alone does not import JAX; install JAX yourself to pass it JAX arrays.
The forward models support JAX's default float32 lane. Enable float64 for
reference calculations and calibration results.

The same functions evaluate a sightline directly:

```python
import jax.numpy as jnp
import zodi

radiance = zodi.specific_intensity(
    120.0,
    30.0,
    jnp.array([500.0, 550.0, 700.0]),
    photon_units=True,
    anchor="table19",
)
```

The arguments are the helioecliptic longitude and the ecliptic latitude in
degrees and the wavelengths in nm. The equinox scene models that wrap these
functions (`AYOZodi`, `LeinertZodi`, `PrecomputedZodi`, the analytic AYO
exozodi) live in skyscapes. Use
`hwoutils.constants.AB_ZERO_POINT_JY * zodi.units.mag_to_flux_ratio(mag)`
for Jy/arcsec2, or scale `zodi.ab_color_correction` by a reference flux to
construct a spectrum.

Random sampling is deliberately absent from the library, and it exposes no
population distributions, such as the number of zodis of a star.

## Not this library

Structured circumstellar disks (rings, gaps, offsets) and scene rendering
belong to scene simulators; solar-system ephemerides belong to the caller.
For thermal-infrared zodiacal emission modeling, see
[zodipy](https://github.com/Cosmoglobe/zodipy); this library covers the
reflected-light brightness conventions used in exoplanet direct imaging.

## Install

```
pip install zodi
```

The tests are in the repository and not in the installed package, so
running them needs a clone. Use the `test` extra for NumPy-only tests. To
run both JAX precision lanes, install the JAX test extra and select the
lane explicitly.

```shell
git clone https://github.com/CoreySpohn/zodi.git
cd zodi
pip install -e ".[test-jax]"
pytest --precision=float32
pytest --precision=float64
```
