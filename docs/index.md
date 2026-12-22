# zodi

Zodiacal and exozodiacal light brightness conventions for exoplanet
imaging, from a single source that runs on numpy and JAX.

The library owns the conventions behind the exoplanet yield and
exposure-time codes: the Leinert et al. (1998) local zodi tables and
the ways the codes interpolate them, the exozodi surface brightness of
Stark et al. (2014) with the radial scaling and the grey-scatterer band
corrections of EXOSIMS and pyEDITH, and the conversions between the
surface-brightness dialects in production use. Geometry, star properties,
spectra, and bandpasses are always caller inputs.

Start with the [conventions](conventions.md) page: it states every
model, constant, and known cross-code difference, with sources and
measured deltas. The [evidence](evidence.md) page lists the main
executable checks and the kind of evidence each one provides.

```{toctree}
:maxdepth: 1

conventions
evidence
api
```
