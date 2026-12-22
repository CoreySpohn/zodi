# Conventions

This page is the contract of the library: every model, constant, unit
convention, and known cross-code difference, with sources. It is written
for maintainers of existing zodi implementations (EXOSIMS, pyEDITH,
scene simulators) who need to know exactly what a function computes
before trusting it.

## 1. Scope and design rules

The library owns *conventions*, not scenes or catalogs:

- the Leinert et al. (1998) local zodiacal light tables and their
  standard interpolation,
- the Stark et al. (2014) exozodi chain, including the grey-scatterer
  band correction,
- the unit conversions between the dialects in production use.

Geometry (look vectors, helio-ecliptic angles), star properties
(magnitudes, luminosities, spectra), and bandpasses are always caller
inputs. The package never generates random numbers: any population
distribution it exposes is a quantile function, and callers supply
uniforms.

Every function runs on numpy or JAX arrays from one source
(`zodi._xp`): numpy inputs run pure numpy, JAX inputs trace natively
(jit/vmap/grad), and numpy arrays act as backend-neutral static data
when mixed with JAX inputs. Forward-model tests compare both working
precisions against float64. Interpolation at table knots reproduces the stored ordinate
exactly. Between knots the roundoff bound depends on the ordinate scale,
and log-space spectral interpolation also accounts for the sensitivity
of the exponential. Calibration and published reference values use float64.

## 2. Local zodiacal light

### 2.1 Data

- **Table 17** (`zodi.tables.TABLE17_RAW`): brightness versus
  helio-ecliptic longitude difference $\Delta\lambda_\odot$ (19 rows,
  0-180 deg) and ecliptic latitude $\beta$ (11 columns, 0-90 deg), at
  500 nm, in units of $10^{-8}\,\mathrm{W\,m^{-2}\,sr^{-1}\,\mu m^{-1}}$.
  Cells inside the near-Sun exclusion zone are `nan` in the raw table.
- **Table 19** (`zodi.tables.TABLE19_*`): spectral radiance at the
  reference geometry (90 deg, 0 deg) at 16 wavelengths from 0.2 to
  140 um, in $\mathrm{W\,m^{-2}\,sr^{-1}\,\mu m^{-1}}$.

### 2.2 The model

$$
I(\Delta\lambda_\odot, \beta, \lambda)
  = I_{17}(\Delta\lambda_\odot, \beta)\,
    \frac{I_{19}(\lambda)}{I_{19}(500\,\mathrm{nm})}
$$

implemented by `zodi.specific_intensity`. Both angle arguments are
symmetric (absolute values are taken, after wrapping the longitude
difference onto [-180, 180] deg) and clamp to the tabulated domain.

### 2.3 Conventions with more than one implementation in the wild

**Anchoring.** Table 19 at 0.5 um reads $2.6\times10^{-6}$ while the
Table 17 reference cell reads $259\times10^{-8}$; the tables disagree
by 0.39 percent at their shared anchor point. `anchor="table17"` (the
default, matching EXOSIMS) treats Table 17 as absolute and applies
Table 19 as a ratio; `anchor="table19"` treats Table 19 as absolute
and applies Table 17 as a normalized position factor (matching
implementations that build the absolute scale from the wavelength
table, e.g. skyscapes). The two differ by the constant factor 1.0039.

**Wavelength interpolation.** This library interpolates Table 19
*linearly* in log10-log10 space. EXOSIMS uses a *quadratic spline* in
the same space. The two agree exactly at every tabulated wavelength
and differ between knots; measured against the EXOSIMS prototype over
0.4-2.5 um: -4.6 percent at 550 nm, +2.8 percent at 850 nm, -3 to -6
percent through 1.15-2.05 um, +10.5 percent at 2.5 um (past the last
optical knot at 2.2 um, where the spline's curvature is largest).
Neither choice is more faithful to the published data, which are
discrete. pyEDITH uses a *cubic spline* in the same space (550 nm over
500 nm: 0.9728 quadratic, 0.9723 cubic, 0.9284 linear). The
`interpolation` argument of `zodi.color_correction`,
`zodi.specific_intensity`, `zodi.zodi_flux_ratio` and the other
wavelength-dependent functions selects the reading: `"linear"` (the
default, unchanged), `"quadratic"` (the `scipy.interpolate.interp1d`
quadratic spline with its default end conditions, as EXOSIMS builds it)
or `"cubic"` (the same call with `kind="cubic"`, as pyEDITH builds it).
The spline coefficients are precomputed and shipped as static data, so
SciPy is not a runtime dependency, and the readings run unchanged under
NumPy and under `jax.jit` and `jax.grad`. The option reproduces the
spectral reading only: position interpolation, the inclination factor and
the zero-point system stay with each host. Outside 0.2 to 140 um every
reading clamps to the edge value, whereas the host codes raise.

Table 19 is a sparse sampling of Leinert's Eq. 14 (the Table 16 map
times the solar spectrum times a reddening factor), so interpolating
between its 16 knots loses the solar spectrum between them. Measured
against Eq. 14 in 20 percent bands the interpolated color is 5 to 10
percent off at most optical wavelengths, within the 10 to 20 percent
accuracy Leinert quotes for the maps.

**Band centre against band average.** All three codes (this library,
EXOSIMS, pyEDITH) evaluate the color at the band centre only. At the
500 and 1000 nm knots, where the interpolant has a kink, the band-centre
value overstates the 20 percent band average of the same interpolant by
3.7 percent (500 nm) and 3.3 percent (1000 nm); elsewhere the
difference is under 1 percent.

**Position interpolation.** This library is bilinear on the
(longitude, latitude) grid. EXOSIMS triangulates the grid points
(`scipy.interpolate.LinearNDInterpolator`); both are exact at every
tabulated point and differ between points: 4.8 percent at the centre
of the cell around (52.5, 37.5) deg, outside a 45 deg keep-out. An
earlier figure of 1.35 percent came from a 64-point sample and is
withdrawn. Position is the one thing the `interpolation` option does
not reproduce; pyEDITH also uses its own latitude interpolation (a
cubic in sin of the latitude), so a host adapter keeps the host's
position lookup.

**Near-Sun exclusion cells.** This library fills them with the
nearest tabulated value along the same longitude row, so queries clamp
(`zodi.tables.TABLE17_FILLED`). The EXOSIMS data file fills them with
$10^{6}$, making near-Sun pointings look catastrophically bright (a
scheduler-penalty convention). Both behaviors are legitimate; the raw
table with `nan` markers is exposed for consumers who want their own
policy.

**Power versus photon units.** Intensity *ratios* change value between
power and photon units by exactly $\lambda/\lambda_\mathrm{ref}$. All
ratios here default to power units (the native units of the Leinert
data), with `photon_units=True` applying the conversion, matching the
EXOSIMS convention of converting to photon units as the final step.

### 2.4 The flux-ratio dialect

`zodi.zodi_flux_ratio` returns the surface brightness as the
dimensionless per-arcsecond-squared ratio used by the ETC and yield
codes,

$$
f_Z = \frac{I_\mathrm{photon} / \mathrm{arcsec^2}}{F_0/\Delta\lambda},
$$

with the zero-magnitude flux density $F_0$ supplied by the caller in
their own photometric system (EXOSIMS passes
`mode["F0"]/mode["deltaLam"]`). AB-referenced consumers can instead
use `zodi.surface_brightness_ab_mag` (exact AB zero point,
$10^{23 - 48.6/2.5}$ Jy) and `zodi.units.mag_to_flux_ratio`.

### 2.5 The AYO default and color in AB

The AYO / ETC calibration convention fixes the local zodi at 22 mag
arcsec$^{-2}$ (AB) at V (550 nm) and carries it to other wavelengths
with the Table 19 color. An AB magnitude is a flux per unit frequency,
so the color must be an $F_\nu$ ratio: the Table 19 ratio times
$(\lambda/\lambda_\mathrm{ref})^2$. `zodi.ab_color_correction` is that
ratio and `zodi.ayo_default_ab_mag` applies it to the default. Applying
the $F_\lambda$ ratio of `zodi.color_correction` to an AB magnitude
instead misses $(\lambda/\lambda_V)^2$, a factor of 2.7 in flux at
910 nm; a test compares the default against the position-dependent
path to guard this.

### 2.6 Two readings of the local zodi color

The default color is Table 19 read by linear interpolation in log10-log10
space (`zodi.color_correction`), the convention of the yield and
exposure-time codes. It stays the default and is bit-for-bit unchanged.

Leinert et al. (1998) also give the color in physical form (their Eq. 14
with the reddening of Eq. 22): the solar spectrum times a color factor
relative to 500 nm,

$$
f_\mathrm{co}(\lambda, \epsilon) = 1 + s \log_{10}\frac{\lambda}{500\,\mathrm{nm}},
$$

with $s = 0.9$ for $\lambda < 500$ nm and $0.6$ for $\lambda \ge 500$ nm at
elongation $\epsilon = 90^\circ$, and $1.2$ and $0.8$ at $30^\circ$. The
slopes are linear in $\epsilon$ between $30^\circ$ and $90^\circ$ and held
outside. `zodi.reddening_factor` is $f_\mathrm{co}$, and
`zodi.solar_color_correction` is

$$
\frac{F_\odot(\lambda)\, f_\mathrm{co}(\lambda, \epsilon)}
     {F_\odot(\lambda_\mathrm{ref})\, f_\mathrm{co}(\lambda_\mathrm{ref}, \epsilon)},
$$

with the solar spectrum $F_\odot$ supplied by the caller (the library bundles
none; smooth or band-average a line-resolved spectrum first). In photon
units the ratio gains $\lambda/\lambda_\mathrm{ref}$, as for
`color_correction`.

The analytic form is the better reading for colors between about 1.0 and
1.6 um: Table 19 has no tabulated point between 1.2 and 2.2 um, and the
log-log reading between those two neighbors falls faster than the physical
form just past 1.2 um. Toward 2.2 um, where Table 19 has a tabulated point
again, the table reading is the closer one (see the evidence page for the
sizes). Its
limits: Leinert states Eq. 22 for 220 nm to 2.5 um, and the code clamps
the factor outside that range; the paper itself notes the factor is least
certain in the ultraviolet and beyond 1 um, where it is partly an
extrapolation; it describes scattered light only, not the thermal emission
that takes over beyond about 3 um; and it needs a solar spectrum.

## 3. Exozodiacal light

### 3.1 The magnitude chain

Following Stark et al. (2014, Appendix C): one zodi is the solar
optical depth at 1 AU placed at the target star's Earth-equivalent
instellation distance (EEID), $\sqrt{L_*}$ AU, where the dust receives
the same bolometric insolation as the Solar System's dust at 1 AU. For
a solar twin its V-band surface brightness there is $x = 22$ mag
arcsec$^{-2}$. Equation C4 of Stark et al. (2014) gives the surface
brightness at the EEID,

$$
I_\mathrm{EZ}^V(\mathrm{EEID}) = n_\mathrm{EZ}\, F_0^V\,
  10^{-0.4 (M_V - M_{V,\odot})}\, 10^{-0.4 x}\, \frac{1}{L_*}.
$$

The $1/L_*$ is the $1/r^2$ illumination evaluated at $r^2 = L_*$. For a
radially flat optical depth, the surface brightness at any other radius
follows the $1/r^2$ falloff measured from the EEID,
$I_\mathrm{EZ}^V(r) = I_\mathrm{EZ}^V(\mathrm{EEID})\,(\mathrm{EEID}/r)^2$,
and the luminosity cancels:

$$
I_\mathrm{EZ}(r) = n_\mathrm{EZ}\, F_0^V\,
  10^{-0.4 (M_V - M_{V,\odot})}\, 10^{-0.4 x}\,
  \frac{f_\lambda\, f(\theta)}{r^2}
$$

with $r$ in AU, $L_*$ in solar luminosities, and $M_{V,\odot} = 4.83$.
The stellar V-band luminosity enters through the magnitude term; the
bolometric luminosity only sets where the EEID lies. For a radial
profile $\tau \propto r^{-\gamma}$ the exponent becomes $2 + \gamma$
($\gamma \approx 0.34$ for the zodiacal cloud); this library adopts the
flat profile.

`zodi.exozodi_flux_ratio_v` is the general-radius chain without
$f_\lambda f(\theta)$ and without $F_0$. `zodi.jez0` is the EEID value
in the observing band, so it carries the $1/L_*$. EXOSIMS `calc_JEZ0`
(v3.6.6 and later) is the 1 AU value and omits that factor, so
`zodi.jez0` with `l_star_lsun=1` equals it, and with the star's
luminosity equals it divided by $L_*$. `zodi.scale_jez` carries the EEID
value to radius $r$:

$$
J_\mathrm{EZ}(r, n_\mathrm{EZ}, \theta)
  = J_\mathrm{EZ,0}\; n_\mathrm{EZ}\, f(\theta)
    \left(\frac{\mathrm{EEID}}{r}\right)^2
  = J_\mathrm{EZ,0}\; \frac{n_\mathrm{EZ}\, f(\theta)\, L_*}{r^2}.
$$

Because `scale_jez` multiplies by $L_*$, the chain `jez0` followed by
`scale_jez` equals the EXOSIMS chain `calc_JEZ0` followed by
`SimulatedUniverse.scale_JEZ` ($n_\mathrm{EZ}\, f(\theta) / r^2$ times
the 1 AU value) to round-off.

### 3.2 The grey-scatterer band correction

The single physical assumption behind moving the V-band definition to
other bands: the dust scatters greyly, so the scattered part of the
exozodi spectrum is proportional to the spectrum of the *illuminating
star*. Two flavors of the same assumption are in production use, and
both are implemented:

**Stellar-color flavor** (pyEDITH): scale by the star's apparent
color,

$$
f_\lambda = 10^{-0.4 (m_\lambda - m_V)},
$$

i.e. the exozodi spectrum *is* the stellar spectrum, renormalized.
`zodi.exozodi_flux_ratio_band` implements the full pyEDITH expression.

**Scattered-plus-thermal flavor** (EXOSIMS): model the spectrum as

$$
I_\mathrm{EZ}(\lambda) \propto
  f_\mathrm{star} F_*(\lambda)\,[\lambda \le 10\,\mu\mathrm{m}]
  + f_\mathrm{thermal} B_\lambda(\lambda, 261.5\,\mathrm{K}),
$$

where $B_\lambda$ is the Planck function at the Leinert local-zodi
dust temperature, the scattered term is truncated beyond 10 um, and
the two constants are calibrated by fitting the *local* zodi
wavelength dependence (Table 19) with the Sun as $F_*$. Then
$f_\lambda$ is the ratio of throughput-weighted bandpass averages
between the observing band and V
(evaluate `zodi.grey_scatter_intensity` and average over each bandpass).

For `blackbody_spectral_radiance`, the float32 CPU check covers a 31 by 13
log-spaced grid from 0.3 to 30 um and 100 to 6000 K. All 375 values in the
normal float32 range remain positive. The largest relative difference from
the float64 SI Planck law was 1.30e-5 for NumPy and 1.39e-5 for JAX, eager
and JIT. The tolerance at each wavelength and temperature scales with the
Planck exponent through $x/(1-\exp(-x))$. Below the smallest normal
float32 radiance a backend can return zero.

Because the model is linear in the two constants, the calibration is a
closed-form least-squares solve
(`zodi.fit_grey_scatter_constants`), so the constants adapt to
whatever units and normalization the caller's star spectrum carries
rather than being copied numbers tied to one code's spectrum handling.
Calibrated with a 5772 K blackbody as a solar proxy, the fit tracks
Table 19 to a few percent through the optical and reproduces the known
worst region near 3.5 um (the crossover between scattered and thermal
components) seen in the EXOSIMS documentation figure.

### 3.3 The latitudinal factor

`zodi.latitudinal_factor` implements the three published models
compared in the EXOSIMS documentation, with their differing
normalizations preserved:

- `"leinert"` (default in EXOSIMS): the Table 17 latitude profile at a
  fixed longitude (135 deg by default), normalized to its in-plane
  value. EXOSIMS interpolates this profile cubically; this library is
  piecewise linear (exact at tabulated latitudes, up to 2.3 percent
  between them, measured).
- `"lindler2006"` (Savransky et al. 2010, eq. 16), renormalized to 1
  at $\theta = 0$: $(2.44 - 0.0403\theta + 0.000269\theta^2)/2.44$.
  Verified exact against EXOSIMS.
- `"stark2014"` (Stark et al. 2014, eq. B4):
  $1.02 - 0.566\sin\theta - 0.884\sin^2\theta + 0.853\sin^3\theta$,
  which is 1.02, not 1, at $\theta = 0$. Verified exact against
  EXOSIMS.

For exozodi the model angle comes from the orbital inclination via
`zodi.theta_from_inclination` ($\theta = 90^\circ - I$ after folding
$I$ into $[0^\circ, 90^\circ]$), matching `EXOSIMS.calc_fbeta`
(verified on a 0-180 deg grid).

## 4. Dialect table

| Consumer | Quantity | Units / convention | zodi equivalent |
|---|---|---|---|
| EXOSIMS | `fZ` | flux ratio arcsec$^{-2}$, mode $F_0$ | `zodi_flux_ratio` |
| EXOSIMS | `JEZ0` | ph s$^{-1}$ m$^{-2}$ arcsec$^{-2}$ | `jez0` + `scale_jez` |
| pyEDITH | exozodi flux | flux ratio arcsec$^{-2}$ via stellar color | `exozodi_flux_ratio_band` |
| jaxedith | `Fzodi`, `Fexozodi` | flux ratio arcsec$^{-2}$, AB-referenced | `mag_to_flux_ratio` of `surface_brightness_ab_mag` |
| skyscapes (`LeinertZodi`) | spectral radiance / mag | W m$^{-2}$ sr$^{-1}$ um$^{-1}$; AB mag arcsec$^{-2}$ | `specific_intensity(anchor="table19")` |
| zodipy | emission | MJy sr$^{-1}$ | `units.intensity_to_mjy_per_sr` |

## 5. Open cross-code questions for maintainers

Documented divergences found while pinning the conventions. Where a
divergence is an error rather than a convention, the library
implements the corrected form and says so.

1. **Luminosity normalization of the exozodi (resolved).** The EXOSIMS
   Fundamental Concepts documentation starts from Eq. C4, rescales the
   solar term by $(1\ \mathrm{AU}/r)^2$, and keeps C4's $1/L_*$, giving
   $1/(L_* r^2)$. That rescales from 1 AU a value that lives at the
   EEID, so the luminosity is counted twice. EXOSIMS v3.6.6 fixed this:
   `calc_JEZ0` is now the 1 AU value (no $1/L_*$) and
   `SimulatedUniverse.scale_JEZ` applies $n_\mathrm{EZ}\, f(\theta) / r^2$
   to it. The chain agrees with `zodi.jez0` followed by `zodi.scale_jez`
   to round-off, and `zodi.jez0` with unit luminosity equals the EXOSIMS
   `calc_JEZ0`. pyEDITH `calc_exozodi_flux` returns the value at 1 AU
   and `calculate_CRbez` scales it by $r^{-2}$ with the projected
   separation, the same radial form as `zodi.scale_jez`. All three codes
   now use the same luminosity-free radial chain.
2. **Table 19 interpolation order** (section 2.3): quadratic spline
   (EXOSIMS) versus log-log linear (this library, skyscapes) is a 4.6
   percent difference at 550 nm; `interpolation="quadratic"` and
   `"cubic"` reproduce the two spline readings.
3. **Near-Sun fill policy** (section 2.3): clamp versus $10^6$
   penalty.
4. **Anchoring** (section 2.3): Table 17 versus Table 19 absolute
   scale, a constant 0.39 percent.

## References

- Leinert, C., et al. 1998, A&AS 127, 1 (Tables 17 and 19; Eqs. 14 and 22)
- Stark, C. C., et al. 2014, ApJ 795, 122 (Appendices B and C)
- Savransky, D., Kasdin, N. J., Cady, E. 2010, PASP 122, 401 (eq. 16)
- Kelsall, T., et al. 1998, ApJ 508, 44 (via zodipy, for validation)
- EXOSIMS documentation, "Fundamental Concepts: Exozodiacal Light",
  and `EXOSIMS.Prototypes.ZodiacalLight` / `TargetList`
- pyEDITH `astrophysical_scene.calc_exozodi_flux`
