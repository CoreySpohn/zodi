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
- the V-band exozodi surface brightness of Stark et al. (2014), with the
  $1/r^2$ radial scaling of EXOSIMS and the grey-scatterer band
  corrections of EXOSIMS and pyEDITH,
- the unit conversions between the dialects in production use.

Geometry (look vectors, helio-ecliptic angles), star properties
(magnitudes, luminosities, spectra), and bandpasses are always caller
inputs. The package generates no random numbers and exposes no population
distributions.

Every function runs on numpy or JAX arrays from one source
(`zodi._xp`): numpy inputs run pure numpy, JAX inputs trace natively
(jit/vmap/grad), and numpy arrays act as backend-neutral static data
when mixed with JAX inputs. Forward-model tests compare both working
precisions against float64. At a table knot, a lookup in linear space
(`zodi.specific_intensity_at_location`) returns the stored value exactly.
Spectral reads, which go through logarithms, and normalized factors agree
with it to rounding. Between knots the roundoff bound depends on the ordinate scale,
and log-space spectral interpolation also accounts for the sensitivity
of the exponential. Calibration and published reference values use float64.

## 2. Local zodiacal light

### 2.1 Data

- **Table 17** (`zodi.tables.TABLE17_RAW`): brightness versus
  helio-ecliptic longitude difference $\Delta\lambda_\odot$ (19 rows,
  0-180 deg) and ecliptic latitude $\beta$, at 500 nm, in units of
  $10^{-8}\,\mathrm{W\,m^{-2}\,sr^{-1}\,\mu m^{-1}}$. The printed table has
  10 latitude columns, 0-75 deg. The 11th column here, at 90 deg, is the
  value at the ecliptic pole, 77, which the paper gives in the caption.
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

**Anchoring.** Table 19 at 0.5 um reads $2.6\times10^{-6}$ and the
Table 17 reference cell reads $259\times10^{-8}$. These are the same
value printed to two and to three figures, 0.39 percent apart at
the shared anchor point. `anchor="table17"` (the
default, matching `EXOSIMS.ZodiacalLight.Stark`) treats Table 17 as
absolute and applies Table 19 as a ratio; `anchor="table19"` treats
Table 19 as absolute and applies Table 17 as a normalized position
factor (the choice of pyEDITH, and of `skyscapes.LeinertZodi`, which
calls this function). The two differ by the constant factor 1.0039.

**Wavelength interpolation.** This library interpolates Table 19
*linearly* in log10-log10 space. EXOSIMS uses a *quadratic spline* in
the same space. The two agree exactly at every tabulated wavelength
and differ between knots. Relative to the quadratic spline, the linear
reading is 4.6 percent low at 550 nm. Its largest differences between 0.4
and 2.5 um are -7.7 percent at 437 nm, -5.9 percent at 598 nm, +3.0 percent
at 832 nm, -6.1 percent at 1.77 um, and +10.5 percent at 2.5 um.
Neither choice is more faithful to the published data, which are
discrete. pyEDITH uses a *cubic spline* in the same space (550 nm over
500 nm: 0.9728 quadratic, 0.9723 cubic, 0.9284 linear). The
`interpolation` argument of `zodi.color_correction`,
`zodi.specific_intensity`, `zodi.zodi_flux_ratio` and the other
functions of `zodi.zodi` that read Table 19 selects the reading: `"linear"` (the
default), `"quadratic"` (the `scipy.interpolate.interp1d`
quadratic spline with its default end conditions, as EXOSIMS builds it)
or `"cubic"` (the same call with `kind="cubic"`, as pyEDITH builds it).
The spline coefficients are precomputed and shipped as static data, so
SciPy is not a runtime dependency, and the readings run unchanged under
NumPy and under `jax.jit` and `jax.grad`. The option reproduces the
spectral reading only: position interpolation, the inclination factor and
the zero-point system stay with each host. Outside 0.2 to 140 um every
reading clamps to the edge value, whereas the host codes raise.

From 0.3 to 1.0 um, Table 19 is a sparse sampling of Leinert's Eq. 14 (the
Table 16 map times the solar spectrum times a reddening factor), so
interpolating between its knots loses the solar spectrum between them. Its
infrared entries come from COBE measurements. Compare the color read at the
band center with Eq. 14 averaged over a 20 percent band, using the CALSPEC
solar spectrum and setting the two equal at 500 nm. From 550 to 900 nm the
reading is 4 to 9 percent low, comparable to the accuracy of the maps
(Leinert et al. quote 10 percent at best, with data sets that differ by
typically 10 and up to 20 percent). At 400 nm it is about 26 percent high,
because the solar spectrum drops steeply inside the band.

**Band center against band average.** All three codes (this library,
EXOSIMS, pyEDITH) evaluate the color at the band center only. The
difference from the average of the same interpolant over a flat 20 percent
band, in power units, is largest at the knots, where the linear reading has
a kink. The band-center value is 9.9 percent high at 400 nm, 3.9 percent
high at 500 nm, 2.8 percent low at 900 nm, and 2.9 percent high at 1000 nm.
From 560 nm to 2.3 um it stays within 3 percent.

**Position interpolation.** This library is bilinear on the
(longitude, latitude) grid. EXOSIMS triangulates the grid points
(`scipy.interpolate.LinearNDInterpolator`); both are exact at every
tabulated point and differ between points, by 4.8 percent at the center
of the cell around (52.5, 37.5) deg, which lies outside a 45 deg keep-out.
The `interpolation` option does not reproduce a host's position lookup.
pyEDITH has no lookup in longitude at all: it takes the 135 deg row for
every target and interpolates it with a cubic spline in the sine of the
latitude.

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
`mode["F0"]/mode["deltaLam"]`). This is the `fZ` of
`EXOSIMS.ZodiacalLight.Stark`. The `fZ` of the EXOSIMS prototype has no
position dependence: it is a constant `magZ`, 23 by default, times the
Table 19 color in photon units. AB-referenced consumers can instead
use `zodi.surface_brightness_ab_mag` (exact AB zero point,
$10^{23 - 48.6/2.5}$ Jy) and `zodi.units.mag_to_flux_ratio`.

### 2.5 One local zodi for every target, and its color in AB

A calculation without a pointing needs a single local zodi brightness. The
customary value is 23 mag arcsec$^{-2}$ at V, and `zodi.ayo_default_ab_mag`
returns it (as an AB magnitude at 550 nm) and carries it to other
wavelengths with the Table 19 color. It describes a typical target. Stark
et al. (2014, Appendix B) compute the local zodi of each star of their
target list from its ecliptic latitude, for observations at 135 deg from
the Sun in ecliptic longitude. They find 22.5 in the ecliptic plane, 23.4
at the poles, and a median of 23.0, and no significant change in yield
when 23 is used for every star instead. At 135 deg the position-dependent
path of this library has a median of 22.94 over an isotropic sky.

The number is the average that the AYO papers list, and not what AYO
applies to a star. AYO uses the ecliptic latitude of each target at a
solar longitude of 135 deg (Stark et al. 2025). The equivalent here is
`zodi.surface_brightness_ab_mag(135.0, latitude_deg, wavelength_nm)`,
which reads the same row of Table 17 where Stark et al. (2014, Eq. B4) fit
a cubic in the sine of the latitude to it. The Error Budget Software (EBS)
does use 23 for every pointing, and at every wavelength.

A value of 22 is sometimes used for the local zodi. That is the brightness
in one direction, the (90, 0) deg reference geometry of Table 19 (22.01
here), and it is brighter than most targets: `mag_v=22.0` selects it. One
zodi of exozodi is also 22 mag arcsec$^{-2}$
(`zodi.exozodi.MAG_1ZODI_V_ARCSEC2`), a separate quantity seen from outside
the cloud. No single number replaces the brightness of a given target on a
given date, which is `zodi.surface_brightness_ab_mag`.

An AB magnitude is a flux per unit frequency,
so the color must be an $F_\nu$ ratio: the Table 19 ratio times
$(\lambda/\lambda_\mathrm{ref})^2$. `zodi.ab_color_correction` is that
ratio and `zodi.ayo_default_ab_mag` applies it to the default. Applying
the $F_\lambda$ ratio of `zodi.color_correction` to an AB magnitude
instead misses $(\lambda/\lambda_V)^2$, a factor of 2.7 in flux at
910 nm; a test compares the default against the position-dependent
path to guard this.

### 2.6 Two readings of the local zodi color

The default color is Table 19 read by linear interpolation in log10-log10
space (`zodi.color_correction`). EXOSIMS and pyEDITH read the same table in
the same space with splines (section 2.3).

Leinert et al. (1998) also give the color in physical form (their Eq. 14
with the reddening of Eq. 22): the solar spectrum times a color factor
relative to 500 nm,

$$
f_\mathrm{co}(\lambda, \epsilon) = 1 + s \log_{10}\frac{\lambda}{500\,\mathrm{nm}},
$$

with $s = 0.9$ for $\lambda < 500$ nm and $0.6$ for $\lambda \ge 500$ nm at
elongation $\epsilon = 90^\circ$, and $1.2$ and $0.8$ at $30^\circ$.
Leinert et al. use these two sets below $30^\circ$ and above $90^\circ$ and
say that intermediate elongations can be interpolated. This library
interpolates the slopes linearly in $\epsilon$. `zodi.reddening_factor` is
$f_\mathrm{co}$, and `zodi.solar_color_correction` is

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
again, the table reading is the closer one. The gain is in colors between
two near-infrared bands. A brightness carried from 550 nm to 1.0 to 1.5 um
gains less, because the analytic form is 4 to 6 percent faint there (see
the evidence page for the sizes). Its
limits: Leinert states Eq. 22 for 220 nm to 2.5 um, and the code clamps
the factor outside that range; the paper itself notes the factor is least
certain in the ultraviolet and beyond 1 um, where it is partly an
extrapolation; it describes scattered light only, not the thermal emission
that takes over beyond about 3 um; and it needs a solar spectrum.

## 3. Exozodiacal light

### 3.1 The magnitude chain

Following Stark et al. (2014, Appendix C.2): one zodi is the solar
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

The $1/L_*$ is the $1/r^2$ illumination evaluated at $r^2 = L_*$. Stark et
al. test a dependence on the position of the planet (Appendix C.1), find a
small effect on yield, and choose to apply this one value at every position.
EXOSIMS and pyEDITH both scale it with radius, as follows. For a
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
in the observing band, so it carries the $1/L_*$. `zodi.scale_jez`
carries it to radius $r$:

$$
J_\mathrm{EZ}(r, n_\mathrm{EZ}, \theta)
  = J_\mathrm{EZ,0}\; n_\mathrm{EZ}\, f(\theta)
    \left(\frac{\mathrm{EEID}}{r}\right)^2
  = J_\mathrm{EZ,0}\; \frac{n_\mathrm{EZ}\, f(\theta)\, L_*}{r^2}.
$$

EXOSIMS (version 3.6.6 and later) stores the reference value at 1 AU
instead: its `calc_JEZ0` carries no $1/L_*$ and equals `zodi.jez0` times
$L_*$ (or `zodi.jez0` with `l_star_lsun=1`), and
`SimulatedUniverse.scale_JEZ` multiplies by
$n_\mathrm{EZ} f(\theta) / r^2$. The scaled intensities of the two codes
agree to round-off.

### 3.2 The grey-scatterer band correction

The single physical assumption behind moving the V-band definition to
other bands: the dust scatters greyly, so the scattered part of the
exozodi spectrum is proportional to the spectrum of the *illuminating
star*. Two flavors of the same assumption are in production use, and
both are implemented:

**Stellar-color flavor** (pyEDITH): scale by the star's apparent
color,

$$
f_\lambda^\mathrm{mag} = 10^{-0.4 (m_\lambda - m_V)},
$$

i.e. the exozodi spectrum *is* the stellar spectrum, renormalized.
`zodi.exozodi_flux_ratio_band` implements the full pyEDITH expression.
This ratio is relative to the zero point of each band. It is not the
$f_\lambda$ of `zodi.jez0`, which is the ratio of photon fluxes below.

From a host spectrum and a bandpass the same assumption is a ratio of
response-weighted band means, `zodi.band_color_factor`, returned in the
photon dialect that `zodi.jez0` and EXOSIMS `calc_JEZ0` take:

$$
f_\lambda^\mathrm{ph}
  = \frac{\langle F_*^\mathrm{ph} \rangle_\lambda}
         {\langle F_*^\mathrm{ph} \rangle_V}
  = f_\lambda^\mathrm{mag}\,\frac{F_{0,\lambda}}{F_{0,V}},
\qquad
\langle X \rangle_b = \frac{\int X\,T_b\,d\lambda}{\int T_b\,d\lambda},
$$

where $F_*^\mathrm{ph}$ is the stellar photon flux density, $T_b$ the
response of band $b$, and $F_{0,b}$ the band mean of the zero-magnitude
photon spectrum. The magnitude form and the spectrum form are the same
assumption in two dialects and differ by the zero-point ratio alone: a
consumer of the magnitude form multiplies by the zero point of the
observing band, a consumer of the photon form by the V zero point. For a
Vega system and 20 percent bands the ratio $F_{0,\lambda}/F_{0,V}$ is
0.32 at 1000 nm and 0.10 at 1600 nm.

**Scattered-plus-thermal flavor** (EXOSIMS): model the spectrum as

$$
I_\mathrm{EZ}(\lambda) \propto
  f_\mathrm{star} F_*(\lambda)\,[\lambda \le 10\,\mu\mathrm{m}]
  + f_\mathrm{thermal} B_\lambda(\lambda, 261.5\,\mathrm{K}),
$$

where $B_\lambda$ is the Planck function at the Leinert local-zodi
dust temperature, the scattered term is truncated beyond 10 um, and
the two constants are calibrated by fitting the *local* zodi
wavelength dependence (Table 19) with the Sun as $F_*$. EXOSIMS writes the
thermal term with the normalized blackbody of synphot
(`BlackBodyNorm1D`) and fits photon intensities, so its two constants and
the ones fitted here are not interchangeable. Then
$f_\lambda$ is the ratio of throughput-weighted bandpass averages
between the observing band and V: `zodi.band_color_factor` applied to
`zodi.grey_scatter_intensity`.

```python
import numpy as np

import zodi
from zodi import tables

# constants: Table 19 fitted with a 5772 K blackbody as the solar proxy
table_um = tables.TABLE19_WAVELENGTH_UM
f_star, f_thermal = zodi.fit_grey_scatter_constants(
    table_um,
    zodi.blackbody_spectral_radiance(table_um, 5772.0),
    tables.TABLE19_RADIANCE_W_M2_SR_UM,
)

# the caller's host spectrum and bandpasses on one wavelength grid
lam_um = np.linspace(0.4, 1.9, 1501)
star = zodi.blackbody_spectral_radiance(lam_um, 4900.0)
v_band = ((lam_um >= 0.5) & (lam_um <= 0.6)).astype(float)
h_band = ((lam_um >= 1.44) & (lam_um <= 1.76)).astype(float)

stellar_color = zodi.band_color_factor(lam_um, star, h_band, v_band)
dust = zodi.grey_scatter_intensity(lam_um, star, f_star, f_thermal)
scattered_plus_thermal = zodi.band_color_factor(lam_um, dust, h_band, v_band)
assert abs(scattered_plus_thermal / stellar_color - 1.0) < 1e-6
```

Spectra and bandpasses are the caller's: `zodi` bundles neither. Both
band means are trapezoid sums on the caller's wavelength grid, so the grid
must resolve the spectrum and both responses.

Three properties of the model follow from its form.

- The scattered term scales with the star spectrum and the thermal term
  does not, so the star spectrum needs the normalization of the spectrum
  that the constants were fitted with. The constants above were fitted to
  a blackbody radiance. A star of $V = 5$ given as its flux at Earth makes
  the thermal term dominate. For a solar twin the factor is then about 20
  times too large at 1.0 um and $10^9$ times at 1.6 um. EXOSIMS has its own pair of
  constants and passes the template normalized to the star's apparent V
  magnitude.
- With that normalization the thermal term is negligible below about 2 um
  (below 1e-6 of the scattered term at 1.6 um and 1e-5 at 2 um for a
  solar twin), so the two flavors give the same factor there and neither
  constant matters.
- The stellar-color flavor has no scattering cutoff; the scattered term of
  this flavor ends at 10 um.

EXOSIMS `starColorFactor` integrates the dust spectrum on the merged
wavelength set of the spectrum and the bandpass, and divides by the
bandpass equivalent width integrated on the bandpass's own set. For a box
bandpass sampled as a step, a spectrum node at a band edge removes up to
one edge sample of the integrand from the first integral only, so its
value differs from a single-grid ratio by up to about one sample over the
width (1e-3 for a 20 percent band at 500 nm sampled every 0.1 nm).
`zodi.band_average` on EXOSIMS's own wavelength sets, with that ratio of
response integrals applied, reproduces `starColorFactor` to 1e-12
(`tests/seams/test_exosims_color_host.py`).

For `blackbody_spectral_radiance`, the float32 CPU check covers a 31 by 13
log-spaced grid from 0.3 to 30 um and 100 to 6000 K. All 375 values in the
normal float32 range remain positive. The largest relative difference from
the float64 SI Planck law was 1.30e-5 for NumPy and 1.39e-5 for JAX, eager
and JIT. The tolerance at each wavelength and temperature scales with the
Planck exponent through $x/(1-\exp(-x))$. Below the smallest normal
float32 radiance a backend can return zero.

Because the model is linear in the two constants, the calibration is a
closed-form least-squares solve (`zodi.fit_grey_scatter_constants`), so the
constants adapt to the normalization of the caller's star spectrum. The
spectrum has to be an energy density per unit wavelength. A photon density
does not work, even with refitted constants, because the thermal term is
an energy radiance.

Calibrated with a 5772 K blackbody as a solar proxy, the fit follows
Table 19 within 5 percent from 0.4 to 0.9 um. The thermal term does not
reach the near infrared, where the dust is redder than the Sun, and the
model falls below the table there: 15 percent at 1.0 um, 39 percent at 2.2
um, and 50 percent at 3.5 um, near the crossover of the two terms. In the
ultraviolet, where the Sun is much fainter than a blackbody, it is a
factor of 2.2 above the table at 0.3 um and 5.5 at 0.2 um.

### 3.3 The color of the dust

Both flavors of section 3.2 take the dust to be grey. The zodiacal light
of the Solar System is redder than the Sun, so grey is an assumption
about the dust and not a property of the chain. `zodi.dust_color` states
the assumption as a factor $\rho(\lambda)$, normalized to 1 at 0.5 um,
that multiplies the spectrum inside both band means of
`zodi.band_color_factor`. The reddening describes scattered light, and the
code applies it to a thermal term too when the spectrum has one, so use it
in bands where scattering dominates (below about 2 um):

$$
f_\lambda^\mathrm{ph}
  = \frac{\langle \rho\, F_*^\mathrm{ph} \rangle_\lambda}
         {\langle \rho\, F_*^\mathrm{ph} \rangle_V}.
$$

Because $\rho$ is a ratio of two spectra at one wavelength, it is the
same in power and photon units. Two curves are named, and a caller can
pass samples of any other curve on the wavelength grid:

- `"grey"` (the default): $\rho = 1$. The exozodi has the color of its
  star, and every value of section 3.2 is unchanged.
- `"local_zodi"`: the reddening of the zodiacal light relative to the Sun
  at elongations of 90 deg and beyond (Leinert et al. 1998, Eq. 22),

$$
\rho(\lambda) =
\begin{cases}
  1 + 0.9 \log_{10}(\lambda / 0.5\,\mu\mathrm{m}), &
    0.22 \le \lambda \le 0.5\,\mu\mathrm{m}, \\
  1 + 0.6 \log_{10}(\lambda / 0.5\,\mu\mathrm{m}), &
    0.5 \le \lambda \le 2.5\,\mu\mathrm{m}.
\end{cases}
$$

  This is `zodi.reddening_factor` at 90 deg with wavelength in um. The end
  values are held outside 0.22 to 2.5 um, and `zodi.band_color_factor`
  raises an error when a band has response there. It can check this only
  when the wavelength grid and the response are both NumPy arrays. The
  wavelength grid itself may extend further.

Whether the dust of another star has the color of the local zodiacal
cloud is a convention and not a measurement. The table gives the size of
the choice: the band color factor with `"local_zodi"` over the grey
factor, for 20 percent bands relative to a V band from 0.5 to 0.6 um.

| Band center (um) | `"local_zodi"` over grey | Uncertainty (judgment) |
|---|---|---|
| 0.7 | +6 percent | 5 points |
| 1.0 | +15 percent | 8 points |
| 1.2 | +20 percent | 10 points |
| 1.6 | +27 percent | 10 points |
| 2.0 | +33 percent | 15 points |

- If the dust has the color of the local zodiacal cloud, the exozodi at
  1.0 um is about 15 percent brighter than the grey value.
- The values are for a 5772 K blackbody host; a 3600 K blackbody changes
  them by at most 0.2 points.
- The uncertainty column is a judgment and not a fit. It covers the
  spread between the closed-form law and interpolations of the Table 19
  wavelength dependence divided by a solar spectrum, and a change of the
  color with viewing geometry.
- At 0.4 um the law gives about -11 percent. The value from Table 19
  there depends strongly on the solar spectrum it is divided by (-6
  percent with a 5772 K blackbody, which is brighter than the Sun at
  0.4 um). The sign is undetermined there; grey is the choice for bands
  below 0.5 um.

For smooth bands the factor separates into the grey factor of the star
and one number for the dust,
$f_\lambda \approx f_\lambda^\mathrm{grey}\,\rho(\lambda_c)/\rho(\lambda_V)$
with $\lambda_c$ and $\lambda_V$ the band centers, to 0.4 percent for the
bands of the table on both hosts. A consumer that caches the grey factor
for each star and mode can therefore apply the dust color as one scalar
for each mode. Across steep spectral edges the dust color belongs inside
the band mean.

```python
import numpy as np

import zodi

lam_um = np.linspace(0.4, 1.9, 1501)
star = zodi.blackbody_spectral_radiance(lam_um, 4900.0)
v_band = ((lam_um >= 0.5) & (lam_um <= 0.6)).astype(float)
h_band = ((lam_um >= 1.44) & (lam_um <= 1.76)).astype(float)

grey = zodi.band_color_factor(lam_um, star, h_band, v_band)
red = zodi.band_color_factor(lam_um, star, h_band, v_band, dust_color="local_zodi")
scalar = zodi.dust_color(1.6, "local_zodi") / zodi.dust_color(0.55, "local_zodi")
assert abs(red / grey / scalar - 1.0) < 5e-3
```

### 3.4 The latitudinal factor

`zodi.latitudinal_factor` implements the three published models
compared in the EXOSIMS documentation, with their differing
normalizations preserved:

- `"leinert"` (`model="interp"` in EXOSIMS, the default there): the Table 17 latitude profile at a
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
(verified on a 0-180 deg grid). The folding covers inclinations from 0 to
360 deg. Negative angles and larger ones are not folded, and give
$\theta$ outside its range, where the three models differ: `"leinert"`
holds the edge value and the two polynomials extrapolate.

The `reference` keyword names the viewing geometry where one zodi has its
reference surface brightness:

- `"plane"` (the default, and the normalization of `EXOSIMS.calc_fbeta`):
  the published normalization of each model, in the plane of the disk
  (1.02 there for `"stark2014"`).
- `"face_on"`: the factor divided by its value at $\theta = 90^\circ$.
- `"isotropic"`: the factor divided by its mean over randomly oriented
  disks (uniform $\cos I$),
  $\int_0^{90^\circ} f(\theta) \cos\theta\, d\theta$.

| Model | Face-on value $f(90^\circ)$ | Isotropic mean |
|---|---|---|
| `"leinert"` (135 deg) | 0.430 | 0.664 |
| `"lindler2006"` | 0.407 | 0.629 |
| `"stark2014"` | 0.423 | 0.656 |

Both constants are in units of the plane-normalized factor. If the 22 mag
arcsec$^{-2}$ of one zodi is the in-plane value, the same disk seen face
on is 22.92 to 22.98 mag arcsec$^{-2}$. If it is the mean over
orientations, every surface brightness is 1.51 to 1.59 times the
plane-referenced value. Which geometry the reference surface brightness
refers to is a convention that the consumer states.

## 4. Dialect table

| Consumer | Quantity | Units / convention | zodi equivalent |
|---|---|---|---|
| EXOSIMS (`ZodiacalLight.Stark`) | `fZ` | flux ratio arcsec$^{-2}$, mode $F_0$ | `zodi_flux_ratio` |
| EXOSIMS | `JEZ0`, at 1 AU | ph s$^{-1}$ m$^{-2}$ arcsec$^{-2}$ | `jez0` with `l_star_lsun=1` |
| EXOSIMS | `JEZ`, at the planet | ph s$^{-1}$ m$^{-2}$ arcsec$^{-2}$ | `jez0`, then `scale_jez` |
| pyEDITH | `Fzodi` | flux ratio arcsec$^{-2}$, band $F_0$ | `zodi_flux_ratio` at 135 deg, with `anchor="table19"` and `interpolation="cubic"`: equal at the tabulated latitudes, within 2 percent between them, and 5 percent apart at the pole ($F_0$ per m$^2$ here, per cm$^2$ in pyEDITH) |
| pyEDITH | `Fexozodi`, at 1 AU | flux ratio arcsec$^{-2}$ via stellar color | `exozodi_flux_ratio_band` |
| skyscapes (`LeinertZodi`) | photon radiance | ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$ | `specific_intensity` with `photon_units=True` and `anchor="table19"`, divided by 1000 |
| zodipy | emission | MJy sr$^{-1}$ | `units.intensity_to_mjy_per_sr` |

## 5. Open cross-code questions for maintainers

Documented divergences found while pinning the conventions. Where a
divergence is an error rather than a convention, the library
implements the corrected form and says so.

1. **Where the luminosity of the exozodi is carried.** Eq. C4 is the
   value at the EEID and carries $1/L_*$. This library stores that value
   (`zodi.jez0`) and multiplies by $L_*/r^2$ (`zodi.scale_jez`). EXOSIMS
   (version 3.6.6 and later) stores the value at 1 AU (`calc_JEZ0`,
   without the $1/L_*$) and multiplies by $1/r^2$
   (`SimulatedUniverse.scale_JEZ`). The reference values differ by the
   factor $L_*$ and the scaled intensities are the same, so a cached
   reference value must be read with its own code's scaling. pyEDITH also
   stores the value at 1 AU (`calc_exozodi_flux`), and `calculate_CRbez`
   multiplies it by $r^{-2}$ with $r$ the projected separation. All three
   codes use the same radial form.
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
- Stark, C. C., et al. 2014, ApJ 795, 122 (Appendix B for the local zodi,
  Appendix C for the exozodi)
- Stark, C. C., et al. 2025, "Cross-Model Validation of Coronagraphic
  Exposure Time Calculators for the Habitable Worlds Observatory"
- Savransky, D., Kasdin, N. J., Cady, E. 2010, PASP 122, 401 (eq. 16)
- Kelsall, T., et al. 1998, ApJ 508, 44 (via zodipy, for comparison)
- EXOSIMS documentation, "Fundamental Concepts: Exozodiacal Light", and
  `EXOSIMS.ZodiacalLight.Stark`, `EXOSIMS.Prototypes.ZodiacalLight`, and
  `EXOSIMS.Prototypes.TargetList`
- pyEDITH `astrophysical_scene.calc_zodi_flux` and `calc_exozodi_flux`
