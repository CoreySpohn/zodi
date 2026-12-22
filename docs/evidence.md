# Evidence

Every claim in the conventions page is backed by an executable check. The
checks are labelled by the kind of evidence they provide, following
Oberkampf and Roy (2010): code verification (the code solves its
mathematics correctly), cross-code benchmark (agreement with an
independently developed code), and calibration (fitting to measured data).
None of the checks below is validation: a comparison with measured data
earns that name only against a held-out set with an acceptance criterion
stated before the comparison, and no such comparison has been run yet.

The unit suite runs in CI on every commit (with and without JAX installed)
and tags each test with its case and evidence kind for the ineedvalidation
plugin (`pytest --vv-evidence PATH`). The cross-code scripts in `scripts/`
run against reference implementations and are re-run before each release.
Numbers below are from 2026-07 on linux x86-64, float64, unless noted.

## Gate matrix

| Gate | Evidence kind | What it checks | How | Result |
|---|---|---|---|---|
| Backend parity | code verification | numpy = JAX through jit/vmap, grad vs finite differences, for every public function | unit suite (`tests/`) | exact at represented knots; arithmetic bounds follow the working dtype, operation count, and conditioning |
| Table data | code verification (data transcription) | tables match the published values | pinned spot values in `tests/test_tables.py` | pass |
| skyscapes reproduction | cross-code benchmark | `anchor="table19"` reproduces `skyscapes.LeinertZodi` radiance and AB magnitudes | `scripts/validate_against_skyscapes.py`, 504-point grid | max rel radiance diff 2.5e-15; max mag diff 1.1e-14 |
| EXOSIMS conventions | cross-code benchmark | closed-form models and magnitude chain match the EXOSIMS prototype | `scripts/validate_against_exosims.py` | Lindler2006, Stark2014, `calc_JEZ0` at unit luminosity and the `jez0`, `scale_jez` chain against `calc_JEZ0` and `scale_JEZ` (EXOSIMS v3.6.6 or later): agree to round-off. Interpolation-flavor deltas: Table 17 position 4.8 percent at the (52.5, 37.5) deg cell centre outside a 45 deg keep-out (bilinear vs triangulated; the earlier 1.35 percent was a 64-point sample); Table 19 color exact at knots, -4.6 percent at 550 nm, max +10.5 percent at 2.5 um (linear vs quadratic spline); latitudinal profile max 2.3 percent (linear vs cubic) |
| Exozodi radial scaling | code verification | the chain reduces to Stark et al. (2014) Eq. C4 at the EEID, and `jez0` followed by `scale_jez` is independent of bolometric luminosity | unit suite (`tests/test_exozodi.py`) | exact to round-off; EXOSIMS v3.6.6 `calc_JEZ0` is the 1 AU value and `SimulatedUniverse.scale_JEZ` omits the factor $L_*$, so `jez0` with unit luminosity equals `calc_JEZ0` and the two chains agree (see conventions section 5) |
| Grey-scatter calibration | code verification (fit recovery); calibration (Table 19 comparison, in-sample) | closed-form fit recovers synthetic constants; blackbody-Sun proxy tracks Table 19 | unit suite | constants recovered to 1e-10; proxy fit within 6 percent over 0.4-0.9 um, worst 0.50 at the 3.5 um crossover (matches the EXOSIMS documentation figure) |
| zodipy cross-model | cross-code benchmark (different model) | brightness against the independent Kelsall (1998) implementation at matched Earth-observer geometry | `scripts/validate_against_zodipy.py` (two processes; zodipy pins numpy below 2) | ratios 0.95-1.23 at 1.25 um over elongations 60-180 deg and latitudes 0-90 deg (gate band 0.7-1.4); 1.04-1.67 at 2.2 um, informational |
| Units arbiter | code verification | conversions against astropy references and hypothesis round-trips | unit suite | MJy conversion matches astropy 7.2.2 to 1e-12; AB/mag round trips to 1e-10 |

## Table 19 color between 1.2 and 2.2 um

Table 19 has no tabulated point between 1.2 and 2.2 um, and its log-log
reading falls about 12 percent faster than per-filter Hubble sky slopes
between 1.05 and 1.6 um; JWST NIRCam same-visit colors show 16 percent
between F115W and F150W. The analytic form (`zodi.solar_color_correction`)
recovers the shape: with a smoothed CALSPEC solar spectrum at 90 deg
elongation, the $F_\lambda$ color $I(1.537\,\mu\mathrm{m})/I(1.055\,\mu\mathrm{m})$
is 0.4005 for the Table 19 reading, 0.4566 for the analytic form, and 0.4619
for the ZodiSURF model fitted to Hubble. The gain does not extend to 2 um:
with all three spectra set equal at 0.55 um, the analytic form is 4 to 5
percent below ZodiSURF from 1.0 to 1.5 um (the Table 19 reading runs from 5
percent above to 9 percent below over the same range), and 13 to 16 percent
below at 2.0 to 2.2 um, where the Table 19 reading is within 5 percent.
ZodiSURF states a tested range of 0.3 to 1.6 um. These comparisons are
calibration-type context, not validation, and are the two readings
described in conventions section 2.6.

## Running the cross-code scripts

```
python scripts/validate_against_skyscapes.py    # needs skyscapes, orbix and jax
python scripts/validate_against_exosims.py      # needs EXOSIMS
python scripts/validate_against_zodipy.py zodi > rows.json
uv run --no-project --with zodipy \
    python scripts/validate_against_zodipy.py zodipy rows.json
```

The zodipy comparison is deliberately model-versus-model: Kelsall and
Leinert are independent fits to different data, so the expected
agreement is a tolerance band, not equality. Its role is to catch
unit, orientation, and geometry-convention errors, which show up as
orders of magnitude rather than tens of percent.
