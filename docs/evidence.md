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
