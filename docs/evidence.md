# Evidence

This page lists the main executable checks behind the conventions page. They
are labelled by the kind of evidence they provide, following
Oberkampf and Roy (2010): code verification (the code solves its
mathematics correctly), cross-code benchmark (agreement with an
independently developed code), and calibration (fitting to measured data).
None of the checks below is validation: a comparison with measured data
earns that name only against a held-out set with an acceptance criterion
stated before the comparison, and no such comparison has been run yet.

The unit suite runs in CI on every commit (with and without JAX installed).
Most tests carry a tag with their case and evidence kind for the
ineedvalidation plugin (`pytest --vv-evidence PATH`). The tests in
`tests/seams/` that call EXOSIMS or pyEDITH run only where those codes are
installed, which is not the case in CI. The same cases are checked
everywhere against recorded values and independent references. The cross-code scripts in `scripts/` print differences and are
run by hand. The numbers below were last reproduced in December 2026 on
macOS (arm64), float64.

## Gate matrix

| Gate | Evidence kind | What it checks | How | Result |
|---|---|---|---|---|
| Backend parity | code verification | numpy = JAX, with jit, vmap, and gradient checks on selected functions | unit suite (`tests/`) | arithmetic bounds follow the working dtype, operation count, and conditioning |
| Table data | code verification (data transcription) | tables match the published values | pinned spot values in `tests/test_tables.py` | pass |
| skyscapes wrapper | integration check | `skyscapes.LeinertZodi`, which calls `zodi.specific_intensity`, keeps its geometry, units, and AB magnitudes; this is not an independent implementation | `scripts/validate_against_skyscapes.py`, 392-point grid | max rel radiance diff 2.3e-15; max mag diff 7.1e-15 |
| EXOSIMS conventions | cross-code benchmark | closed-form models and magnitude chain match the EXOSIMS prototype | `scripts/validate_against_exosims.py` | Lindler2006, Stark2014, `calc_JEZ0` at unit luminosity and the `jez0`, `scale_jez` chain against `calc_JEZ0` and `scale_JEZ` (EXOSIMS v3.6.6 or later): agree to round-off. Interpolation-flavor deltas: Table 19 color exact at knots, -4.6 percent at 550 nm, max +10.5 percent at 2.5 um (linear vs quadratic spline); latitudinal profile max 2.3 percent (linear vs cubic). Position (bilinear vs triangulated) is checked in `tests/seams/test_exosims_pins.py`: 4.8 percent at the center of the (52.5, 37.5) deg cell |
| Exozodi radial scaling | code verification | the chain reduces to Stark et al. (2014) Eq. C4 at the EEID, and `jez0` followed by `scale_jez` is independent of bolometric luminosity | unit suite (`tests/test_exozodi.py`) | exact to round-off; EXOSIMS (3.6.6 and later) stores the 1 AU value, so its `calc_JEZ0` equals `jez0` times $L_*$ and the scaled intensities of the two codes agree (see conventions section 5) |
| Grey-scatter calibration | code verification (fit recovery); calibration (Table 19 comparison, in-sample) | closed-form fit recovers synthetic constants; blackbody-Sun proxy tracks Table 19 | unit suite | constants recovered to 1e-10; proxy fit within 5 percent over 0.4-0.9 um; model over table is 0.85 at 1.0 um, 0.61 at 2.2 um, 0.50 at 3.5 um, 2.2 at 0.3 um, and 5.5 at 0.2 um |
| zodipy cross-model | cross-code benchmark (different model) | brightness against the Kelsall (1998) model at matched Earth-observer geometry | `scripts/validate_against_zodipy.py` (two processes; zodipy pins numpy below 2) | ratios 0.95-1.23 at 1.25 um over elongations 60-180 deg and latitudes 0-90 deg (expected band 0.7-1.4, read from the printed table); 1.04-1.67 at 2.2 um, informational |
| Units arbiter | code verification | conversions against astropy references and hypothesis round-trips | unit suite | MJy conversion matches astropy 7.2.2 to 1e-12; AB/mag round trips to 1e-10 |

## Table 19 color between 1.2 and 2.2 um

Table 19 has no tabulated point between 1.2 and 2.2 um, and its log-log
reading falls too fast there. Straight-line fits to Hubble sky levels,
filter by filter, put the color between F105W and F160W 18 percent below
the sky for this reading, 8 percent for the analytic form, and 7 percent for
the ZodiSURF model, which was fitted to Hubble. JWST NIRCam colors taken in
the same visit put this reading 16 percent below the sky between F115W and
F150W. The analytic form (`zodi.solar_color_correction`)
recovers the shape: with a smoothed CALSPEC solar spectrum at 90 deg
elongation, the $F_\lambda$ color $I(1.537\,\mu\mathrm{m})/I(1.055\,\mu\mathrm{m})$
is 0.4005 for the Table 19 reading, 0.4566 for the analytic form, and 0.4619
for ZodiSURF. The gain does not extend to 2 um:
with all three spectra set equal at 0.55 um, the analytic form is 4 to 6
percent below ZodiSURF from 1.0 to 1.5 um (the Table 19 reading runs from 5
percent above to 7 percent below over the same range), and 13 to 16 percent
below at 2.0 to 2.2 um, where the Table 19 reading is within 5 percent.
ZodiSURF states a tested range of 0.3 to 1.6 um. These comparisons were made
outside this repository, and no check here reproduces them. They are context
for the two readings described in conventions section 2.6, and not
validation.

## Running the cross-code scripts

```
python scripts/validate_against_skyscapes.py    # needs skyscapes, orbix and jax
python scripts/validate_against_exosims.py      # needs EXOSIMS
python scripts/validate_against_zodipy.py zodi > rows.json
uv run --no-project --with zodipy \
    python scripts/validate_against_zodipy.py zodipy rows.json
```

The zodipy comparison is deliberately model-versus-model. The two maps of
the sky are independent: Leinert's rests on photometry in the visible, and
Kelsall's was fitted to COBE/DIRBE in the infrared. The levels at 1.25 and
2.2 um are not, because the infrared entries of Table 19 come from COBE as
well. The expected
agreement is a tolerance band, not equality. Its role is to catch
unit, orientation, and geometry-convention errors, which show up as
orders of magnitude rather than tens of percent.
