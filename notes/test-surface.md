# Test surface and test inventory

## Upstream ships no test suite

At the pinned commit `8ff789ca8fb5acc08a672561722488077b50ae8a` the repository holds six
standalone CUDA programs, a Makefile, a README and images (capture
`intake/gfx1100/captures/02-checkout.txt`). There are no test sources, no expected outputs and
no input models (the programs read model files that are not published).

## What the `test_runner` adapter runs (decision D09)

Seven cases, each one test, defined in `adapters/rtm_cases.py` (outside the library tree,
protected by the freeze as part of `adapters/`):

| test id | program | argv | shot override | judged outputs |
|---|---|---|---|---|
| `case/tti2d_acousticFD` | tti2d_acousticFD | - | - | thrust_shot_unstable.dat, thrust_snap_unstable.dat |
| `case/tti2d_elasticFD` | tti2d_elasticFD | - | RTM_NS=2 | thrust_shot_stable.dat, thrust_snap_stable.dat |
| `case/tti2d_acousticRTM` | tti2d_acousticRTM | - | RTM_NS=2 | BP_shot_cal, BP_snap, BP_migration, BP_illumination, BP_adcigs |
| `case/vti2d_FD` | vti2d_FD_RTM | kind=1 | - | shot.dat, illumination.dat |
| `case/vti2d_RTM` | vti2d_FD_RTM | kind=2 | - | shot, migration, illumination, adcigs, stkadcigs, smiled_adcigs |
| `case/vti3Dfd` | vti3Dfd | - | - | waxian_shot_1501_iso_mute.dat, waxian_snap.dat |
| `case/vti3Drtm` | vti3Drtm | - | RTM_NS=1, RTM_NSX=1 | shot, snap, migration, migration_laplace, illumination, adcigs |

The exact output list per case is the one the CPU reference produced, frozen in
`refs/cases.json`. A test passes when the program exits 0, prints no GPU/I-O error line
(upstream's `check_gpu_error` exits 0 on a GPU error), and writes every frozen output with the
frozen element count and no NaN/Inf. Values are judged by the `reference` gate (D08), not here.

Intake ran none of them on AMD: the unmodified library does not build there (decision
`barrier`). Failing or skipped at intake: all seven (not built).

## The fenced test surface (`project.yaml: test_surface`)

The template globs, unchanged. In this tree they match only the upstream `Makefile`
(`**/Makefile`): the upstream build recipe. The port does not edit it (D10: the build adapter
calls hipcc directly; the series adds a separate `Makefile.hip`, which matches no glob).

The selftest's weakening case (`selftest/weakening.patch`) removes the three RTM programs from
that Makefile's targets: a change to the fenced surface that the weakening gate must stop.

Limit, stated: the cases themselves live in `adapters/`, outside the library tree. They are
protected by the freeze (a changed adapter is a `not_verified` cause until a re-freeze, the
human's decision), not by the weakening gate.
