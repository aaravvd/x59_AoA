# Source provenance

The public tree is a curated copy. Portability edits changed paths, defaults,
and orchestration without importing generated solution data.

| Public component | Original project source | Original SHA-256 |
|---|---|---|
| AoA controller | `c608_missing_aoa_relaxed_skew_recovery_2026_07_16/run_c608_missing_aoa_recovery.py` | `11f4937ea49c4d20a7379b2d45ad0e4d98259eb143f7772f961f3df6da6e9683` |
| AoA 0.8 s profile | `c608_missing_aoa_relaxed_skew_recovery_2026_07_16/run_c608_missing_aoa_recovery_t0p8.py` | `e6cf62269f7e30fc3516e39d4fc834663ba71dfdbf88a0231312ab56ee88380d` |
| RANS mesh builder | `workflows/c608/lava_validation_light/scripts/01_build_mesh.sh` | `d7be4e44dffe412e15dd46411af775bd32e3952170ebad49690ed2eaba30aab1` |
| RANS initializer | `workflows/c608/lava_validation_light/scripts/02_prepare_initial_condition.sh` | `91dbf9d7dd900a42706f2a85dba9c963b73894440b665f1db833d5990fdc0be5` |
| RANS segment runner | `workflows/c608/lava_validation_light/scripts/run_one_segment.sh` | `17d061f703d783ce8ddba8742d2c110cbe7373bd33f2cd749722e765b73b7d44` |
| C608 screening STL | `workflows/c608/lava_validation_light/case/constant/triSurface/c608_source_metric.stl` | `12733fe9480513035b7ef4129b0d46cbe274155e37a6b1619425b7a7de5adf5b` |
| Beta PLdB module | `beta_burgers_pldb/src/beta_boom/pldb.py` | `f08e4a49498b818be59d0a2279b9427e4eb87a78a881b1eb2dc259bf9493efd0` |

Known provenance gap: the exact controller revisions that produced the 87
historical `t = 5 s` AoA baseline cases and one strict endpoint were absent at
project close. The included AoA controller is the newest maintained future
rerun controller, not a claim of byte-exact historical reproduction.
