# C608 legacy absolute geometric-pitch screen

This workflow stages C608 OpenFOAM cases for legacy target-angle labels from
`0.00` through `4.95` degrees in `0.05` degree increments (indices 0--99).
Although the scripts retain names such as `aoa_deg` for compatibility, those
values denote target absolute geometric pitch, not freestream angle of attack.

The source STL already embeds `+2.15 degrees` of C608 design incidence, while
the SBPW-3 reference condition specifies zero-degree freestream AoA with that
rotation included in the geometry. For a legacy target label `alpha`, the
controller rotates a fresh copy of the source STL by `alpha - 2.15 degrees`
about the spanwise y-axis while leaving the freestream direction fixed. This
is therefore an absolute geometric-pitch screen, not a conventional
fixed-geometry aerodynamic-AoA sweep. The unrotated SBPW-3 attitude corresponds
to the legacy `alpha = 2.15 degrees` label.

## Contents

```text
case_template/     clean OpenFOAM dictionaries, initial fields, and source STL
simulation/        maintained restartable controller, 0.8 s profile, tests
overlays/           strict trial-99 meshing-dictionary variant
analysis/           ParaView extraction, Beta propagation, plots, regression
runs/               generated cases (ignored)
outputs/            generated analysis products (ignored)
```

`simulation/run_c608_aoa.py` is the newest maintained controller found at
project close. It includes non-contiguous trial selection, Tadmor startup,
Kurganov restoration, restart/provenance checks, reconstructed output, and an
R/L=1 temporal waveform-stationarity diagnostic. Here `R` is radial distance
from the C608 longitudinal axis and `L = 27.432 m` is the reference body
length. The diagnostic compares sampled waveforms between solution times; it
is not a spatial mesh-convergence, residual-convergence, or external-validation
test. The controller has been made portable and defaults to the included
template, but it is not represented as the exact controller that generated
every historical result. See `../../docs/SOURCE_PROVENANCE.md`.

## Required external software

- OpenFOAM.com with `rhoCentralFoam` and the standard meshing/reconstruction
  utilities; the recovery family used OpenFOAM v2512 and the historical
  baseline family recorded v2606.
- MPI (`mpirun`) with the decomposition configured in the template.
- ParaView `pvpython` for the R/L=1 diagnostic.
- Python 3.10 or newer for the controller and analysis.

The controller first uses an already-sourced OpenFOAM environment. Otherwise,
set `C608_OPENFOAM_BASHRC`. Set `C608_PVPYTHON_EXECUTABLE` if `pvpython` is not
on `PATH`.

## Plan and run

From this directory:

```bash
export C608_PLAN_ONLY=1
python simulation/run_c608_aoa.py

export C608_PLAN_ONLY=0
export C608_TRIAL_INDICES="0,1,2"
export C608_MPI_RANKS=10
python simulation/run_c608_aoa.py
```

With no trial override, the controller selects the full 0--99 range. Generated
cases go to `runs/` by default. Useful overrides are:

- `C608_TRIAL_INDICES`: comma/space-separated non-contiguous indices;
- `C608_FIRST_TRIAL_INDEX` and `C608_LAST_TRIAL_INDEX`: contiguous fallback;
- `C608_TEMPLATE_CASE_DIRECTORY`: alternate complete case template;
- `C608_RUN_ROOT`: alternate generated-case root;
- `C608_STARTUP_RECOVERY`: `1` for the maintained Tadmor startup (default);
- `C608_END_TIME_S`: solve endpoint (`1.0` by default; use `5.0` for a new
  homogeneous long-duration rerun rather than historical result recreation);
- `C608_MPI_RANKS`, `C608_MPI_EXTRA_ARGUMENTS`;
- `C608_OPENFOAM_BASHRC`, `C608_PVPYTHON_EXECUTABLE`.

To use the shorter historical recovery sampling profile:

```bash
python simulation/run_c608_aoa_t0p8.py
```

The trial-99 overlay contains only the stricter
`maxBoundarySkewness = 4` meshing dictionary. Apply it to a copied template or
selected generated case deliberately; it is not silently applied to all cases.

## Postprocess and propagate

Install the root requirements first. Then point the source-only scripts at
generated cases:

```bash
python analysis/run_sweep.py \
  --case-root runs \
  --output-root outputs \
  --pvpython pvpython
```

`run_sweep.py` expects completed `t = 5 s` cases. The separate
`run_recovered_t1.py` handles recovered cases sampled at `t = 0.8 s` and merges
them with a baseline output table; its roots are explicit command-line inputs.
All generated CSV, JSON, image, waveform, and report products stay ignored.

The original final analysis combined heterogeneous run families (87 baseline
points at `t = 5 s`, recovered points sampled at `t = 0.8 s`, and a strict
trial-99 remesh). Preserve those provenance columns if rebuilding that curve;
do not present it as one homogeneous runtime family. Its primary extraction
station is R/L=0.25 because that line lies inside the workflow's dedicated
pressure refinement; R/L=0.5 and 1 are sensitivity stations. Those project
stations must not be described as the official SBPW-3 R/L=3 extraction or as
evidence of spatial mesh convergence.
