# Refined C608 SA RANS screen through 0.65 s

This is the source-only form of the final refined RANS screen. It uses the
Spalart--Allmaras (SA) Reynolds-averaged Navier--Stokes closure through
OpenFOAM's `simulationType RAS` framework, with OpenFOAM.com v2506
`rhoCentralFoam`, the canonical vanLeer/vanLeerV reconstruction, staged
Courant limits, reconstructed pressure fields, and ParaView radial-line
sampling.

It is an off-body wave-preservation screen, not a full powered,
wall-resolved, or official SBPW-3 C608 validation. The included watertight
two-component STL has a generic wall and no powered inlet, exhaust, or other
propulsion patches. It already embeds `2.15 degrees` of design incidence, so
the unchanged geometry is run at the SBPW-3 zero-degree freestream-AoA
condition; no additional geometric rotation is applied.

## Reproducibility boundary

The accepted refined mesh was initialized by mapping six fields from an
external coarse screening case at `t = 0.6 s`. That checkpoint is generated
simulation data and is not included. Uniform cold-start attempts were not an
accepted path, so the initializer requires `--source-case` and never silently
falls back.

The default initializer verifies the source checkpoint's six field hashes.
Use `--skip-checksums` only when intentionally testing a different checkpoint,
and record that change as a new method variant.

## Required external software

- OpenFOAM.com v2506 with `rhoCentralFoam`, `mapFields`, meshing,
  decomposition, reconstruction, and postprocessing tools;
- MPI (`mpirun`);
- ParaView 5.13.3-compatible `pvpython`;
- Python 3.10+ with NumPy and pandas; Matplotlib is needed for optional mesh
  figures.

Source OpenFOAM before running, or set `OPENFOAM_BASHRC` (the alias
`C608_OPENFOAM_BASHRC` is also accepted). Set
`C608_PVPYTHON_EXECUTABLE` and `PYTHON_EXECUTABLE` when the tools are not on
`PATH`.

## Run the accepted 0.65 s chain

```bash
scripts/run_refine_to_0p65.sh \
  --source-case /path/to/coarse_checkpoint_case \
  --source-time 0.6
```

The restartable driver:

1. builds and quality-gates the refined mesh;
2. maps the external checkpoint;
3. runs targets `0.005`, `0.015`, `0.025`, `0.040`, `0.100`, `0.200`,
   `0.300`, `0.400`, `0.450`, `0.475`, and every `0.025 s` through `0.650`;
4. reconstructs pressure at `0.600`, `0.625`, and `0.650 s`;
5. samples clean radial signatures with isolated ParaView workers; and
6. evaluates the two consecutive pairs at R/L = 1, 2, and 3.

Here `R` is radial distance from the C608 longitudinal x-axis and
`L = 27.432 m` is the reference body length. The sampled lines are on-track
(`phi = 0 degrees`) at R/L = 1, 2, and 3; the R/L=3 radius is therefore
`82.296 m`.

The accepted temporal waveform-stationarity gate requires correlation >
0.999, peak-to-peak drift < 1%, normalized RMSE < 1%, normalized maximum
difference < 2%, no more than two samples of shift, and complete 2401-point
lines for all six time-pair/radius comparisons. Despite the historical
`check_paraview_convergence.py` filename, this gate measures change between
successive solution times. It does not establish spatial mesh convergence,
iterative-residual convergence, agreement with an independent solver, or
validation against SBPW-3 reference data. Parallel OpenFOAM runtime `sets`
output is not used for acceptance.

The resource limits are configurable:

- `C608_MPI_RANKS` (default 10);
- `C608_RAM_LIMIT_GIB` (default 25.2);
- `C608_DISK_RESERVE_GIB` (default 12);
- `C608_AVAILABLE_RAM_GIB` (default 36, used only in the mesh estimate);
- `C608_MAX_CELL_COUNT` and `C608_MAX_RUNTIME_HOURS`.

Generated mesh files, solution times, processor directories, logs, sampled
traces, status JSON, and visualizations are ignored by Git.
