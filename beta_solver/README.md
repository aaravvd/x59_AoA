# Beta Boom Toolkit

Beta is a self-contained research package for turning a validated,
Mach-equivalent near-field CFD pressure line into a screening-level incident
waveform at a configured ground altitude and a Stevens Mark VII perceived
level (PLdB).

The primary path combines:

1. strict CFD-trace validation and retarded-time source construction;
2. dimensional, operator-split augmented Burgers propagation along a straight
   Mach-angle slant;
3. nonlinear steepening with a TVD MUSCL/SSP-RK2 update;
4. thermoviscous loss, molecular relaxation, standard-atmosphere
   stratification, and an explicit geometric-spreading approximation; and
5. an independent Mark VII PLdB implementation following the procedure in
   NASA/TM-20250003346.

Beta is reproducible screening software. It is not sBOOM, PCBoom, a certified
flight tool, or a validated replacement for measured ground signatures.

## What is in this package

```text
src/beta_boom/
  core.py                 CFD source construction and legacy regression path
  augmented_burgers.py    dimensional propagation driver
  numerics.py             first- and second-order nonlinear updates
  absorption.py           thermoviscous coefficients
  relaxation.py           ISO/Bass frequency-domain loss operator
  standard_atmosphere.py  atmospheric profile
  pldb.py                 NASA-TM-following and legacy Mark VII implementations
  pipeline.py             audited end-to-end Beta method
  cli.py                  command-line workflows
docs/                     method, data contract, validation, and limitations
examples/                 synthetic end-to-end smoke example
tests/                    deterministic unit and integration tests
```

Large CFD cases, generated traces, cached bytecode, diagnostic websites, and
result trees are intentionally excluded. The selected ParaView extraction
launchers live in the sibling workflow directories of the combined repository.

## Install

Use Python 3.10 or newer in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For tests and packaging tools:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

## Propagate a CFD trace

```bash
beta-boom propagate \
  --trace path/to/extracted_signature.csv \
  --output-dir results/case_name
```

The C608 defaults are explicit: Mach 1.4, aircraft altitude 16,000 m,
reference length 27.432 m, freestream speed 413.097 m/s, 30% relative
humidity, and cylindrical spreading exponent 0.5. Every one can be overridden
from the CLI; run `beta-boom propagate --help` for the complete list.

The input must contain at least 100 rows, a validity flag, a strictly
increasing Mach-equivalent coordinate after sorting, perturbation pressure (or
normalized/absolute pressure inputs from which it can be formed), orientation
metadata, CFD time, and extraction `R/L`. The C608 workflow's legacy AoA field
records target geometric pitch. The exact aliases and rules are documented in
[`docs/INPUT_FORMAT.md`](docs/INPUT_FORMAT.md).

The run writes:

- `result.json` — full source metadata, settings, diagnostics, limitations,
  and incident/scaled-pressure PLdB summaries;
- `source_waveform.csv` — constructed retarded-time source;
- `ground_waveform.csv` — incident, configurable scaled-pressure, and ideal
  rigid-limit 2x columns at the ground-altitude endpoint;
- `range_snapshots.csv` — waveform evolution along the slant path; and
- `pldb_bands.csv` — one-third-octave energy and loudness quantities.

The incident waveform at the configured ground altitude is the primary
propagation result. The default 1.9x value is only a configurable pressure-
scaling convention for sensitivity or comparison; it is not a NASA-prescribed
factor or a ground-reflection model. An ideal rigid-limit 2x pressure column is
also reported separately. Neither scaling is silently folded into the incident
result.

## Calculate PLdB only

```bash
beta-boom pldb \
  --waveform results/case_name/ground_waveform.csv \
  --time-column tau_s \
  --pressure-column ground_incident_pressure_pa \
  --output results/case_name/pldb_only.json
```

The implementation following NASA/TM-20250003346 is primary; `nasa_2025` is an
internal code label, not the name of an official NASA software tool or method.
The older Bolander/PyLdB-style implementation is kept in the output as a
regression comparison because its padding, integration, and blanket `-3 dB`
conventions can produce a materially different number.

## Python API

```python
from beta_boom import (
    AuditedPropagationConfig,
    load_and_construct_source,
    propagate_audited_beta,
)

tau, pressure, metadata, source_table = load_and_construct_source(
    "extracted_signature.csv"
)
summary, waveform, snapshots, bands = propagate_audited_beta(
    tau,
    pressure,
    metadata,
    AuditedPropagationConfig(),
)
print(summary["nasa_2025_incident"]["pldb"])
```

For a standalone waveform, call
`stevens_mark_vii_pldb_nasa_2025(time_s, pressure_pa)` directly.

## Scientific status

Implemented and unit-tested:

- strict source-coordinate and validity checks;
- endpoint-bias removal without waveform smoothing;
- straight Mach-angle path geometry;
- dimensional nonlinear and loss operators with SI units;
- Mark VII band construction, FFT-bin apportionment, loudness conversion,
  low-level summation factor, and explicit event correction following
  NASA/TM-20250003346; and
- legacy Mark VII regression comparison.

Not implemented or externally validated:

- refracted ray tracing through winds and temperature gradients;
- a three-dimensional neighboring-ray Jacobian;
- time-domain O2/N2 relaxation state variables;
- any ground interaction, including finite-impedance or terrain-dependent
  reflection;
- turbulence, caustics, and lateral off-track propagation; and
- reproduction of sBOOM, PCBoom, flight-test, or microphone data.

Read [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md),
[`docs/VALIDATION.md`](docs/VALIDATION.md), and
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) before interpreting a result.

## License

No open-source license has been selected yet. The current conservative terms
are in [`LICENSE.md`](LICENSE.md); replace them with the chosen license before
public open-source release.
