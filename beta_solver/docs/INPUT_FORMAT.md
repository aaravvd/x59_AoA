# Input data contract

Beta starts from a one-dimensional, on-track CFD extraction that has already
been written in a Mach-equivalent coordinate. CFD sampling itself is outside
this package so that ParaView/OpenFOAM installations and case-specific paths do
not contaminate the reusable solver.

The included C608 use case refers to the NASA Third Sonic Boom Prediction
Workshop C608 reference configuration. It is a computational benchmark, not a
measured X-59 flight signature or a claim that C608 is the X-59 aircraft.

## Required information

| Quantity | Accepted columns | Rule |
| --- | --- | --- |
| Mach-equivalent coordinate | `x_equivalent_over_L`, `x_over_L_equivalent`, `x_over_L_mach_shifted` | finite and strictly increasing after sorting |
| Pressure | `delta_p_Pa`, `delta_p`, or `delta_p_over_p_inf` | finite perturbation pressure in Pa, or dimensionless pressure times ambient pressure |
| Validity | `valid_sample` or `vtk_valid_point_mask` | every sample must be at least 0.5 |
| Target orientation (legacy AoA field) | `trial_target_absolute_angle_deg` or `aoa_deg` | exactly one finite value, unless overridden |
| CFD time | `time_s` or `time` | exactly one finite value, unless overridden |
| Extraction radius | `R_over_L` or `r_over_L` | exactly one positive value, unless overridden |

At least 100 samples are required. Beta fails closed if any probe is invalid;
it does not fill or extrapolate a partially out-of-domain extraction.

For this repository's C608 geometric-pitch workflow, the historical
`trial_target_absolute_angle_deg` and `aoa_deg` names record target absolute
geometric pitch. They do not describe a change in freestream angle of attack
around a fixed geometry. The field names remain unchanged for compatibility.

## Optional flow-state columns

`p_inf_Pa`/`p_inf`, `rho_kg_m3`/`rho`, `T_K`/`T`, `Ma`/`Mach`, and
`U_mag_m_s`/`U_mag` are recorded as source metadata when present. They improve
traceability but do not replace the propagation configuration.

If only `delta_p_over_p_inf` is supplied, Beta multiplies it by the row-wise
ambient pressure. If the ambient-pressure column is absent, it uses the
explicit `--ambient-pressure-pa` value, whose C608 default is 10,520 Pa.

## Coordinate convention

For the current on-track C608 benchmark workflow, the upstream extractor used

```text
x_eq/L = x/L - (R/L) sqrt(M^2 - 1)
```

The CSV must identify the actual extraction radius. Beta then maps equivalent
distance to retarded time with the configured reference length and freestream
speed. It does not infer `R/L` from file names.

## Absolute versus perturbation pressure

Never pass absolute CFD pressure as `delta_p_Pa`. Form perturbation pressure as
`p - p_inf`, or provide `delta_p_over_p_inf` and `p_inf_Pa`. A mistaken absolute
pressure input can dominate both propagation and PLdB while still looking
numerically well-formed.
