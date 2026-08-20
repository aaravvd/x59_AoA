# Methodology

## 1. Near-field source construction

The input coordinate is the Mach-equivalent axial position `x_eq/L`. After
sorting and validity checks, Beta removes either no baseline, a constant
endpoint baseline, or the audited default: a line between robust pressure
medians over the first and last 5% of the extraction. It applies no waveform
smoothing.

Equivalent position becomes retarded time through

```text
tau = L_ref [x_eq/L - min(x_eq/L)] / U_inf .
```

The corrected signal is linearly interpolated onto a uniform, zero-padded time
grid. Interpolation changes the computational resolution but cannot recreate
spatial frequencies absent from the native CFD extraction.

## 2. Propagation geometry

For Mach number `M > 1`, the Mach angle and straight slant length are

```text
mu = asin(1/M)
R_slant = (h_source - h_ground) / sin(mu) .
```

The source altitude is the aircraft altitude minus the physical extraction
radius `R/L * L_ref`. This keeps extraction geometry separate from the
retarded-time mapping. Atmospheric state is sampled along that straight path
using a standard-atmosphere profile. The configured ground altitude is the
propagation endpoint; reaching it does not apply a surface boundary condition
or calculate ground reflection.

## 3. Augmented Burgers operators

The dimensional waveform is advanced in path range `r` with an operator-split
model whose nonlinear and thermoviscous core is

```text
dp/dr = k_nl p dp/dtau + nu_tv d2p/dtau2
k_nl = beta / (rho c^3)
nu_tv = delta / (2 c^3)
beta = (gamma + 1)/2 .
```

The nonlinear term uses a conservative flux `F = -k_nl p^2/2`. The audited
default is a minmod-limited MUSCL reconstruction with Rusanov interface flux
and SSP-RK2 range stepping. The first-order Rusanov update remains available
for regression comparisons. Explicit diffusion and nonlinear CFL limits bound
the range step.

The remaining effects are split into separate, reportable operators:

- thermoviscous diffusion from Sutherland viscosity and a Prandtl-based
  thermal conductivity;
- ISO 9613-1/Bass-style frequency-domain atmospheric absorption for O2/N2
  molecular relaxation, with classical absorption disabled in the audited
  pipeline because thermoviscous diffusion already supplies that loss;
- geometric pressure scaling
  `(R_ref + r_old)/(R_ref + r_new)` raised to the configured spreading
  exponent; and
- stratification scaling by the square root of the local acoustic-impedance
  ratio.

The default exponent `0.5` is a cylindrical line-source ray-tube
approximation, not a computed neighboring-ray Jacobian.

## 4. Ground-altitude output and scaling conventions

The propagated waveform is incident pressure at the configured ground
altitude. Beta additionally reports that same waveform multiplied by a
user-configurable pressure factor whose default is 1.9, plus a 2.0x ideal
rigid-ground pressure-doubling limit. The 1.9x default is a project comparison
and sensitivity convention, not a NASA-prescribed factor. Neither scaled
column is produced by a finite-impedance reflection model, and neither replaces
the incident waveform as the primary result.

## 5. Mark VII PLdB following NASA/TM-20250003346

The primary calculator is an independent implementation following the
procedure in NASA/TM-20250003346. The source-code label `nasa_2025` is internal
shorthand, not the name of an official NASA software tool or method:

1. require uniform time sampling and taper the event ends;
2. zero-pad to a power-of-two record longer than two seconds by default;
3. form a one-sided narrow-band energy spectrum;
4. fractionally apportion FFT bins that overlap exact base-10 one-third-octave
   boundaries;
5. use the 41 Mark VII bands from 1.2589 Hz through 12.589 kHz;
6. transform band SPL to 3150 Hz-equivalent loudness with the
   Jackson-Leventhall/Mark VII relations;
7. convert each band to sones using the level-aware low- and high-level
   equations; and
8. combine bands as

```text
S_total = S_max + F(S_max) [sum(S_i) - S_max]
```

with the updated low-level-complete `F(S)` table, then convert total sones to
perceived level.

No blanket `-3 dB` adjustment is present in this primary path. Any event
correction must be passed explicitly and is written to the result metadata.
The older Bolander/PyLdB-style implementation is retained and labeled as
legacy because its spectral-integration conventions differ.
