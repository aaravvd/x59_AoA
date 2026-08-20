# Validation and verification status

## Automated verification included here

The test suite checks:

- exact base-10 one-third-octave band count, anchor frequencies, and contiguous
  boundaries;
- reciprocal level/sone equations following NASA/TM-20250003346 across low-
  and high-level ranges;
- the NASA/TM-20250003346 constant-loudness example of 30.472 PLdB for 41
  bands at 0.180 sone;
- explicit event-correction behavior and power-of-two padding;
- rejection of nonuniform PLdB time samples;
- constant-state preservation and total-variation behavior of the MUSCL
  nonlinear update;
- strict rejection of partially invalid CFD extractions; and
- an end-to-end source/propagation/PLdB smoke run.

The preserved legacy implementation was previously checked against the PyLdB
PANAIR reference: 77.6820 PLdB locally versus 77.6799 PLdB expected. That is a
regression check for the old convention, not validation of the primary
NASA-TM-following path.

## What has not been validated

This package has not been benchmarked end-to-end against sBOOM, PCBoom,
measured flight signatures (including any future X-59 measurements),
microphone recordings, or a controlled analytic augmented-Burgers solution
spanning every enabled operator. The C608 inputs are computational benchmark
data, not measured X-59 data. Passing unit tests means the implementation is
internally consistent with the tested formulas; it does not establish
predictive accuracy for flight conditions.

## Minimum evidence for stronger claims

Before describing Beta as quantitatively predictive, add:

1. waveform and PLdB comparisons against at least one independent propagation
   solver using identical near-field input and atmosphere;
2. grid, source-sampling, padding, range-step, humidity, and extraction-radius
   convergence studies;
3. isolated tests for nonlinear steepening, absorption, relaxation, geometric
   divergence, and stratification; and
4. a measured or published reference case with an unambiguous incident-versus-
   ground-reflected convention. Beta currently propagates only to a configured
   ground altitude and does not calculate a ground interaction.
