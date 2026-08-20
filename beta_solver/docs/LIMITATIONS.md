# Limitations

Beta is intentionally a screening model. Its largest uncertainty is not the
Mark VII arithmetic; it is whether the supplied near-field waveform and the
propagation geometry preserve the physical spectral content that Mark VII
weights strongly.

## Source limitations

- A one-dimensional line cannot recover missing lateral gradients or a full
  ray family.
- Resampling a coarse CFD line creates more points, not more information.
- Source baselines and extraction-window ends can influence low-frequency
  energy.
- Under-resolved shocks remove high-frequency energy and can depress PLdB even
  when broadband SPL or peak pressure appears plausible.

## Propagation limitations

- The path is a straight Mach line; atmospheric refraction and winds do not
  bend it.
- Cylindrical spreading is assumed instead of deriving a 3D ray-tube Jacobian.
- Molecular relaxation is a linear frequency-domain layer filter, not the
  coupled time-domain relaxation-variable system used by higher-fidelity
  sonic-boom tools.
- Turbulence, caustics, terrain, lateral propagation, and multipath are absent.
- Standard-atmosphere and constant-relative-humidity assumptions may not match
  a real flight day.

## Ground and metric limitations

- Incident, 1.9x, and ideal 2x pressure are conventions, not a finite-impedance
  ground model.
- PLdB is sensitive to sampling rate, source bandwidth, event window, padding,
  and metric convention. Compare only results made with the same documented
  pipeline.
- Bands above the native source Nyquist limit remain unsupported even if the
  computational grid has a higher Nyquist frequency. Nonlinear propagation can
  generate harmonics, but it cannot repair missing input-waveform detail.

Every publication using Beta should state the extraction radius, native
spatial resolution, time mapping, atmosphere, propagation settings, ground
convention, Mark VII method identifier, and whether the result is incident or
pressure-scaled.
