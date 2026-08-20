# NASA SBPW-3 C608 probe utilities

The scripts define the Third AIAA Sonic Boom Prediction Workshop (SBPW-3)
C608 near-field probe geometry at R/L = 3, generate an optional layout, and
sample a reconstructed OpenFOAM case through ParaView. Here `R` is radial
distance from the body longitudinal x-axis and `L = 1080 in = 27.432 m` is the
C608 reference length, so R/L = 3 corresponds to `R = 3240 in = 82.296 m`.

The prescribed azimuths run from `phi = 0 degrees` below the aircraft through
`180 degrees` in `2-degree` increments, using `y = -R sin(phi)` and
`z = -R cos(phi)`. The two symmetry-plane lines retain the workshop's small
`y = -0.001 in` locator offset. `reference/c608-near-locations.txt` is the
coordinate table used by the geometry unit test; it is an input, not a CFD
result or a NASA reference solution.

Generated layouts, sampled traces, manifests, and images are ignored by the
repository. These utilities verify probe placement, domain coverage, and file
format only. Passing those checks does not establish temporal stationarity,
spatial mesh convergence, or agreement with the SBPW-3 solution ensemble.
