# Changelog

## 0.1.0 - 2026-07-15

- Packaged the Beta solver as the importable `beta_boom` module.
- Removed workspace-specific import-path manipulation.
- Exposed Mach, altitude, atmosphere, numerical, and source-mapping settings.
- Made the second-order TVD MUSCL/SSP-RK2 nonlinear step the audited default.
- Included the NASA/TM-20250003346 Mark VII implementation as the primary PLdB
  metric and preserved the Bolander/PyLdB-style path as a labeled regression
  comparison.
- Added command-line propagation and standalone PLdB workflows.
- Added examples, tests, methodology, input-contract, validation, and
  limitations documentation.
