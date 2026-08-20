# Provenance and scope notice

This package is the cleaned, reusable component of the C608 source repository.
It combines the reusable source constructor,
dimensional augmented Burgers solver, atmospheric-loss operators, and Stevens
Mark VII perceived-level calculators that previously lived in separate local
folders.

The code is an independent research implementation informed by the public
references listed in `docs/REFERENCES.md`. Cited publications and standards
are not bundled or relicensed here. The primary Mark VII calculator follows
the algorithmic procedure in NASA/TM-20250003346; `nasa_2025` is an internal
code label, not the name of an official NASA software tool or method. The
package does not claim NASA endorsement or certification.

The C608 use case is based on the NASA Third Sonic Boom Prediction Workshop
C608 computational reference configuration. C608 is not identified here as
the X-59 aircraft, and the package includes no measured X-59 flight data.

Propagation ends at a configurable ground altitude and yields an incident
waveform. The separately reported 1.9x default is a configurable pressure-
scaling convention, not a NASA-prescribed factor or a finite-impedance ground
model; the incident waveform remains primary.

No CFD case, geometry, mesh, generated output, or cached bytecode is included
inside this package. Source extraction belongs to the sibling workflows.
