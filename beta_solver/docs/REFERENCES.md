# References

Primary algorithm and physics references used by the implementation:

1. NASA, *Recommended Computation Methods for Stevens Mark VII Perceived
   Level*, NASA/TM-20250003346, 2025.
   <https://ntrs.nasa.gov/citations/20250003346>
2. ISO 9613-1:1993, *Acoustics - Attenuation of sound during propagation
   outdoors - Part 1: Calculation of the absorption of sound by the
   atmosphere*.
3. Bass, H. E.; Sutherland, L. C.; Zuckerwar, A. J.; Blackstock, D. T.; and
   Hester, D. M., *Atmospheric absorption of sound: Further developments*,
   Journal of the Acoustical Society of America, 97(1), 1995.
4. Bolander et al. (2019), the table-based Stevens Mark VII/PyLdB computation
   path used only for the preserved legacy regression method.

The NASA memo is the controlling reference for the package's primary PLdB
implementation. ISO and Bass et al. support the atmospheric-absorption
operator. Context from high-fidelity tools such as sBOOM and PCBoom is not
treated as proof that Beta reproduces those tools.
