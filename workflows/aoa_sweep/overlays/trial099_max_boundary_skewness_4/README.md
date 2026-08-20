# Trial-99 strict meshing overlay

This overlay preserves the final trial-99 `snappyHexMeshDict` variant. Relative
to the base template, its intended policy change is
`maxBoundarySkewness: 20 -> 4`.

Apply the dictionary only to a copied template or generated trial-99 case and
record the overlay in that run's provenance. It is not a result and is not
silently applied to the full sweep.
