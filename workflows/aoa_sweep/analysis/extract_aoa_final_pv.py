#!/usr/bin/env pvpython
"""Extract final-time signatures across the C608 target geometric-pitch sweep.

The command-line option and output schema retain their legacy ``aoa`` naming
for compatibility; the value denotes target geometric pitch in this workflow.
CFD cases are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("VTK_SMP_MAX_THREADS", "1")

from paraview import servermanager
from paraview.simple import Delete, OpenFOAMReader, PlotOverLine
from vtk.util.numpy_support import vtk_to_numpy


L_REF_M = 27.432
MACH = 1.4
P_INF_PA = 10520.0
POINT_COUNT = 2401
EQUIVALENT_X_MIN = -0.199572876525
EQUIVALENT_X_MAX = 1.700427123475
Y_M = -0.0000254
LOCATOR_OFFSET_X_M = 1.0e-6
LOCATOR_OFFSET_Z_M = -1.0e-6
REQUESTED_FIELDS = ("p", "U", "T", "rho", "Ma")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--aoa", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--times", default="5.0")
    parser.add_argument("--radii", default="0.25,0.5,1.0")
    return parser.parse_args()


def arrays_from_fetch(data_object):
    arrays = {"Points": vtk_to_numpy(data_object.GetPoints().GetData())}
    point_data = data_object.GetPointData()
    for index in range(point_data.GetNumberOfArrays()):
        array = point_data.GetArray(index)
        if array is not None:
            arrays[array.GetName() or f"array_{index}"] = vtk_to_numpy(array)
    return arrays


def scalar(array, index: int) -> float:
    if array is None:
        return float("nan")
    value = array[index]
    try:
        return float(value[0])
    except (IndexError, TypeError):
        return float(value)


def vector_component(array, index: int, component: int) -> float:
    if array is None:
        return float("nan")
    value = array[index]
    try:
        return float(value[component])
    except (IndexError, TypeError):
        return float("nan")


def number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def main() -> None:
    args = parse_args()
    case = args.case.resolve()
    marker = next(
        (candidate for candidate in (case / "case.foam", case / "case.Foam") if candidate.is_file()),
        None,
    )
    if marker is None:
        raise RuntimeError(f"missing case marker under: {case}")
    times = [float(value) for value in args.times.split(",") if value.strip()]
    radii = [float(value) for value in args.radii.split(",") if value.strip()]
    if not times or not radii or any(radius <= 0.0 for radius in radii):
        raise RuntimeError("at least one positive radius and one time are required")

    reader = OpenFOAMReader(FileName=str(marker))
    for property_name, value in (
        ("MeshRegions", ["internalMesh"]),
        ("CellArrays", list(REQUESTED_FIELDS)),
        ("PointArrays", list(REQUESTED_FIELDS)),
        ("SkipZeroTime", 0),
    ):
        try:
            setattr(reader, property_name, value)
        except Exception:
            pass
    reader.UpdatePipelineInformation()
    available = sorted(float(value) for value in reader.TimestepValues)
    missing_times = [
        requested
        for requested in times
        if not any(math.isclose(requested, value, abs_tol=1.0e-9) for value in available)
    ]
    if missing_times:
        Delete(reader)
        raise RuntimeError(f"requested times unavailable: {missing_times}; have {available}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    beta = math.sqrt(MACH * MACH - 1.0)
    products = []
    for time_s in times:
        reader.UpdatePipeline(time=time_s)
        for radius in radii:
            shift = radius * beta
            start = [
                L_REF_M * (EQUIVALENT_X_MIN + shift) + LOCATOR_OFFSET_X_M,
                Y_M,
                -radius * L_REF_M + LOCATOR_OFFSET_Z_M,
            ]
            end = [
                L_REF_M * (EQUIVALENT_X_MAX + shift) + LOCATOR_OFFSET_X_M,
                Y_M,
                -radius * L_REF_M + LOCATOR_OFFSET_Z_M,
            ]
            sampler = PlotOverLine(Input=reader)
            sampler.Point1 = start
            sampler.Point2 = end
            sampler.Resolution = POINT_COUNT - 1
            sampler.ComputeTolerance = 0
            sampler.Tolerance = 1.0e-6
            sampler.UpdatePipeline(time=time_s)
            arrays = arrays_from_fetch(servermanager.Fetch(sampler))
            if "p" not in arrays or len(arrays["Points"]) != POINT_COUNT:
                raise RuntimeError(
                    f"invalid pressure extraction at t={time_s:g}, R/L={radius:g}; "
                    f"arrays={sorted(arrays)}, points={len(arrays['Points'])}"
                )
            mask_array = arrays.get("vtkValidPointMask")
            rows = []
            for index, point in enumerate(arrays["Points"]):
                x, y, z = map(float, point)
                pressure = scalar(arrays.get("p"), index)
                mask = scalar(mask_array, index) if mask_array is not None else float(math.isfinite(pressure))
                velocity = arrays.get("U")
                ux = vector_component(velocity, index, 0)
                uy = vector_component(velocity, index, 1)
                uz = vector_component(velocity, index, 2)
                u_mag = math.sqrt(ux * ux + uy * uy + uz * uz) if all(map(math.isfinite, (ux, uy, uz))) else float("nan")
                rows.append(
                    {
                        "trial_target_absolute_angle_deg": args.aoa,
                        "time_s": time_s,
                        "R_over_L": radius,
                        "sample_index": index,
                        "x_m": x,
                        "y_m": y,
                        "z_m": z,
                        "x_over_L_raw": x / L_REF_M,
                        "x_equivalent_over_L": x / L_REF_M - shift,
                        "p_Pa": pressure,
                        "p_inf_Pa": P_INF_PA,
                        "delta_p_Pa": pressure - P_INF_PA,
                        "delta_p_over_p_inf": (pressure - P_INF_PA) / P_INF_PA,
                        "Ma": scalar(arrays.get("Ma"), index),
                        "rho_kg_m3": scalar(arrays.get("rho"), index),
                        "T_K": scalar(arrays.get("T"), index),
                        "Ux_m_s": ux,
                        "Uy_m_s": uy,
                        "Uz_m_s": uz,
                        "U_mag_m_s": u_mag,
                        "valid_sample": int(mask > 0.5 and math.isfinite(pressure)),
                    }
                )
            valid_count = sum(row["valid_sample"] for row in rows)
            if valid_count != POINT_COUNT:
                raise RuntimeError(
                    f"invalid probe at t={time_s:g}, R/L={radius:g}: "
                    f"{valid_count}/{POINT_COUNT} valid"
                )
            output_file = output_dir / (
                f"signature_RL_{number_slug(radius)}_t_{number_slug(time_s)}.csv"
            )
            with output_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            products.append(
                {
                    "time_s": time_s,
                    "r_over_l": radius,
                    "file": str(output_file),
                    "point_count": POINT_COUNT,
                    "valid_count": valid_count,
                    "available_arrays": sorted(arrays),
                    "full_primitive_fields_present": all(
                        field in arrays for field in ("p", "U", "T", "rho", "Ma")
                    ),
                    "inside_pressure_line_refinement_box": bool(math.isclose(radius, 0.25)),
                    "sampled_start_m": start,
                    "sampled_end_m": end,
                }
            )
            Delete(sampler)

    manifest = {
        "status": "multiradius_bundle_complete",
        "case": str(case),
        "aoa_deg": args.aoa,
        "times_s": times,
        "radii_over_l": radii,
        "point_count_per_line": POINT_COUNT,
        "interpolation": "ParaView PlotOverLine point interpolation",
        "locator_offset_m": [LOCATOR_OFFSET_X_M, 0.0, LOCATOR_OFFSET_Z_M],
        "smoothing": "none",
        "mesh_note": (
            "R/L=0.25 passes through the dedicated pressureLineRefinement box; "
            "R/L=0.5 and 1.0 are outside that box and their 2401 values are interpolated "
            "from substantially fewer independent CFD cells."
        ),
        "products": products,
    }
    (output_dir / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    Delete(reader)
    print(json.dumps({"status": manifest["status"], "product_count": len(products)}, indent=2))


if __name__ == "__main__":
    main()
