#!/usr/bin/env pvpython
"""Sample NASA SBPW-3 C608 R/L=3 pressure probes from one OpenFOAM case."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

from paraview import servermanager
from paraview.simple import Delete, OpenFOAMReader, PlotOverLine
from vtkmodules.util.numpy_support import vtk_to_numpy

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from c608_sbpw3_probe_geometry import (  # noqa: E402
    INCH_TO_M,
    L_REF_M,
    MACH_SHIFT_OVER_L,
    NASA_AZIMUTHS_DEG,
    P_INF_DEFAULT_PA,
    R_OVER_L,
    domain_preflight,
    make_probe_lines,
    metadata as geometry_metadata,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "outputs"
PROBE_RELATIVE_TOLERANCE = 1.0e-6
CSV_FIELDS = [
    "case_id",
    "time_s",
    "line_id",
    "phi_deg",
    "r_over_L",
    "sample_index",
    "s_m",
    "s_over_L",
    "x_m",
    "y_m",
    "z_m",
    "x_in",
    "y_in",
    "z_in",
    "x_over_L_physical",
    "x_over_L_equivalent",
    "p_Pa",
    "p_inf_Pa",
    "delta_p_over_p_inf",
    "Ma",
    "rho_kg_m3",
    "T_K",
    "Ux_m_s",
    "Uy_m_s",
    "Uz_m_s",
    "U_mag_m_s",
    "vtk_valid_point_mask",
]


def table_to_rows(table):
    data = {}
    if hasattr(table, "GetNumberOfColumns"):
        for idx in range(table.GetNumberOfColumns()):
            array = table.GetColumn(idx)
            if array is None:
                continue
            data[array.GetName() or f"col_{idx}"] = vtk_to_numpy(array)
    else:
        points = table.GetPoints()
        if points is not None:
            data["Points"] = vtk_to_numpy(points.GetData())
        point_data = table.GetPointData()
        for idx in range(point_data.GetNumberOfArrays()):
            array = point_data.GetArray(idx)
            if array is None:
                continue
            data[array.GetName() or f"point_array_{idx}"] = vtk_to_numpy(array)

    if not data:
        raise RuntimeError("PlotOverLine returned no arrays")
    row_count = len(next(iter(data.values())))
    return [{name: values[idx] for name, values in data.items()} for idx in range(row_count)]


def scalar_value(row, names):
    for name in names:
        if name not in row:
            continue
        value = row[name]
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(value[0])
    return float("nan")


def component_value(value, component):
    try:
        return float(value[component])
    except (TypeError, IndexError):
        return float("nan")


def point_coordinates(row):
    x = scalar_value(row, ["Points_X", "Points:0", "coordsX", "X", "x"])
    y = scalar_value(row, ["Points_Y", "Points:1", "coordsY", "Y", "y"])
    z = scalar_value(row, ["Points_Z", "Points:2", "coordsZ", "Z", "z"])
    if math.isnan(x) and "Points" in row:
        x = component_value(row["Points"], 0)
        y = component_value(row["Points"], 1)
        z = component_value(row["Points"], 2)
    return x, y, z


def velocity_components(row):
    if "U" in row:
        return tuple(component_value(row["U"], idx) for idx in range(3))
    return (
        scalar_value(row, ["U_X", "U:0", "U_0"]),
        scalar_value(row, ["U_Y", "U:1", "U_1"]),
        scalar_value(row, ["U_Z", "U:2", "U_2"]),
    )


def resolve_case_marker(case_path: Path) -> Path:
    for name in ("case.foam", "case.Foam", "case.OpenFOAM"):
        marker = case_path / name
        if marker.exists():
            return marker
    marker = case_path / "case.foam"
    marker.touch()
    return marker


def resolve_time(reader, requested: str) -> float:
    values = sorted(float(value) for value in getattr(reader, "TimestepValues", []))
    if not values:
        raise RuntimeError("OpenFOAMReader reported no reconstructed time directories")
    if requested == "latest":
        return values[-1]

    target = float(requested)
    selected = min(values, key=lambda value: abs(value - target))
    if not math.isclose(selected, target, rel_tol=0.0, abs_tol=1.0e-9):
        raise RuntimeError(f"Requested time {target} is unavailable; available times: {values}")
    return selected


def sample_line(
    reader,
    time_value,
    line,
    point_count,
    p_inf,
    relative_tolerance=PROBE_RELATIVE_TOLERANCE,
):
    sampler = PlotOverLine(Input=reader)
    sampler.Point1 = list(line.start_m)
    sampler.Point2 = list(line.end_m)
    sampler.Resolution = point_count - 1
    # Keep exact NASA coordinates while avoiding false gaps when the line lies
    # on a Cartesian refinement interface.
    sampler.ComputeTolerance = 0
    sampler.Tolerance = relative_tolerance
    sampler.UpdatePipeline(time=time_value)
    raw_rows = table_to_rows(servermanager.Fetch(sampler))

    rows = []
    for sample_index, raw in enumerate(raw_rows):
        x, y, z = point_coordinates(raw)
        p = scalar_value(raw, ["p", "p_0"])
        valid = scalar_value(raw, ["vtkValidPointMask"])
        if math.isnan(valid):
            valid = 1.0 if math.isfinite(p) else 0.0

        ux, uy, uz = velocity_components(raw)
        u_mag = (
            math.sqrt(ux * ux + uy * uy + uz * uz)
            if all(math.isfinite(value) for value in (ux, uy, uz))
            else float("nan")
        )
        arc = scalar_value(raw, ["arc_length", "Distance", "distance"])
        if math.isnan(arc) and math.isfinite(x):
            arc = math.sqrt(
                (x - line.start_m[0]) ** 2
                + (y - line.start_m[1]) ** 2
                + (z - line.start_m[2]) ** 2
            )

        mach_shift_over_l = line.r_over_L * math.sqrt(1.4**2 - 1.0)
        rows.append(
            {
                "line_id": line.line_id,
                "phi_deg": line.phi_deg,
                "r_over_L": line.r_over_L,
                "sample_index": sample_index,
                "s_m": arc,
                "s_over_L": arc / L_REF_M,
                "x_m": x,
                "y_m": y,
                "z_m": z,
                "x_in": x / INCH_TO_M,
                "y_in": y / INCH_TO_M,
                "z_in": z / INCH_TO_M,
                "x_over_L_physical": x / L_REF_M,
                "x_over_L_equivalent": x / L_REF_M - mach_shift_over_l,
                "p_Pa": p,
                "p_inf_Pa": p_inf,
                "delta_p_over_p_inf": (p - p_inf) / p_inf,
                "Ma": scalar_value(raw, ["Ma", "Ma_0"]),
                "rho_kg_m3": scalar_value(raw, ["rho", "rho_0"]),
                "T_K": scalar_value(raw, ["T", "T_0"]),
                "Ux_m_s": ux,
                "Uy_m_s": uy,
                "Uz_m_s": uz,
                "U_mag_m_s": u_mag,
                "vtk_valid_point_mask": valid,
            }
        )

    Delete(sampler)
    return rows


def write_csv(path: Path, rows) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_nasa_dat(path: Path, rows_by_phi: dict[int, list[dict]]) -> None:
    with path.open("w") as stream:
        stream.write("# NASA SBPW-3 C608 near-field signatures sampled at R/L=3.\n")
        stream.write("# Coordinates are inches from the C608 nose-axis origin.\n")
        stream.write("VARIABLES = \"x\" \"y\" \"z\" \"dp/pinf\"\n")
        for phi_deg in sorted(rows_by_phi):
            stream.write(f'ZONE T="HL= 3,PHI={phi_deg:02d}"\n')
            for row in rows_by_phi[phi_deg]:
                stream.write(
                    f"{row['x_in']:.9f} {row['y_in']:.9f} {row['z_in']:.9f} "
                    f"{row['delta_p_over_p_inf']:.12e}\n"
                )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--time", default="latest", help="Reconstructed time or 'latest'")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--points", type=int, default=2401)
    parser.add_argument("--p-inf", type=float, default=P_INF_DEFAULT_PA)
    parser.add_argument("--azimuths", type=int, nargs="*")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_path = args.case.resolve()
    if not case_path.is_dir():
        raise SystemExit(f"Case directory does not exist: {case_path}")
    if args.points < 2:
        raise SystemExit("--points must be at least 2")

    azimuths = tuple(args.azimuths) if args.azimuths else NASA_AZIMUTHS_DEG
    invalid = [phi for phi in azimuths if phi not in NASA_AZIMUTHS_DEG]
    if invalid:
        raise SystemExit(f"Non-SBPW-3 azimuths requested: {invalid}")
    lines = make_probe_lines(azimuths)

    case_id = args.case_id or case_path.name
    output_dir = args.output_root / case_id
    data_dir = output_dir / "data"
    reports_dir = output_dir / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    marker = resolve_case_marker(case_path)
    reader = OpenFOAMReader(FileName=str(marker))
    for prop, value in (
        ("MeshRegions", ["internalMesh"]),
        ("CellArrays", ["p", "Ma", "rho", "T", "U"]),
        ("PointArrays", ["p", "Ma", "rho", "T", "U"]),
        ("SkipZeroTime", 0),
    ):
        try:
            setattr(reader, prop, value)
        except Exception:
            pass

    reader.UpdatePipelineInformation()
    time_value = resolve_time(reader, args.time)
    reader.UpdatePipeline(time=time_value)
    bounds = tuple(float(value) for value in reader.GetDataInformation().GetBounds())
    preflight = domain_preflight(lines, bounds)
    preflight.update(
        {
            "case_id": case_id,
            "case_path": str(case_path),
            "time_s": time_value,
            "verdict": "compatible" if preflight["compatible"] else "incompatible",
        }
    )
    preflight_path = reports_dir / "domain_preflight.json"
    write_json(preflight_path, preflight)
    print(f"Domain preflight: {preflight['verdict']} ({preflight_path})")

    if args.preflight_only:
        Delete(reader)
        return
    if not preflight["compatible"]:
        Delete(reader)
        raise SystemExit(
            "Refusing to sample: the case domain does not contain every requested NASA "
            f"R/L=3 line. See {preflight_path}"
        )

    all_rows = []
    rows_by_phi = {}
    for line in lines:
        print(f"Sampling {line.line_id} at t={time_value}")
        rows = sample_line(reader, time_value, line, args.points, args.p_inf)
        for row in rows:
            row["case_id"] = case_id
            row["time_s"] = time_value

        valid_rows = [row for row in rows if row["vtk_valid_point_mask"] > 0.5]
        if len(valid_rows) != len(rows):
            Delete(reader)
            raise RuntimeError(
                f"{line.line_id} returned {len(valid_rows)}/{len(rows)} valid points; "
                "no partial NASA signature will be written"
            )

        rows_by_phi[line.phi_deg] = rows
        all_rows.extend(rows)
        write_csv(data_dir / f"{case_id}_{line.line_id}.csv", rows)

    write_csv(data_dir / f"{case_id}_c608_sbpw3_r3_all_probes.csv", all_rows)
    write_nasa_dat(data_dir / f"{case_id}_c608_near.dat", rows_by_phi)

    run_metadata = geometry_metadata(lines)
    run_metadata.update(
        {
            "case_id": case_id,
            "case_path": str(case_path),
            "time_s": time_value,
            "p_inf_Pa": args.p_inf,
            "points_per_line": args.points,
            "vtk_relative_locator_tolerance": PROBE_RELATIVE_TOLERANCE,
            "total_sample_count": len(all_rows),
            "domain_preflight": preflight,
            "output_csv": str(data_dir / f"{case_id}_c608_sbpw3_r3_all_probes.csv"),
            "output_nasa_dat": str(data_dir / f"{case_id}_c608_near.dat"),
        }
    )
    write_json(reports_dir / "sampling_metadata.json", run_metadata)
    Delete(reader)
    print(f"Wrote {len(all_rows)} valid samples for {len(lines)} NASA probes")


if __name__ == "__main__":
    main()
