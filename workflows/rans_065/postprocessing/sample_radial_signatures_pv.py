#!/usr/bin/env pvpython
"""Sample clean C608 radial signatures from reconstructed OpenFOAM fields."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

# OpenFOAM point interpolation on this polyhedral mesh is not reproducible when
# VTK's SMP backend changes reduction order between runs.
os.environ.setdefault("VTK_SMP_MAX_THREADS", "1")

from paraview.simple import Delete, OpenFOAMReader


SCRIPT_DIR = Path(__file__).resolve().parent / "nasa_probe" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from c608_sbpw3_probe_geometry import (  # noqa: E402
    INCH_TO_M,
    L_REF_M,
    MACH_INF,
    ProbeLine,
    X_END_M,
    X_START_M,
)
from sample_nasa_sbpw3_probes_pv import (  # noqa: E402
    resolve_case_marker,
    sample_line,
)


P_INF_PA = 10520.0
CLEAN_TIME_S = 0.45
POINT_COUNT = 2401
RADII = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0)
LOCATOR_X_OFFSET_M = 1e-3
LOCATOR_Z_OFFSET_M = -1e-3
LOCATOR_RELATIVE_TOLERANCE = 1e-10
PV_PYTHON = os.environ.get(
    "C608_PVPYTHON_EXECUTABLE", os.environ.get("PV_PYTHON", "pvpython")
)
R3_SHIFT = 3.0 * math.sqrt(MACH_INF**2 - 1.0)
EQUIVALENT_X_START_OVER_L = X_START_M / L_REF_M - R3_SHIFT
EQUIVALENT_X_END_OVER_L = X_END_M / L_REF_M - R3_SHIFT
FIELDS = (
    "time",
    "R_over_L",
    "phi_deg",
    "sample_index",
    "x",
    "y",
    "z",
    "x_over_L_raw",
    "x_over_L_mach_shifted",
    "p",
    "p_inf",
    "delta_p",
    "delta_p_over_p_inf",
    "valid_sample",
    "clean_window_eligible",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", required=True)
    parser.add_argument("--points", type=int, default=POINT_COUNT)
    parser.add_argument("--p-inf", type=float, default=P_INF_PA)
    parser.add_argument("--worker-radius", type=float, choices=RADII, help=argparse.SUPPRESS)
    return parser.parse_args()


def radial_line(radius: float) -> ProbeLine:
    beta = math.sqrt(MACH_INF**2 - 1.0)
    x_start = L_REF_M * (EQUIVALENT_X_START_OVER_L + radius * beta)
    x_end = L_REF_M * (EQUIVALENT_X_END_OVER_L + radius * beta)
    tag = f"{radius:g}".replace(".", "p")
    return ProbeLine(
        line_id=f"RL_{tag}",
        phi_deg=0,
        r_over_L=radius,
        x_start_m=x_start + LOCATOR_X_OFFSET_M,
        x_end_m=x_end + LOCATOR_X_OFFSET_M,
        y_m=-0.001 * INCH_TO_M,
        z_m=-radius * L_REF_M + LOCATOR_Z_OFFSET_M,
    )


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def converted_rows(time_value: float, sampled: list[dict]) -> list[dict[str, object]]:
    rows = []
    for row in sampled:
        valid = int(
            row["vtk_valid_point_mask"] > 0.5
            and math.isfinite(row["p_Pa"])
        )
        rows.append(
            {
                "time": time_value,
                "R_over_L": row["r_over_L"],
                "phi_deg": row["phi_deg"],
                "sample_index": row["sample_index"],
                "x": row["x_m"],
                "y": row["y_m"],
                "z": row["z_m"],
                "x_over_L_raw": row["x_over_L_physical"],
                "x_over_L_mach_shifted": row["x_over_L_equivalent"],
                "p": row["p_Pa"],
                "p_inf": row["p_inf_Pa"],
                "delta_p": row["p_Pa"] - row["p_inf_Pa"],
                "delta_p_over_p_inf": row["delta_p_over_p_inf"],
                "valid_sample": valid,
                "clean_window_eligible": int(time_value >= CLEAN_TIME_S - 1e-9),
            }
        )
    return rows


def open_pressure_reader(marker: Path):
    reader = OpenFOAMReader(FileName=str(marker))
    for prop, value in (
        ("MeshRegions", ["internalMesh"]),
        ("CellArrays", ["p"]),
        ("PointArrays", ["p"]),
        ("SkipZeroTime", 0),
    ):
        try:
            setattr(reader, prop, value)
        except Exception:
            pass
    reader.UpdatePipelineInformation()
    return reader


def reject_isolated_point_artifacts(rows, line_id, time_value):
    values = [float(row["delta_p_over_p_inf"]) for row in rows]
    amplitude = max(values) - min(values)
    if amplitude <= 0.0:
        return
    bad = []
    for index in range(1, len(values) - 1):
        neighbor_difference = abs(values[index + 1] - values[index - 1])
        isolated_deviation = abs(
            values[index] - 0.5 * (values[index - 1] + values[index + 1])
        )
        if isolated_deviation > 0.30 * amplitude and neighbor_difference < 0.02 * amplitude:
            bad.append(index)
    if bad:
        raise RuntimeError(
            f"{line_id} at t={time_value:g} contains isolated point artifacts at {bad}"
        )


def line_output_path(output_dir, line, time_value):
    time_tag = f"{time_value:g}".replace(".", "p")
    return output_dir / f"{line.line_id}_t_{time_tag}.csv"


def sample_worker(args, time_value, radius):
    case = args.case.resolve()
    marker = resolve_case_marker(case)
    reader = open_pressure_reader(marker)
    available = sorted(float(value) for value in reader.TimestepValues)
    if not any(math.isclose(time_value, item, abs_tol=1e-9) for item in available):
        Delete(reader)
        raise RuntimeError(
            f"reconstructed time {time_value:g} is unavailable; have {available}"
        )
    reader.UpdatePipeline(time=time_value)
    line = radial_line(radius)
    sampled = sample_line(
        reader,
        time_value,
        line,
        args.points,
        args.p_inf,
        relative_tolerance=LOCATOR_RELATIVE_TOLERANCE,
    )
    rows = converted_rows(time_value, sampled)
    Delete(reader)
    reject_isolated_point_artifacts(rows, line.line_id, time_value)
    valid_count = sum(int(row["valid_sample"]) for row in rows)
    if len(rows) != args.points or valid_count != args.points:
        raise RuntimeError(
            f"{line.line_id} at t={time_value:g} returned "
            f"{valid_count}/{len(rows)} valid samples"
        )
    output = line_output_path(args.output_dir, line, time_value)
    write_rows(output, rows)
    print(json.dumps({"status": "pass", "output": str(output)}))


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_isolated_worker(args, time_value, radius):
    command = [
        PV_PYTHON,
        str(Path(__file__).resolve()),
        "--case",
        str(args.case.resolve()),
        "--output",
        str(args.output),
        "--output-dir",
        str(args.output_dir),
        "--times",
        f"{time_value:.12g}",
        "--points",
        str(args.points),
        "--p-inf",
        f"{args.p_inf:.12g}",
        "--worker-radius",
        f"{radius:.12g}",
    ]
    last_error = ""
    for attempt in range(1, 4):
        completed = subprocess.run(command, text=True, capture_output=True)
        if completed.returncode == 0:
            return attempt
        last_error = completed.stdout + completed.stderr
    raise RuntimeError(
        f"isolated ParaView worker failed three times for R/L={radius:g}, "
        f"t={time_value:g}:\n{last_error}"
    )


def main() -> None:
    args = parse_args()
    requested = sorted(set(args.times))
    if args.worker_radius is not None:
        if len(requested) != 1:
            raise RuntimeError("an isolated worker requires exactly one time")
        sample_worker(args, requested[0], args.worker_radius)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    manifest = []
    for time_value in requested:
        for radius in RADII:
            line = radial_line(radius)
            attempt_count = run_isolated_worker(args, time_value, radius)
            output = line_output_path(args.output_dir, line, time_value)
            rows = read_rows(output)
            valid_count = sum(int(row["valid_sample"]) for row in rows)
            if len(rows) != args.points or valid_count != args.points:
                raise RuntimeError(
                    f"{line.line_id} at t={time_value:g} returned "
                    f"{valid_count}/{len(rows)} valid samples"
                )
            all_rows.extend(rows)
            manifest.append(
                {
                    "time_s": time_value,
                    "R_over_L": radius,
                    "sample_count": len(rows),
                    "valid_count": valid_count,
                    "isolated_worker_attempt_count": attempt_count,
                    "output": str(output),
                }
            )

    write_rows(args.output, all_rows)
    metadata = {
        "source": "ParaView PlotOverLine on reconstructed OpenFOAM volume fields",
        "pressure_interpolation": "ParaView OpenFOAMReader point fields",
        "normalization": "(p - p_inf) / p_inf",
        "p_inf_Pa": args.p_inf,
        "reference_length_m": L_REF_M,
        "Mach": MACH_INF,
        "phi_deg": 0,
        "y_offset_in": -0.001,
        "deterministic_locator_offset_m": {
            "x": LOCATOR_X_OFFSET_M,
            "y": 0.0,
            "z": LOCATOR_Z_OFFSET_M,
        },
        "vtk_relative_locator_tolerance": LOCATOR_RELATIVE_TOLERANCE,
        "equivalent_x_over_L_range": [
            EQUIVALENT_X_START_OVER_L,
            EQUIVALENT_X_END_OVER_L,
        ],
        "times_s": requested,
        "radii_over_L": list(RADII),
        "points_per_line": args.points,
        "process_isolation": "one fresh pvpython process per time-radius trace",
        "maximum_worker_attempts": 3,
        "smoothing": "none",
        "row_count": len(all_rows),
        "manifest": manifest,
    }
    (args.output_dir / "sampling_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps({"status": "pass", **metadata}, indent=2))


if __name__ == "__main__":
    main()
