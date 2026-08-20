#!/usr/bin/env python3
"""Parse accepted rhoCentralFoam logs into solver-history data and plots."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_FIELDS = (
    "time_s",
    "deltaT_s",
    "meanCo",
    "maxCo",
    "execution_time_s",
    "clock_time_s",
    "T_min_K",
    "T_max_K",
    "p_min_Pa",
    "p_max_Pa",
    "rho_min_kg_m3",
    "rho_max_kg_m3",
    "Ma_min",
    "Ma_max",
    "nuTilda_min_m2_s",
    "nuTilda_max_m2_s",
    "nut_min_m2_s",
    "nut_max_m2_s",
    "source_log",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    return parser.parse_args()


def accepted_logs(run_dir):
    prefixes = (
        "mapped_",
        "stage1_",
        "stage2",
        "stage3",
        "clean_window",
        "production_",
    )
    paths = []
    for segment_path in sorted(run_dir.glob("segment_*.json")):
        segment = json.loads(segment_path.read_text())
        label = str(segment.get("label", ""))
        if label.startswith(prefixes):
            path = run_dir / f"log.rhoCentralFoam.{label}"
            if path.is_file():
                paths.append(path)
    return paths


def parse_log(path):
    time_re = re.compile(r"^Time = ([0-9.eE+-]+)$")
    dt_re = re.compile(r"^deltaT = ([0-9.eE+-]+)$")
    co_re = re.compile(
        r"^Mean and max Courant Numbers = ([0-9.eE+-]+) ([0-9.eE+-]+)$"
    )
    execution_re = re.compile(
        r"^ExecutionTime = ([0-9.eE+-]+) s  ClockTime = ([0-9.eE+-]+) s$"
    )
    extrema_re = re.compile(r"^    (min|max)\(([^)]+)\) = ([0-9.eE+-]+)")
    rows = {}
    current_time = None
    delta_t = None
    mean_co = None
    max_co = None
    for line in path.read_text(errors="replace").splitlines():
        match = dt_re.match(line)
        if match:
            delta_t = float(match.group(1))
            continue
        match = co_re.match(line)
        if match:
            mean_co = float(match.group(1))
            max_co = float(match.group(2))
            continue
        match = time_re.match(line)
        if match:
            current_time = float(match.group(1))
            row = rows.setdefault(current_time, {key: "" for key in BASE_FIELDS})
            row.update(
                {
                    "time_s": current_time,
                    "deltaT_s": delta_t,
                    "meanCo": mean_co,
                    "maxCo": max_co,
                    "source_log": str(path),
                }
            )
            continue
        match = execution_re.match(line)
        if match and current_time is not None:
            rows[current_time]["execution_time_s"] = float(match.group(1))
            rows[current_time]["clock_time_s"] = float(match.group(2))
            continue
        match = extrema_re.match(line)
        if match and current_time is not None:
            bound, field, value = match.groups()
            key_map = {
                ("min", "T"): "T_min_K",
                ("max", "T"): "T_max_K",
                ("min", "p"): "p_min_Pa",
                ("max", "p"): "p_max_Pa",
                ("min", "rho"): "rho_min_kg_m3",
                ("max", "rho"): "rho_max_kg_m3",
                ("min", "Ma"): "Ma_min",
                ("max", "Ma"): "Ma_max",
                ("min", "nuTilda"): "nuTilda_min_m2_s",
                ("max", "nuTilda"): "nuTilda_max_m2_s",
                ("min", "nut"): "nut_min_m2_s",
                ("max", "nut"): "nut_max_m2_s",
            }
            key = key_map.get((bound, field))
            if key:
                rows[current_time][key] = float(value)
    return list(rows.values())


def save_figure(fig, base):
    fig.savefig(base.with_suffix(".png"), dpi=240)
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)


def numeric(rows, key):
    return np.asarray(
        [float(row[key]) if row[key] != "" else np.nan for row in rows],
        dtype=float,
    )


def main():
    args = parse_args()
    workflow = args.workflow.resolve()
    run_dir = workflow / "run"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    logs = accepted_logs(run_dir)
    if not logs:
        raise SystemExit("no accepted segment logs found")
    by_time = {}
    for path in logs:
        for row in parse_log(path):
            by_time[float(row["time_s"])] = row
    rows = [by_time[key] for key in sorted(by_time)]

    output_csv = args.output_dir / "solver_history.csv"
    with output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BASE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    time = numeric(rows, "time_s")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].plot(time, numeric(rows, "deltaT_s"), color="#0072b2", linewidth=1.0)
    axes[0].set_ylabel("deltaT (s)")
    axes[1].plot(time, numeric(rows, "maxCo"), color="#d55e00", linewidth=1.0, label="max Co")
    axes[1].plot(time, numeric(rows, "meanCo"), color="#009e73", linewidth=1.0, label="mean Co")
    axes[1].set(xlabel="Simulation time (s)", ylabel="Courant number")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, alpha=0.22)
    save_figure(fig, args.figure_dir / "11_timestep_and_courant_history")

    extrema_mask = np.isfinite(numeric(rows, "T_min_K"))
    ext_time = time[extrema_mask]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    axes[0].plot(ext_time, numeric(rows, "T_min_K")[extrema_mask], "o-", color="#0072b2")
    axes[0].axhline(100.0, color="#d55e00", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("minimum T (K)")
    axes[1].plot(ext_time, numeric(rows, "p_min_Pa")[extrema_mask], "o-", color="#009e73")
    axes[1].axhline(0.0, color="#d55e00", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("minimum p (Pa)")
    axes[2].plot(ext_time, numeric(rows, "rho_min_kg_m3")[extrema_mask], "o-", color="#cc79a7")
    axes[2].axhline(0.0, color="#d55e00", linestyle="--", linewidth=0.9)
    axes[2].set(xlabel="Simulation time (s)", ylabel="minimum rho (kg/m3)")
    for axis in axes:
        axis.grid(True, alpha=0.22)
    save_figure(fig, args.figure_dir / "12_physical_extrema_history")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].plot(ext_time, numeric(rows, "Ma_max")[extrema_mask], "o-", color="#d55e00")
    axes[0].axhline(5.0, color="#777777", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("maximum Mach")
    axes[1].plot(
        ext_time,
        numeric(rows, "nuTilda_max_m2_s")[extrema_mask],
        "o-",
        color="#0072b2",
        label="max nuTilda",
    )
    axes[1].plot(
        ext_time,
        numeric(rows, "nut_max_m2_s")[extrema_mask],
        "s-",
        color="#009e73",
        label="max nut",
    )
    axes[1].set(xlabel="Simulation time (s)", ylabel="m2/s")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, alpha=0.22)
    save_figure(fig, args.figure_dir / "13_mach_and_turbulence_history")

    summary = {
        "accepted_logs": [str(path) for path in logs],
        "row_count": len(rows),
        "time_start_s": float(time.min()),
        "time_end_s": float(time.max()),
        "maximum_observed_Courant": float(np.nanmax(numeric(rows, "maxCo"))),
        "minimum_observed_temperature_K": float(
            np.nanmin(numeric(rows, "T_min_K"))
        ),
        "minimum_observed_pressure_Pa": float(np.nanmin(numeric(rows, "p_min_Pa"))),
        "minimum_observed_density_kg_m3": float(
            np.nanmin(numeric(rows, "rho_min_kg_m3"))
        ),
    }
    (args.output_dir / "solver_history_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
