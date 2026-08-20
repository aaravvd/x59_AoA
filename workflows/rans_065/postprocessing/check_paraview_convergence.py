#!/usr/bin/env python3
"""Evaluate temporal convergence from clean ParaView radial signatures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


L_REF_M = 27.432
RADII = (1.0, 2.0, 3.0)
MIN_TIME_S = 0.45
SAMPLE_COUNT = 2401


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    return parser.parse_args()


def best_lag_shift(x, old, new):
    old_centered = old - np.mean(old)
    new_centered = new - np.mean(new)
    best_lag = 0
    best_corr = -math.inf
    for lag in range(-20, 21):
        if lag < 0:
            left, right = old_centered[-lag:], new_centered[:lag]
        elif lag > 0:
            left, right = old_centered[:-lag], new_centered[lag:]
        else:
            left, right = old_centered, new_centered
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        correlation = float(np.dot(left, right) / denominator) if denominator else -math.inf
        if correlation > best_corr:
            best_corr = correlation
            best_lag = lag
    dx_over_l = float(np.median(np.diff(x)) / L_REF_M)
    return best_lag, best_lag * dx_over_l


def trace(data, time_value, radius):
    group = data[
        np.isclose(data.time, time_value) & np.isclose(data.R_over_L, radius)
    ].sort_values("sample_index")
    if len(group) != SAMPLE_COUNT:
        raise RuntimeError(
            f"R/L={radius:g} t={time_value:g} has {len(group)} rows, expected {SAMPLE_COUNT}"
        )
    if not np.array_equal(group.sample_index.to_numpy(), np.arange(SAMPLE_COUNT)):
        raise RuntimeError(f"R/L={radius:g} t={time_value:g} has an invalid sample grid")
    valid = (
        (group.valid_sample.to_numpy() == 1)
        & np.isfinite(group.x.to_numpy())
        & np.isfinite(group.delta_p_over_p_inf.to_numpy())
    )
    if not np.all(valid):
        raise RuntimeError(
            f"R/L={radius:g} t={time_value:g} has {np.count_nonzero(~valid)} invalid rows"
        )
    return group.x.to_numpy(), group.delta_p_over_p_inf.to_numpy()


def compare(data, radius, old_time, new_time, source):
    old_x, old_q = trace(data, old_time, radius)
    new_x, new_q = trace(data, new_time, radius)
    max_x_difference = float(np.max(np.abs(new_x - old_x)))
    if max_x_difference > 5e-5:
        raise RuntimeError(
            f"R/L={radius:g} coordinate grid changed by {max_x_difference:g} m"
        )
    x = 0.5 * (old_x + new_x)
    old_p2p = float(np.ptp(old_q))
    new_p2p = float(np.ptp(new_q))
    scale = max(new_p2p, 1e-12)
    delta = new_q - old_q
    correlation = float(np.corrcoef(old_q, new_q)[0, 1])
    p2p_drift = abs(new_p2p - old_p2p) / max(old_p2p, 1e-12)
    normalized_rmse = float(np.sqrt(np.mean(delta * delta)) / scale)
    normalized_max_difference = float(np.max(np.abs(delta)) / scale)
    lag, shift = best_lag_shift(x, old_q, new_q)
    dx_over_l = abs(float(np.median(np.diff(x)) / L_REF_M))
    passed = (
        correlation > 0.999
        and p2p_drift < 0.01
        and normalized_rmse < 0.01
        and normalized_max_difference < 0.02
        and abs(shift) <= 2.0 * dx_over_l
    )
    return {
        "R_over_L": radius,
        "old_time_s": old_time,
        "new_time_s": new_time,
        "requested_sample_count": SAMPLE_COUNT,
        "old_valid_sample_count": SAMPLE_COUNT,
        "new_valid_sample_count": SAMPLE_COUNT,
        "common_measured_sample_count": SAMPLE_COUNT,
        "common_valid_fraction": 1.0,
        "common_missing_sample_count": 0,
        "max_coordinate_difference_m": max_x_difference,
        "correlation": correlation,
        "old_peak_to_peak": old_p2p,
        "new_peak_to_peak": new_p2p,
        "peak_to_peak_drift_fraction": p2p_drift,
        "normalized_rmse": normalized_rmse,
        "normalized_max_difference": normalized_max_difference,
        "best_lag_samples": lag,
        "best_shift_x_over_L": shift,
        "passed": passed,
        "source_file": str(source),
    }


def main():
    args = parse_args()
    data = pd.read_csv(args.input)
    times = sorted(
        float(value)
        for value in data.loc[data.time >= MIN_TIME_S - 1e-9, "time"].unique()
    )
    rows = []
    for old_time, new_time in zip(times, times[1:]):
        for radius in RADII:
            rows.append(compare(data, radius, old_time, new_time, args.input))

    evaluated_pairs = list(zip(times[-3:-1], times[-2:])) if len(times) >= 3 else []
    latest_rows = [
        row
        for row in rows
        if (row["old_time_s"], row["new_time_s"]) in evaluated_pairs
    ]
    if len(times) < 3:
        status = "insufficient_samples"
    else:
        status = "converged" if len(latest_rows) == 6 and all(
            row["passed"] for row in latest_rows
        ) else "not_converged"
    result = {
        "status": status,
        "source": (
            "process-isolated ParaView PlotOverLine on reconstructed OpenFOAM "
            "pressure fields with fixed +1mm x/-1mm z locator offset"
        ),
        "supersedes_for_acceptance": "parallel OpenFOAM cellPointFace convergence evidence",
        "minimum_clean_time_s": MIN_TIME_S,
        "sample_times_s": times,
        "evaluated_latest_pairs_s": evaluated_pairs,
        "criteria": {
            "required_consecutive_comparisons": 2,
            "correlation_gt": 0.999,
            "peak_to_peak_drift_lt": 0.01,
            "normalized_rmse_lt": 0.01,
            "normalized_max_difference_lt": 0.02,
            "max_abs_shift_samples": 2,
            "required_radii": list(RADII),
            "requested_samples_per_line": SAMPLE_COUNT,
            "required_valid_fraction": 1.0,
        },
        "comparisons": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
