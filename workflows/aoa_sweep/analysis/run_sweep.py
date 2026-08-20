"""Extract and propagate every recoverable final-time C608 pitch-sweep case.

The CFD case root is read-only. All extraction, Beta propagation, metric, and
audit products are written beneath this project's output directory. Historical
``aoa`` identifiers are retained for schema and path compatibility; they denote
target geometric pitch in this workflow.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

from beta_boom import (
    AuditedPropagationConfig,
    load_and_construct_source,
    propagate_audited_beta,
)


DEFAULT_CASE_ROOT = PROJECT_ROOT / "runs"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_PVPYTHON = Path(os.environ.get("C608_PVPYTHON_EXECUTABLE", "pvpython"))
EXTRACTOR = PROJECT_ROOT / "analysis" / "extract_aoa_final_pv.py"
OLD_AUDIT_ROOT = Path(
    os.environ.get("C608_OLD_AUDIT_ROOT", PROJECT_ROOT / "external" / "old_audit")
)
EXPECTED_TRIALS = tuple(range(100))
FINAL_TIME_S = 5.0
RADII = (0.25, 0.50, 1.00)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-root", type=Path, default=DEFAULT_CASE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pvpython", type=Path, default=DEFAULT_PVPYTHON)
    parser.add_argument("--extract-workers", type=int, default=3)
    parser.add_argument("--propagation-workers", type=int, default=4)
    parser.add_argument("--primary-grid", type=int, default=16384)
    parser.add_argument("--station-grid", type=int, default=8192)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--force-propagate", action="store_true")
    return parser.parse_args()


def number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def angle_slug(value: float) -> str:
    return f"{value:05.2f}".replace("-", "m").replace(".", "p")


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")


def parse_mesh_quality(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(errors="replace")
    matches = re.findall(r"Max skewness\s*=\s*([0-9.eE+-]+)", text)
    max_skewness = float(matches[-1]) if matches else math.nan
    strict_ok = "Mesh OK." in text
    failed_match = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
    failed_checks = int(failed_match.group(1)) if failed_match else 0
    if strict_ok:
        status = "strict_mesh_ok"
    elif failed_checks == 1 and "highly skew faces detected" in text:
        status = "accepted_limited_boundary_skewness"
    else:
        status = "mesh_status_unresolved"
    return {
        "mesh_quality": status,
        "max_skewness": max_skewness,
        "failed_mesh_checks": failed_checks,
        "check_mesh_reported_mesh_ok": strict_ok,
    }


def discover_cases(case_root: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    case_root = case_root.resolve()
    old_metrics_path = OLD_AUDIT_ROOT / "audited_aoa_sweep.csv"
    old_metrics: dict[float, dict[str, Any]] = {}
    if old_metrics_path.is_file():
        old_frame = pd.read_csv(old_metrics_path)
        old_metrics = {
            round(float(row["aoa_deg"]), 8): row
            for row in old_frame.to_dict(orient="records")
        }

    by_index: dict[int, dict[str, Any]] = {}
    for result_path in sorted(case_root.glob("trial_*/_automation/case_result.json")):
        trial = result_path.parents[1]
        result = json.loads(result_path.read_text())
        index = int(result["trial_index"])
        marker = next(
            (candidate for candidate in (trial / "case.foam", trial / "case.Foam") if candidate.is_file()),
            None,
        )
        if result.get("status") != "complete" or marker is None:
            continue
        if not math.isclose(float(result.get("end_time_s", -1.0)), FINAL_TIME_S, abs_tol=1e-9):
            continue
        manifest_path = trial / "_automation" / "input_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        mesh = parse_mesh_quality(trial / "_automation" / "logs" / "log.checkMesh")
        aoa = float(result["target_absolute_angle_deg"])
        old = old_metrics.get(round(aoa, 8))
        by_index[index] = {
            "trial_index": index,
            "trial_name": trial.name,
            "trial": str(trial.resolve()),
            "marker": str(marker.resolve()),
            "aoa_deg": aoa,
            "end_time_s": float(result["end_time_s"]),
            "mesh_cell_count": int(result["mesh_cell_count"]),
            "solver_wall_seconds": float(result["solver_wall_seconds"]),
            "configuration_fingerprint": str(result["configuration_fingerprint"]),
            "template_fingerprint": str(manifest["template_fingerprint"]),
            "mpi_ranks": int(manifest["mpi_ranks"]),
            "source_embedded_pitch_deg": float(manifest["source_embedded_pitch_deg"]),
            "applied_stl_rotation_deg": float(manifest["applied_stl_rotation_deg"]),
            "old_0p8_incident_pldb": (
                float(old["incident_pldb"]) if old is not None else math.nan
            ),
            **mesh,
        }

    inventory_rows = []
    for index in EXPECTED_TRIALS:
        expected_aoa = index * 0.05
        record = by_index.get(index)
        trial_pattern = f"trial_{index:03d}_AOA_*"
        candidates = sorted(case_root.glob(trial_pattern))
        inventory_rows.append(
            {
                "trial_index": index,
                "expected_aoa_deg": expected_aoa,
                "available_complete_foam": record is not None,
                "trial_name": record["trial_name"] if record else (candidates[0].name if candidates else ""),
                "reason_if_missing": (
                    "" if record else "no completed final-time case.foam and case_result.json"
                ),
            }
        )
    records = sorted(by_index.values(), key=lambda row: row["aoa_deg"])
    return records, pd.DataFrame(inventory_rows)


def extract_case(
    record: dict[str, Any],
    extraction_root: Path,
    pvpython: Path,
    force: bool,
) -> dict[str, Any]:
    output = extraction_root / record["trial_name"]
    manifest_path = output / "extraction_manifest.json"
    if force or not manifest_path.is_file():
        output.mkdir(parents=True, exist_ok=True)
        command = [
            str(pvpython),
            str(EXTRACTOR),
            "--case",
            record["trial"],
            "--aoa",
            f"{record['aoa_deg']:.12g}",
            "--output-dir",
            str(output),
            "--times",
            f"{FINAL_TIME_S:g}",
            "--radii",
            ",".join(f"{value:g}" for value in RADII),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        (output / "extraction.log").write_text(
            completed.stdout + ("\nSTDERR\n" + completed.stderr if completed.stderr else "")
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"extraction failed for {record['trial_name']} with code {completed.returncode}: "
                f"{completed.stderr[-1200:]}"
            )
    payload = json.loads(manifest_path.read_text())
    products = payload.get("products", [])
    if payload.get("status") != "multiradius_bundle_complete" or len(products) != len(RADII):
        raise RuntimeError(f"incomplete extraction manifest for {record['trial_name']}")
    if any(item.get("valid_count") != 2401 for item in products):
        raise RuntimeError(f"invalid probe samples for {record['trial_name']}")
    if any(not item.get("full_primitive_fields_present") for item in products):
        raise RuntimeError(f"missing primitive fields for {record['trial_name']}")
    return {**record, "extraction_dir": str(output.resolve())}


def trace_path(extraction_dir: Path, radius: float) -> Path:
    return extraction_dir / f"signature_RL_{number_slug(radius)}_t_5.csv"


def waveform_metrics(time_s: np.ndarray, pressure_pa: np.ndarray) -> dict[str, float]:
    pressure = np.asarray(pressure_pa, dtype=float)
    time = np.asarray(time_s, dtype=float)
    centered = pressure - float(np.mean(pressure))
    return {
        "positive_peak_pa": float(np.max(pressure)),
        "negative_peak_pa": float(np.min(pressure)),
        "peak_to_peak_pa": float(np.ptp(pressure)),
        "rms_pa": float(np.sqrt(np.mean(centered * centered))),
        "positive_impulse_pa_s": float(np.trapezoid(np.maximum(pressure, 0.0), time)),
        "negative_impulse_pa_s": float(np.trapezoid(np.minimum(pressure, 0.0), time)),
        "max_abs_slope_pa_per_s": float(np.max(np.abs(np.gradient(pressure, time)))),
    }


def compare_with_old_trace(record: dict[str, Any], new_trace: Path) -> dict[str, float]:
    old_trace = OLD_AUDIT_ROOT / "extractions" / record["trial_name"] / "signature_RL_0p25_t_0p8.csv"
    if not old_trace.is_file():
        return {
            "old_0p8_comparison_available": 0,
            "source_corr_t5_vs_t0p8": math.nan,
            "source_nrmse_t5_vs_t0p8": math.nan,
            "source_p2p_change_pct_t5_vs_t0p8": math.nan,
        }
    new_tau, new_pressure, _, _ = load_and_construct_source(new_trace, grid_points=4096)
    old_tau, old_pressure, _, _ = load_and_construct_source(old_trace, grid_points=4096)
    old_aligned = np.interp(new_tau, old_tau, old_pressure)
    scale = max(float(np.ptp(new_pressure)), 1e-12)
    return {
        "old_0p8_comparison_available": 1,
        "source_corr_t5_vs_t0p8": float(np.corrcoef(new_pressure, old_aligned)[0, 1]),
        "source_nrmse_t5_vs_t0p8": float(
            np.sqrt(np.mean((new_pressure - old_aligned) ** 2)) / scale
        ),
        "source_p2p_change_pct_t5_vs_t0p8": float(
            100.0 * (np.ptp(new_pressure) / max(np.ptp(old_aligned), 1e-12) - 1.0)
        ),
    }


def run_one_case(
    record: dict[str, Any],
    output_root: str,
    primary_grid: int,
    station_grid: int,
    force: bool,
) -> dict[str, Any]:
    started = perf_counter()
    output = Path(output_root) / "cases" / record["trial_name"]
    result_path = output / "case_summary.json"
    if result_path.is_file() and not force:
        return json.loads(result_path.read_text())["summary"]
    output.mkdir(parents=True, exist_ok=True)
    extraction_dir = Path(record["extraction_dir"])
    config = AuditedPropagationConfig()
    station_rows = []
    station_primary_payload = None

    for radius in RADII:
        trace = trace_path(extraction_dir, radius)
        tau, pressure, metadata, _ = load_and_construct_source(trace, grid_points=station_grid)
        payload, _, _, _ = propagate_audited_beta(tau, pressure, metadata, config)
        station_rows.append(
            {
                "r_over_l": radius,
                "grid_points": station_grid,
                "source_peak_to_peak_pa": payload["source_peak_to_peak_pa"],
                "ground_peak_to_peak_pa": payload["ground_peak_to_peak_pa"],
                "incident_pldb": payload["nasa_2025_incident"]["pldb"],
                "ground_scaled_pldb": payload["nasa_2025_ground_scaled"]["pldb"],
                "native_nyquist_hz": payload["source_native_nyquist_hz"],
            }
        )
        if math.isclose(radius, 0.25):
            station_primary_payload = payload

    primary_trace = trace_path(extraction_dir, 0.25)
    tau, pressure, metadata, source = load_and_construct_source(
        primary_trace,
        grid_points=primary_grid,
    )
    payload, waveform, _, bands = propagate_audited_beta(tau, pressure, metadata, config)
    source.to_csv(output / "source_r025_t5.csv", index=False)
    waveform.to_csv(output / "ground_r025_t5.csv", index=False)
    bands.to_csv(output / "pldb_bands_r025_t5.csv", index=False)
    pd.DataFrame(station_rows).to_csv(output / "station_sensitivity.csv", index=False)

    source_metrics = waveform_metrics(tau, pressure)
    ground_metrics = waveform_metrics(
        waveform["tau_s"].to_numpy(dtype=float),
        waveform["ground_incident_pressure_pa"].to_numpy(dtype=float),
    )
    station_values = [float(item["incident_pldb"]) for item in station_rows]
    raw = pd.read_csv(primary_trace)
    medians = {
        field: float(pd.to_numeric(raw[field], errors="coerce").median())
        for field in ("Ma", "rho_kg_m3", "T_K", "U_mag_m_s")
    }
    old_compare = compare_with_old_trace(record, primary_trace)
    old_pldb = float(record["old_0p8_incident_pldb"])
    summary = {
        **{key: value for key, value in record.items() if key not in {"trial", "marker", "extraction_dir"}},
        "primary_extraction_r_over_l": 0.25,
        "primary_grid_points": primary_grid,
        "station_grid_points": station_grid,
        "source_peak_to_peak_pa": payload["source_peak_to_peak_pa"],
        "source_positive_peak_pa": source_metrics["positive_peak_pa"],
        "source_negative_peak_pa": source_metrics["negative_peak_pa"],
        "source_rms_pa": source_metrics["rms_pa"],
        "source_positive_impulse_pa_s": source_metrics["positive_impulse_pa_s"],
        "source_negative_impulse_pa_s": source_metrics["negative_impulse_pa_s"],
        "source_max_abs_slope_pa_per_s": source_metrics["max_abs_slope_pa_per_s"],
        "ground_peak_to_peak_pa": payload["ground_peak_to_peak_pa"],
        "ground_positive_peak_pa": ground_metrics["positive_peak_pa"],
        "ground_negative_peak_pa": ground_metrics["negative_peak_pa"],
        "ground_rms_pa": ground_metrics["rms_pa"],
        "ground_max_abs_slope_pa_per_s": ground_metrics["max_abs_slope_pa_per_s"],
        "ground_broadband_spl_db": payload["ground_broadband_spl_db"],
        "incident_pldb": payload["nasa_2025_incident"]["pldb"],
        "ground_scaled_pldb": payload["nasa_2025_ground_scaled"]["pldb"],
        "ideal_rigid_x2_pldb": payload["nasa_2025_ideal_rigid_x2"]["pldb"],
        "legacy_incident_pldb": payload["legacy_bolander_2019_incident"]["pldb"],
        "nasa_minus_legacy_pldb": (
            payload["nasa_2025_incident"]["pldb"]
            - payload["legacy_bolander_2019_incident"]["pldb"]
        ),
        "source_native_nyquist_hz": payload["source_native_nyquist_hz"],
        "grid_difference_primary_minus_station_pldb": (
            payload["nasa_2025_incident"]["pldb"]
            - station_primary_payload["nasa_2025_incident"]["pldb"]
        ),
        "radius_station_min_pldb": min(station_values),
        "radius_station_max_pldb": max(station_values),
        "radius_station_span_pldb": max(station_values) - min(station_values),
        "pldb_change_t5_vs_old_t0p8": (
            payload["nasa_2025_incident"]["pldb"] - old_pldb
            if math.isfinite(old_pldb)
            else math.nan
        ),
        **old_compare,
        **{f"median_{key}": value for key, value in medians.items()},
        "case_runtime_s": perf_counter() - started,
        "case_output": str(output.resolve()),
        "classification": (
            "screening-level laminar/slip CFD; R/L=0.25 is primary because it lies in the "
            "pressure-line refinement; R/L=0.5 and 1.0 are extraction sensitivities"
        ),
    }
    write_json(
        result_path,
        {
            "summary": summary,
            "station_sensitivity": station_rows,
            "primary": payload,
        },
    )
    return summary


def main() -> None:
    args = parse_args()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, inventory = discover_cases(args.case_root)
    inventory.to_csv(output / "case_inventory.csv", index=False)
    if not records:
        raise RuntimeError("no complete 5.0 s cases discovered")
    print(
        f"available_cases={len(records)} expected_cases={len(EXPECTED_TRIALS)} "
        f"missing_cases={len(EXPECTED_TRIALS) - len(records)}",
        flush=True,
    )

    extraction_root = output / "extractions"
    extraction_root.mkdir(parents=True, exist_ok=True)
    extracted = []
    extraction_errors = []
    with ThreadPoolExecutor(max_workers=max(1, args.extract_workers)) as pool:
        futures = {
            pool.submit(
                extract_case,
                record,
                extraction_root,
                args.pvpython,
                args.force_extract,
            ): record
            for record in records
        }
        for count, future in enumerate(as_completed(futures), start=1):
            record = futures[future]
            try:
                item = future.result()
                extracted.append(item)
                print(f"extracted {count}/{len(records)}: {record['trial_name']}", flush=True)
            except Exception as exc:
                extraction_errors.append({"trial_name": record["trial_name"], "error": str(exc)})
                print(f"EXTRACTION FAILED {record['trial_name']}: {exc}", flush=True)
    write_json(output / "extraction_errors.json", {"errors": extraction_errors})
    if extraction_errors:
        raise RuntimeError(f"{len(extraction_errors)} extraction failures; propagation not started")
    extracted.sort(key=lambda row: row["aoa_deg"])

    metrics = []
    propagation_errors = []
    with ProcessPoolExecutor(max_workers=max(1, args.propagation_workers)) as pool:
        futures = {
            pool.submit(
                run_one_case,
                record,
                str(output),
                args.primary_grid,
                args.station_grid,
                args.force_propagate,
            ): record
            for record in extracted
        }
        for count, future in enumerate(as_completed(futures), start=1):
            record = futures[future]
            try:
                row = future.result()
                metrics.append(row)
                print(
                    f"propagated {count}/{len(extracted)}: {row['aoa_deg']:.2f} deg, "
                    f"incident={row['incident_pldb']:.3f} PLdB",
                    flush=True,
                )
            except Exception as exc:
                propagation_errors.append({"trial_name": record["trial_name"], "error": str(exc)})
                print(f"PROPAGATION FAILED {record['trial_name']}: {exc}", flush=True)
    write_json(output / "propagation_errors.json", {"errors": propagation_errors})
    if propagation_errors:
        raise RuntimeError(f"{len(propagation_errors)} propagation failures")

    frame = pd.DataFrame(metrics).sort_values("aoa_deg").reset_index(drop=True)
    frame.to_csv(output / "aoa_beta_sweep.csv", index=False)
    missing = inventory.loc[~inventory["available_complete_foam"], "expected_aoa_deg"].tolist()
    manifest = {
        "status": "complete",
        "expected_case_count": len(EXPECTED_TRIALS),
        "available_case_count": len(frame),
        "missing_case_count": len(missing),
        "missing_aoa_deg": missing,
        "aoa_min_deg": float(frame["aoa_deg"].min()),
        "aoa_max_deg": float(frame["aoa_deg"].max()),
        "cfd_final_time_s": FINAL_TIME_S,
        "primary_extraction_r_over_l": 0.25,
        "station_sensitivity_radii_over_l": list(RADII),
        "primary_grid_points": args.primary_grid,
        "station_grid_points": args.station_grid,
        "beta_package": "installed beta-boom-toolkit",
        "primary_pldb_method": "stevens_mark_vii_nasa_tm_20250003346_narrow_band_summation",
        "comparison_note": (
            "The 0.8 s overlap is a cross-run convergence check with identical template hashes "
            "but different MPI rank count and final time."
        ),
    }
    write_json(output / "sweep_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
