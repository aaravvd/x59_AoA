"""Propagate recovered cases at t=0.8 s and merge them with the 5.0 s sweep.

This script is intentionally restartable.  It processes whichever recovery
cases are complete when invoked, caches extraction/propagation products, and
writes a revised combined table without modifying the CFD case directories.
"""

from __future__ import annotations

import argparse
import hashlib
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


PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL_OUTPUT = PROJECT / "outputs"
DEFAULT_OUTPUT = ORIGINAL_OUTPUT / "revised_complete_sweep"
DEFAULT_PVPYTHON = Path(os.environ.get("C608_PVPYTHON_EXECUTABLE", "pvpython"))
EXTRACTOR = PROJECT / "analysis" / "extract_aoa_final_pv.py"

from beta_boom import (
    AuditedPropagationConfig,
    load_and_construct_source,
    propagate_audited_beta,
)


RECOVERY_ROOTS = (
    (PROJECT / "runs", "maintained_recovery_sample_t0p8"),
)
ENDPOINT_CASES: tuple[Path, ...] = ()
RADII = (0.25, 0.50, 1.00)
ANALYSIS_CFD_TIME_S = 0.8
PLANNED_INDICES = tuple(range(100))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pvpython", type=Path, default=DEFAULT_PVPYTHON)
    parser.add_argument(
        "--baseline-output-root",
        type=Path,
        default=ORIGINAL_OUTPUT,
        help="output root produced by run_sweep.py",
    )
    parser.add_argument(
        "--recovery-root",
        type=Path,
        action="append",
        help="generated recovery run root; repeat for multiple families",
    )
    parser.add_argument(
        "--endpoint-case",
        type=Path,
        action="append",
        help="optional individual completed endpoint case; repeat as needed",
    )
    parser.add_argument("--primary-grid", type=int, default=16384)
    parser.add_argument("--station-grid", type=int, default=8192)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--force-propagate", action="store_true")
    return parser.parse_args()


def number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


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


def safe_manifest(case: Path) -> dict[str, Any]:
    path = case / "_automation" / "input_manifest.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_mesh(result: dict[str, Any]) -> dict[str, Any]:
    mesh = result.get("mesh_quality_assessment") or {}
    raw_status = str(mesh.get("status", "unresolved"))
    accepted = raw_status in {
        "accepted_skewness_only",
        "accepted_limited_boundary_skewness",
    }
    return {
        "mesh_quality": (
            "accepted_limited_boundary_skewness" if accepted else "strict_mesh_ok"
            if raw_status == "strict_mesh_ok" else "mesh_status_unresolved"
        ),
        "mesh_quality_raw": raw_status,
        "mesh_policy_id": str(mesh.get("policy_id", "endpoint-recovery-template")),
        "max_skewness": float(mesh.get("max_skewness", math.nan)),
        "highly_skew_face_count": int(mesh.get("highly_skew_face_count", 0) or 0),
        "failed_mesh_checks": 1 if accepted else 0,
        "check_mesh_reported_mesh_ok": bool(mesh.get("check_mesh_reported_mesh_ok", False)),
        "check_mesh_log_sha256": str(mesh.get("check_mesh_log_sha256", "")),
        "skew_faces_set_sha256": str(mesh.get("skew_faces_set_sha256", "")),
    }


def record_from_case(case: Path) -> dict[str, Any] | None:
    result_path = case / "_automation" / "case_result.json"
    marker = next(
        (path for path in (case / "case.foam", case / "case.Foam") if path.is_file()),
        None,
    )
    if not result_path.is_file() or marker is None:
        return None
    result = json.loads(result_path.read_text())
    solve_end_time = float(result.get("end_time_s", -1.0))
    if result.get("status") != "complete" or solve_end_time < ANALYSIS_CFD_TIME_S - 1e-9:
        return None
    manifest = safe_manifest(case)
    stationarity_path = case / "_automation" / "RL1" / "RL1_summary.json"
    stationarity = json.loads(stationarity_path.read_text()) if stationarity_path.is_file() else {}
    comparisons = stationarity.get("adjacent_comparisons", [])
    startup = result.get("startup_recovery") or {}
    phases = startup.get("phases", [])
    mesh_normalized = normalize_mesh(result)
    if mesh_normalized["mesh_quality"] == "mesh_status_unresolved":
        check_mesh = case / "_automation" / "logs" / "log.checkMesh"
        if check_mesh.is_file():
            check_text = check_mesh.read_text(errors="replace")
            skew_match = re.findall(r"Max skewness\s*=\s*([0-9.eE+-]+)", check_text)
            if "Mesh OK." in check_text:
                mesh_normalized.update(
                    {
                        "mesh_quality": "strict_mesh_ok",
                        "mesh_quality_raw": "strict_mesh_ok_from_checkMesh_log",
                        "max_skewness": float(skew_match[-1]) if skew_match else math.nan,
                        "check_mesh_reported_mesh_ok": True,
                        "check_mesh_log_sha256": sha256_file(check_mesh),
                    }
                )
    index = int(result["trial_index"])
    run_family = "endpoint_recovery_t1_sample_t0p8"
    for root, family in RECOVERY_ROOTS:
        if case.is_relative_to(root):
            run_family = family
            break
    stationarity_times = sorted(
        {
            float(item[key])
            for item in comparisons
            for key in ("old_time_s", "new_time_s")
            if item.get(key) is not None
        }
    )
    return {
        "trial_index": index,
        "trial_name": case.name,
        "trial": str(case.resolve()),
        "marker": str(marker.resolve()),
        "aoa_deg": float(result["target_absolute_angle_deg"]),
        "end_time_s": solve_end_time,
        "analysis_time_s": ANALYSIS_CFD_TIME_S,
        "mesh_cell_count": int(result["mesh_cell_count"]),
        "solver_wall_seconds": float(result.get("solver_wall_seconds", math.nan)),
        "configuration_fingerprint": str(result.get("configuration_fingerprint", "")),
        "template_fingerprint": str(manifest.get("template_fingerprint", "")),
        "mpi_ranks": int(result.get("mpi_ranks", manifest.get("mpi_ranks", 0))),
        "source_embedded_pitch_deg": float(result.get("source_embedded_pitch_deg", 2.15)),
        "applied_stl_rotation_deg": float(result.get("applied_stl_rotation_deg", math.nan)),
        "old_0p8_incident_pldb": math.nan,
        "run_family": run_family,
        "result_quality_flag": str(result.get("result_quality_flag", "")),
        "waveform_stationarity_status": str(result.get("waveform_stationarity_status", "unreported")),
        "candidate_stationary_window_onset_time_s": float(
            result.get("candidate_stationary_window_onset_time_s", math.nan)
        ),
        "stationarity_confirmed_at_time_s": float(
            result.get("stationarity_confirmed_at_time_s", math.nan)
        ),
        "baseline_controls_verified": bool(result.get("baseline_controls_verified", False)),
        "baseline_fv_schemes_verified": bool(result.get("baseline_fv_schemes_verified", False)),
        "recovery_result_sha256": sha256_file(result_path),
        "stationarity_max_adjacent_nrmse": max(
            (float(item.get("normalized_rmse", math.nan)) for item in comparisons),
            default=math.nan,
        ),
        "stationarity_max_adjacent_p2p_drift_fraction": max(
            (float(item.get("peak_to_peak_drift_fraction", math.nan)) for item in comparisons),
            default=math.nan,
        ),
        "stationarity_min_adjacent_correlation": min(
            (float(item.get("correlation", math.nan)) for item in comparisons),
            default=math.nan,
        ),
        "stationarity_audit_start_s": stationarity_times[0] if stationarity_times else math.nan,
        "stationarity_audit_end_s": stationarity_times[-1] if stationarity_times else math.nan,
        "startup_phase_count": len(phases),
        "baseline_flux_restored_at_s": float(
            startup.get("baseline_flux_scheme_restored_at_s", math.nan)
        ),
        "full_baseline_controls_restored_at_s": float(
            startup.get("full_baseline_controlDict_restored_at_s", math.nan)
        ),
        **mesh_normalized,
    }


def discover_completed() -> list[dict[str, Any]]:
    candidates = [
        case
        for root, _family in RECOVERY_ROOTS
        for case in sorted(root.glob("trial_*"))
    ] + list(ENDPOINT_CASES)
    by_index: dict[int, dict[str, Any]] = {}
    for case in candidates:
        record = record_from_case(case)
        if record is not None:
            by_index[int(record["trial_index"])] = record
    return sorted(by_index.values(), key=lambda row: row["trial_index"])


def extract_case(
    record: dict[str, Any], output_root: Path, pvpython: Path, force: bool
) -> Path:
    output = output_root / "extractions" / record["trial_name"]
    manifest_path = output / "extraction_manifest.json"
    if force or not manifest_path.is_file():
        output.mkdir(parents=True, exist_ok=True)
        command = [
            str(pvpython), str(EXTRACTOR),
            "--case", record["trial"],
            "--aoa", f"{record['aoa_deg']:.12g}",
            "--output-dir", str(output),
            "--times", f"{ANALYSIS_CFD_TIME_S:g}",
            "--radii", ",".join(f"{radius:g}" for radius in RADII),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        (output / "extraction.log").write_text(
            completed.stdout + ("\nSTDERR\n" + completed.stderr if completed.stderr else "")
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"extraction failed for {record['trial_name']}: {completed.stderr[-1500:]}"
            )
    payload = json.loads(manifest_path.read_text())
    products = payload.get("products", [])
    if payload.get("status") != "multiradius_bundle_complete" or len(products) != 3:
        raise RuntimeError(f"incomplete extraction manifest for {record['trial_name']}")
    if any(item.get("valid_count") != 2401 for item in products):
        raise RuntimeError(f"invalid samples for {record['trial_name']}")
    if any(not math.isclose(float(item.get("time_s", -1.0)), ANALYSIS_CFD_TIME_S, abs_tol=1e-9) for item in products):
        raise RuntimeError(f"wrong extraction time for {record['trial_name']}")
    return output


def trace_path(extraction: Path, radius: float) -> Path:
    return extraction / (
        f"signature_RL_{number_slug(radius)}_t_{number_slug(ANALYSIS_CFD_TIME_S)}.csv"
    )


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


def propagate_case(
    record: dict[str, Any],
    extraction: Path,
    output_root: Path,
    primary_grid: int,
    station_grid: int,
    force: bool,
) -> dict[str, Any]:
    started = perf_counter()
    output = output_root / "cases" / record["trial_name"]
    result_path = output / "case_summary.json"
    if result_path.is_file() and not force:
        cached = json.loads(result_path.read_text())["summary"]
        return {**cached, **{key: value for key, value in record.items() if key not in {"trial", "marker"}}}
    output.mkdir(parents=True, exist_ok=True)
    config = AuditedPropagationConfig()
    station_rows: list[dict[str, Any]] = []
    station_primary = None
    for radius in RADII:
        trace = trace_path(extraction, radius)
        tau, pressure, metadata, _ = load_and_construct_source(trace, grid_points=station_grid)
        payload, _, _, _ = propagate_audited_beta(tau, pressure, metadata, config)
        row = {
            "r_over_l": radius,
            "grid_points": station_grid,
            "source_peak_to_peak_pa": payload["source_peak_to_peak_pa"],
            "ground_peak_to_peak_pa": payload["ground_peak_to_peak_pa"],
            "incident_pldb": payload["nasa_2025_incident"]["pldb"],
            "ground_scaled_pldb": payload["nasa_2025_ground_scaled"]["pldb"],
            "native_nyquist_hz": payload["source_native_nyquist_hz"],
        }
        station_rows.append(row)
        if math.isclose(radius, 0.25):
            station_primary = payload

    primary_trace = trace_path(extraction, 0.25)
    tau, pressure, metadata, source = load_and_construct_source(
        primary_trace, grid_points=primary_grid
    )
    payload, waveform, snapshots, bands = propagate_audited_beta(
        tau, pressure, metadata, config
    )
    source_file = output / "source_r025_t0p8.csv"
    ground_file = output / "ground_r025_t0p8.csv"
    source.to_csv(source_file, index=False)
    waveform.to_csv(ground_file, index=False)
    snapshots.to_csv(output / "range_snapshots_r025_t0p8.csv", index=False)
    bands.to_csv(output / "pldb_bands_r025_t0p8.csv", index=False)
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
    summary = {
        **{key: value for key, value in record.items() if key not in {"trial", "marker"}},
        "primary_extraction_r_over_l": 0.25,
        "analysis_time_s": ANALYSIS_CFD_TIME_S,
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
            - station_primary["nasa_2025_incident"]["pldb"]
        ),
        "radius_station_min_pldb": min(station_values),
        "radius_station_max_pldb": max(station_values),
        "radius_station_span_pldb": max(station_values) - min(station_values),
        "pldb_change_t5_vs_old_t0p8": math.nan,
        "old_0p8_comparison_available": 0,
        "source_corr_t5_vs_t0p8": math.nan,
        "source_nrmse_t5_vs_t0p8": math.nan,
        "source_p2p_change_pct_t5_vs_t0p8": math.nan,
        **{f"median_{key}": value for key, value in medians.items()},
        "case_runtime_s": perf_counter() - started,
        "case_output": str(output.resolve()),
        "source_trace_path": str(primary_trace.resolve()),
        "ground_waveform_path": str(ground_file.resolve()),
        "classification": (
            f"screening-level laminar/slip CFD; t={ANALYSIS_CFD_TIME_S:g} s extraction "
            f"from a solve ending at t={record['end_time_s']:g} s; R/L=0.25 primary "
            "extraction inside the pressure-line refinement"
        ),
    }
    write_json(
        result_path,
        {"summary": summary, "station_sensitivity": station_rows, "primary": payload},
    )
    return summary


def merge_results(recovered: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    baseline = pd.read_csv(ORIGINAL_OUTPUT / "aoa_beta_sweep.csv")
    baseline["run_family"] = "baseline_t5"
    baseline["result_quality_flag"] = baseline["mesh_quality"]
    baseline["mesh_quality_raw"] = baseline["mesh_quality"]
    baseline["mesh_policy_id"] = "original-screen-policy"
    baseline["highly_skew_face_count"] = np.where(
        baseline["mesh_quality"].eq("accepted_limited_boundary_skewness"), 1, 0
    )
    baseline["check_mesh_log_sha256"] = ""
    baseline["skew_faces_set_sha256"] = ""
    baseline["waveform_stationarity_status"] = "supported_by_t0p8_vs_t5_overlap"
    baseline["candidate_stationary_window_onset_time_s"] = np.nan
    baseline["stationarity_confirmed_at_time_s"] = 5.0
    baseline["baseline_controls_verified"] = True
    baseline["baseline_fv_schemes_verified"] = True
    baseline["recovery_result_sha256"] = ""
    baseline["source_trace_path"] = baseline["trial_name"].map(
        lambda name: str((ORIGINAL_OUTPUT / "extractions" / name / "signature_RL_0p25_t_5.csv").resolve())
    )
    baseline["ground_waveform_path"] = baseline["trial_name"].map(
        lambda name: str((ORIGINAL_OUTPUT / "cases" / name / "ground_r025_t5.csv").resolve())
    )
    combined = pd.concat([baseline, recovered], ignore_index=True, sort=False)
    combined = combined.sort_values(["trial_index", "end_time_s"]).drop_duplicates(
        "trial_index", keep="last"
    )
    combined = combined.sort_values("aoa_deg").reset_index(drop=True)
    combined.to_csv(output_root / "complete_aoa_beta_sweep.csv", index=False)

    available = set(combined["trial_index"].astype(int))
    inventory = pd.DataFrame(
        [
            {
                "trial_index": index,
                "expected_aoa_deg": index * 0.05,
                "planned_100_point_sweep": index < 100,
                "available": index in available,
                "run_family": (
                    str(combined.loc[combined["trial_index"].eq(index), "run_family"].iloc[0])
                    if index in available else "missing"
                ),
            }
            for index in range(100)
        ]
    )
    inventory.to_csv(output_root / "case_inventory_revised.csv", index=False)
    return combined


def main() -> None:
    global ENDPOINT_CASES, ORIGINAL_OUTPUT, RECOVERY_ROOTS
    args = parse_args()
    ORIGINAL_OUTPUT = args.baseline_output_root.resolve()
    if args.recovery_root:
        RECOVERY_ROOTS = tuple(
            (path.resolve(), f"recovery_family_{index}")
            for index, path in enumerate(args.recovery_root, start=1)
        )
    ENDPOINT_CASES = tuple(path.resolve() for path in (args.endpoint_case or []))
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = discover_completed()
    if not records:
        raise RuntimeError("no completed recovery cases with t=0.8 s pressure discovered")
    print(f"completed recovery cases discovered: {len(records)}", flush=True)
    summaries = []
    errors = []
    for count, record in enumerate(records, start=1):
        try:
            extraction = extract_case(record, output, args.pvpython, args.force_extract)
            summary = propagate_case(
                record,
                extraction,
                output,
                args.primary_grid,
                args.station_grid,
                args.force_propagate,
            )
            summaries.append(summary)
            print(
                f"processed {count}/{len(records)} {record['trial_name']}: "
                f"{summary['incident_pldb']:.3f} PLdB",
                flush=True,
            )
        except Exception as exc:
            errors.append({"trial_name": record["trial_name"], "error": str(exc)})
            print(f"FAILED {record['trial_name']}: {exc}", flush=True)
    write_json(output / "recovery_processing_errors.json", {"errors": errors})
    recovered = pd.DataFrame(summaries)
    if not recovered.empty:
        recovered = recovered.sort_values("aoa_deg").reset_index(drop=True)
    recovered.to_csv(output / "recovered_t0p8_beta_results.csv", index=False)
    combined = merge_results(recovered, output)
    planned = combined.loc[combined["trial_index"].isin(PLANNED_INDICES)]
    missing = sorted(set(PLANNED_INDICES) - set(planned["trial_index"].astype(int)))
    manifest = {
        "status": "complete" if not missing and not errors else "partial",
        "planned_case_count": 100,
        "planned_available_count": int(len(planned)),
        "planned_missing_indices": missing,
        "extra_endpoint_5deg_available": bool((combined["trial_index"] == 100).any()),
        "combined_row_count": int(len(combined)),
        "recovered_row_count": int(len(recovered)),
        "processing_error_count": len(errors),
        "primary_extraction_r_over_l": 0.25,
        "primary_grid_points": args.primary_grid,
        "station_grid_points": args.station_grid,
        "recovery_analysis_time_s": ANALYSIS_CFD_TIME_S,
        "recovery_solve_end_times_s": (
            sorted(recovered["end_time_s"].dropna().unique().tolist())
            if "end_time_s" in recovered.columns else []
        ),
        "baseline_cfd_time_s": 5.0,
        "merge_policy": (
            "Original 5.0 s rows retained; missing planned rows filled by recovered "
            "t=0.8 s pressure signatures; solve endpoints remain labeled as 0.8 or 1.0 s; "
            "trial 100/5.00 deg is retained as an extra endpoint."
        ),
        "primary_pldb_method": "stevens_mark_vii_nasa_tm_20250003346_narrow_band_summation",
    }
    write_json(output / "revised_sweep_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
