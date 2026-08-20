"""Build analysis products for the C608 target geometric-pitch sweep.

Historical ``aoa_deg`` schema keys and output paths are retained for
compatibility; they denote target geometric pitch in this workflow.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL_OUTPUT = PROJECT / "outputs"
OUTPUT = ORIGINAL_OUTPUT
ANALYSIS = OUTPUT / "analysis"
FIGURES = ANALYSIS / "figures"
from beta_boom import stevens_mark_vii_pldb_nasa_2025


NAVY = "#15324B"
BLUE = "#2B6F9E"
CYAN = "#54A6B8"
GOLD = "#D99B2B"
ORANGE = "#D6652F"
RED = "#B8423A"
INK = "#25313B"
MUTED = "#657582"
GRID = "#DCE3E8"
PAPER = "#FAFBFC"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ORIGINAL_OUTPUT)
    return parser.parse_args()


def available_column(inventory: pd.DataFrame) -> str:
    return "available" if "available" in inventory.columns else "available_complete_foam"


def ground_path(row: pd.Series) -> Path:
    if "ground_waveform_path" in row and pd.notna(row["ground_waveform_path"]):
        return Path(str(row["ground_waveform_path"]))
    return case_dir(row) / "ground_r025_t5.csv"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#AAB7C0",
            "axes.linewidth": 0.8,
            "axes.facecolor": "white",
            "figure.facecolor": PAPER,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "legend.frameon": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "savefig.facecolor": PAPER,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor=PAPER)
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def segments(frame: pd.DataFrame, gap: float = 0.051) -> list[pd.DataFrame]:
    ordered = frame.sort_values("aoa_deg").reset_index(drop=True)
    if ordered.empty:
        return []
    split = np.flatnonzero(np.diff(ordered["aoa_deg"].to_numpy()) > gap) + 1
    return [part for part in np.split(ordered, split) if not part.empty]


def nearest(frame: pd.DataFrame, angle: float) -> pd.Series:
    return frame.iloc[int(np.argmin(np.abs(frame["aoa_deg"].to_numpy() - angle)))]


def case_dir(row: pd.Series) -> Path:
    if "case_output" in row and pd.notna(row["case_output"]):
        return Path(str(row["case_output"]))
    return OUTPUT / "cases" / str(row["trial_name"])


def source_path(row: pd.Series) -> Path:
    if "source_trace_path" in row and pd.notna(row["source_trace_path"]):
        return Path(str(row["source_trace_path"]))
    return OUTPUT / "extractions" / str(row["trial_name"]) / "signature_RL_0p25_t_5.csv"


def select_iconic(frame: pd.DataFrame) -> pd.DataFrame:
    roles: dict[int, list[str]] = {}

    def add(row: pd.Series, role: str) -> None:
        roles.setdefault(int(row["trial_index"]), []).append(role)

    add(frame.loc[frame["incident_pldb"].idxmax()], "highest PLdB")
    add(frame.loc[frame["incident_pldb"].idxmin()], "lowest PLdB")
    add(nearest(frame, 2.15), "C608 source attitude; zero added STL rotation")
    add(frame.loc[frame["aoa_deg"].idxmax()], "highest complete target pitch")

    ordered = frame.sort_values("aoa_deg").reset_index(drop=True)
    adjacent = ordered["aoa_deg"].diff().le(0.051)
    jumps = ordered["incident_pldb"].diff().abs().where(adjacent)
    if jumps.notna().any():
        add(ordered.loc[jumps.idxmax()], "largest adjacent PLdB step")

    for target in (0.0, 1.25, 3.5, 4.25):
        if len(roles) >= 5:
            break
        add(nearest(frame, target), "range coverage")

    selected = frame.loc[frame["trial_index"].isin(roles)].copy()
    selected["selection_role"] = selected["trial_index"].map(
        lambda value: "; ".join(roles[int(value)])
    )
    selected = selected.sort_values("aoa_deg").head(5).reset_index(drop=True)
    return selected


def supplemental_result() -> dict | None:
    if OUTPUT != ORIGINAL_OUTPUT:
        return None
    root = OUTPUT / "supplemental_recovery" / "trial_099_AOA_04p95_t1"
    paths = {
        0.25: root / "beta_r025" / "result.json",
        0.5: root / "beta_r05" / "result.json",
        1.0: root / "beta_r1" / "result.json",
    }
    if not all(path.is_file() for path in paths.values()):
        return None
    payloads = {radius: json.loads(path.read_text()) for radius, path in paths.items()}
    values = {
        radius: float(payload["nasa_2025_incident"]["pldb"])
        for radius, payload in payloads.items()
    }
    return {
        "aoa_deg": 4.95,
        "cfd_time_s": 1.0,
        "incident_pldb_r025": values[0.25],
        "ground_scaled_pldb_r025": float(payloads[0.25]["nasa_2025_ground_scaled"]["pldb"]),
        "incident_pldb_r05": values[0.5],
        "incident_pldb_r1": values[1.0],
        "station_span_pldb": max(values.values()) - min(values.values()),
        "classification": "supplemental only: 1.0 s startup recovery with modified maxBoundarySkewness=4 mesh template",
    }


def coverage_figure(frame: pd.DataFrame, inventory: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 2.8), constrained_layout=True)
    available = frame.set_index("trial_index")
    colors = {
        "strict_mesh_ok": BLUE,
        "accepted_limited_boundary_skewness": GOLD,
    }
    final_index = 100 if int(frame["trial_index"].max()) >= 100 else 99
    for index in range(final_index + 1):
        if index in available.index:
            quality = str(available.loc[index, "mesh_quality"])
            color = colors.get(quality, MUTED)
        else:
            color = RED
        ax.add_patch(Rectangle((index - 0.44, 0.15), 0.88, 0.7, facecolor=color, edgecolor="white"))
    ax.set_xlim(-1, final_index + 1)
    ax.set_ylim(0, 1.55)
    ax.set_yticks([])
    ticks = np.arange(0, final_index + 1, 10)
    ax.set_xticks(ticks, [f"{value * 0.05:.1f}" for value in ticks])
    ax.set_xlabel("Target absolute geometric pitch (deg); each tile is 0.05°")
    planned_available = int(frame["trial_index"].between(0, 99).sum())
    endpoint_text = " + 5.00° endpoint" if final_index == 100 else ""
    ax.set_title(
        f"{planned_available} of 100 planned geometric-pitch cases available{endpoint_text}",
        loc="left",
    )
    availability = available_column(inventory)
    planned_mask = inventory["trial_index"].between(0, 99) if "trial_index" in inventory else True
    missing = inventory.loc[planned_mask & ~inventory[availability], "expected_aoa_deg"].tolist()
    ax.text(
        0,
        1.2,
        ("Missing: " + ", ".join(f"{value:.2f}°" for value in missing)) if missing else "All 100 planned points recovered",
        color=RED,
        fontsize=9,
        va="center",
    )
    ax.legend(
        handles=[
            Patch(color=BLUE, label="Strict Mesh OK"),
            Patch(color=GOLD, label="Accepted one boundary-skewness check"),
            Patch(color=RED, label="No recovered CFD case"),
        ],
        loc="upper right",
        ncol=3,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, "01_case_coverage")


def source_heatmap(frame: pd.DataFrame, inventory: pd.DataFrame) -> None:
    xgrid = np.linspace(-0.2, 1.7, 720)
    row_count = int(frame["trial_index"].max()) + 1
    matrix = np.full((row_count, xgrid.size), np.nan)
    for row in frame.itertuples(index=False):
        raw = pd.read_csv(source_path(pd.Series(row._asdict())))
        x = raw["x_equivalent_over_L"].to_numpy(dtype=float)
        p = raw["delta_p_Pa"].to_numpy(dtype=float)
        order = np.argsort(x)
        matrix[int(row.trial_index)] = np.interp(xgrid, x[order], p[order])
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = float(np.quantile(finite, 0.995))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E8EDF1")
    fig, ax = plt.subplots(figsize=(13.2, 6.8), constrained_layout=True)
    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[xgrid.min(), xgrid.max(), -0.025, (row_count - 1) * 0.05 + 0.025],
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        interpolation="nearest",
    )
    ax.set_title(
        "Near-field pressure signatures across the geometric-pitch sweep",
        loc="left",
        pad=28,
    )
    ax.text(
        0,
        1.015,
        "R/L = 0.25; original rows use t=5.0 s and recovered rows use t=0.8 s pressure; no rows are interpolated",
        transform=ax.transAxes,
        color=MUTED,
    )
    ax.set_xlabel("Mach-equivalent axial coordinate, x/L")
    ax.set_ylabel("Target absolute geometric pitch (deg)")
    cbar = fig.colorbar(image, ax=ax, pad=0.018, shrink=0.92)
    cbar.set_label("Gauge pressure Δp (Pa)")
    save_figure(fig, "02_source_signature_map")


def ground_heatmap(frame: pd.DataFrame) -> None:
    first = pd.read_csv(ground_path(frame.iloc[0]))
    tau_grid = np.linspace(float(first["tau_s"].min()), float(first["tau_s"].max()), 720)
    row_count = int(frame["trial_index"].max()) + 1
    matrix = np.full((row_count, tau_grid.size), np.nan)
    for row in frame.itertuples(index=False):
        wave = pd.read_csv(ground_path(pd.Series(row._asdict())))
        matrix[int(row.trial_index)] = np.interp(
            tau_grid,
            wave["tau_s"].to_numpy(dtype=float),
            wave["ground_incident_pressure_pa"].to_numpy(dtype=float),
        )
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = float(np.quantile(finite, 0.995))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E8EDF1")
    fig, ax = plt.subplots(figsize=(13.2, 6.8), constrained_layout=True)
    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[tau_grid.min() * 1000, tau_grid.max() * 1000, -0.025, (row_count - 1) * 0.05 + 0.025],
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        interpolation="nearest",
    )
    ax.set_title("Beta-predicted incident signatures at ground altitude", loc="left", pad=28)
    ax.text(
        0,
        1.015,
        "Primary R/L = 0.25 extraction propagated on the Mach-ray slant path; no ground multiplier",
        transform=ax.transAxes,
        color=MUTED,
    )
    ax.set_xlabel("Retarded time τ (ms)")
    ax.set_ylabel("Target absolute geometric pitch (deg)")
    cbar = fig.colorbar(image, ax=ax, pad=0.018, shrink=0.92)
    cbar.set_label("Incident pressure at ground altitude (Pa)")
    save_figure(fig, "03_ground_signature_map")


def pldb_figure(frame: pd.DataFrame, inventory: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.1), constrained_layout=True)
    for part in segments(frame):
        ax.plot(part["aoa_deg"], part["incident_pldb"], color=NAVY, lw=2.1, zorder=2)
    ax.scatter(
        frame["aoa_deg"], frame["incident_pldb"], s=34, marker="o",
        color=NAVY, edgecolor="white", linewidth=0.55,
        label="Solved CFD + Beta result", zorder=3,
    )
    ax.axhline(75.0, color=RED, ls="--", lw=1.4, label="75 PLdB reference")
    ymin = min(74.0, float(frame["incident_pldb"].min()) - 1.2)
    availability = available_column(inventory)
    planned_mask = inventory["trial_index"].between(0, 99) if "trial_index" in inventory else True
    missing = inventory.loc[planned_mask & ~inventory[availability], "expected_aoa_deg"].to_numpy()
    if missing.size:
        ax.scatter(missing, np.full_like(missing, ymin + 0.35), marker="x", color=RED, s=38, label="Missing case")
    supplemental = supplemental_result()
    if supplemental is not None:
        ax.scatter(
            [supplemental["aoa_deg"]], [supplemental["incident_pldb_r025"]],
            marker="*", s=180, facecolor="white", edgecolor=RED, linewidth=1.5,
            label="Supplemental 4.95° (1.0 s, modified mesh)", zorder=4,
        )
    extrema = [frame.loc[frame["incident_pldb"].idxmin()], frame.loc[frame["incident_pldb"].idxmax()], nearest(frame, 2.15)]
    for row in extrema:
        ax.annotate(
            f"{row['aoa_deg']:.2f}°\n{row['incident_pldb']:.2f}",
            (row["aoa_deg"], row["incident_pldb"]),
            xytext=(8, 9), textcoords="offset points", fontsize=8.5, color=INK,
        )
    if supplemental is not None:
        ax.annotate(
            f"supplemental\n{supplemental['incident_pldb_r025']:.2f}",
            (supplemental["aoa_deg"], supplemental["incident_pldb_r025"]),
            xytext=(-56, -30), textcoords="offset points", fontsize=8.2, color=RED,
        )
    ax.set_ylim(ymin, float(frame["incident_pldb"].max()) + 1.4)
    ax.set_xlim(-0.08, 5.12)
    ax.set_xlabel("Target absolute geometric pitch (deg)")
    ax.set_ylabel("Incident Mark VII level (PLdB; NASA/TM-20250003346 implementation)")
    ax.set_title(
        "Perceived level is non-monotonic through the low-pitch region",
        loc="left",
        pad=28,
    )
    ax.text(0, 1.015, "Primary values use R/L = 0.25 and a 16,384-point Beta grid; all solved cases use one visual style", transform=ax.transAxes, color=MUTED)
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=2, fontsize=8.2)
    save_figure(fig, "04_aoa_to_pldb")


def iconic_figure(selected: pd.DataFrame) -> None:
    cmap = plt.get_cmap("cividis")
    norm = Normalize(0, 5)
    source_arrays = []
    ground_arrays = []
    for _, row in selected.iterrows():
        source_arrays.append(pd.read_csv(source_path(row)))
        ground_arrays.append(pd.read_csv(ground_path(row)))
    source_limit = max(float(np.max(np.abs(item["delta_p_Pa"]))) for item in source_arrays) * 1.05
    ground_limit = max(float(np.max(np.abs(item["ground_incident_pressure_pa"]))) for item in ground_arrays) * 1.05
    fig, axes = plt.subplots(len(selected), 2, figsize=(13.4, 2.35 * len(selected) + 1.2), sharex="col", sharey="col", constrained_layout=True)
    for index, ((_, row), source, ground) in enumerate(zip(selected.iterrows(), source_arrays, ground_arrays)):
        color = cmap(norm(float(row["aoa_deg"])))
        left, right = axes[index]
        left.plot(source["x_equivalent_over_L"], source["delta_p_Pa"], color=color, lw=1.45)
        right.plot(ground["tau_s"] * 1000, ground["ground_incident_pressure_pa"], color=color, lw=1.45)
        for ax in (left, right):
            ax.axhline(0, color="#9AA8B1", lw=0.7)
            ax.grid(axis="y")
        left.set_ylabel(f"{row['aoa_deg']:.2f}°\nPressure (Pa)")
        right.text(
            0.985, 0.88,
            f"{row['incident_pldb']:.2f} PLdB\n{row['selection_role']}",
            transform=right.transAxes, ha="right", va="top", fontsize=8.2, color=MUTED,
        )
    axes[0, 0].set_title("Extracted near-field signature (R/L = 0.25)", loc="left")
    axes[0, 1].set_title("Propagated incident signature at ground altitude", loc="left")
    axes[-1, 0].set_xlabel("Mach-equivalent x/L")
    axes[-1, 1].set_xlabel("Retarded time τ (ms)")
    axes[0, 0].set_ylim(-source_limit, source_limit)
    axes[0, 1].set_ylim(-ground_limit, ground_limit)
    fig.suptitle(
        "Representative pitch trials: what Beta changes between extraction and ground altitude",
        x=0.01,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    save_figure(fig, "05_iconic_source_and_ground")


def station_figure(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        station = pd.read_csv(case_dir(pd.Series(row._asdict())) / "station_sensitivity.csv")
        station["aoa_deg"] = row.aoa_deg
        station["trial_index"] = row.trial_index
        rows.append(station)
    stations = pd.concat(rows, ignore_index=True)
    stations.to_csv(ANALYSIS / "station_sensitivity_long.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    ax = axes[0]
    styles = {0.25: (NAVY, 2.2), 0.5: (CYAN, 1.5), 1.0: (GOLD, 1.5)}
    for radius in (0.25, 0.5, 1.0):
        subset = stations.loc[np.isclose(stations["r_over_l"], radius)].rename(columns={"incident_pldb": "value"})
        for part in segments(subset):
            ax.plot(part["aoa_deg"], part["value"], color=styles[radius][0], lw=styles[radius][1])
        ax.scatter(subset["aoa_deg"], subset["value"], color=styles[radius][0], s=10, label=f"R/L = {radius:g}")
    ax.set_title("Extraction station changes the absolute answer", loc="left")
    ax.set_xlabel("Target absolute geometric pitch (deg)")
    ax.set_ylabel("Incident PLdB (common 8,192-point grid)")
    ax.grid(axis="y")
    ax.legend()

    grid_difference = frame["grid_difference_primary_minus_station_pldb"]
    axes[1].hist(grid_difference, bins=18, color=BLUE, edgecolor="white")
    axes[1].axvline(float(grid_difference.median()), color=GOLD, ls="--", lw=1.5)
    axes[1].text(
        0.97, 0.94, f"median {grid_difference.median():.3f} PLdB",
        transform=axes[1].transAxes, ha="right", va="top", color=MUTED,
    )
    axes[1].set_title("16k versus 8k PLdB check", loc="left")
    axes[1].set_xlabel("16,384 minus 8,192 grid result (PLdB)")
    axes[1].set_ylabel("Cases")
    axes[1].grid(axis="y")
    save_figure(fig, "06_station_and_grid_sensitivity")
    return stations


def convention_figure(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 5.8), constrained_layout=True)
    series = [
        (
            "incident_pldb",
            "NASA/TM-20250003346 implementation: incident",
            NAVY,
            "-",
            2.2,
        ),
        (
            "ground_scaled_pldb",
            "Same metric with configured 1.9× pressure scale",
            ORANGE,
            "-",
            1.6,
        ),
        (
            "ideal_rigid_x2_pldb",
            "Same metric with ideal rigid-plane 2× pressure",
            RED,
            "--",
            1.35,
        ),
        ("legacy_incident_pldb", "Legacy 2019 incident", MUTED, ":", 1.6),
    ]
    for field, label, color, line_style, width in series:
        for part in segments(frame):
            ax.plot(part["aoa_deg"], part[field], color=color, ls=line_style, lw=width)
        ax.plot([], [], color=color, ls=line_style, lw=width, label=label)
    ax.set_title("Metric and pressure-scaling conventions must be compared like-for-like", loc="left")
    ax.set_xlabel("Target absolute geometric pitch (deg)")
    ax.set_ylabel("Perceived level (PLdB)")
    ax.grid(axis="y")
    ax.legend(ncol=2)
    save_figure(fig, "07_pldb_conventions")


def temporal_figure(frame: pd.DataFrame) -> None:
    overlap = frame.loc[frame["old_0p8_comparison_available"] == 1].copy()
    if overlap.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)
    sc = axes[0].scatter(
        overlap["old_0p8_incident_pldb"], overlap["incident_pldb"],
        c=overlap["aoa_deg"], cmap="cividis", s=42, edgecolor="white", linewidth=0.5,
    )
    lo = float(min(overlap["old_0p8_incident_pldb"].min(), overlap["incident_pldb"].min()))
    hi = float(max(overlap["old_0p8_incident_pldb"].max(), overlap["incident_pldb"].max()))
    axes[0].plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=1)
    axes[0].set_xlabel("Earlier 0.8 s screen (PLdB)")
    axes[0].set_ylabel("Current 5.0 s screen (PLdB)")
    axes[0].set_title("The 5.0 s screen closely reproduces 0.8 s", loc="left")
    cbar = fig.colorbar(sc, ax=axes[0], pad=0.02)
    cbar.set_label("Target geometric pitch (deg)")
    for part in segments(overlap):
        axes[1].plot(part["aoa_deg"], part["pldb_change_t5_vs_old_t0p8"], color=BLUE, lw=1.8)
    axes[1].scatter(overlap["aoa_deg"], overlap["pldb_change_t5_vs_old_t0p8"], color=BLUE, s=24)
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].set_xlabel("Target absolute geometric pitch (deg)")
    axes[1].set_ylabel("5.0 s minus 0.8 s (PLdB)")
    axes[1].set_title("Change over the 46 overlapping cases", loc="left")
    axes[1].grid(axis="y")
    save_figure(fig, "08_t5_vs_t0p8_validation")


def driver_figure(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)
    amplitude = frame["source_peak_to_peak_pa"].to_numpy(dtype=float)
    pldb = frame["incident_pldb"].to_numpy(dtype=float)
    amplitude_fit = np.polyfit(amplitude, pldb, 1)
    amplitude_prediction = np.polyval(amplitude_fit, amplitude)
    residual = pldb - amplitude_prediction
    sc = axes[0].scatter(
        amplitude, pldb, c=frame["aoa_deg"], cmap="cividis", s=40,
        edgecolor="white", linewidth=0.5,
    )
    xfit = np.linspace(amplitude.min(), amplitude.max(), 100)
    axes[0].plot(xfit, np.polyval(amplitude_fit, xfit), color=MUTED, ls="--", lw=1.2)
    axes[0].text(
        0.03, 0.95, f"Pearson r = {np.corrcoef(amplitude, pldb)[0, 1]:.2f}",
        transform=axes[0].transAxes, va="top", color=MUTED,
    )
    axes[0].set_xlabel("Near-field peak-to-peak pressure (Pa)")
    axes[0].set_ylabel("Incident PLdB")
    axes[0].grid(axis="y")

    slope = frame["source_max_abs_slope_pa_per_s"].to_numpy(dtype=float)
    residual_fit = np.polyfit(slope, residual, 1)
    slope_grid = np.linspace(slope.min(), slope.max(), 100)
    axes[1].scatter(
        slope, residual, c=frame["aoa_deg"], cmap="cividis", s=40,
        edgecolor="white", linewidth=0.5,
    )
    axes[1].plot(slope_grid, np.polyval(residual_fit, slope_grid), color=MUTED, ls="--", lw=1.2)
    axes[1].axhline(0, color="#9AA8B1", lw=0.8)
    axes[1].text(
        0.03, 0.95, f"residual range {residual.min():+.1f} to {residual.max():+.1f} PLdB",
        transform=axes[1].transAxes, va="top", color=MUTED,
    )
    axes[1].set_xlabel("Near-field maximum |dp/dτ| (Pa/s)")
    axes[1].set_ylabel("PLdB residual after p2p-only fit")
    axes[1].grid(axis="y")
    axes[0].set_title("Amplitude alone does not fully determine PLdB", loc="left")
    axes[1].set_title("A p2p-only fit still misses by several PLdB", loc="left")
    cbar = fig.colorbar(sc, ax=axes, pad=0.015)
    cbar.set_label("Target geometric pitch (deg)")
    save_figure(fig, "09_source_features_vs_pldb")


def build_recovery_audit(inventory: pd.DataFrame, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    if frame is not None and "run_family" in frame.columns:
        recovered = frame.loc[~frame["run_family"].eq("baseline_t5")].copy()
        audit = recovered[
            [
                "trial_index", "aoa_deg", "run_family", "end_time_s", "analysis_time_s", "mesh_quality",
                "max_skewness", "highly_skew_face_count", "result_quality_flag",
                "waveform_stationarity_status", "incident_pldb", "ground_scaled_pldb",
                "stationarity_max_adjacent_nrmse", "stationarity_max_adjacent_p2p_drift_fraction",
                "stationarity_min_adjacent_correlation", "baseline_flux_restored_at_s",
                "full_baseline_controls_restored_at_s", "stationarity_audit_start_s",
                "stationarity_audit_end_s", "recovery_result_sha256",
            ]
        ].sort_values("aoa_deg")
        audit.to_csv(ANALYSIS / "recovery_audit.csv", index=False)
        return audit
    availability = available_column(inventory)
    planned_mask = inventory["trial_index"].between(0, 99) if "trial_index" in inventory else True
    missing = inventory.loc[planned_mask & ~inventory[availability]].copy()
    audit_rows = []
    old_start_only = {0.10, 0.60, 0.65, 2.20, 2.25, 2.70, 2.75, 3.25, 3.30}
    absent = {1.15, 1.65, 1.70}
    supplemental = supplemental_result()
    for row in missing.itertuples(index=False):
        aoa = round(float(row.expected_aoa_deg), 2)
        if aoa == 4.95:
            audit_rows.append(
                {
                    "aoa_deg": aoa,
                    "primary_status": "missing from comparable 5.0 s family",
                    "older_material": "complete 1.0 s startup-recovery case",
                    "comparability": "supplemental only",
                    "reason": "modified maxBoundarySkewness=4 template and 1.0 s end time",
                    "supplemental_incident_pldb": supplemental["incident_pldb_r025"] if supplemental else np.nan,
                    "supplemental_ground_x1p9_pldb": supplemental["ground_scaled_pldb_r025"] if supplemental else np.nan,
                }
            )
        elif aoa in old_start_only:
            audit_rows.append(
                {
                    "aoa_deg": aoa,
                    "primary_status": "missing from comparable 5.0 s family",
                    "older_material": "initial-condition/template directory only",
                    "comparability": "not usable",
                    "reason": "no completed reconstructed flow field beyond time 0",
                    "supplemental_incident_pldb": np.nan,
                    "supplemental_ground_x1p9_pldb": np.nan,
                }
            )
        elif aoa in absent:
            audit_rows.append(
                {
                    "aoa_deg": aoa,
                    "primary_status": "missing from comparable 5.0 s family",
                    "older_material": "no matching older trial directory found",
                    "comparability": "not usable",
                    "reason": "no recoverable CFD state",
                    "supplemental_incident_pldb": np.nan,
                    "supplemental_ground_x1p9_pldb": np.nan,
                }
            )
        else:
            audit_rows.append(
                {
                    "aoa_deg": aoa,
                    "primary_status": "missing from comparable 5.0 s family",
                    "older_material": "not established",
                    "comparability": "not usable",
                    "reason": "no completed reconstructed 5.0 s state",
                    "supplemental_incident_pldb": np.nan,
                    "supplemental_ground_x1p9_pldb": np.nan,
                }
            )
    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        audit = audit.sort_values("aoa_deg")
    audit.to_csv(ANALYSIS / "recovery_audit.csv", index=False)
    return audit


def local_baseline_estimate(baseline: pd.DataFrame, angle: float) -> float:
    ordered = baseline.sort_values("aoa_deg")
    x = ordered["aoa_deg"].to_numpy(dtype=float)
    y = ordered["incident_pldb"].to_numpy(dtype=float)
    lower = np.flatnonzero(x < angle)
    upper = np.flatnonzero(x > angle)
    if lower.size and upper.size:
        i0, i1 = lower[-1], upper[0]
    elif lower.size >= 2:
        i0, i1 = lower[-2], lower[-1]
    elif upper.size >= 2:
        i0, i1 = upper[0], upper[1]
    else:
        return math.nan
    fraction = (angle - x[i0]) / (x[i1] - x[i0])
    return float(y[i0] + fraction * (y[i1] - y[i0]))


def recovery_figures(frame: pd.DataFrame) -> pd.DataFrame:
    if "run_family" not in frame.columns:
        return pd.DataFrame()
    recovered = frame.loc[~frame["run_family"].eq("baseline_t5")].copy()
    baseline = frame.loc[frame["run_family"].eq("baseline_t5")].copy()
    if recovered.empty:
        return recovered
    recovered["local_baseline_trend_pldb"] = recovered["aoa_deg"].map(
        lambda value: local_baseline_estimate(baseline, float(value))
    )
    recovered["delta_from_local_baseline_trend_pldb"] = (
        recovered["incident_pldb"] - recovered["local_baseline_trend_pldb"]
    )
    recovered.to_csv(ANALYSIS / "recovered_case_comparison.csv", index=False)

    family_markers = {
        "relaxed_skew_recovery_t1_sample_t0p8": "^",
        "relaxed_skew_recovery_t0p8": "s",
        "endpoint_recovery_t1_sample_t0p8": "*",
    }
    quality_colors = {
        "strict_mesh_ok": BLUE,
        "accepted_limited_boundary_skewness": ORANGE,
        "mesh_status_unresolved": MUTED,
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    for row in recovered.itertuples(index=False):
        marker = family_markers.get(str(row.run_family), "o")
        color = quality_colors.get(str(row.mesh_quality), MUTED)
        axes[0].scatter(row.aoa_deg, row.delta_from_local_baseline_trend_pldb, marker=marker, color=color, s=75, edgecolor="white", linewidth=0.7)
        nrmse = float(getattr(row, "stationarity_max_adjacent_nrmse", math.nan)) * 100.0
        axes[1].scatter(row.aoa_deg, nrmse, marker=marker, color=color, s=75, edgecolor="white", linewidth=0.7)
    axes[0].axhline(0, color=MUTED, lw=1)
    axes[0].set_title("Recovered PLdB follows the local sweep structure", loc="left")
    axes[0].set_xlabel("Target absolute geometric pitch (deg)")
    axes[0].set_ylabel("Recovered minus local baseline trend (PLdB)")
    axes[0].grid(axis="y")
    axes[1].axhline(1.0, color=RED, ls="--", lw=1.3, label="1% stationarity threshold")
    axes[1].set_yscale("log")
    axes[1].set_title("Late-time R/L=1 waveforms are stationary", loc="left")
    axes[1].set_xlabel("Target absolute geometric pitch (deg)")
    axes[1].set_ylabel("Maximum adjacent normalized RMSE (%)")
    axes[1].grid(axis="y", which="both")
    axes[1].legend()
    handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor=MUTED, markeredgecolor="white", label="Solve t=1; sample t=0.8"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=MUTED, markeredgecolor="white", label="Solve/sample t=0.8"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=MUTED, markeredgecolor="white", markersize=10, label="Endpoint; sample t=0.8"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", label="Strict Mesh OK"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor="white", label="Skewness-only waiver"),
    ]
    axes[0].legend(handles=handles, loc="best", ncol=2, fontsize=8.2)
    save_figure(fig, "10_recovery_consistency_and_stationarity")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    colors = [quality_colors.get(str(value), MUTED) for value in recovered["mesh_quality"]]
    axes[0].bar(recovered["aoa_deg"].map(lambda value: f"{value:.2f}°"), recovered["solver_wall_seconds"] / 60.0, color=colors)
    axes[0].set_title("Recovery solver cost by case", loc="left")
    axes[0].set_ylabel("Solver wall time (minutes)")
    axes[0].tick_params(axis="x", rotation=55)
    axes[0].grid(axis="y")
    for quality, color, label in (
        ("strict_mesh_ok", BLUE, "Strict Mesh OK"),
        ("accepted_limited_boundary_skewness", ORANGE, "Skewness-only waiver"),
    ):
        subset = recovered.loc[recovered["mesh_quality"].eq(quality)]
        axes[1].scatter(subset["aoa_deg"], subset["max_skewness"], color=color, s=58, label=label, edgecolor="white", linewidth=0.6)
    axes[1].set_title("Accepted mesh status remains explicit", loc="left")
    axes[1].set_xlabel("Target absolute geometric pitch (deg)")
    axes[1].set_ylabel("Maximum face skewness")
    axes[1].grid(axis="y")
    axes[1].legend()
    save_figure(fig, "11_recovery_cost_and_mesh_provenance")
    return recovered


def validation(frame: pd.DataFrame, inventory: pd.DataFrame, selected: pd.DataFrame) -> dict:
    extraction_error_path = OUTPUT / "extraction_errors.json"
    propagation_error_path = OUTPUT / "propagation_errors.json"
    recovery_error_path = OUTPUT / "recovery_processing_errors.json"
    extraction_errors = json.loads(extraction_error_path.read_text())["errors"] if extraction_error_path.is_file() else []
    propagation_errors = json.loads(propagation_error_path.read_text())["errors"] if propagation_error_path.is_file() else []
    recovery_errors = json.loads(recovery_error_path.read_text())["errors"] if recovery_error_path.is_file() else []
    finite_fields = [
        "incident_pldb", "ground_scaled_pldb", "legacy_incident_pldb",
        "source_peak_to_peak_pa", "ground_peak_to_peak_pa",
        "grid_difference_primary_minus_station_pldb", "radius_station_span_pldb",
    ]
    spot_rows = []
    for _, row in selected.iloc[[0, len(selected) // 2, -1]].drop_duplicates("trial_index").iterrows():
        wave = pd.read_csv(ground_path(row))
        metric = stevens_mark_vii_pldb_nasa_2025(
            wave["tau_s"].to_numpy(dtype=float),
            wave["ground_incident_pressure_pa"].to_numpy(dtype=float),
            taper_duration_s=0.010,
            minimum_padded_duration_s=2.0,
            event_correction_db=0.0,
        )
        spot_rows.append(
            {
                "trial_name": row["trial_name"],
                "saved_pldb": float(row["incident_pldb"]),
                "recomputed_pldb": float(metric.pldb),
                "absolute_difference_pldb": abs(float(metric.pldb) - float(row["incident_pldb"])),
            }
        )
    availability = available_column(inventory)
    planned_inventory = inventory.loc[inventory["trial_index"].between(0, 99)] if "trial_index" in inventory else inventory
    expected_complete = int(planned_inventory[availability].sum())
    missing_count = int((~planned_inventory[availability]).sum())
    planned_frame = frame.loc[frame["trial_index"].between(0, 99)]
    checks = [
        {"name": "all available planned cases represented", "passed": len(planned_frame) == expected_complete, "value": len(planned_frame)},
        {"name": "100 planned inventory rows", "passed": len(planned_inventory) == 100, "value": len(planned_inventory)},
        {"name": "missing planned cases disclosed", "passed": missing_count == 100 - len(planned_frame), "value": missing_count},
        {"name": "unique target geometric-pitch values", "passed": not frame["aoa_deg"].duplicated().any(), "value": int(frame["aoa_deg"].nunique())},
        {"name": "recognized CFD run times", "passed": set(frame["end_time_s"].round(9)).issubset({0.8, 1.0, 5.0}), "value": sorted(frame["end_time_s"].unique().tolist())},
        {"name": "all primary stations equal R/L=0.25", "passed": bool(np.allclose(frame["primary_extraction_r_over_l"], 0.25)), "value": sorted(frame["primary_extraction_r_over_l"].unique().tolist())},
        {"name": "no extraction errors", "passed": not extraction_errors, "value": len(extraction_errors)},
        {"name": "no propagation errors", "passed": not propagation_errors, "value": len(propagation_errors)},
        {"name": "no recovery processing errors", "passed": not recovery_errors, "value": len(recovery_errors)},
        {"name": "all core metrics finite", "passed": bool(np.isfinite(frame[finite_fields].to_numpy(dtype=float)).all()), "value": finite_fields},
        {"name": "independent PLdB spot checks", "passed": max(item["absolute_difference_pldb"] for item in spot_rows) < 1e-9, "value": spot_rows},
    ]
    payload = {
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "checks": checks,
        "spot_recomputations": spot_rows,
        "diagnostics": {
            "max_abs_grid_difference_pldb": float(frame["grid_difference_primary_minus_station_pldb"].abs().max()),
            "median_radius_station_span_pldb": float(frame["radius_station_span_pldb"].median()),
            "max_radius_station_span_pldb": float(frame["radius_station_span_pldb"].max()),
            "native_source_nyquist_hz": [float(frame["source_native_nyquist_hz"].min()), float(frame["source_native_nyquist_hz"].max())],
        },
    }
    (ANALYSIS / "validation.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def write_interpretation(frame: pd.DataFrame, inventory: pd.DataFrame, selected: pd.DataFrame, qa: dict) -> None:
    minimum = frame.loc[frame["incident_pldb"].idxmin()]
    maximum = frame.loc[frame["incident_pldb"].idxmax()]
    nominal = nearest(frame, 2.15)
    overlap = frame.loc[frame["old_0p8_comparison_available"] == 1]
    availability = available_column(inventory)
    planned_mask = inventory["trial_index"].between(0, 99) if "trial_index" in inventory else True
    missing = inventory.loc[planned_mask & ~inventory[availability], "expected_aoa_deg"].tolist()
    planned = frame.loc[frame["trial_index"].between(0, 99)] if "trial_index" in frame else frame
    recovered = frame.loc[~frame.get("run_family", pd.Series("baseline_t5", index=frame.index)).eq("baseline_t5")]
    endpoint = frame.loc[frame["trial_index"].eq(100)] if "trial_index" in frame else pd.DataFrame()
    missing_text = ", ".join(f"{value:.2f}°" for value in missing) if missing else "none"
    recovery_text = (
        f"The revised dataset fills **{len(recovered.loc[recovered['trial_index'].between(0, 99)])}** formerly missing planned cases with "
        "recovered startup solutions sampled consistently at t=0.8 s. These use the same R/L=0.25 extraction and Beta/Mark VII settings, "
        "but remain visibly labeled as a different CFD run family."
        if not recovered.empty else "No recovery-family rows are merged into this edition."
    )
    body = f"""# C608 geometric-pitch and Beta screening interpretation

## Bottom line

The dataset contains **{len(planned)} of 100 planned cases**{f' plus the recovered 5.00° endpoint' if not endpoint.empty else ''}. The incident result from the Mark VII implementation following NASA/TM-20250003346 ranges from **{minimum['incident_pldb']:.2f} PLdB at {minimum['aoa_deg']:.2f}° target pitch** to **{maximum['incident_pldb']:.2f} PLdB at {maximum['aoa_deg']:.2f}° target pitch**. The 2.15° target, which applies zero additional STL rotation, is **{nominal['incident_pldb']:.2f} PLdB incident**. The curve is not monotonic: it falls through the low-pitch region, reaches a trough near {minimum['aoa_deg']:.2f}°, then rises through most of the upper sweep.

Historical filenames and the `aoa_deg` field retain their legacy AoA naming for compatibility. In this analysis they denote the C608 target absolute geometric pitch, not a conventional fixed-geometry flow-AoA sweep and not an X-59 flight prediction.

This is a **screening result, not an externally validated ground-certification prediction**. The source is the R/L=0.25 line because it lies inside the dedicated pressure-line refinement. R/L=0.5 and 1.0 are useful sensitivity stations but are outside that refinement, and their PLdB span has a median of **{frame['radius_station_span_pldb'].median():.2f} PLdB** and a maximum of **{frame['radius_station_span_pldb'].max():.2f} PLdB**. That station dependence is larger than the Burgers time-grid difference, whose maximum absolute 16k-minus-8k change is **{frame['grid_difference_primary_minus_station_pldb'].abs().max():.3f} PLdB**.

## What the plots say

- The source and ground heatmaps show coherent waveform families rather than one isolated optimum. The gray rows are missing CFD cases; no interpolation was used to invent them.
- PLdB strongly tracks near-field peak-to-peak amplitude (Pearson **r = {frame['source_peak_to_peak_pa'].corr(frame['incident_pldb']):.2f}**), but a linear amplitude-only fit still leaves residuals from **{(frame['incident_pldb'] - np.polyval(np.polyfit(frame['source_peak_to_peak_pa'], frame['incident_pldb'], 1), frame['source_peak_to_peak_pa'])).min():+.1f} to {(frame['incident_pldb'] - np.polyval(np.polyfit(frame['source_peak_to_peak_pa'], frame['incident_pldb'], 1), frame['source_peak_to_peak_pa'])).max():+.1f} PLdB**. Shock spacing and waveform shape matter for that remaining variation.
- The overlap with the earlier 0.8 s screen covers **{len(overlap)} original-family cases**. Its median waveform correlation is **{overlap['source_corr_t5_vs_t0p8'].median():.6f}**, while the median PLdB change is **{overlap['pldb_change_t5_vs_old_t0p8'].median():+.4f} dB**. Recovery cases carry their own R/L=1 temporal audit: 0.8–1.0 s for the longer solves and 0.6–0.8 s for the direct 0.8 s solves.
- Source native-equivalent Nyquist is approximately **{frame['source_native_nyquist_hz'].median()/1000:.3g} kHz**, below the final 10 and 12.589 kHz Mark VII bands. A finer Burgers grid can resolve harmonics produced during propagation but cannot reconstruct high-frequency information absent from the CFD line.

## Recovery status

Missing planned target pitches: **{missing_text}**. {recovery_text} A skewness-only check is accepted only when it is the sole `checkMesh` failure; all other mesh failures remain fatal and the exact mesh/log hashes are retained.

## Correct comparison value

Use **incident PLdB from the implementation following NASA/TM-20250003346** for solver-to-solver comparisons before any ground-pressure scaling. Use the separately reported **configured 1.9× pressure-scaled PLdB** only against references that apply that same multiplier. Do not compare the legacy 2019 incident value or an ideal rigid-plane 2× value to a target without labeling the convention.

## Method limits

The CFD sweep is laminar/slip-wall screening data. Beta follows a straight Mach-ray slant path, uses a cylindrical spreading proxy rather than a neighboring-ray Jacobian, uses a simplified atmosphere/humidity treatment, and does not solve finite ground impedance. The validation record is **{qa['status']}** for internal reproducibility and bookkeeping; it does not establish agreement with PCBoom, sBOOM, measured sonic-boom signatures, or X-59 flight performance.
"""
    (ANALYSIS / "INTERPRETATION.md").write_text(body)


def chart_map() -> None:
    rows = [
        ("coverage", "Which planned cases are actually usable?", "tile strip", "01_case_coverage", "Color encodes mesh/recovery status; missing cases are red."),
        ("source map", "How does the extracted pressure field change with target pitch?", "diverging heatmap", "02_source_signature_map", "Target geometric pitch versus x/L with missing rows left blank."),
        ("ground map", "How does the predicted incident signature at ground altitude change?", "diverging heatmap", "03_ground_signature_map", "Target geometric pitch versus retarded time after Beta propagation."),
        ("PLdB trend", "What is the target-pitch-to-PLdB relationship?", "segmented line and markers", "04_aoa_to_pldb", "No lines bridge missing 0.05° cases."),
        ("iconic trials", "What changes between extraction and ground altitude?", "paired small multiples", "05_iconic_source_and_ground", "Five programmatically selected representative cases."),
        ("sensitivity", "Which numerical/data choice dominates?", "station curves and histogram", "06_station_and_grid_sensitivity", "Extraction-station spread versus time-grid convergence."),
        ("conventions", "Which PLdB value is comparable to which target?", "four-series line", "07_pldb_conventions", "Incident, configured 1.9×, ideal rigid-plane 2×, and legacy values are labeled separately."),
        ("late-time check", "Did the 5 s results reproduce the 0.8 s screen?", "scatter and delta", "08_t5_vs_t0p8_validation", "Uses only the 46 overlapping cases."),
        ("drivers", "How do source features relate to PLdB?", "two scatterplots", "09_source_features_vs_pldb", "Descriptive correlations, not causal fits."),
        ("recovery consistency", "Do recovered points agree with local sweep structure and pass stationarity?", "two-panel scatter", "10_recovery_consistency_and_stationarity", "Local trend is context only; every plotted PLdB is a solved case."),
        ("recovery provenance", "What did each recovery cost and what mesh status was accepted?", "bar and scatter", "11_recovery_cost_and_mesh_provenance", "Run family and skewness-only waivers remain explicit."),
    ]
    pd.DataFrame(rows, columns=["section", "question", "chart_family", "file_stem", "design_note"]).to_csv(ANALYSIS / "chart_map.csv", index=False)


def main() -> None:
    global OUTPUT, ANALYSIS, FIGURES
    args = parse_args()
    OUTPUT = args.output_root.resolve()
    ANALYSIS = OUTPUT / "analysis"
    FIGURES = ANALYSIS / "figures"
    set_style()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    data_path = OUTPUT / "complete_aoa_beta_sweep.csv"
    if not data_path.is_file():
        data_path = OUTPUT / "aoa_beta_sweep.csv"
    inventory_path = OUTPUT / "case_inventory_revised.csv"
    if not inventory_path.is_file():
        inventory_path = OUTPUT / "case_inventory.csv"
    frame = pd.read_csv(data_path).sort_values("aoa_deg").reset_index(drop=True)
    inventory = pd.read_csv(inventory_path)
    selected = select_iconic(frame)
    selected.to_csv(ANALYSIS / "iconic_trials.csv", index=False)
    frame.to_csv(ANALYSIS / "analysis_summary.csv", index=False)
    build_recovery_audit(inventory, frame)
    coverage_figure(frame, inventory)
    source_heatmap(frame, inventory)
    ground_heatmap(frame)
    pldb_figure(frame, inventory)
    iconic_figure(selected)
    station_figure(frame)
    convention_figure(frame)
    temporal_figure(frame)
    driver_figure(frame)
    recovered = recovery_figures(frame)
    qa = validation(frame, inventory, selected)
    write_interpretation(frame, inventory, selected, qa)
    chart_map()
    figure_count = 11 if not recovered.empty else 9
    print(json.dumps({"status": "complete", "cases": len(frame), "validation": qa["status"], "figures": figure_count}, indent=2))


if __name__ == "__main__":
    main()
