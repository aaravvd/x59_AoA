#!/usr/bin/env python3
"""Generate the NASA SBPW-3 C608 probe coordinate manifest and preview."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from c608_sbpw3_probe_geometry import (
    INCH_TO_M,
    L_REF_M,
    MACH_SHIFT_OVER_L,
    RADIUS_M,
    make_probe_lines,
    metadata,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "layout"


def write_csv(path: Path, lines) -> None:
    rows = [line.to_dict() for line in lines]
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_plot(output_dir: Path, lines) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), constrained_layout=True)

    y_over_L = [line.y_m / L_REF_M for line in lines]
    z_over_L = [line.z_m / L_REF_M for line in lines]
    axes[0].plot(y_over_L, z_over_L, color="#1769aa", linewidth=2.0)
    axes[0].scatter(y_over_L, z_over_L, s=13, color="#1769aa", zorder=3)
    for line in lines:
        if line.phi_deg % 30 == 0:
            axes[0].annotate(
                f"{line.phi_deg} deg",
                (line.y_m / L_REF_M, line.z_m / L_REF_M),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )
    axes[0].scatter([0.0], [0.0], marker="x", s=70, color="#b42318", label="nose axis")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("y/L")
    axes[0].set_ylabel("z/L")
    axes[0].set_title("NASA C608 probe cylinder cross-section")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    x_start = lines[0].x_start_m / L_REF_M
    x_end = lines[0].x_end_m / L_REF_M
    x_equivalent_start = x_start - MACH_SHIFT_OVER_L
    x_equivalent_end = x_end - MACH_SHIFT_OVER_L
    axes[1].plot([0.0, 1.0], [0.0, 0.0], color="#111827", linewidth=5.0, label="reference body length")
    axes[1].plot([x_start, x_end], [-3.0, -3.0], color="#1769aa", linewidth=3.0, label="R/L=3, phi=0 probe")
    axes[1].plot([x_equivalent_start, x_start], [0.0, -3.0], color="#b42318", linestyle="--", linewidth=1.5, label="Mach-line context")
    axes[1].annotate(
        f"Mach-shifted equivalent x/L: {x_equivalent_start:.3f} to {x_equivalent_end:.3f}",
        ((x_start + x_end) / 2.0, -3.0),
        xytext=(0, -28),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
    axes[1].set_xlim(-0.4, max(5.0, x_end + 0.3))
    axes[1].set_ylim(-3.7, 0.7)
    axes[1].set_xlabel("physical x/L")
    axes[1].set_ylabel("z/L")
    axes[1].set_title("NASA LAVA axial extraction placement")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right")

    fig.suptitle("C608 SBPW-3 official near-field probe layout", fontsize=15)
    fig.savefig(output_dir / "c608_sbpw3_probe_layout.png", dpi=220)
    fig.savefig(output_dir / "c608_sbpw3_probe_layout.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lines = make_probe_lines()
    write_csv(args.output_dir / "c608_sbpw3_probe_locations.csv", lines)
    write_json(args.output_dir / "c608_sbpw3_probe_metadata.json", metadata(lines))
    if not args.no_plot:
        write_plot(args.output_dir, lines)

    print(f"Wrote {len(lines)} official R/L=3 probe locations to {args.output_dir}")
    print(f"Radius: {RADIUS_M:.6f} m ({RADIUS_M / INCH_TO_M:.1f} in)")


if __name__ == "__main__":
    main()
