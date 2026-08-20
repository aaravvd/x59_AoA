#!/usr/bin/env python3
"""Generate nested closed STL prisms aligned with C608 on-track Mach rays."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


L_REF = 27.432
MACH = 1.4
BETA = math.sqrt(MACH * MACH - 1.0)
R_END = 3.35 * L_REF

SOURCES = (
    ("nose", 0.2, 0.0),
    ("forebody_cockpit", 5.0, 0.35),
    ("canard", 11.9, 0.35),
    ("inlet", 15.0, 0.1),
    ("wing_leading_edge", 17.0, -0.15),
    ("wing_body", 19.5, -0.25),
    ("wing_trailing_edge", 22.3, -0.35),
    ("aft_fuselage", 25.0, -0.45),
    ("tail_nozzle", 27.5, -0.55),
)

LEVELS = (
    ("halo", 2, 3.5, -10.0),
    ("shoulder", 3, 1.5, -6.0),
    ("core", 4, 0.7, -3.0),
)


def prism_vertices(x0: float, z0: float, half_normal: float, y_min: float):
    ray = (BETA / MACH, -1.0 / MACH)
    normal = (1.0 / MACH, BETA / MACH)
    start_s = -1.0
    end_s = MACH * R_END
    endpoints = (
        (x0 + start_s * ray[0], z0 + start_s * ray[1]),
        (x0 + end_s * ray[0], z0 + end_s * ray[1]),
    )
    vertices = []
    for x, z in endpoints:
        for sign in (-1.0, 1.0):
            for y in (y_min, 0.25):
                vertices.append((x + sign * half_normal * normal[0], y, z + sign * half_normal * normal[1]))
    return vertices


FACES = (
    (0, 1, 3), (0, 3, 2),
    (4, 6, 7), (4, 7, 5),
    (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6),
    (0, 2, 6), (0, 6, 4),
    (1, 5, 7), (1, 7, 3),
)


def normal(a, b, c):
    ux, uy, uz = (b[i] - a[i] for i in range(3))
    vx, vy, vz = (c[i] - a[i] for i in range(3))
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / mag, ny / mag, nz / mag


def write_stl(path: Path, level_name: str, half_normal: float, y_min: float):
    with path.open("w") as stream:
        stream.write(f"solid {level_name}\n")
        for source_name, x0, z0 in SOURCES:
            verts = prism_vertices(x0, z0, half_normal, y_min)
            for i, k, j in FACES:
                n = normal(verts[i], verts[j], verts[k])
                stream.write(f"  facet normal {n[0]:.12g} {n[1]:.12g} {n[2]:.12g}\n")
                stream.write("    outer loop\n")
                for idx in (i, j, k):
                    x, y, z = verts[idx]
                    stream.write(f"      vertex {x:.12g} {y:.12g} {z:.12g}\n")
                stream.write("    endloop\n  endfacet\n")
        stream.write(f"endsolid {level_name}\n")


def main():
    mesh_dir = Path(__file__).resolve().parent
    tri_dir = mesh_dir.parent / "case" / "constant" / "triSurface"
    tri_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for level_name, level, half_normal, y_min in LEVELS:
        write_stl(tri_dir / f"corridor_{level_name}.stl", level_name, half_normal, y_min)
        cell_edge = (L_REF / 16.0) / (2**level)
        rows.append(
            {
                "region": level_name,
                "refinement_level": level,
                "half_normal_width_m": half_normal,
                "spanwise_y_min_m": y_min,
                "nominal_cell_edge_m": cell_edge,
            }
        )

    with (mesh_dir / "corridor_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(13, 7), constrained_layout=True)
    colors = {"halo": "#8fb9cf", "shoulder": "#2d7fa3", "core": "#b42318"}
    r = [0.0, R_END]
    for level_name, _, half_normal, _ in LEVELS:
        for index, (_, x0, z0) in enumerate(SOURCES):
            x = [x0 + BETA * rr for rr in r]
            z = [z0 - rr for rr in r]
            ax.plot(x, z, color=colors[level_name], linewidth={"halo": 7, "shoulder": 4, "core": 1.4}[level_name], alpha=0.45 if level_name != "core" else 0.9, label=level_name if index == 0 else None)
    for radius in (0.1, 0.25, 0.5, 1.0, 2.0, 3.0):
        ax.axhline(-radius * L_REF, color="#555555", linewidth=0.55, alpha=0.6)
        ax.text(-24, -radius * L_REF + 1.0, f"R/L={radius:g}", fontsize=8)
    ax.plot([0, 28.6], [0, 0], color="black", linewidth=4, label="C608 axial extent")
    ax.set_xlim(-L_REF, 6.5 * L_REF)
    ax.set_ylim(-6.0 * L_REF, 4.0 * L_REF)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(f"C608 lightweight on-track characteristic corridors, M={MACH}, mu={math.degrees(math.asin(1/MACH)):.3f} deg")
    ax.grid(True, alpha=0.18)
    ax.legend(loc="upper right")
    fig.savefig(mesh_dir / "corridor_architecture.png", dpi=220)
    fig.savefig(mesh_dir / "corridor_architecture.svg")


if __name__ == "__main__":
    main()
