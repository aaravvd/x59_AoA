#!/usr/bin/env pvpython
"""Independently trace representative Mach rays through the accepted mesh."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from paraview import servermanager
from paraview.simple import OpenFOAMReader
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator


WORKFLOW = Path(__file__).resolve().parents[1]
CASE = WORKFLOW / "case"
OUTPUT = WORKFLOW / "mesh"
L_REF = 27.432
MACH = 1.4
RADII = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0)
SAMPLES = 60001


def dataset(data):
    if not data.IsA("vtkCompositeDataSet"):
        return data
    iterator = data.NewIterator()
    iterator.SkipEmptyNodesOn()
    iterator.InitTraversal()
    while not iterator.IsDoneWithTraversal():
        block = iterator.GetCurrentDataObject()
        if block is not None and block.GetNumberOfCells():
            return block
        iterator.GoToNextItem()
    raise RuntimeError("No internal mesh returned by ParaView")


def cell_metrics(mesh, cell_id, ray, normal):
    cell = mesh.GetCell(int(cell_id))
    points = np.asarray([cell.GetPoints().GetPoint(i) for i in range(cell.GetNumberOfPoints())])
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / max(len(points) - 1, 1)
    _, axes = np.linalg.eigh(covariance)
    angle = min(math.degrees(math.acos(min(1.0, abs(float(np.dot(axes[:, i], ray)))))) for i in range(3))
    return float(np.ptp(points @ ray)), float(np.ptp(points @ normal)), angle


def trace(mesh, locator, landmark):
    beta = math.sqrt(MACH * MACH - 1.0)
    ray = np.asarray([beta / MACH, 0.0, -1.0 / MACH])
    normal = np.asarray([1.0 / MACH, 0.0, beta / MACH])
    radial = np.linspace(0.0, 3.0 * L_REF, SAMPLES)
    start = np.asarray([landmark["x_m"], -0.001 * 0.0254, landmark["z_start_m"]])
    points = start + np.column_stack((beta * radial, np.zeros_like(radial), -radial))
    cell_ids = np.fromiter((locator.FindCell(point) for point in points), dtype=np.int64, count=len(points))
    transitions = np.r_[True, cell_ids[1:] != cell_ids[:-1]]
    ids = cell_ids[transitions]
    positions = radial[transitions]
    valid = ids >= 0
    ids, positions = ids[valid], positions[valid]
    metrics = {int(i): cell_metrics(mesh, int(i), ray, normal) for i in np.unique(ids)}
    rows = []
    interfaces = []
    for radius in RADII:
        use = positions <= radius * L_REF
        selected = ids[use]
        selected_r = positions[use]
        lengths = np.asarray([metrics[int(i)][0] for i in selected])
        widths = np.asarray([metrics[int(i)][1] for i in selected])
        angles = np.asarray([metrics[int(i)][2] for i in selected])
        ratios = np.maximum(lengths[1:] / lengths[:-1], lengths[:-1] / lengths[1:])
        rows.append({
            "station": landmark["label"],
            "station_x_m": landmark["x_m"],
            "ray_start_z_m": landmark["z_start_m"],
            "R_over_L": radius,
            "sampled_cell_segments": len(selected),
            "unique_cells": len(np.unique(selected)),
            "invalid_locator_sample_count": int(np.sum((radial <= radius * L_REF) & (cell_ids < 0))),
            "projected_cell_length_min_m": float(lengths.min()),
            "projected_cell_length_median_m": float(np.median(lengths)),
            "projected_cell_length_p90_m": float(np.percentile(lengths, 90)),
            "projected_cell_length_max_m": float(lengths.max()),
            "normal_cell_width_median_m": float(np.median(widths)),
            "principal_axis_to_ray_angle_median_deg": float(np.median(angles)),
            "principal_axis_to_ray_angle_p90_deg": float(np.percentile(angles, 90)),
            "abrupt_size_transitions_ratio_gt_1p5": int(np.sum(ratios > 1.5)),
            "max_adjacent_projected_size_ratio": float(ratios.max()) if len(ratios) else 1.0,
            "sampling_step_radial_m": float(radial[1] - radial[0]),
        })
        if radius == 3.0:
            for i, ratio in enumerate(ratios):
                if ratio > 1.5:
                    interfaces.append({
                        "station": landmark["label"],
                        "R_over_L_location": float(selected_r[i + 1] / L_REF),
                        "x_m": float(start[0] + beta * selected_r[i + 1]),
                        "z_m": float(start[2] - selected_r[i + 1]),
                        "adjacent_projected_size_ratio": float(ratio),
                        "cell_before": int(selected[i]),
                        "cell_after": int(selected[i + 1]),
                    })
    return rows, interfaces


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


reader = OpenFOAMReader(FileName=str(CASE / "case.foam"))
reader.MeshRegions = ["internalMesh"]
reader.SkipZeroTime = 0
reader.UpdatePipeline(time=0.0)
mesh = dataset(servermanager.Fetch(reader))
expected_cells = json.loads((OUTPUT / "resource_gate.json").read_text())["cell_count"]
if mesh.GetNumberOfCells() != expected_cells:
    raise RuntimeError(f"Expected accepted {expected_cells:,}-cell mesh, got {mesh.GetNumberOfCells():,}")
locator = vtkStaticCellLocator()
locator.SetDataSet(mesh)
locator.BuildLocator()

all_rows, all_interfaces = [], []
for landmark in json.loads((OUTPUT / "mach_ray_landmarks.json").read_text()):
    rows, interfaces = trace(mesh, locator, landmark)
    all_rows.extend(rows)
    all_interfaces.extend(interfaces)
    print(landmark["label"], rows[-1]["sampled_cell_segments"], rows[-1]["projected_cell_length_median_m"])
write_csv(OUTPUT / "mesh_propagation_metrics.csv", all_rows)
write_csv(OUTPUT / "mesh_refinement_interfaces.csv", all_interfaces)
