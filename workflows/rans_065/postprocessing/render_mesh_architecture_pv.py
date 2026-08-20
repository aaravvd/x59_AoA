#!/usr/bin/env pvpython
"""Render the accepted mesh, characteristic corridors, and sampling geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from paraview.simple import (
    ColorBy,
    CreateView,
    Delete,
    Line,
    OpenFOAMReader,
    SaveScreenshot,
    Show,
    Slice,
    STLReader,
    Text,
    UpdatePipeline,
)


L_REF = 27.432
MACH = 1.4
RAY_COLORS = (
    (0.80, 0.12, 0.12),
    (0.00, 0.45, 0.70),
    (0.00, 0.62, 0.45),
    (0.90, 0.62, 0.00),
    (0.84, 0.37, 0.00),
    (0.80, 0.47, 0.65),
    (0.34, 0.34, 0.34),
    (0.15, 0.55, 0.55),
    (0.60, 0.35, 0.10),
)
RADIAL_LINES = (
    ((-2.786907044, -0.021, -2.7432), (49.333892956, -0.021, -2.7432)),
    ((1.244757114, -0.021, -6.858), (53.365557114, -0.021, -6.858)),
    ((7.964197376, -0.021, -13.716), (60.084997376, -0.021, -13.716)),
    ((21.403077901, -0.021, -27.432), (73.523877901, -0.021, -27.432)),
    ((48.280838950, -0.021, -54.864), (100.401638950, -0.021, -54.864)),
    ((75.1586, -0.021, -82.296), (127.2794, -0.021, -82.296)),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--time", default="latest")
    parser.add_argument(
        "--mode",
        action="append",
        choices=("domain", "full", "near"),
        help="render only the selected view; may be repeated",
    )
    return parser.parse_args()


def reader_for(case, regions):
    marker = case / "case.foam"
    marker.touch(exist_ok=True)
    reader = OpenFOAMReader(FileName=str(marker))
    reader.MeshRegions = list(regions)
    for prop in ("CellArrays", "PointArrays"):
        try:
            setattr(reader, prop, [])
        except Exception:
            pass
    reader.UpdatePipelineInformation()
    return reader


def select_time(reader, requested):
    times = sorted(float(value) for value in reader.TimestepValues)
    if not times:
        raise RuntimeError("no reconstructed OpenFOAM time is available")
    if requested == "latest":
        return times[-1]
    target = float(requested)
    selected = min(times, key=lambda value: abs(value - target))
    if abs(selected - target) > 1e-9:
        raise RuntimeError(f"requested time {target} is unavailable: {times}")
    return selected


def view():
    result = CreateView("RenderView")
    result.ViewSize = [3840, 2160]
    result.Background = [1.0, 1.0, 1.0]
    result.UseColorPaletteForBackground = 0
    result.OrientationAxesVisibility = 0
    result.CameraParallelProjection = 1
    return result


def add_title(render_view, value):
    source = Text()
    source.Text = value
    display = Show(source, render_view)
    display.Color = [0.05, 0.05, 0.05]
    display.FontSize = 28
    display.WindowLocation = "Upper Center"
    return source


def use_solid_color(display):
    """Disable scalar coloring across ParaView representation variants."""
    try:
        ColorBy(display, None)
    except RuntimeError:
        display.ColorArrayName = [None, ""]


def add_line(render_view, point1, point2, color, width):
    source = Line()
    source.Point1 = list(point1)
    source.Point2 = list(point2)
    source.Resolution = 1
    display = Show(source, render_view)
    use_solid_color(display)
    display.DiffuseColor = list(color)
    display.AmbientColor = list(color)
    display.LineWidth = width
    return source


def add_aircraft(case, time_value, render_view):
    source = reader_for(case, ["patch/c608"])
    source.UpdatePipeline(time=time_value)
    display = Show(source, render_view)
    use_solid_color(display)
    display.Representation = "Surface"
    display.DiffuseColor = [0.08, 0.08, 0.08]
    display.AmbientColor = [0.08, 0.08, 0.08]
    return source


def add_corridors(case, render_view, sources):
    specs = (
        ("corridor_halo.stl", (0.72, 0.84, 0.90), 0.16),
        ("corridor_shoulder.stl", (0.36, 0.66, 0.78), 0.20),
        ("corridor_core.stl", (0.80, 0.18, 0.12), 0.24),
    )
    for filename, color, opacity in specs:
        stl = STLReader(FileNames=[str(case / "constant" / "triSurface" / filename)])
        cut = Slice(Input=stl)
        cut.SliceType = "Plane"
        cut.SliceType.Origin = [0.0, -0.02, 0.0]
        cut.SliceType.Normal = [0.0, 1.0, 0.0]
        display = Show(cut, render_view)
        use_solid_color(display)
        display.Representation = "Surface"
        display.DiffuseColor = list(color)
        display.AmbientColor = list(color)
        display.Opacity = opacity
        sources.extend((stl, cut))


def configure_camera(render_view, mode):
    render_view.CameraPosition = [58.0, -450.0, -43.0]
    render_view.CameraFocalPoint = [58.0, 0.0, -43.0]
    render_view.CameraViewUp = [0.0, 0.0, 1.0]
    render_view.CameraParallelScale = 62.0 if mode == "full" else 24.0
    if mode == "near":
        render_view.CameraPosition = [21.0, -450.0, -12.0]
        render_view.CameraFocalPoint = [21.0, 0.0, -12.0]
    elif mode == "domain":
        render_view.CameraPosition = [75.0, -500.0, -27.0]
        render_view.CameraFocalPoint = [75.0, 0.0, -27.0]
        render_view.CameraParallelScale = 150.0


def render(case, time_value, landmarks, output_dir, mode):
    internal = reader_for(case, ["internalMesh"])
    internal.UpdatePipeline(time=time_value)
    plane = Slice(Input=internal)
    plane.SliceType = "Plane"
    plane.SliceType.Origin = [0.0, -0.02, 0.0]
    plane.SliceType.Normal = [0.0, 1.0, 0.0]
    plane.UpdatePipeline(time=time_value)

    render_view = view()
    mesh_display = Show(plane, render_view)
    use_solid_color(mesh_display)
    mesh_display.Representation = "Surface With Edges"
    mesh_display.DiffuseColor = [0.97, 0.97, 0.97]
    mesh_display.AmbientColor = [0.97, 0.97, 0.97]
    mesh_display.EdgeColor = [0.58, 0.58, 0.58]
    mesh_display.LineWidth = 0.35
    mesh_display.Opacity = 0.72
    sources = [internal, plane]

    add_corridors(case, render_view, sources)
    beta = math.sqrt(MACH * MACH - 1.0)
    for landmark, color in zip(landmarks, RAY_COLORS):
        radius = 3.0 * L_REF
        point1 = (landmark["x_m"], -0.021, landmark["z_start_m"])
        point2 = (
            point1[0] + beta * radius,
            point1[1],
            point1[2] - radius,
        )
        sources.append(add_line(render_view, point1, point2, color, 2.2))
    for start, end in RADIAL_LINES:
        sources.append(add_line(render_view, start, end, (0.10, 0.10, 0.10), 1.5))
    sources.append(add_aircraft(case, time_value, render_view))

    if mode == "domain":
        bounds = (-27.432, 178.308, -164.592, 109.728)
        corners = (
            (bounds[0], -0.021, bounds[2]),
            (bounds[1], -0.021, bounds[2]),
            (bounds[1], -0.021, bounds[3]),
            (bounds[0], -0.021, bounds[3]),
        )
        for left, right in zip(corners, corners[1:] + corners[:1]):
            sources.append(add_line(render_view, left, right, (0.25, 0.25, 0.25), 2.0))

    titles = {
        "domain": "Domain bounds with C608 corridors, Mach rays, and pressure lines",
        "full": "Accepted mesh slice, characteristic corridors, Mach rays, and pressure lines",
        "near": "Near-body accepted mesh with C608 source rays and corridor transitions",
    }
    title = titles[mode]
    sources.append(add_title(render_view, title))
    configure_camera(render_view, mode)
    UpdatePipeline(time=time_value)
    output = output_dir / f"mesh_architecture_{mode}.png"
    SaveScreenshot(str(output), render_view, ImageResolution=[3840, 2160], CompressionLevel="2")
    for source in reversed(sources):
        Delete(source)
    Delete(render_view)
    return output


def main():
    args = parse_args()
    args.case = args.case.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    landmarks = json.loads(args.landmarks.read_text())
    probe = reader_for(args.case, ["internalMesh"])
    time_value = select_time(probe, args.time)
    Delete(probe)
    modes = args.mode or ["domain", "full", "near"]
    outputs = [
        render(args.case, time_value, landmarks, args.output_dir, mode)
        for mode in modes
    ]
    metadata_path = args.output_dir / "mesh_render_metadata.json"
    prior_outputs = []
    if metadata_path.exists():
        prior_outputs = json.loads(metadata_path.read_text()).get("outputs", [])
    metadata = {
        "case": str(args.case),
        "time_s": time_value,
        "slice_y_m": -0.02,
        "Mach": MACH,
        "ray_radius_over_L": 3.0,
        "sampling_radii_over_L": [0.1, 0.25, 0.5, 1.0, 2.0, 3.0],
        "outputs": sorted(set(prior_outputs + [str(path) for path in outputs])),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
