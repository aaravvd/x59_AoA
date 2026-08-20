#!/usr/bin/env pvpython
"""Render one native OpenFOAM gradient-magnitude slice in an isolated process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paraview.simple import (
    ColorBy,
    CreateView,
    Delete,
    GetColorTransferFunction,
    GetOpacityTransferFunction,
    GetScalarBar,
    Line,
    MergeBlocks,
    OpenFOAMReader,
    PythonCalculator,
    SaveScreenshot,
    SaveData,
    Show,
    Slice,
    Text,
    UpdatePipeline,
    XMLPolyDataReader,
)


P_INF = 10520.0
RHO_INF = 0.1691607
L_REF = 27.432
SLICE_Y = -0.02
LINE_Y = -0.021
FIELDS = {
    "log_pressure_gradient": ("gradPMag", P_INF, "L |grad(delta p / p_inf)|"),
    "log_density_gradient": ("gradRhoMag", RHO_INF, "L |grad rho| / rho_inf"),
}
VIEWS = ("full_domain", "near_field_overview", "aircraft_zoom")
RADIAL_LINES = (
    ((-2.786907044, LINE_Y, -2.7432), (49.333892956, LINE_Y, -2.7432)),
    ((1.244757114, LINE_Y, -6.858), (53.365557114, LINE_Y, -6.858)),
    ((7.964197376, LINE_Y, -13.716), (60.084997376, LINE_Y, -13.716)),
    ((21.403077901, LINE_Y, -27.432), (73.523877901, LINE_Y, -27.432)),
    ((48.280838950, LINE_Y, -54.864), (100.401638950, LINE_Y, -54.864)),
    ((75.1586, LINE_Y, -82.296), (127.2794, LINE_Y, -82.296)),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--field", choices=sorted(FIELDS), required=True)
    parser.add_argument("--view-mode", choices=VIEWS, required=True)
    return parser.parse_args()


def reader(case, regions, arrays=()):
    marker = case / "case.foam"
    marker.touch(exist_ok=True)
    source = OpenFOAMReader(FileName=str(marker))
    source.MeshRegions = list(regions)
    source.UpdatePipelineInformation()
    if arrays:
        source.CellArrays = list(arrays)
        source.PointArrays = list(arrays)
    source.UpdatePipelineInformation()
    return source


def array_names(source, association):
    info = (
        source.GetPointDataInformation()
        if association == "POINTS"
        else source.GetCellDataInformation()
    )
    return {
        info.GetArray(index).GetName()
        for index in range(info.GetNumberOfArrays())
    }


def configure_camera(view, mode):
    if mode == "aircraft_zoom":
        view.CameraPosition = [15.0, -420.0, 0.0]
        view.CameraFocalPoint = [15.0, 0.0, 0.0]
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraParallelScale = 18.0
    elif mode == "near_field_overview":
        view.CameraPosition = [50.0, -470.0, 0.0]
        view.CameraFocalPoint = [50.0, 0.0, 0.0]
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraParallelScale = 42.0
    else:
        view.CameraPosition = [75.0, -520.0, -27.432]
        view.CameraFocalPoint = [75.0, 0.0, -27.432]
        view.CameraViewUp = [0.0, 0.0, 1.0]
        view.CameraParallelScale = 145.0


def configure_lut(field, normalization, display):
    def raw(log_value):
        return (10.0**log_value - 1.0e-8) * normalization / L_REF

    lut = GetColorTransferFunction(
        field, representation=display, separate=True
    )
    lut.ColorSpace = "RGB"
    lut.RGBPoints = [
        raw(-2.0), 1.0, 1.0, 1.0,
        raw(-1.5), 0.92, 0.92, 0.92,
        raw(-1.0), 0.65, 0.65, 0.65,
        raw(-0.5), 0.30, 0.30, 0.30,
        raw(0.0), 0.08, 0.08, 0.08,
        raw(1.5), 0.0, 0.0, 0.0,
    ]
    lut.UseLogScale = 1
    lut.RescaleTransferFunction(raw(-2.0), raw(1.5))
    GetOpacityTransferFunction(
        field, representation=display, separate=True
    ).RescaleTransferFunction(raw(-2.0), raw(1.5))
    return lut


def add_aircraft(case, time_value, view):
    source = reader(case, ["patch/c608"])
    source.UpdatePipeline(time=time_value)
    display = Show(source, view)
    display.Representation = "Surface"
    display.DiffuseColor = [0.08, 0.08, 0.08]
    display.AmbientColor = [0.08, 0.08, 0.08]
    return source


def add_lines(view):
    colors = (
        (0.0, 0.45, 0.70),
        (0.0, 0.62, 0.45),
        (0.90, 0.62, 0.0),
        (0.84, 0.37, 0.0),
        (0.80, 0.47, 0.65),
        (0.15, 0.15, 0.15),
    )
    sources = []
    for (start, end), color in zip(RADIAL_LINES, colors):
        source = Line()
        source.Point1 = list(start)
        source.Point2 = list(end)
        source.Resolution = 1
        display = Show(source, view)
        display.DiffuseColor = list(color)
        display.AmbientColor = list(color)
        display.LineWidth = 2.0
        sources.append(source)
    return sources


def update_metadata(path, case, time_value, field, view_mode, output):
    prior = json.loads(path.read_text()) if path.exists() else {}
    prior_outputs = prior.get("outputs", []) if prior.get("time_s") == time_value else []
    prior_fields = prior.get("fields", []) if prior.get("time_s") == time_value else []
    prior_views = prior.get("view_modes", []) if prior.get("time_s") == time_value else []
    payload = {
        **prior,
        "case": str(case),
        "time_s": time_value,
        "p_inf_Pa": P_INF,
        "gradient_source": "OpenFOAM finite-volume gradPMag/gradRhoMag fields",
        "pressure_gradient_definition": "log10(L_ref*mag(grad(delta_p_over_p_inf)) + 1e-8)",
        "schlieren_definition": "log10(L_ref*mag(grad(rho))/rho_inf + 1e-8)",
        "shock_line_log_range": [-2.0, 1.5],
        "slice_y_m": SLICE_Y,
        "fields": sorted(set(prior_fields + [field])),
        "view_modes": sorted(set(prior_views + [view_mode])),
        "outputs": sorted(set(prior_outputs + [str(output)])),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    args = parse_args()
    args.case = args.case.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_field, normalization, scalar_title = FIELDS[args.field]

    internal = reader(args.case, ["internalMesh"], [source_field])
    internal.UpdatePipeline(time=args.time)
    if source_field not in array_names(internal, "POINTS"):
        raise RuntimeError(f"missing point array {source_field}")

    merged = MergeBlocks(Input=internal)
    merged.MergePoints = 1
    merged.UpdatePipeline(time=args.time)
    merged.UpdatePipelineInformation()
    if source_field not in array_names(merged, "POINTS"):
        raise RuntimeError(f"merged mesh did not retain {source_field}")

    copied = PythonCalculator(Input=merged)
    copied.ArrayAssociation = "Point Data"
    copied.ArrayName = args.field
    copied.Expression = f"inputs[0].PointData['{source_field}']"
    copied.UpdatePipeline(time=args.time)
    if args.field not in array_names(copied, "POINTS"):
        raise RuntimeError(f"Calculator did not produce {args.field}")

    plane = Slice(Input=copied)
    plane.SliceType = "Plane"
    plane.SliceType.Origin = [0.0, SLICE_Y, 0.0]
    plane.SliceType.Normal = [0.0, 1.0, 0.0]
    plane.UpdatePipeline(time=args.time)
    if args.field not in array_names(plane, "POINTS"):
        raise RuntimeError(f"slice did not retain {args.field}")

    data_dir = args.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    plane_path = data_dir / f"c608_{args.field}_slice_t_{args.time:g}.vtp"
    SaveData(
        str(plane_path),
        proxy=plane,
        PointDataArrays=[args.field],
    )
    flat_plane = XMLPolyDataReader(FileName=[str(plane_path)])
    flat_plane.PointArrayStatus = [args.field]
    flat_plane.UpdatePipeline()
    if args.field not in array_names(flat_plane, "POINTS"):
        raise RuntimeError(f"VTP plane did not retain {args.field}")

    view = CreateView("RenderView")
    view.ViewSize = [3840, 2160]
    view.Background = [1.0, 1.0, 1.0]
    view.UseColorPaletteForBackground = 0
    view.OrientationAxesVisibility = 0
    view.CameraParallelProjection = 1

    display = Show(flat_plane, view)
    display.Representation = "Surface"
    display.UseSeparateColorMap = 1
    ColorBy(display, ("POINTS", args.field))
    display.LookupTable = configure_lut(args.field, normalization, display)
    display.SetScalarBarVisibility(view, True)
    scalar_bar = GetScalarBar(display.LookupTable, view)
    scalar_bar.Title = scalar_title

    aircraft = add_aircraft(args.case, args.time, view)
    overlays = add_lines(view) if args.field == "log_pressure_gradient" else []
    title = Text()
    title.Text = (
        f"C608 rhoCentralFoam + SA, t={args.time:g} s | "
        + (
            "shock lines: log10(L |grad(delta p / p_inf)|)"
            if args.field == "log_pressure_gradient"
            else "numerical schlieren: log10(L |grad rho| / rho_inf)"
        )
    )
    title_display = Show(title, view)
    title_display.Color = [0.06, 0.06, 0.06]
    title_display.FontSize = 28
    title_display.WindowLocation = "Upper Center"
    configure_camera(view, args.view_mode)
    UpdatePipeline(time=args.time)

    output = args.output_dir / f"c608_{args.field}_{args.view_mode}.png"
    SaveScreenshot(str(output), view, ImageResolution=[3840, 2160], CompressionLevel="2")
    update_metadata(
        args.output_dir / "render_metadata.json",
        args.case,
        args.time,
        args.field,
        args.view_mode,
        output,
    )

    Delete(title)
    for overlay in reversed(overlays):
        Delete(overlay)
    Delete(aircraft)
    Delete(flat_plane)
    Delete(plane)
    Delete(copied)
    Delete(merged)
    Delete(internal)
    Delete(view)


if __name__ == "__main__":
    main()
