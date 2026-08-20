#!/usr/bin/env pvpython
"""Render C608 pressure and numerical-schlieren symmetry-plane views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paraview.simple import (
    Calculator,
    ColorBy,
    Contour,
    Delete,
    GetColorTransferFunction,
    GetOpacityTransferFunction,
    GetScalarBar,
    Gradient,
    Hide,
    Line,
    OpenFOAMReader,
    SaveScreenshot,
    Show,
    Slice,
    Text,
    UpdatePipeline,
    CreateView,
)


P_INF = 10520.0
L_REF_M = 27.432
SLICE_Y_M = -0.02
SAMPLING_LINE_PHYSICAL_Y_M = -2.54e-05
SAMPLING_LINE_DISPLAY_Y_M = -0.021
FIELDS = ("delta_p_over_p_inf", "log_pressure_gradient", "log_density_gradient")
VIEW_MODES = ("full_domain", "near_field_overview", "aircraft_zoom")
RADIAL_LINES = (
    ((-2.786907044, -2.54e-05, -2.7432), (49.333892956, -2.54e-05, -2.7432)),
    ((1.244757114, -2.54e-05, -6.858), (53.365557114, -2.54e-05, -6.858)),
    ((7.964197376, -2.54e-05, -13.716), (60.084997376, -2.54e-05, -13.716)),
    ((21.403077901, -2.54e-05, -27.432), (73.523877901, -2.54e-05, -27.432)),
    ((48.280838950, -2.54e-05, -54.864), (100.401638950, -2.54e-05, -54.864)),
    ((75.1586, -2.54e-05, -82.296), (127.2794, -2.54e-05, -82.296)),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--time", default="latest")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=FIELDS)
    parser.add_argument("--view-modes", nargs="+", choices=VIEW_MODES, default=VIEW_MODES)
    return parser.parse_args()


def reader_for(case_path: Path, regions):
    marker = next(
        (case_path / name for name in ("case.foam", "case.Foam", "case.OpenFOAM") if (case_path / name).exists()),
        case_path / "case.foam",
    )
    marker.touch(exist_ok=True)
    reader = OpenFOAMReader(FileName=str(marker))
    reader.MeshRegions = list(regions)
    reader.UpdatePipelineInformation()
    for prop, value in (
        ("CellArrays", ["p", "rho", "Ma", "T", "U", "nuTilda", "nut", "gradPMag", "gradRhoMag"]),
        ("PointArrays", ["p", "rho", "Ma", "T", "U", "nuTilda", "nut", "gradPMag", "gradRhoMag"]),
        ("SkipZeroTime", 0),
    ):
        try:
            setattr(reader, prop, value)
        except Exception:
            pass
    reader.UpdatePipelineInformation()
    return reader


def select_time(reader, requested: str) -> float:
    times = sorted(float(value) for value in getattr(reader, "TimestepValues", []))
    if not times:
        raise RuntimeError("No reconstructed OpenFOAM times are available")
    if requested == "latest":
        return times[-1]
    target = float(requested)
    return min(times, key=lambda value: abs(value - target))


def make_view(background=(1.0, 1.0, 1.0)):
    view = CreateView("RenderView")
    view.ViewSize = [3840, 2160]
    view.Background = background
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.CameraParallelProjection = 1
    return view


def add_title(view, text: str, color):
    source = Text()
    source.Text = text
    display = Show(source, view)
    display.Color = color
    display.FontSize = 28
    display.WindowLocation = "Upper Center"
    return source


def add_aircraft(case_path: Path, time_value: float, view, color):
    reader = reader_for(case_path, ["patch/c608"])
    reader.UpdatePipeline(time=time_value)
    display = Show(reader, view)
    ColorBy(display, None)
    display.Representation = "Surface"
    display.DiffuseColor = color
    display.AmbientColor = color
    return reader


def configure_camera(view, mode: str):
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


def add_sampling_lines(view, sources):
    colors = (
        (0.0, 0.45, 0.70),
        (0.0, 0.62, 0.45),
        (0.90, 0.62, 0.0),
        (0.84, 0.37, 0.0),
        (0.80, 0.47, 0.65),
        (0.15, 0.15, 0.15),
    )
    for (start, end), color in zip(RADIAL_LINES, colors):
        line = Line()
        line.Point1 = [start[0], SAMPLING_LINE_DISPLAY_Y_M, start[2]]
        line.Point2 = [end[0], SAMPLING_LINE_DISPLAY_Y_M, end[2]]
        line.Resolution = 1
        display = Show(line, view)
        display.DiffuseColor = color
        display.AmbientColor = color
        display.LineWidth = 2.0
        sources.append(line)


def set_delta_p_lut(field: str):
    lut = GetColorTransferFunction(field)
    lut.ColorSpace = "RGB"
    lut.RGBPoints = [
        -0.012, 0.050, 0.180, 0.650,
        0.0, 1.0, 1.0, 1.0,
        0.012, 0.720, 0.040, 0.050,
    ]
    lut.RescaleTransferFunction(-0.012, 0.012)
    GetOpacityTransferFunction(field).RescaleTransferFunction(-0.012, 0.012)
    return lut


def set_shock_line_lut(field: str, normalization: float):
    def raw_value(log_value):
        return (10.0**log_value - 1.0e-8) * normalization / L_REF_M

    lut = GetColorTransferFunction(field)
    lut.ColorSpace = "RGB"
    lut.RGBPoints = [
        raw_value(-2.0), 1.0, 1.0, 1.0,
        raw_value(-1.5), 0.92, 0.92, 0.92,
        raw_value(-1.0), 0.65, 0.65, 0.65,
        raw_value(-0.5), 0.30, 0.30, 0.30,
        raw_value(0.0), 0.08, 0.08, 0.08,
        raw_value(1.5), 0.0, 0.0, 0.0,
    ]
    lut.UseLogScale = 1
    lut.RescaleTransferFunction(raw_value(-2.0), raw_value(1.5))
    GetOpacityTransferFunction(field).RescaleTransferFunction(
        raw_value(-2.0), raw_value(1.5)
    )
    return lut


def render_field(case_path, time_value, output_dir, field, view_mode):
    internal = reader_for(case_path, ["internalMesh"])
    internal.UpdatePipeline(time=time_value)
    sources = [internal]

    required_input = {
        "delta_p_over_p_inf": "p",
        "log_pressure_gradient": "gradPMag",
        "log_density_gradient": "gradRhoMag",
    }[field]
    point_info = internal.GetPointDataInformation()
    available = {
        point_info.GetArray(index).GetName()
        for index in range(point_info.GetNumberOfArrays())
    }
    if required_input not in available:
        raise RuntimeError(
            f"required point array {required_input!r} is unavailable; found {sorted(available)}"
        )

    calc = Calculator(Input=internal)
    calc.AttributeType = "Point Data"
    calc.ResultArrayName = field
    if field == "delta_p_over_p_inf":
        calc.Function = f"(p-{P_INF})/{P_INF}"
        gradient_normalization = None
    elif field == "log_pressure_gradient":
        calc.Function = "gradPMag"
        gradient_normalization = P_INF
    else:
        calc.Function = "gradRhoMag"
        gradient_normalization = 0.1691607
    calc.UpdatePipeline(time=time_value)
    sources.append(calc)
    field_source = calc
    color_field = field
    color_association = "POINTS"

    background = (1.0, 1.0, 1.0)
    aircraft_color = (0.12, 0.12, 0.12)
    title_color = (0.06, 0.06, 0.06)

    plane = Slice(Input=field_source)
    plane.SliceType = "Plane"
    plane.SliceType.Origin = [0.0, SLICE_Y_M, 0.0]
    plane.SliceType.Normal = [0.0, 1.0, 0.0]
    plane.UpdatePipeline(time=time_value)
    sources.append(plane)
    display_source = plane

    view = make_view(background)
    display = Show(display_source, view)
    display.Representation = "Surface"
    ColorBy(display, (color_association, color_field))
    if field == "delta_p_over_p_inf":
        display.LookupTable = set_delta_p_lut(field)
        title = "delta p / p_inf with isocontours"
        contour = Contour(Input=display_source)
        contour.ContourBy = ["POINTS", field]
        contour.Isosurfaces = [-0.010, -0.006, -0.003, -0.001, 0.001, 0.003, 0.006, 0.010]
        contour.UpdatePipeline(time=time_value)
        sources.append(contour)
        contour_display = Show(contour, view)
        ColorBy(contour_display, None)
        contour_display.DiffuseColor = [0.05, 0.05, 0.05]
        contour_display.AmbientColor = [0.05, 0.05, 0.05]
        contour_display.LineWidth = 2.0
    elif field == "log_pressure_gradient":
        display.LookupTable = set_shock_line_lut(
            color_field, gradient_normalization
        )
        title = "shock lines: log10(L |grad(delta p / p_inf)|)"
        scalar_bar_title = "L |grad(delta p / p_inf)|"
    else:
        display.LookupTable = set_shock_line_lut(
            color_field, gradient_normalization
        )
        title = "numerical schlieren: log10(L |grad rho| / rho_inf)"
        scalar_bar_title = "L |grad rho| / rho_inf"
    display.SetScalarBarVisibility(view, True)
    if field != "delta_p_over_p_inf":
        scalar_bar = GetScalarBar(display.LookupTable, view)
        scalar_bar.Title = scalar_bar_title

    aircraft = add_aircraft(case_path, time_value, view, aircraft_color)
    if field == "log_pressure_gradient":
        add_sampling_lines(view, sources)
    title_source = add_title(view, f"C608 rhoCentralFoam + SA, t={time_value:g} s | {title}", title_color)
    configure_camera(view, view_mode)
    UpdatePipeline(time=time_value)

    output_path = output_dir / f"c608_{field}_{view_mode}.png"
    SaveScreenshot(str(output_path), view, ImageResolution=[3840, 2160], CompressionLevel="2")

    Delete(title_source)
    Delete(aircraft)
    for source in reversed(sources):
        Delete(source)
    Delete(view)
    return output_path


def render_patch_inventory(case_path, time_value, output_dir):
    view = make_view((1.0, 1.0, 1.0))
    sources = []
    patch_specs = (
        ("patch/c608", (0.10, 0.10, 0.10), "Surface", 1.0),
        ("patch/inlet", (0.00, 0.45, 0.70), "Wireframe", 0.30),
        ("patch/outlet", (0.84, 0.37, 0.00), "Wireframe", 0.30),
        ("patch/symmetry", (0.00, 0.62, 0.45), "Wireframe", 0.30),
        ("patch/farSide", (0.80, 0.47, 0.65), "Wireframe", 0.30),
        ("patch/bottom", (0.90, 0.62, 0.00), "Wireframe", 0.30),
        ("patch/top", (0.35, 0.35, 0.35), "Wireframe", 0.30),
    )
    for region, color, representation, opacity in patch_specs:
        reader = reader_for(case_path, [region])
        reader.UpdatePipeline(time=time_value)
        display = Show(reader, view)
        ColorBy(display, None)
        display.Representation = representation
        display.DiffuseColor = color
        display.AmbientColor = color
        display.Opacity = opacity
        sources.append(reader)

    title = add_title(
        view,
        "C608 patch inventory: one aircraft wall plus six domain patches",
        (0.06, 0.06, 0.06),
    )
    view.CameraPosition = [65.0, -330.0, 85.0]
    view.CameraFocalPoint = [65.0, -30.0, -25.0]
    view.CameraViewUp = [0.0, 0.2, 1.0]
    view.CameraParallelScale = 145.0
    UpdatePipeline(time=time_value)
    output = output_dir / "c608_patch_inventory.png"
    SaveScreenshot(str(output), view, ImageResolution=[3840, 2160], CompressionLevel="2")
    Delete(title)
    for source in reversed(sources):
        Delete(source)
    Delete(view)
    return output


def main():
    args = parse_args()
    args.case = args.case.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    probe_reader = reader_for(args.case, ["internalMesh"])
    time_value = select_time(probe_reader, args.time)
    Delete(probe_reader)

    outputs = []
    for field in args.fields:
        for view_mode in args.view_modes:
            outputs.append(render_field(args.case, time_value, args.output_dir, field, view_mode))
    outputs.append(render_patch_inventory(args.case, time_value, args.output_dir))

    metadata_path = args.output_dir / "render_metadata.json"
    prior = {}
    if metadata_path.exists():
        with metadata_path.open() as stream:
            prior = json.load(stream)

    prior_outputs = prior.get("outputs", []) if prior.get("time_s") == time_value else []
    prior_fields = prior.get("fields", []) if prior.get("time_s") == time_value else []
    prior_views = prior.get("view_modes", []) if prior.get("time_s") == time_value else []
    metadata = {
        "case": str(args.case),
        "time_s": time_value,
        "p_inf_Pa": P_INF,
        "schlieren_definition": "log10(L_ref*mag(grad(rho))/rho_inf + 1e-8)",
        "pressure_gradient_definition": "log10(L_ref*mag(grad(delta_p_over_p_inf)) + 1e-8)",
        "gradient_source": "OpenFOAM finite-volume gradP/gradRho and native gradPMag/gradRhoMag postProcess fields",
        "delta_p_over_p_inf_range": [-0.012, 0.012],
        "shock_line_range": [-2.0, 1.5],
        "slice_y_m": SLICE_Y_M,
        "sampling_line_physical_y_m": SAMPLING_LINE_PHYSICAL_Y_M,
        "sampling_line_display_y_m": SAMPLING_LINE_DISPLAY_Y_M,
        "sampling_line_display_offset_note": "display-only depth offset toward camera; physical x/z and sampled data are unchanged",
        "fields": sorted(set(prior_fields + list(args.fields))),
        "view_modes": sorted(set(prior_views + list(args.view_modes))),
        "outputs": sorted(set(prior_outputs + [str(path) for path in outputs])),
    }
    with metadata_path.open("w") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
