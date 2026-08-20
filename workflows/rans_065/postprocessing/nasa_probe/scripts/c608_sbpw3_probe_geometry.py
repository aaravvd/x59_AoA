#!/usr/bin/env python3
"""Geometry and file-format helpers for the NASA SBPW-3 C608 probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


INCH_TO_M = 0.0254
L_REF_IN = 1080.0
L_REF_M = L_REF_IN * INCH_TO_M
MACH_INF = 1.4
R_OVER_L = 3.0
RADIUS_IN = R_OVER_L * L_REF_IN
RADIUS_M = RADIUS_IN * INCH_TO_M

# Axial range used for the C608 R/L=3 extraction in the NASA LAVA study.
X_START_IN = 2959.0
X_END_IN = 5011.0
X_START_M = X_START_IN * INCH_TO_M
X_END_M = X_END_IN * INCH_TO_M
MACH_SHIFT_OVER_L = R_OVER_L * math.sqrt(MACH_INF**2 - 1.0)
MACH_SHIFT_IN = MACH_SHIFT_OVER_L * L_REF_IN

P_INF_DEFAULT_PA = 10520.0
NASA_AZIMUTHS_DEG = tuple(range(0, 181, 2))
NASA_TEMPLATE_URL = (
    "https://lbpw-ftp.larc.nasa.gov/sbpw3/c608/data-submittal/"
    "c608-near-LastName-CaseName.dat"
)
NASA_TEST_CASE_URL = (
    "https://lbpw.larc.nasa.gov/sbpw3/c608-low-boom-flight-demonstrator-test-case/"
)
NASA_LAVA_PAPER_URL = (
    "https://ntrs.nasa.gov/api/citations/20205010920/downloads/"
    "LAVA_SBPW3_AIAA_SciTech2021_v4.pdf"
)


@dataclass(frozen=True)
class ProbeLine:
    line_id: str
    phi_deg: int
    r_over_L: float
    x_start_m: float
    x_end_m: float
    y_m: float
    z_m: float

    @property
    def start_m(self) -> tuple[float, float, float]:
        return (self.x_start_m, self.y_m, self.z_m)

    @property
    def end_m(self) -> tuple[float, float, float]:
        return (self.x_end_m, self.y_m, self.z_m)

    def to_dict(self) -> dict:
        result = asdict(self)
        result.update(
            {
                "x_start_in": self.x_start_m / INCH_TO_M,
                "x_end_in": self.x_end_m / INCH_TO_M,
                "y_in": self.y_m / INCH_TO_M,
                "z_in": self.z_m / INCH_TO_M,
                "x_start_over_L_physical": self.x_start_m / L_REF_M,
                "x_end_over_L_physical": self.x_end_m / L_REF_M,
                "x_start_over_L_equivalent": (
                    self.x_start_m / L_REF_M - MACH_SHIFT_OVER_L
                ),
                "x_end_over_L_equivalent": (
                    self.x_end_m / L_REF_M - MACH_SHIFT_OVER_L
                ),
            }
        )
        return result


def _validate_phi(phi_deg: int) -> None:
    if phi_deg not in NASA_AZIMUTHS_DEG:
        raise ValueError(
            f"phi={phi_deg} is not an official SBPW-3 azimuth; expected 0:2:180 degrees"
        )


def make_probe_line(
    phi_deg: int,
    x_start_in: float = X_START_IN,
    x_end_in: float = X_END_IN,
) -> ProbeLine:
    """Return one R/L=3 probe using the NASA nose-axis convention."""
    _validate_phi(phi_deg)
    phi_rad = math.radians(phi_deg)
    y_in = -RADIUS_IN * math.sin(phi_rad)
    z_in = -RADIUS_IN * math.cos(phi_rad)

    # NASA offsets the two symmetry-plane entries by 0.001 inch.
    if phi_deg in (0, 180):
        y_in = -0.001

    return ProbeLine(
        line_id=f"r3_phi{phi_deg:03d}",
        phi_deg=phi_deg,
        r_over_L=R_OVER_L,
        x_start_m=x_start_in * INCH_TO_M,
        x_end_m=x_end_in * INCH_TO_M,
        y_m=y_in * INCH_TO_M,
        z_m=z_in * INCH_TO_M,
    )


def make_probe_lines(azimuths: tuple[int, ...] = NASA_AZIMUTHS_DEG) -> list[ProbeLine]:
    return [make_probe_line(phi_deg) for phi_deg in azimuths]


def required_bounds(lines: list[ProbeLine]) -> tuple[float, float, float, float, float, float]:
    points = [point for line in lines for point in (line.start_m, line.end_m)]
    return (
        min(point[0] for point in points),
        max(point[0] for point in points),
        min(point[1] for point in points),
        max(point[1] for point in points),
        min(point[2] for point in points),
        max(point[2] for point in points),
    )


def point_within_bounds(
    point: tuple[float, float, float],
    bounds: tuple[float, float, float, float, float, float],
    tolerance_m: float = 1.0e-6,
) -> bool:
    return all(
        (
            bounds[0] - tolerance_m <= point[0] <= bounds[1] + tolerance_m,
            bounds[2] - tolerance_m <= point[1] <= bounds[3] + tolerance_m,
            bounds[4] - tolerance_m <= point[2] <= bounds[5] + tolerance_m,
        )
    )


def domain_preflight(
    lines: list[ProbeLine],
    domain_bounds_m: tuple[float, float, float, float, float, float],
) -> dict:
    outside = []
    for line in lines:
        missing_endpoints = []
        if not point_within_bounds(line.start_m, domain_bounds_m):
            missing_endpoints.append("start")
        if not point_within_bounds(line.end_m, domain_bounds_m):
            missing_endpoints.append("end")
        if missing_endpoints:
            outside.append(
                {
                    "line_id": line.line_id,
                    "phi_deg": line.phi_deg,
                    "outside_endpoints": missing_endpoints,
                    "start_m": line.start_m,
                    "end_m": line.end_m,
                }
            )

    return {
        "compatible": not outside,
        "domain_bounds_m": domain_bounds_m,
        "required_probe_bounds_m": required_bounds(lines),
        "requested_line_count": len(lines),
        "outside_line_count": len(outside),
        "outside_lines": outside,
    }


def metadata(lines: list[ProbeLine]) -> dict:
    return {
        "standard": "NASA Third Sonic Boom Prediction Workshop C608 near-field format",
        "reference_length_in": L_REF_IN,
        "reference_length_m": L_REF_M,
        "mach_inf": MACH_INF,
        "radius_over_L": R_OVER_L,
        "radius_in": RADIUS_IN,
        "radius_m": RADIUS_M,
        "azimuth_definition": "phi=0 below aircraft; y=-R*sin(phi), z=-R*cos(phi)",
        "azimuths_deg": [line.phi_deg for line in lines],
        "axial_range_source": "NASA LAVA C608 R/L=3 extraction range",
        "x_start_in": X_START_IN,
        "x_end_in": X_END_IN,
        "x_start_over_L_physical": X_START_IN / L_REF_IN,
        "x_end_over_L_physical": X_END_IN / L_REF_IN,
        "mach_shift_over_L": MACH_SHIFT_OVER_L,
        "x_start_over_L_equivalent": X_START_IN / L_REF_IN - MACH_SHIFT_OVER_L,
        "x_end_over_L_equivalent": X_END_IN / L_REF_IN - MACH_SHIFT_OVER_L,
        "nasa_template_url": NASA_TEMPLATE_URL,
        "nasa_test_case_url": NASA_TEST_CASE_URL,
        "nasa_lava_paper_url": NASA_LAVA_PAPER_URL,
        "lines": [line.to_dict() for line in lines],
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
