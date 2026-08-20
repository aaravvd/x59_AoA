#!/usr/bin/env python3

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
REFERENCE_DIR = Path(__file__).resolve().parents[1] / "reference"
sys.path.insert(0, str(SCRIPT_DIR))

from c608_sbpw3_probe_geometry import (  # noqa: E402
    INCH_TO_M,
    L_REF_M,
    MACH_SHIFT_OVER_L,
    NASA_AZIMUTHS_DEG,
    RADIUS_M,
    X_END_IN,
    X_START_IN,
    domain_preflight,
    make_probe_line,
    make_probe_lines,
)


class ProbeGeometryTest(unittest.TestCase):
    def test_reference_dimensions(self):
        self.assertAlmostEqual(L_REF_M, 27.432, places=12)
        self.assertAlmostEqual(RADIUS_M, 82.296, places=12)
        self.assertEqual(X_START_IN, 2959.0)
        self.assertEqual(X_END_IN, 5011.0)

    def test_full_workshop_azimuth_set(self):
        self.assertEqual(len(NASA_AZIMUTHS_DEG), 91)
        self.assertEqual(NASA_AZIMUTHS_DEG[0], 0)
        self.assertEqual(NASA_AZIMUTHS_DEG[-1], 180)

    def test_template_coordinates(self):
        phi_zero = make_probe_line(0)
        self.assertAlmostEqual(phi_zero.y_m / INCH_TO_M, -0.001, places=9)
        self.assertAlmostEqual(phi_zero.z_m / INCH_TO_M, -3240.0, places=6)

        phi_two = make_probe_line(2)
        self.assertAlmostEqual(phi_two.y_m / INCH_TO_M, -113.074369, places=6)
        self.assertAlmostEqual(phi_two.z_m / INCH_TO_M, -3238.026280, places=6)

        phi_ninety = make_probe_line(90)
        self.assertAlmostEqual(phi_ninety.y_m / INCH_TO_M, -3240.0, places=6)
        self.assertAlmostEqual(phi_ninety.z_m / INCH_TO_M, 0.0, places=6)

        phi_180 = make_probe_line(180)
        self.assertAlmostEqual(phi_180.y_m / INCH_TO_M, -0.001, places=9)
        self.assertAlmostEqual(phi_180.z_m / INCH_TO_M, 3240.0, places=6)

    def test_all_coordinates_match_nasa_location_table(self):
        rows = []
        location_file = REFERENCE_DIR / "c608-near-locations.txt"
        for text in location_file.read_text().splitlines():
            if not text.strip() or text.lstrip().startswith("#"):
                continue
            y_in, z_in, r_over_l, phi_deg = map(float, text.split())
            rows.append((int(phi_deg), y_in, z_in, r_over_l))

        self.assertEqual(len(rows), len(NASA_AZIMUTHS_DEG))
        for phi_deg, expected_y_in, expected_z_in, expected_r_over_l in rows:
            line = make_probe_line(phi_deg)
            self.assertEqual(line.r_over_L, expected_r_over_l)
            self.assertAlmostEqual(line.y_m / INCH_TO_M, expected_y_in, places=5)
            self.assertAlmostEqual(line.z_m / INCH_TO_M, expected_z_in, places=5)

    def test_lava_axial_range_maps_to_aircraft_length(self):
        start_equivalent = X_START_IN / 1080.0 - MACH_SHIFT_OVER_L
        end_equivalent = X_END_IN / 1080.0 - MACH_SHIFT_OVER_L
        self.assertAlmostEqual(start_equivalent, -0.2, delta=0.001)
        self.assertAlmostEqual(end_equivalent, 1.7, delta=0.001)

    def test_current_two_L_domain_is_rejected(self):
        current_bounds = (-28.6132, 114.4528, -57.2264, 0.0, -57.2264, 57.2264)
        report = domain_preflight(make_probe_lines(), current_bounds)
        self.assertFalse(report["compatible"])
        self.assertEqual(report["outside_line_count"], 91)

    def test_non_workshop_azimuth_is_rejected(self):
        with self.assertRaises(ValueError):
            make_probe_line(1)


if __name__ == "__main__":
    unittest.main()
