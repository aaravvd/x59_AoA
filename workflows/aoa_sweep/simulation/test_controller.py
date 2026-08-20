#!/usr/bin/env python3
"""Non-CFD unit checks for the relaxed-skew mesh acceptance policy."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
SPEC = spec_from_file_location("recovery_controller", HERE / "run_c608_aoa.py")
assert SPEC and SPEC.loader
CONTROLLER = module_from_spec(SPEC)
SPEC.loader.exec_module(CONTROLLER)


class RelaxedSkewPolicyTests(unittest.TestCase):
    def test_publication_grid_is_zero_through_four_point_nine_five(self) -> None:
        angles = CONTROLLER.build_angle_grid()
        self.assertEqual(len(angles), 100)
        self.assertEqual(angles[0], 0.0)
        self.assertEqual(angles[-1], 4.95)

    def test_default_profile_uses_maintained_startup_and_final_diagnostics(self) -> None:
        self.assertTrue(CONTROLLER.STARTUP_RECOVERY_ENABLED)
        self.assertEqual(
            CONTROLLER.DIAGNOSTIC_TIMES_S,
            (0.8, 0.85, 0.9, 0.95, 1.0),
        )

    def test_strict_mesh_is_preserved_as_strict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = CONTROLLER.assess_relaxed_skew_mesh(
                Path(temporary), "Max skewness = 3.2 OK.\nMesh OK.\nEnd\n"
            )
        self.assertEqual(result["status"], "strict_mesh_ok")
        self.assertEqual(result["highly_skew_face_count"], 0)

    def test_skewness_only_failure_is_accepted_and_hashed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            skew_set = case / "constant/polyMesh/sets/skewFaces"
            skew_set.parent.mkdir(parents=True)
            skew_set.write_text("FoamFile{}\n5(1 2 3 4 5)\n")
            log = (
                "trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).\n"
                " ***Max skewness = 6.82446587, 5 highly skew faces detected "
                "which may impair the quality of the results\n"
                "  <<Writing 5 skew faces to set skewFaces\n"
                "Failed 1 mesh checks.\nEnd\n"
            )
            result = CONTROLLER.assess_relaxed_skew_mesh(case, log)
        self.assertEqual(result["status"], "accepted_skewness_only")
        self.assertEqual(result["highly_skew_face_count"], 5)
        self.assertAlmostEqual(result["max_skewness"], 6.82446587)
        self.assertEqual(len(result["skew_faces_set_sha256"]), 64)

    def test_non_skew_mesh_failure_remains_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(CONTROLLER.SweepError):
                CONTROLLER.assess_relaxed_skew_mesh(
                    Path(temporary),
                    "***Cells with negative volume detected\nFailed 1 mesh checks.\nEnd\n",
                )


if __name__ == "__main__":
    unittest.main()
