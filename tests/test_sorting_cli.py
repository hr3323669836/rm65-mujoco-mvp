import os
os.environ.setdefault("MUJOCO_GL", "egl")

import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_sorting_demo import build_sorting_summary, main


class TestSortingCLI(unittest.TestCase):
    def test_sorting_cli_headless_and_empty_summary_strict_json(self):
        empty = build_sorting_summary(
            episodes=1,
            successes=0,
            records=[
                {
                    "episode": 0,
                    "localization_errors_mm": {},
                    "placement_errors_mm": {},
                    "success": False,
                }
            ],
        )
        self.assertIsNone(empty["mean_localization_error_mm"])
        self.assertIsNone(empty["mean_placement_error_mm"])
        self.assertIn("null", json.dumps(empty, allow_nan=False))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "sorting_out"
            rc = main(
                [
                    "--headless",
                    "--episodes",
                    "10",
                    "--seed",
                    "42",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0, "10-episode randomized 3-color sorting acceptance failed")
            summary_path = out_dir / "sorting_summary.json"
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["episodes"], 10)
            self.assertGreaterEqual(summary["successes"], 9)
            self.assertLessEqual(summary["mean_localization_error_mm"], 3.0)
            self.assertLessEqual(summary["mean_placement_error_mm"], 10.0)
            self.assertTrue((out_dir / "sorting_ep_00_detection.png").exists())
            self.assertTrue((out_dir / "sorting_ep_00_after_place.png").exists())

            # Also verify explicit custom --order CLI flag works cleanly
            custom_dir = Path(tmpdir) / "custom_order_out"
            rc_custom = main(
                [
                    "--headless",
                    "--episodes",
                    "1",
                    "--seed",
                    "7",
                    "--order",
                    "yellow:H8,blue:D12",
                    "--output-dir",
                    str(custom_dir),
                ]
            )
            self.assertEqual(rc_custom, 0)
            custom_summary = json.loads(
                (custom_dir / "sorting_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(custom_summary["successes"], 1)


if __name__ == "__main__":
    unittest.main()
