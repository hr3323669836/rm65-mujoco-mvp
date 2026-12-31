import json
import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import tempfile
import unittest
import numpy as np

from rm65_mvp.gomoku_pipeline import list_reachable_gomoku_coords
from rm65_mvp.interactive_gui import BoardMapRenderer
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import GomokuStoneDetection, GomokuWorkspaceDetectionResult
from rm65_mvp.sorting_pipeline import chessboard_coord_to_world_xy
from scripts.run_gomoku_demo import build_gomoku_summary, main as gomoku_main
from scripts.run_sorting_demo import _parse_args as parse_sorting_args


class TestGomokuCLIAndGUI(unittest.TestCase):
    def test_board_map_renderer_dispenser_hit_test_and_gomoku_render(self):
        kin_mag = ArmKinematics(tool_mode="electromagnet")
        reachable = list_reachable_gomoku_coords(kin_mag)
        renderer = BoardMapRenderer(width=520, height=620, reachable_coords=reachable)

        # Dispenser hit-test returns ("dispenser", "DISPENSER")
        x0, y0, x1, y1 = renderer._dispenser_rect()
        self.assertEqual(
            renderer.hit_test(int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))),
            ("dispenser", "DISPENSER"),
        )

        # Render Gomoku scan with black dispenser stone + adjacent black/white board stones
        disp_det = GomokuStoneDetection(
            color="black",
            xy_world=np.array([0.290, 0.233]),
            xy_apparent=np.array([0.290, 0.233]),
            pixel_uv=(480.0, 62.0),
            zone="dispenser",
            board_coord=None,
        )
        h8_xy = np.array(chessboard_coord_to_world_xy("H8"))
        i8_xy = np.array(chessboard_coord_to_world_xy("I8"))
        g_scan = GomokuWorkspaceDetectionResult(
            ok=True,
            reason="ok",
            dispenser_stone=disp_det,
            board_stones=[
                GomokuStoneDetection("black", h8_xy, h8_xy, (480.0, 295.0), "board", "H8"),
                GomokuStoneDetection("white", i8_xy, i8_xy, (480.0, 323.0), "board", "I8"),
            ],
            detected_marker_ids=[0, 1, 2, 3],
            annotated_bgr=np.zeros((720, 960, 3), dtype=np.uint8),
        )
        img = renderer.render(g_scan, selected_color="black", selected_target="H9", work_mode="gomoku")
        self.assertEqual(img.size, (520, 620))
        self.assertEqual(img.mode, "RGB")

    def test_build_gomoku_summary_strict_json_and_sorting_cli_mode_flag(self):
        empty = build_gomoku_summary(episodes=0, successes=0, records=[])
        dumped = json.dumps(empty, allow_nan=False)
        self.assertIn('"success_rate": 0.0', dumped)
        self.assertIsNone(empty["mean_localization_error_mm"])
        self.assertIsNone(empty["mean_placement_error_mm"])

        args_default = parse_sorting_args([])
        self.assertEqual(args_default.mode, "sorting")
        args_gomoku = parse_sorting_args(["--mode", "gomoku", "--interactive"])
        self.assertEqual(args_gomoku.mode, "gomoku")
        self.assertTrue(args_gomoku.interactive)

    def test_gomoku_cli_headless_single_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "gomoku_out"
            rc = gomoku_main(
                [
                    "--headless",
                    "--episodes",
                    "1",
                    "--moves",
                    "H8,H9",
                    "--dispenser-color",
                    "black",
                    "--seed",
                    "7",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary_path = out_dir / "gomoku_summary.json"
            self.assertTrue(summary_path.exists())
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(data["episodes"], 1)
            self.assertEqual(data["successes"], 1)
            self.assertEqual(len(data["records"][0]["moves"]), 2)
            self.assertTrue(data["records"][0]["dispenser_auto_refreshed"])
            self.assertLessEqual(data["mean_placement_error_mm"], 5.0)
            self.assertTrue((out_dir / "gomoku_ep_00_detection.png").exists())
            self.assertTrue((out_dir / "gomoku_ep_00_after_place.png").exists())


if __name__ == "__main__":
    unittest.main()
