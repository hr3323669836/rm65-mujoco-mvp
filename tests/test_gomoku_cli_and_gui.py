import json
import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
import numpy as np

from rm65_mvp.gomoku_pipeline import list_reachable_gomoku_coords
from rm65_mvp.interactive_gui import BoardMapRenderer, InteractiveSortingApp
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
        img = renderer.render(
            g_scan,
            selected_color="black",
            selected_target="H9",
            work_mode="gomoku",
            last_human_move="H8",
            last_ai_move="I8",
            winning_line=["H5", "H6", "H7", "H8", "H9"],
        )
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

    def test_gomoku_cli_vs_ai_headless_single_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "gomoku_vs_ai_out"
            rc = gomoku_main(
                [
                    "--headless",
                    "--vs-ai",
                    "--difficulty",
                    "hard",
                    "--episodes",
                    "1",
                    "--human-moves",
                    "H8,I9",
                    "--seed",
                    "42",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "gomoku_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["episodes"], 1)
            self.assertEqual(summary["successes"], 1)
            rec = summary["records"][0]
            self.assertEqual(len(rec["turns"]), 2)
            for t in rec["turns"]:
                self.assertIn("detected_human_move", t)
                self.assertIn("ai_move", t)
                self.assertLess(t["sim_turn_time_sec"], 30.0)
                self.assertLess(t["placement_error_mm"], 5.0)
            self.assertTrue(rec["dispenser_auto_refreshed"])

    def test_streamlined_gui_controls_and_press_hold_release_jog(self):
        try:
            app = InteractiveSortingApp(
                seed=42,
                enable_3d_viewer=False,
                realtime_viewer=False,
                initial_mode="gomoku",
            )
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display unavailable: {exc}")

        try:
            # Req 1: Gomoku mode keeps only human-vs-AI controls (no manual stone placement submode)
            for removed in ("gomoku_submode", "stone_black", "stone_white"):
                self.assertNotIn(removed, app._button_labels)
            self.assertFalse(hasattr(app, "_gomoku_submode"))
            for kept in ("human_black", "human_white", "diff_easy", "diff_medium", "diff_hard"):
                self.assertIn(kept, app._button_labels)

            app._on_new_ai_game("black")
            self.assertEqual(app._backend._dispenser_color, "white")
            dx0, dy0, dx1, dy1 = app._board_renderer._dispenser_rect()
            disp_event = type("Evt", (), {"x": int(round(0.5 * (dx0 + dx1))), "y": int(round(0.5 * (dy0 + dy1)))})()
            app._on_board_click(disp_event)
            self.assertEqual(app._selected_target, "DISPENSER")
            self.assertEqual(app._backend._dispenser_color, "white")

            # Req 2: Only 2 joint hold buttons (j_neg, j_pos) + 6 joint selector pills
            for j in range(6):
                self.assertNotIn(f"j_neg_{j}", app._button_labels)
                self.assertNotIn(f"j_pos_{j}", app._button_labels)
                self.assertIn(f"j_sel_{j}", app._button_labels)
            self.assertIn("j_neg", app._button_labels)
            self.assertIn("j_pos", app._button_labels)
            self.assertEqual(app.selected_joint, 0)

            # Select J2, hold j_pos for 4 ticks, then release and confirm immediate stop
            app._select_joint(1)
            self.assertEqual(app.selected_joint, 1)
            q_before = app._backend.get_joint_positions().copy()
            app._start_joint_jog(1.0)
            self.assertTrue(app._jog_active)
            for _ in range(6):
                time.sleep(0.01)
                app._root.update()
            q_moving = app._backend.get_joint_positions().copy()
            self.assertGreater(float(np.rad2deg(q_moving[1] - q_before[1])), 2.0)
            self.assertLess(abs(float(np.rad2deg(q_moving[0] - q_before[0]))), 0.4)

            app._stop_continuous_jog()
            self.assertFalse(app._jog_active)
            q_released = app._backend.get_joint_positions().copy()
            for _ in range(4):
                time.sleep(0.01)
                app._root.update()
            app._backend._step_physics(60)
            q_after_wait = app._backend.get_joint_positions().copy()
            self.assertLess(float(np.max(np.abs(q_after_wait - q_released))), 2e-3)

            # Hold Cartesian +X for 6 ticks, then release and confirm stop
            p_before = app.manual_controller.get_telemetry().tcp_pos.copy()
            app._start_cartesian_jog(1.0, 0.0, 0.0)
            self.assertTrue(app._jog_active)
            for _ in range(6):
                time.sleep(0.01)
                app._root.update()
            p_moved = app.manual_controller.get_telemetry().tcp_pos.copy()
            self.assertGreater(float(p_moved[0] - p_before[0]), 0.004)
            app._stop_continuous_jog()
            self.assertFalse(app._jog_active)
            p_released = app.manual_controller.get_telemetry().tcp_pos.copy()
            for _ in range(4):
                time.sleep(0.01)
                app._root.update()
            app._backend._step_physics(60)
            p_after_wait = app.manual_controller.get_telemetry().tcp_pos.copy()
            self.assertLess(float(np.linalg.norm(p_after_wait - p_released)), 0.001)

            # Req 3: Remove 姿态回正垂直
            self.assertNotIn("align_vert", app._button_labels)
            self.assertFalse(hasattr(app, "_on_align_vertical"))
            self.assertIn("move_above", app._button_labels)
            self.assertIn("move_overview", app._button_labels)

            # Req 4: Remove 微张 / 微合
            self.assertNotIn("grip_inc", app._button_labels)
            self.assertNotIn("grip_dec", app._button_labels)
            self.assertFalse(hasattr(app, "_on_gripper_step"))
            for kept in ("grip_open", "grip_box", "grip_close", "mag_on", "mag_off"):
                self.assertIn(kept, app._button_labels)

            # Req 5: Remove command input box & Run button
            self.assertFalse(hasattr(app, "_entry"))
            self.assertFalse(hasattr(app, "_command_var"))
            self.assertNotIn("run", app._button_labels)

            def _iter_widgets(widget):
                yield widget
                for child in widget.winfo_children():
                    yield from _iter_widgets(child)

            entry_widgets = [w for w in _iter_widgets(app._root) if isinstance(w, tk.Entry)]
            self.assertEqual(entry_widgets, [])

            # Switching to sorting mode keeps sorting controls and instant_toggle intact without Entry
            app.switch_mode("sorting")
            for kept in ("color_red", "to_box", "all_to_box", "instant_toggle"):
                self.assertIn(kept, app._button_labels)
            self.assertEqual([w for w in _iter_widgets(app._root) if isinstance(w, tk.Entry)], [])
        finally:
            app.close()


if __name__ == "__main__":
    unittest.main()
