import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    DISPENSER_CENTER_XY,
    GOMOKU_OVERVIEW_TCP_POS,
    GOMOKU_SCENE_XML,
    R_DOWN,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import locate_gomoku_stones
from rm65_mvp.sorting_pipeline import chessboard_coord_to_world_xy


class TestGomokuPerception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics(tool_mode="electromagnet")
        cls.q_ov = cls.kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="electromagnet",
        )

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_locates_dispenser_stone_and_adjacent_black_white_board_stones_accurately(self):
        expected_board = {
            "H8": "black",
            "H9": "black",
            "A8": "black",
            "B8": "black",
            "I8": "white",
            "I9": "white",
            "D4": "white",
        }
        board_stones = [
            (color, chessboard_coord_to_world_xy(coord))
            for coord, color in expected_board.items()
        ]
        self.backend.reset_gomoku_scene(
            board_stones=board_stones,
            dispenser_color="black",
            keep_boxes=True,
            q_init=self.q_ov,
        )

        rgb = self.backend.capture_wrist_rgb()
        cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
        res = locate_gomoku_stones(rgb, cam_pos, cam_rot)

        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.detected_marker_ids, [0, 1, 2, 3])
        self.assertIsNotNone(res.dispenser_stone)
        self.assertEqual(res.dispenser_stone.color, "black")
        disp_err_mm = float(
            np.linalg.norm(res.dispenser_stone.xy_world - np.array(DISPENSER_CENTER_XY)) * 1000.0
        )
        self.assertLessEqual(disp_err_mm, 2.5, f"dispenser err={disp_err_mm:.2f} mm")

        detected_map = {det.board_coord: det for det in res.board_stones}
        self.assertEqual(
            set(detected_map.keys()),
            set(expected_board.keys()),
            f"Mismatch: detected={sorted(detected_map.keys())} expected={sorted(expected_board.keys())}",
        )
        for coord, exp_color in expected_board.items():
            det = detected_map[coord]
            self.assertEqual(det.color, exp_color)
            tx, ty = chessboard_coord_to_world_xy(coord)
            err_mm = float(np.hypot(det.xy_world[0] - tx, det.xy_world[1] - ty) * 1000.0)
            self.assertLessEqual(err_mm, 2.5, f"{coord} ({exp_color}) err={err_mm:.2f} mm")

    def test_empty_dispenser_and_white_dispenser_stone_detection(self):
        # 1. Empty dispenser case
        self.backend.reset_gomoku_scene(
            board_stones=[("white", chessboard_coord_to_world_xy("H8"))],
            dispenser_color="black",
            keep_boxes=True,
            q_init=self.q_ov,
        )
        # Disable auto-refresh and park active dispenser stone off-table
        self.backend._dispenser_enabled = False
        if self.backend._active_dispenser_stone is not None:
            col, idx = self.backend._active_dispenser_stone
            _, qadr, vadr, park_xyz = self.backend._stone_pools[col][idx]
            self.backend._data.qpos[qadr : qadr + 7] = np.array(
                [park_xyz[0], park_xyz[1], park_xyz[2], 1.0, 0.0, 0.0, 0.0]
            )
            self.backend._data.qvel[vadr : vadr + 6] = 0.0
            self.backend._active_dispenser_stone = None
            self.backend._step_physics(5)

        rgb = self.backend.capture_wrist_rgb()
        cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
        res_empty = locate_gomoku_stones(rgb, cam_pos, cam_rot)
        self.assertTrue(res_empty.ok, res_empty.reason)
        self.assertIsNone(res_empty.dispenser_stone)
        self.assertEqual([d.board_coord for d in res_empty.board_stones], ["H8"])

        # 2. White stone in dispenser case
        self.backend.set_dispenser_color("white", refresh_now=True)
        rgb2 = self.backend.capture_wrist_rgb()
        cam_pos2, cam_rot2 = self.backend.get_camera_pose_from_fk()
        res_white = locate_gomoku_stones(rgb2, cam_pos2, cam_rot2)
        self.assertTrue(res_white.ok, res_white.reason)
        self.assertIsNotNone(res_white.dispenser_stone)
        self.assertEqual(res_white.dispenser_stone.color, "white")
        disp_err_mm = float(
            np.linalg.norm(res_white.dispenser_stone.xy_world - np.array(DISPENSER_CENTER_XY)) * 1000.0
        )
        self.assertLessEqual(disp_err_mm, 2.5, f"white dispenser err={disp_err_mm:.2f} mm")


if __name__ == "__main__":
    unittest.main()
