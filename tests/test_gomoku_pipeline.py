import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    DISPENSER_CENTER_XY,
    GOMOKU_SCENE_XML,
    Z_MAT,
)
from rm65_mvp.gomoku_pipeline import (
    GomokuPickPlaceRunner,
    InteractiveGomokuSession,
    is_stone_at_board_target,
    parse_gomoku_moves,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.sorting_pipeline import (
    InteractiveSortingSession,
    MultiColorSortingRunner,
    chessboard_coord_to_world_xy,
    parse_sorting_order,
)


class TestGomokuPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin_mag = ArmKinematics(tool_mode="electromagnet")
        cls.backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="electromagnet",
        )

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_parse_gomoku_moves_allows_adjacent_cells_and_rejects_invalid_or_unreachable(self):
        moves = parse_gomoku_moves(" h8 , H9,i8 ", self.kin_mag)
        self.assertEqual([m[0] for m in moves], ["H8", "H9", "I8"])

        for bad in ["", "H8,H8", "P8", "H16", "H1", "INVALID"]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                parse_gomoku_moves(bad, self.kin_mag)

    def test_mode_guard_blocks_gomoku_with_gripper_and_blocks_sorting_with_electromagnet(self):
        # Electromagnet mounted -> sorting runners MUST reject safely
        self.backend.switch_tool("electromagnet", park_first=False)
        sort_runner = MultiColorSortingRunner(self.backend, ArmKinematics(tool_mode="gripper"))
        sort_order = parse_sorting_order("red:H8")
        res_s1 = sort_runner.run_episode(sort_order)
        self.assertFalse(res_s1.success)
        self.assertEqual(res_s1.stage_reached, "WRONG_TOOL_MODE")

        sort_session = InteractiveSortingSession(self.backend, ArmKinematics(tool_mode="gripper"))
        res_s2 = sort_session.execute_spec("red:H8")
        self.assertFalse(res_s2.success)
        self.assertEqual(res_s2.stage_reached, "WRONG_TOOL_MODE")

        # Gripper mounted -> Gomoku runner and session MUST reject safely
        self.backend.switch_tool("gripper", park_first=False)
        g_runner = GomokuPickPlaceRunner(self.backend, self.kin_mag)
        res_g1 = g_runner.run_moves(["H8"])
        self.assertFalse(res_g1.success)
        self.assertEqual(res_g1.stage_reached, "WRONG_TOOL_MODE")

        g_session = InteractiveGomokuSession(self.backend, self.kin_mag)
        res_g2 = g_session.execute_moves("H8")
        self.assertFalse(res_g2.success)
        self.assertEqual(res_g2.stage_reached, "WRONG_TOOL_MODE")

    def test_sequential_adjacent_gomoku_pick_and_place_with_auto_refresh_and_occupancy_guard(self):
        self.backend.switch_tool("electromagnet", park_first=False)
        session = InteractiveGomokuSession(self.backend, kinematics=self.kin_mag)
        scan0 = session.reset_board(dispenser_color="black")
        self.assertTrue(scan0.ok, scan0.reason)
        self.assertIsNotNone(scan0.dispenser_stone)
        self.assertEqual(scan0.dispenser_stone.color, "black")

        # Place 3 adjacent stones sequentially from single auto-refreshing dispenser
        res = session.execute_moves("H8,H9,I8")
        self.assertTrue(res.success, res.reason)
        self.assertEqual(res.stage_reached, "COMPLETE")
        self.assertEqual(len(res.moves), 3)

        stones = self.backend.get_eval_gomoku_stones()["black"]
        for coord in ("H8", "H9", "I8"):
            tx, ty = chessboard_coord_to_world_xy(coord)
            matches = [
                (pos, z_up)
                for pos, z_up in stones
                if is_stone_at_board_target(pos, z_up, (tx, ty), xy_tol=0.005)
            ]
            self.assertEqual(len(matches), 1, f"Missing flat accurate stone at {coord}")

        # Verify a 4th black stone auto-refreshed inside the dispenser
        disp_matches = [
            pos
            for pos, _ in stones
            if np.hypot(pos[0] - DISPENSER_CENTER_XY[0], pos[1] - DISPENSER_CENTER_XY[1]) <= 0.025
            and pos[2] < 0.030
        ]
        self.assertEqual(len(disp_matches), 1, "Expected 4th stone auto-refreshed in dispenser")

        # Record H8 position before occupancy guard test
        tx_h8, ty_h8 = chessboard_coord_to_world_xy("H8")
        h8_before = next(
            pos for pos, _ in stones if np.hypot(pos[0] - tx_h8, pos[1] - ty_h8) < 0.010
        ).copy()

        # Attempt to place onto already occupied H8 -> must abort with OCCUPIED_CELL without disturbing H8
        res_occ = session.execute_moves("H8")
        self.assertFalse(res_occ.success)
        self.assertEqual(res_occ.stage_reached, "OCCUPIED_CELL")

        stones_after = self.backend.get_eval_gomoku_stones()["black"]
        h8_after = next(
            pos for pos, _ in stones_after if np.hypot(pos[0] - tx_h8, pos[1] - ty_h8) < 0.010
        )
        np.testing.assert_allclose(h8_after[:2], h8_before[:2], atol=0.002)
        self.assertAlmostEqual(float(h8_after[2]), Z_MAT + 0.0035, delta=0.0015)


if __name__ == "__main__":
    unittest.main()
