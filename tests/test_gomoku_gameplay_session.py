import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    DISPENSER_CENTER_XY,
    GOMOKU_SCENE_XML,
    STONE_HEIGHT,
    STONE_POOL_PER_COLOR,
    Z_MAT,
)
from rm65_mvp.gomoku_ai import BLACK, WHITE, coord_to_rc
from rm65_mvp.gomoku_pipeline import InteractiveGomokuSession, is_stone_at_board_target
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.sorting_pipeline import chessboard_coord_to_world_xy
from scripts.build_assets import build_all_assets


class TestGomokuGameplaySession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_all_assets()
        cls.kin_mag = ArmKinematics(tool_mode="electromagnet")
        cls.backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="electromagnet",
        )

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_expanded_120_stone_pool_and_human_spawn_preserves_dispenser_stone(self):
        self.assertEqual(STONE_POOL_PER_COLOR, 60)
        self.backend.reset_gomoku_scene(dispenser_color="white", keep_boxes=True)
        stones0 = self.backend.get_eval_gomoku_stones()
        self.assertEqual(len(stones0["black"]), 60)
        self.assertEqual(len(stones0["white"]), 60)

        # Parked stones must rest stably on invisible off-table shelf (top at Z=0.005 m -> COM ~0.0085 m)
        parked_z = [pos[2] for pos, _ in stones0["black"]]
        self.assertGreater(min(parked_z), 0.007)
        self.assertLess(max(parked_z), 0.012)

        def disp_stones():
            out = []
            for color in ("black", "white"):
                for idx, (pos, _) in enumerate(self.backend.get_eval_gomoku_stones()[color]):
                    if (
                        np.hypot(pos[0] - DISPENSER_CENTER_XY[0], pos[1] - DISPENSER_CENTER_XY[1]) <= 0.025
                        and pos[2] < 0.030
                    ):
                        out.append((color, idx, pos))
            return out

        d_before = disp_stones()
        self.assertEqual(len(d_before), 1)
        self.assertEqual(d_before[0][0], "white")

        # Spawn a white human stone directly onto H8 (SAME color as active dispenser!) -> must NOT steal dispenser stone
        h8_xy = chessboard_coord_to_world_xy("H8")
        self.backend.spawn_human_gomoku_stone("white", h8_xy)
        d_after = disp_stones()
        self.assertEqual(len(d_after), 1)
        self.assertEqual(d_after[0][1], d_before[0][1])

        # Spawning on occupied intersection must raise ValueError
        with self.assertRaises(ValueError):
            self.backend.spawn_human_gomoku_stone("black", h8_xy)

    def test_zero_cheat_visual_diff_and_full_physical_ai_block_under_30s(self):
        session = InteractiveGomokuSession(self.backend, kinematics=self.kin_mag)
        # Human plays black; pre-populate a human 3-in-a-row threat so the 4th stone triggers immediate physical block!
        board_seed = [
            ("black", chessboard_coord_to_world_xy("H5")),
            ("black", chessboard_coord_to_world_xy("H6")),
            ("black", chessboard_coord_to_world_xy("H7")),
            ("white", chessboard_coord_to_world_xy("D4")),
        ]
        session.reset_board(dispenser_color="white", board_stones=board_seed)
        session._configure_match_state(human_color="black", difficulty="hard")

        t_start = float(self.backend._data.time)
        turn = session.play_human_stone_and_ai_reply("H8")
        sim_elapsed = float(self.backend._data.time) - t_start

        self.assertTrue(turn.ok, turn.reason)
        self.assertEqual(turn.detected_human_move, "H8")
        self.assertIsNotNone(turn.ai_decision)
        self.assertIn(turn.ai_decision.coord, {"H4", "H9"})
        self.assertLess(sim_elapsed, 30.0, f"Single turn took {sim_elapsed:.2f}s >= 30s protocol limit")

        # Verify physical white AI stone actually landed flat on the chosen blocking cell
        chosen = turn.ai_decision.coord
        tx, ty = chessboard_coord_to_world_xy(chosen)
        white_stones = self.backend.get_eval_gomoku_stones()["white"]
        matches = [
            (pos, z_up)
            for pos, z_up in white_stones
            if is_stone_at_board_target(pos, z_up, (tx, ty), xy_tol=0.005)
        ]
        self.assertEqual(len(matches), 1, f"AI stone was not physically placed on {chosen}")

        # Verify board state updated solely from vision matches H8 black and chosen blocking cell white
        self.assertEqual(int(session.known_board[coord_to_rc("H8")]), BLACK)
        self.assertEqual(int(session.known_board[coord_to_rc(chosen)]), WHITE)

    def test_ai_black_opening_and_five_in_a_row_win_termination(self):
        session = InteractiveGomokuSession(self.backend, kinematics=self.kin_mag)
        # Human plays white -> AI (black) automatically opens physically at H8!
        scan0 = session.start_new_game(human_color="white", difficulty="hard")
        self.assertTrue(scan0.ok, scan0.reason)
        self.assertEqual(session.human_color, "white")
        self.assertEqual(session.ai_color, "black")
        self.assertEqual(session.last_ai_decision.coord, "H8")
        self.assertEqual(int(session.known_board[coord_to_rc("H8")]), BLACK)

        # Verify human winning 5-in-a-row stops the game cleanly without AI replying
        board_seed = [
            ("black", chessboard_coord_to_world_xy("D5")),
            ("black", chessboard_coord_to_world_xy("D6")),
            ("black", chessboard_coord_to_world_xy("D7")),
            ("black", chessboard_coord_to_world_xy("D8")),
        ]
        session.reset_board(dispenser_color="white", board_stones=board_seed)
        session._configure_match_state(human_color="black", difficulty="hard")
        turn_win = session.play_human_stone_and_ai_reply("D9")
        self.assertTrue(turn_win.ok, turn_win.reason)
        self.assertTrue(turn_win.game_over)
        self.assertEqual(turn_win.winner, "black")
        self.assertEqual(len(turn_win.winning_line), 5)
        self.assertIsNone(turn_win.ai_decision)

        # Further click after game_over is safely rejected
        turn_after = session.play_human_stone_and_ai_reply("H8")
        self.assertFalse(turn_after.ok)


if __name__ == "__main__":
    unittest.main()
