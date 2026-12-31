import time
import tracemalloc
import unittest
import numpy as np

from rm65_mvp.gomoku_ai import (
    BLACK,
    DIFFICULTY_LEVELS,
    EMPTY,
    GomokuAI,
    WHITE,
    check_gomoku_winner,
    coord_to_rc,
    detections_to_board_matrix,
    diff_human_move,
    rc_to_coord,
)


class TestGomokuAI(unittest.TestCase):
    def test_winner_detection_horizontal_vertical_and_diagonals(self):
        # Horizontal along Col H (row 4..8)
        b_h = np.zeros((15, 15), dtype=np.int8)
        for r in range(4, 9):
            b_h[7, r] = BLACK
        winner, line = check_gomoku_winner(b_h)
        self.assertEqual(winner, "black")
        self.assertEqual(len(line), 5)
        self.assertEqual(set(line), {"H5", "H6", "H7", "H8", "H9"})

        # Vertical along Row 8 (Col D..H)
        b_v = np.zeros((15, 15), dtype=np.int8)
        for c in range(3, 8):
            b_v[c, 7] = WHITE
        winner, line = check_gomoku_winner(b_v)
        self.assertEqual(winner, "white")
        self.assertEqual(set(line), {"D8", "E8", "F8", "G8", "H8"})

        # Main diagonal
        b_d1 = np.zeros((15, 15), dtype=np.int8)
        for k in range(5):
            b_d1[4 + k, 4 + k] = BLACK
        winner, line = check_gomoku_winner(b_d1)
        self.assertEqual(winner, "black")
        self.assertEqual(len(line), 5)

        # Anti-diagonal
        b_d2 = np.zeros((15, 15), dtype=np.int8)
        for k in range(5):
            b_d2[4 + k, 10 - k] = WHITE
        winner, line = check_gomoku_winner(b_d2)
        self.assertEqual(winner, "white")
        self.assertEqual(len(line), 5)

        # 4 in a row is NOT a win
        b_4 = np.zeros((15, 15), dtype=np.int8)
        for r in range(4, 8):
            b_4[7, r] = BLACK
        winner, line = check_gomoku_winner(b_4)
        self.assertIsNone(winner)
        self.assertEqual(line, [])

    def test_diff_human_move_valid_missing_extra_and_displaced(self):
        prev = detections_to_board_matrix({"H8": "black", "I8": "white"})

        # Valid single new black stone at H9
        curr_ok = detections_to_board_matrix({"H8": "black", "I8": "white", "H9": "black"})
        d_ok = diff_human_move(prev, curr_ok, "black")
        self.assertTrue(d_ok.ok, d_ok.reason)
        self.assertEqual(d_ok.new_human_coord, "H9")
        self.assertEqual(d_ok.displaced_coords, [])
        self.assertEqual(d_ok.extra_coords, [])

        # Missing new stone
        d_miss = diff_human_move(prev, prev.copy(), "black")
        self.assertFalse(d_miss.ok)
        self.assertIsNone(d_miss.new_human_coord)

        # Extra stone (2 new human stones at once)
        curr_extra = detections_to_board_matrix(
            {"H8": "black", "I8": "white", "H9": "black", "H10": "black"}
        )
        d_extra = diff_human_move(prev, curr_extra, "black")
        self.assertFalse(d_extra.ok)
        self.assertEqual(set(d_extra.extra_coords), {"H9", "H10"})

        # Displaced existing stone (I8 disappeared or changed color)
        curr_disp = detections_to_board_matrix({"H8": "black", "I9": "white", "H9": "black"})
        d_disp = diff_human_move(prev, curr_disp, "black")
        self.assertFalse(d_disp.ok)
        self.assertIn("I8", d_disp.displaced_coords)

        # Wrong color placed
        curr_wrong = detections_to_board_matrix({"H8": "black", "I8": "white", "H9": "white"})
        d_wrong = diff_human_move(prev, curr_wrong, "black")
        self.assertFalse(d_wrong.ok)

    def test_ai_blocks_immediate_four_gapped_four_open_three_and_takes_winning_five(self):
        ai = GomokuAI(difficulty="hard", time_budget_sec=0.35, seed=42)

        # 1. AI takes immediate winning 5-in-a-row even while opponent also has 4-in-a-row
        b_win = detections_to_board_matrix(
            {
                "H5": "white", "H6": "white", "H7": "white", "H8": "white",
                "D4": "black", "D5": "black", "D6": "black", "D7": "black",
            }
        )
        dec_win = ai.select_move(b_win, "white")
        self.assertIn(dec_win.coord, {"H4", "H9"})
        self.assertGreaterEqual(dec_win.win_prob, 0.99)

        # 2. AI blocks opponent straight 4-in-a-row (blocked on one end -> 1 winning cell)
        b_block4 = detections_to_board_matrix(
            {"H4": "white", "H5": "black", "H6": "black", "H7": "black", "H8": "black"}
        )
        dec_b4 = ai.select_move(b_block4, "white")
        self.assertEqual(dec_b4.coord, "H9")

        # 3. AI blocks opponent gapped four (XX.XX)
        b_gap4 = detections_to_board_matrix(
            {"H5": "black", "H6": "black", "H8": "black", "H9": "black"}
        )
        dec_gap = ai.select_move(b_gap4, "white")
        self.assertEqual(dec_gap.coord, "H7")

        # 4. AI blocks opponent open three (.XXX.)
        b_open3 = detections_to_board_matrix(
            {"H6": "black", "H7": "black", "H8": "black", "D4": "white", "E5": "white"}
        )
        dec_o3 = ai.select_move(b_open3, "white")
        self.assertIn(dec_o3.coord, {"H5", "H9"})

    def test_ai_strictly_respects_reachable_playable_coords_mask(self):
        # Only allow cells in rows 4..12, cols D..L; place opponent 4 near unreachable H1..H2
        playable = {
            rc_to_coord(c, r) for c in range(3, 12) for r in range(3, 12)
        }
        ai = GomokuAI(difficulty="hard", time_budget_sec=0.30, seed=42)
        b = detections_to_board_matrix(
            {"H1": "black", "H2": "black", "H3": "black", "H4": "black"}
        )
        dec = ai.select_move(b, "white", playable_coords=playable)
        self.assertIn(dec.coord, playable)
        self.assertEqual(dec.coord, "H5")

        # If winning move is outside playable set, AI must still pick a playable cell
        b2 = detections_to_board_matrix(
            {"H1": "white", "H2": "white", "H3": "white", "H4": "white", "H5": "black"}
        )
        dec2 = ai.select_move(b2, "white", playable_coords=playable)
        self.assertIn(dec2.coord, playable)

    def test_edge_board_memory_under_4mb_latency_under_500ms_and_hard_beats_easy(self):
        self.assertEqual(DIFFICULTY_LEVELS, ("easy", "medium", "hard"))
        tracemalloc.start()
        ai_hard = GomokuAI(difficulty="hard", time_budget_sec=0.35, max_tt_entries=16384, seed=42)
        ai_easy = GomokuAI(difficulty="easy", time_budget_sec=0.20, seed=7)

        # Mid-game cluttered position stress test
        mid = detections_to_board_matrix(
            {
                "H8": "black", "H9": "black", "I8": "white", "G7": "white",
                "I9": "black", "G9": "white", "F8": "black", "J7": "white",
                "I10": "black", "G10": "white", "H7": "black", "H10": "white",
                "F9": "black", "E8": "white", "J8": "black", "K7": "white",
            }
        )
        t0 = time.perf_counter()
        dec = ai_hard.select_move(mid, "black")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(mid[coord_to_rc(dec.coord)], EMPTY)
        self.assertLessEqual(elapsed_ms, 500.0, f"Hard AI too slow: {elapsed_ms:.1f} ms")
        self.assertLessEqual(peak_bytes, 4 * 1024 * 1024, f"Peak RAM exceeded 4 MB: {peak_bytes/1024/1024:.2f} MB")
        self.assertLessEqual(len(ai_hard._tt), 16384)

        # Quick head-to-head match: hard (black) vs easy (white) -> hard wins decisively
        hard_wins = 0
        for g_idx in range(2):
            board = np.zeros((15, 15), dtype=np.int8)
            h_ai = GomokuAI(difficulty="hard", time_budget_sec=0.18, seed=10 + g_idx)
            e_ai = GomokuAI(difficulty="easy", time_budget_sec=0.10, seed=20 + g_idx)
            turn = "black"
            winner = None
            for _ in range(60):
                dec_m = (h_ai if turn == "black" else e_ai).select_move(board, turn)
                c, r = coord_to_rc(dec_m.coord)
                board[c, r] = BLACK if turn == "black" else WHITE
                winner, _ = check_gomoku_winner(board)
                if winner is not None:
                    break
                turn = "white" if turn == "black" else "black"
            if winner == "black":
                hard_wins += 1
        self.assertEqual(hard_wins, 2, f"Expected hard to beat easy 2/2, got {hard_wins}/2")


if __name__ == "__main__":
    unittest.main()
