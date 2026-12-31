"""Edge-lightweight Gomoku AI engine (pure Python + NumPy, < 4 MB RAM, <= 0.40 s/move)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any
import numpy as np

BOARD_SIZE: int = 15
_VALID_COLS: str = "ABCDEFGHIJKLMNO"

EMPTY: int = 0
BLACK: int = 1
WHITE: int = 2
COLOR_TO_STONE: dict[str, int] = {"black": BLACK, "white": WHITE}
STONE_TO_COLOR: dict[int, str] = {BLACK: "black", WHITE: "white"}

DIFFICULTY_LEVELS: tuple[str, ...] = ("easy", "medium", "hard")
DIFFICULTY_CN: dict[str, str] = {
    "easy": "入门",
    "medium": "进阶",
    "hard": "大师",
}

_DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1), (1, -1))
_POW3: tuple[int, ...] = tuple(3**k for k in range(9))

_KIND_OTHER: int = 0
_KIND_SLEEP3: int = 1
_KIND_LIVE3: int = 2
_KIND_RUSH4: int = 3
_KIND_LIVE4: int = 4
_KIND_FIVE: int = 5

_SCORE_FIVE: int = 1_000_000
_SCORE_LIVE4: int = 120_000
_SCORE_RUSH4: int = 18_000
_SCORE_LIVE3: int = 16_000
_SCORE_SLEEP3: int = 2_000
_SCORE_LIVE2: int = 1_100
_SCORE_SLEEP2: int = 220

_TT_EXACT: int = 0
_TT_LOWER: int = 1
_TT_UPPER: int = 2


def _classify_line9(c: list[int]) -> tuple[int, int]:
    """Classify a 9-cell window centered at index 4 (1=own, 0=empty, 2=opp/border)."""
    win_cells = 0
    win_mask = 0
    has_three = False
    has_two = False
    for s in range(5):
        w0, w1, w2, w3, w4 = c[s], c[s + 1], c[s + 2], c[s + 3], c[s + 4]
        if w0 == 2 or w1 == 2 or w2 == 2 or w3 == 2 or w4 == 2:
            continue
        cnt = w0 + w1 + w2 + w3 + w4
        if cnt == 5:
            return _SCORE_FIVE, _KIND_FIVE
        if cnt == 4:
            if w0 == 0:
                bit = 1 << s
                if not (win_mask & bit):
                    win_mask |= bit
                    win_cells += 1
            elif w1 == 0:
                bit = 1 << (s + 1)
                if not (win_mask & bit):
                    win_mask |= bit
                    win_cells += 1
            elif w2 == 0:
                bit = 1 << (s + 2)
                if not (win_mask & bit):
                    win_mask |= bit
                    win_cells += 1
            elif w3 == 0:
                bit = 1 << (s + 3)
                if not (win_mask & bit):
                    win_mask |= bit
                    win_cells += 1
            elif w4 == 0:
                bit = 1 << (s + 4)
                if not (win_mask & bit):
                    win_mask |= bit
                    win_cells += 1
        elif cnt == 3:
            has_three = True
        elif cnt == 2:
            has_two = True

    if win_cells >= 2:
        return _SCORE_LIVE4, _KIND_LIVE4
    if win_cells == 1:
        return _SCORE_RUSH4, _KIND_RUSH4
    if has_three:
        for s6 in range(4):
            if s6 <= 4 <= s6 + 5:
                if c[s6] == 0 and c[s6 + 5] == 0:
                    w = c[s6 : s6 + 6]
                    if 2 not in w and sum(w) == 3:
                        return _SCORE_LIVE3, _KIND_LIVE3
        return _SCORE_SLEEP3, _KIND_SLEEP3
    if has_two:
        for s6 in range(4):
            if s6 <= 4 <= s6 + 5:
                if c[s6] == 0 and c[s6 + 5] == 0:
                    w = c[s6 : s6 + 6]
                    if 2 not in w and sum(w) == 2:
                        return _SCORE_LIVE2, _KIND_OTHER
        return _SCORE_SLEEP2, _KIND_OTHER
    return 30, _KIND_OTHER


def _build_luts() -> tuple[np.ndarray, np.ndarray]:
    score_lut = np.zeros(19683, dtype=np.int32)
    kind_lut = np.zeros(19683, dtype=np.uint8)
    for code in range(19683):
        if (code // 81) % 3 != 1:
            continue
        tmp = code
        arr = [0] * 9
        for k in range(9):
            arr[k] = tmp % 3
            tmp //= 3
        sc, kd = _classify_line9(arr)
        score_lut[code] = sc
        kind_lut[code] = kd
    return score_lut, kind_lut


_SCORE_LUT, _KIND_LUT = _build_luts()
_SCORE_LUT_LIST: list[int] = _SCORE_LUT.tolist()
_KIND_LUT_LIST: list[int] = _KIND_LUT.tolist()

# Precomputed fixed Zobrist 64-bit hash keys (~5.4 KB)
_ZOBRIST_RNG = np.random.default_rng(20261231)
_ZOBRIST: list[list[list[int]]] = [
    [
        [int(x) for x in _ZOBRIST_RNG.integers(0, (1 << 63) - 1, size=2, dtype=np.int64)]
        for _ in range(BOARD_SIZE)
    ]
    for _ in range(BOARD_SIZE)
]


def coord_to_rc(coord: str) -> tuple[int, int]:
    """Convert chessboard label ('A1'..'O15') to (col_idx, row_idx) in 0..14."""
    token = coord.strip().upper()
    if len(token) < 2 or len(token) > 3:
        raise ValueError(f"Invalid chessboard coordinate {coord!r}")
    col_ch = token[0]
    row_str = token[1:]
    if col_ch not in _VALID_COLS or not row_str.isdigit():
        raise ValueError(f"Invalid chessboard coordinate {coord!r}")
    row_num = int(row_str)
    if not (1 <= row_num <= BOARD_SIZE):
        raise ValueError(f"Row {row_num} out of 1..15 range in {coord!r}")
    return _VALID_COLS.index(col_ch), row_num - 1


def rc_to_coord(col_idx: int, row_idx: int) -> str:
    """Convert (col_idx, row_idx) in 0..14 to chessboard label ('A1'..'O15')."""
    if not (0 <= col_idx < BOARD_SIZE and 0 <= row_idx < BOARD_SIZE):
        raise ValueError(f"Board index out of range: ({col_idx}, {row_idx})")
    return f"{_VALID_COLS[col_idx]}{row_idx + 1}"


def detections_to_board_matrix(board_stones: list[Any] | dict[str, str]) -> np.ndarray:
    """Convert GomokuStoneDetection list or {coord: color} dict into (15, 15) int8 matrix."""
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    if isinstance(board_stones, dict):
        for coord, color in board_stones.items():
            c, r = coord_to_rc(coord)
            col_key = color.strip().lower()
            if col_key not in COLOR_TO_STONE:
                raise ValueError(f"Unsupported stone color {color!r}")
            board[c, r] = COLOR_TO_STONE[col_key]
        return board

    for det in board_stones:
        coord = getattr(det, "board_coord", None)
        color = getattr(det, "color", None)
        if coord is None or color is None:
            continue
        c, r = coord_to_rc(coord)
        col_key = str(color).strip().lower()
        if col_key in COLOR_TO_STONE:
            board[c, r] = COLOR_TO_STONE[col_key]
    return board


def check_gomoku_winner(board: np.ndarray) -> tuple[str | None, list[str]]:
    """Return ('black'|'white', [5+ winning coords]) if a 5-in-a-row exists, else (None, [])."""
    b = np.asarray(board, dtype=np.int8)
    for c in range(BOARD_SIZE):
        for r in range(BOARD_SIZE):
            stone = int(b[c, r])
            if stone == EMPTY:
                continue
            for dc, dr in _DIRECTIONS:
                # Only start from the leading edge of a maximal run
                pc, pr = c - dc, r - dr
                if 0 <= pc < BOARD_SIZE and 0 <= pr < BOARD_SIZE and int(b[pc, pr]) == stone:
                    continue
                line: list[str] = []
                nc, nr = c, r
                while 0 <= nc < BOARD_SIZE and 0 <= nr < BOARD_SIZE and int(b[nc, nr]) == stone:
                    line.append(rc_to_coord(nc, nr))
                    nc += dc
                    nr += dr
                if len(line) >= 5:
                    return STONE_TO_COLOR[stone], line
    return None, []


@dataclass(frozen=True)
class BoardDiffResult:
    ok: bool
    reason: str
    new_human_coord: str | None
    displaced_coords: list[str]
    extra_coords: list[str]


def diff_human_move(
    prev_board: np.ndarray,
    curr_board: np.ndarray,
    human_color: str,
) -> BoardDiffResult:
    """Discover the single newly placed human stone strictly by comparing two vision board matrices."""
    col_key = human_color.strip().lower()
    if col_key not in COLOR_TO_STONE:
        raise ValueError(f"Unsupported human_color {human_color!r}")
    human_stone = COLOR_TO_STONE[col_key]

    displaced: list[str] = []
    added_human: list[str] = []
    added_wrong: list[str] = []

    for c in range(BOARD_SIZE):
        for r in range(BOARD_SIZE):
            p = int(prev_board[c, r])
            q = int(curr_board[c, r])
            if p == q:
                continue
            coord = rc_to_coord(c, r)
            if p != EMPTY:
                displaced.append(coord)
            elif q == human_stone:
                added_human.append(coord)
            elif q != EMPTY:
                added_wrong.append(coord)

    if displaced:
        return BoardDiffResult(
            False,
            f"检测到已有棋子被移位或遮挡: {displaced}",
            None,
            displaced,
            added_human + added_wrong,
        )
    if added_wrong:
        return BoardDiffResult(
            False,
            f"检测到非玩家颜色的新棋子: {added_wrong}",
            None,
            [],
            added_wrong,
        )
    if len(added_human) == 0:
        return BoardDiffResult(False, "未检测到新的玩家落子", None, [], [])
    if len(added_human) > 1:
        return BoardDiffResult(
            False,
            f"单回合检测到多颗新落子: {added_human}",
            None,
            [],
            added_human,
        )
    return BoardDiffResult(True, "ok", added_human[0], [], [])


def _score_point_for_stone(grid: list[list[int]], c: int, r: int, stone: int) -> tuple[int, bool, bool]:
    """Evaluate placing `stone` at empty (c, r). Returns (score, is_five, is_unstoppable_fork)."""
    opp = WHITE if stone == BLACK else BLACK
    total = 0
    n_live4 = 0
    n_rush4 = 0
    n_live3 = 0
    is_five = False

    for dc, dr in _DIRECTIONS:
        code = 81  # center index 4 = own (1 * 3^4)
        for off_idx, d in enumerate((-4, -3, -2, -1, 1, 2, 3, 4)):
            nc = c + d * dc
            nr = r + d * dr
            if 0 <= nc < BOARD_SIZE and 0 <= nr < BOARD_SIZE:
                v = grid[nc][nr]
                if v == stone:
                    code += _POW3[off_idx if off_idx < 4 else off_idx + 1]
                elif v == opp:
                    code += 2 * _POW3[off_idx if off_idx < 4 else off_idx + 1]
            else:
                code += 2 * _POW3[off_idx if off_idx < 4 else off_idx + 1]
        sc = _SCORE_LUT_LIST[code]
        kd = _KIND_LUT_LIST[code]
        total += sc
        if kd == _KIND_FIVE:
            is_five = True
        elif kd == _KIND_LIVE4:
            n_live4 += 1
        elif kd == _KIND_RUSH4:
            n_rush4 += 1
        elif kd == _KIND_LIVE3:
            n_live3 += 1

    # Subtle center preference breaks symmetric openings toward H8
    total += 14 - (abs(c - 7) + abs(r - 7))
    unstoppable = False
    if n_live4 >= 1 or n_rush4 >= 2 or (n_rush4 >= 1 and n_live3 >= 1):
        total += 95_000
        unstoppable = True
    elif n_live3 >= 2:
        total += 70_000
    return total, is_five, unstoppable


def _is_win_at(grid: list[list[int]], c: int, r: int, stone: int) -> bool:
    for dc, dr in _DIRECTIONS:
        cnt = 1
        nc, nr = c + dc, r + dr
        while 0 <= nc < BOARD_SIZE and 0 <= nr < BOARD_SIZE and grid[nc][nr] == stone:
            cnt += 1
            nc += dc
            nr += dr
        nc, nr = c - dc, r - dr
        while 0 <= nc < BOARD_SIZE and 0 <= nr < BOARD_SIZE and grid[nc][nr] == stone:
            cnt += 1
            nc -= dc
            nr -= dr
        if cnt >= 5:
            return True
    return False


@dataclass(frozen=True)
class AIMoveDecision:
    coord: str
    win_prob: float
    score: int
    depth_reached: int
    nodes_searched: int
    elapsed_ms: float
    tactical_note: str


class GomokuAI:
    """Bounded-memory iterative-deepening Alpha-Beta Gomoku engine tuned for RDK X5 (4GB)."""

    def __init__(
        self,
        difficulty: str = "hard",
        time_budget_sec: float = 0.35,
        max_tt_entries: int = 16384,
        seed: int = 42,
    ) -> None:
        self._difficulty = "hard"
        self.set_difficulty(difficulty)
        self._time_budget_sec = max(0.02, float(time_budget_sec))
        self._max_tt_entries = max(256, int(max_tt_entries))
        self._rng = np.random.default_rng(seed)
        self._tt: dict[int, tuple[int, int, int, int]] = {}
        self._nodes = 0
        self._deadline = 0.0
        self._timed_out = False

    @property
    def difficulty(self) -> str:
        return self._difficulty

    def set_difficulty(self, difficulty: str) -> None:
        norm = difficulty.strip().lower()
        if norm not in DIFFICULTY_LEVELS:
            raise ValueError(f"Unsupported difficulty {difficulty!r}; expected {DIFFICULTY_LEVELS}")
        self._difficulty = norm

    def _compute_hash(self, grid: list[list[int]]) -> int:
        h = 0
        for c in range(BOARD_SIZE):
            row = grid[c]
            for r in range(BOARD_SIZE):
                v = row[r]
                if v != EMPTY:
                    h ^= _ZOBRIST[c][r][v - 1]
        return h

    def _generate_candidates(
        self,
        grid: list[list[int]],
        side: int,
        allowed_mask: list[list[bool]] | None,
        limit: int,
        radius: int = 2,
    ) -> list[tuple[int, int, int, bool, bool]]:
        """Return ordered [(priority, c, r, is_win, is_fork)] near existing stones."""
        opp = WHITE if side == BLACK else BLACK
        cands: list[tuple[int, int, int, bool, bool]] = []
        for c in range(BOARD_SIZE):
            for r in range(BOARD_SIZE):
                if grid[c][r] != EMPTY:
                    continue
                if allowed_mask is not None and not allowed_mask[c][r]:
                    continue
                has_nbr = False
                c0 = max(0, c - radius)
                c1 = min(BOARD_SIZE, c + radius + 1)
                r0 = max(0, r - radius)
                r1 = min(BOARD_SIZE, r + radius + 1)
                for nc in range(c0, c1):
                    nr_row = grid[nc]
                    for nr in range(r0, r1):
                        if nr_row[nr] != EMPTY:
                            has_nbr = True
                            break
                    if has_nbr:
                        break
                if not has_nbr:
                    continue
                off_sc, off_win, off_fork = _score_point_for_stone(grid, c, r, side)
                def_sc, def_win, def_fork = _score_point_for_stone(grid, c, r, opp)
                if off_win:
                    pri = 10_000_000 + off_sc
                elif def_win:
                    pri = 5_000_000 + def_sc
                elif off_fork:
                    pri = 2_000_000 + off_sc + def_sc
                elif def_fork:
                    pri = 1_200_000 + def_sc + off_sc
                else:
                    pri = off_sc + int(0.95 * def_sc)
                cands.append((pri, c, r, off_win, off_fork))

        if not cands:
            for c in range(BOARD_SIZE):
                for r in range(BOARD_SIZE):
                    if grid[c][r] == EMPTY and (allowed_mask is None or allowed_mask[c][r]):
                        dist = abs(c - 7) + abs(r - 7)
                        cands.append((100 - dist, c, r, False, False))

        cands.sort(key=lambda item: item[0], reverse=True)
        return cands[:limit]

    def _evaluate_leaf(self, grid: list[list[int]], side: int) -> int:
        opp = WHITE if side == BLACK else BLACK
        my_best = 0
        my_sum = 0
        opp_best = 0
        opp_sum = 0
        my_wins = 0
        opp_wins = 0
        my_forks = 0
        opp_forks = 0
        for c in range(BOARD_SIZE):
            for r in range(BOARD_SIZE):
                if grid[c][r] != EMPTY:
                    continue
                c0 = 0 if c == 0 else c - 1
                c1 = BOARD_SIZE if c == 14 else c + 2
                r0 = 0 if r == 0 else r - 1
                r1 = BOARD_SIZE if r == 14 else r + 2
                near = False
                for nc in range(c0, c1):
                    row = grid[nc]
                    for nr in range(r0, r1):
                        if row[nr] != EMPTY:
                            near = True
                            break
                    if near:
                        break
                if not near:
                    continue
                sc_me, win_me, fork_me = _score_point_for_stone(grid, c, r, side)
                sc_op, win_op, fork_op = _score_point_for_stone(grid, c, r, opp)
                if win_me:
                    my_wins += 1
                    continue
                if win_op:
                    opp_wins += 1
                    continue
                if fork_me:
                    my_forks += 1
                if fork_op:
                    opp_forks += 1
                if sc_me > my_best:
                    my_best = sc_me
                if sc_op > opp_best:
                    opp_best = sc_op
                my_sum += sc_me
                opp_sum += sc_op

        if my_wins >= 1:
            return 950_000
        if opp_wins >= 2:
            return -920_000
        # It is `side`'s turn: 1 opponent win is a single blockable rush-4 (forced reply), not an immediate loss
        if opp_wins == 1:
            return -35_000 + int(0.15 * (my_best - opp_best))

        if my_forks >= 1:
            return 220_000 + 20_000 * my_forks - 15_000 * opp_forks
        if opp_forks >= 1:
            return -140_000 - 20_000 * opp_forks + int(0.2 * my_best)

        return int(
            (my_best - 1.12 * opp_best)
            + 0.14 * (my_sum - 1.08 * opp_sum)
        )

    def _negamax(
        self,
        grid: list[list[int]],
        zhash: int,
        side: int,
        ai_stone: int,
        root_allowed_mask: list[list[bool]] | None,
        depth: int,
        alpha: int,
        beta: int,
    ) -> tuple[int, int, int]:
        self._nodes += 1
        if (self._nodes & 63) == 0 and time.perf_counter() >= self._deadline:
            self._timed_out = True
            return 0, -1, -1

        alpha_orig = alpha
        tt_entry = self._tt.get(zhash)
        if tt_entry is not None:
            tt_depth, tt_flag, tt_val, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == _TT_EXACT:
                    return tt_val, tt_move // 15, tt_move % 15
                if tt_flag == _TT_LOWER and tt_val > alpha:
                    alpha = tt_val
                elif tt_flag == _TT_UPPER and tt_val < beta:
                    beta = tt_val
                if alpha >= beta:
                    return tt_val, tt_move // 15, tt_move % 15

        if depth == 0:
            return self._evaluate_leaf(grid, side), -1, -1

        # Restrict AI plies to robot-reachable mask; keep human opponent unrestricted to anticipate edge threats
        ply_mask = root_allowed_mask if side == ai_stone else None
        limit = 12 if self._difficulty == "hard" else 10
        cands = self._generate_candidates(grid, side, ply_mask, limit=limit, radius=2)
        if not cands:
            return 0, -1, -1

        opp = WHITE if side == BLACK else BLACK
        best_val = -10_000_000
        best_c, best_r = cands[0][1], cands[0][2]

        for _, c, r, is_win, _ in cands:
            if is_win:
                val = _SCORE_FIVE + depth * 100
                best_val = val
                best_c, best_r = c, r
                break

            grid[c][r] = side
            n_hash = zhash ^ _ZOBRIST[c][r][side - 1]
            child_val, _, _ = self._negamax(
                grid, n_hash, opp, ai_stone, root_allowed_mask, depth - 1, -beta, -alpha
            )
            grid[c][r] = EMPTY
            if self._timed_out:
                return best_val, best_c, best_r

            val = -child_val
            if val > best_val:
                best_val = val
                best_c, best_r = c, r
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if not self._timed_out:
            if len(self._tt) >= self._max_tt_entries:
                # Bounded edge-safe TT eviction
                self._tt.clear()
            if best_val <= alpha_orig:
                flag = _TT_UPPER
            elif best_val >= beta:
                flag = _TT_LOWER
            else:
                flag = _TT_EXACT
            self._tt[zhash] = (depth, flag, best_val, best_c * 15 + best_r)

        return best_val, best_c, best_r

    @staticmethod
    def _score_to_win_prob(score: int) -> float:
        x = max(-10.0, min(10.0, float(score) / 22_000.0))
        prob = 1.0 / (1.0 + math.exp(-x))
        return round(float(max(0.01, min(0.99, prob))), 3)

    def select_move(
        self,
        board: np.ndarray,
        ai_color: str,
        playable_coords: set[str] | None = None,
    ) -> AIMoveDecision:
        t0 = time.perf_counter()
        col_key = ai_color.strip().lower()
        if col_key not in COLOR_TO_STONE:
            raise ValueError(f"Unsupported ai_color {ai_color!r}")
        ai_stone = COLOR_TO_STONE[col_key]
        opp_stone = WHITE if ai_stone == BLACK else BLACK

        b_arr = np.asarray(board, dtype=np.int8)
        grid = [[int(b_arr[c, r]) for r in range(BOARD_SIZE)] for c in range(BOARD_SIZE)]

        allowed_mask: list[list[bool]] | None = None
        if playable_coords is not None:
            allowed_mask = [[False] * BOARD_SIZE for _ in range(BOARD_SIZE)]
            for coord in playable_coords:
                cc, rr = coord_to_rc(coord)
                allowed_mask[cc][rr] = True

        # Empty board opening -> H8 (or closest allowed cell)
        if not np.any(b_arr != EMPTY):
            if allowed_mask is None or allowed_mask[7][7]:
                best_c, best_r = 7, 7
            else:
                best_c, best_r = min(
                    ((c, r) for c in range(BOARD_SIZE) for r in range(BOARD_SIZE) if allowed_mask[c][r]),
                    key=lambda pair: abs(pair[0] - 7) + abs(pair[1] - 7),
                )
            return AIMoveDecision(
                coord=rc_to_coord(best_c, best_r),
                win_prob=0.52,
                score=100,
                depth_reached=0,
                nodes_searched=1,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note="天元开局",
            )

        # Tactical short-circuits over robot-reachable empty cells
        win_moves: list[tuple[int, int]] = []
        block_four_moves: list[tuple[int, int, int]] = []
        fork_moves: list[tuple[int, int, int]] = []
        block_fork_moves: list[tuple[int, int, int]] = []

        for c in range(BOARD_SIZE):
            for r in range(BOARD_SIZE):
                if grid[c][r] != EMPTY:
                    continue
                if allowed_mask is not None and not allowed_mask[c][r]:
                    continue
                if _is_win_at(grid, c, r, ai_stone):
                    win_moves.append((c, r))
                elif _is_win_at(grid, c, r, opp_stone):
                    off_sc, _, _ = _score_point_for_stone(grid, c, r, ai_stone)
                    def_sc, _, _ = _score_point_for_stone(grid, c, r, opp_stone)
                    block_four_moves.append((off_sc + def_sc, c, r))
                elif self._difficulty in ("medium", "hard"):
                    off_sc, _, is_fork = _score_point_for_stone(grid, c, r, ai_stone)
                    def_sc, _, opp_fork = _score_point_for_stone(grid, c, r, opp_stone)
                    if is_fork:
                        fork_moves.append((off_sc, c, r))
                    elif opp_fork:
                        block_fork_moves.append((def_sc + off_sc, c, r))

        if win_moves:
            c, r = win_moves[0]
            return AIMoveDecision(
                coord=rc_to_coord(c, r),
                win_prob=0.999,
                score=_SCORE_FIVE,
                depth_reached=1,
                nodes_searched=1,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note="连五制胜",
            )

        if block_four_moves:
            should_block = self._difficulty != "easy" or float(self._rng.random()) < 0.70
            if should_block:
                block_four_moves.sort(key=lambda item: item[0], reverse=True)
                sc, c, r = block_four_moves[0]
                return AIMoveDecision(
                    coord=rc_to_coord(c, r),
                    win_prob=0.45 if len(block_four_moves) == 1 else 0.15,
                    score=0,
                    depth_reached=1,
                    nodes_searched=len(block_four_moves),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    tactical_note="必防冲四",
                )

        if fork_moves and self._difficulty in ("medium", "hard"):
            fork_moves.sort(key=lambda item: item[0], reverse=True)
            sc, c, r = fork_moves[0]
            return AIMoveDecision(
                coord=rc_to_coord(c, r),
                win_prob=0.96,
                score=sc,
                depth_reached=1,
                nodes_searched=len(fork_moves),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note="绝杀进攻",
            )

        if block_fork_moves and self._difficulty in ("medium", "hard"):
            block_fork_moves.sort(key=lambda item: item[0], reverse=True)
            sc, c, r = block_fork_moves[0]
            return AIMoveDecision(
                coord=rc_to_coord(c, r),
                win_prob=0.42 if len(block_fork_moves) == 1 else 0.20,
                score=0,
                depth_reached=1,
                nodes_searched=len(block_fork_moves),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note="严防活三",
            )

        # Tier-specific search
        if self._difficulty == "easy":
            cands = self._generate_candidates(grid, ai_stone, allowed_mask, limit=3, radius=2)
            jittered = [
                (pri + int(self._rng.integers(-600, 601)), c, r)
                for pri, c, r, _, _ in cands
            ]
            jittered.sort(key=lambda item: item[0], reverse=True)
            sc, best_c, best_r = jittered[0]
            return AIMoveDecision(
                coord=rc_to_coord(best_c, best_r),
                win_prob=self._score_to_win_prob(sc // 10),
                score=sc,
                depth_reached=1,
                nodes_searched=len(cands),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note="入门落子",
            )

        self._nodes = 0
        self._timed_out = False
        self._deadline = t0 + self._time_budget_sec
        zhash = self._compute_hash(grid)

        if self._difficulty == "medium":
            val, best_c, best_r = self._negamax(
                grid, zhash, ai_stone, ai_stone, allowed_mask, 2, -10_000_000, 10_000_000
            )
            if best_c < 0:
                cands = self._generate_candidates(grid, ai_stone, allowed_mask, limit=1, radius=2)
                best_c, best_r = cands[0][1], cands[0][2]
            note = "积极进攻" if val > 10_000 else ("稳健防守" if val < -10_000 else "均衡布子")
            return AIMoveDecision(
                coord=rc_to_coord(best_c, best_r),
                win_prob=self._score_to_win_prob(val),
                score=val,
                depth_reached=2,
                nodes_searched=self._nodes,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                tactical_note=note,
            )

        # Hard: iterative deepening depth 2..6 with hard time budget & bounded Zobrist TT
        fallback = self._generate_candidates(grid, ai_stone, allowed_mask, limit=1, radius=2)[0]
        best_c, best_r = fallback[1], fallback[2]
        best_val = 0
        depth_reached = 1

        for depth in range(2, 7):
            if time.perf_counter() >= self._deadline:
                break
            self._timed_out = False
            val, c_cand, r_cand = self._negamax(
                grid, zhash, ai_stone, ai_stone, allowed_mask, depth, -10_000_000, 10_000_000
            )
            if not self._timed_out and c_cand >= 0:
                best_val = val
                best_c, best_r = c_cand, r_cand
                depth_reached = depth
                if abs(best_val) >= _SCORE_FIVE - 1000:
                    break

        note = "深度攻势" if best_val > 12_000 else ("严密防线" if best_val < -12_000 else "搜索最优")
        return AIMoveDecision(
            coord=rc_to_coord(best_c, best_r),
            win_prob=self._score_to_win_prob(best_val),
            score=best_val,
            depth_reached=depth_reached,
            nodes_searched=self._nodes,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            tactical_note=note,
        )
