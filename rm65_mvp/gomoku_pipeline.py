"""Pure-2D-vision Gomoku stone pick-and-place pipeline for the electromagnet end-effector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from rm65_mvp.config import (
    DISPENSER_PICK_TCP_Z,
    GOMOKU_BOARD_PLACE_TCP_Z,
    GOMOKU_OVERVIEW_TCP_POS,
    GOMOKU_TRANSIT_Z,
    MAX_JOINT_VEL,
    R_DOWN,
    STONE_COLORS,
    STONE_HEIGHT,
    Z_MAT,
)
from rm65_mvp.gomoku_ai import (
    AIMoveDecision,
    BOARD_SIZE,
    DIFFICULTY_CN,
    DIFFICULTY_LEVELS,
    EMPTY,
    GomokuAI,
    check_gomoku_winner,
    detections_to_board_matrix,
    diff_human_move,
)
from rm65_mvp.hal import ArmBackend, MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import GomokuWorkspaceDetectionResult, locate_gomoku_stones
from rm65_mvp.sorting_pipeline import chessboard_coord_to_world_xy

_VALID_COLS: str = "ABCDEFGHIJKLMNO"


@dataclass
class GomokuMoveRecord:
    board_coord: str
    stone_color: str | None
    target_xy: tuple[float, float]
    detected_dispenser_xy: np.ndarray | None
    stage_reached: str
    success: bool
    reason: str


@dataclass
class GomokuEpisodeResult:
    success: bool
    stage_reached: str
    reason: str
    moves: list[GomokuMoveRecord]
    detection_annotated_bgr: np.ndarray | None


def _is_gomoku_xy_reachable(kinematics: ArmKinematics, xy: tuple[float, float]) -> bool:
    for z_val in (GOMOKU_BOARD_PLACE_TCP_Z, GOMOKU_TRANSIT_Z):
        ik = kinematics.solve_ik(
            np.array([xy[0], xy[1], z_val], dtype=np.float64), R_DOWN
        )
        if not ik.converged:
            return False
    return True


def list_reachable_gomoku_coords(kinematics: ArmKinematics) -> set[str]:
    """Return all 'A1'..'O15' intersections vertically reachable with the electromagnet tool."""
    reachable: set[str] = set()
    for col_ch in _VALID_COLS:
        for row_num in range(1, 16):
            coord = f"{col_ch}{row_num}"
            xy = chessboard_coord_to_world_xy(coord)
            if _is_gomoku_xy_reachable(kinematics, xy):
                reachable.add(coord)
    return reachable


def parse_gomoku_moves(
    spec: str,
    kinematics: ArmKinematics | None = None,
) -> list[tuple[str, tuple[float, float]]]:
    """Parse comma-separated 15x15 intersections like 'H8,H9,I8' (adjacent stones allowed)."""
    raw = spec.strip()
    if not raw:
        raise ValueError("落子坐标不能为空，例如: H8 或 H8,I9,G7")

    entries = [part.strip().upper() for part in raw.split(",") if part.strip()]
    if not entries:
        raise ValueError("落子坐标不能为空，例如: H8 或 H8,I9,G7")

    moves: list[tuple[str, tuple[float, float]]] = []
    seen: set[str] = set()
    for coord in entries:
        if coord in seen:
            raise ValueError(f"单次指令中棋盘坐标 {coord!r} 重复")
        target_xy = chessboard_coord_to_world_xy(coord)
        if kinematics is not None and not _is_gomoku_xy_reachable(kinematics, target_xy):
            raise ValueError(
                f"棋盘格点 {coord} ({target_xy[0]:.3f}, {target_xy[1]:.3f})m 超出电磁铁垂直可达范围"
            )
        seen.add(coord)
        moves.append((coord, target_xy))
    return moves


def sample_random_gomoku_moves(
    rng: np.random.Generator,
    kinematics: ArmKinematics,
    count: int = 3,
    exclude_coords: set[str] | None = None,
) -> list[tuple[str, tuple[float, float]]]:
    """Sample `count` distinct reachable chessboard intersections (interior 1-grid margin optional)."""
    excluded = set() if exclude_coords is None else {c.upper() for c in exclude_coords}
    candidates: list[tuple[str, tuple[float, float]]] = []
    for col_ch in _VALID_COLS[1:-1]:
        for row_num in range(2, 15):
            coord = f"{col_ch}{row_num}"
            if coord in excluded:
                continue
            xy = chessboard_coord_to_world_xy(coord)
            if _is_gomoku_xy_reachable(kinematics, xy):
                candidates.append((coord, xy))
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} reachable cells available for count={count}")
    perm = rng.permutation(len(candidates))[:count]
    return [candidates[int(idx)] for idx in perm]


def is_stone_at_board_target(
    pos_world: np.ndarray,
    z_up: float,
    target_xy: tuple[float, float],
    xy_tol: float = 0.005,
) -> bool:
    """Evaluation check: verify flat seated Gomoku stone within xy_tol of target intersection."""
    pos = np.asarray(pos_world, dtype=np.float64).reshape(3)
    xy_err = float(np.hypot(float(pos[0]) - target_xy[0], float(pos[1]) - target_xy[1]))
    expected_z = Z_MAT + 0.5 * STONE_HEIGHT
    return xy_err <= xy_tol and float(z_up) > 0.95 and abs(float(pos[2]) - expected_z) <= 0.002


def _move_cartesian_vertical(
    backend: ArmBackend,
    kin: ArmKinematics,
    xy: tuple[float, float],
    z_waypoints: list[float],
    q_seed: np.ndarray,
    max_vel: float,
    settle_last: float = 0.12,
) -> tuple[bool, np.ndarray, str]:
    q_cur = q_seed.copy()
    for idx, z_val in enumerate(z_waypoints):
        target = np.array([xy[0], xy[1], z_val], dtype=np.float64)
        ik = kin.solve_ik(target, R_DOWN, q_init=q_cur)
        if not ik.converged:
            return False, q_cur, f"IK failed at {target.tolist()} (err={ik.pos_err:.4f}m)"
        is_last = idx == len(z_waypoints) - 1
        backend.move_joints(
            ik.q,
            max_vel=max_vel,
            settle_sec=settle_last if is_last else 0.03,
        )
        q_cur = ik.q
    return True, q_cur, "ok"


class GomokuPickPlaceRunner:
    """Executes pure-2D-vision sequential Gomoku stone picks from the fixed single dispenser."""

    def __init__(
        self,
        backend: ArmBackend,
        kinematics: ArmKinematics | None = None,
    ) -> None:
        self._backend = backend
        self._kin = (
            ArmKinematics(tool_mode="electromagnet") if kinematics is None else kinematics
        )
        if self._kin.tool_mode != "electromagnet":
            self._kin.set_tool_mode("electromagnet")

    def _scan_from_overview(self) -> tuple[GomokuWorkspaceDetectionResult, np.ndarray | None]:
        ik_ov = self._kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN)
        if not ik_ov.converged:
            res = GomokuWorkspaceDetectionResult(
                ok=False,
                reason="Gomoku overview IK failed",
                dispenser_stone=None,
                board_stones=[],
                detected_marker_ids=[],
                annotated_bgr=np.zeros((720, 960, 3), dtype=np.uint8),
            )
            return res, None
        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.22)
        rgb = self._backend.capture_wrist_rgb()
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        scan = locate_gomoku_stones(rgb, cam_pos, cam_rot)
        return scan, ik_ov.q

    def run_moves(self, moves: str | list[str]) -> GomokuEpisodeResult:
        if getattr(self._backend, "tool_mode", "gripper") != "electromagnet":
            return GomokuEpisodeResult(
                False,
                "WRONG_TOOL_MODE",
                "当前已安装平行夹爪，请先手动切换为电磁铁后再执行五子棋抓放",
                [],
                None,
            )

        spec = ",".join(moves) if isinstance(moves, list) else moves
        try:
            parsed = parse_gomoku_moves(spec, self._kin)
        except ValueError as exc:
            return GomokuEpisodeResult(False, "VALIDATE_MOVES", str(exc), [], None)

        records: list[GomokuMoveRecord] = []
        last_img: np.ndarray | None = None

        for coord, (tx, ty) in parsed:
            scan, q_ov = self._scan_from_overview()
            last_img = scan.annotated_bgr
            if not scan.ok or q_ov is None:
                return GomokuEpisodeResult(
                    False, "DETECT", scan.reason, records, last_img
                )

            occupied = {
                det.board_coord for det in scan.board_stones if det.board_coord is not None
            }
            if coord in occupied:
                msg = f"目标格点 {coord} 已有棋子，安全拒放"
                records.append(
                    GomokuMoveRecord(coord, None, (tx, ty), None, "OCCUPIED_CELL", False, msg)
                )
                return GomokuEpisodeResult(
                    False, "OCCUPIED_CELL", msg, records, last_img
                )

            if scan.dispenser_stone is None:
                msg = "取子器当前为空，无法取子"
                records.append(
                    GomokuMoveRecord(coord, None, (tx, ty), None, "DISPENSER_EMPTY", False, msg)
                )
                return GomokuEpisodeResult(
                    False, "DISPENSER_EMPTY", msg, records, last_img
                )

            disp_det = scan.dispenser_stone
            dx, dy = float(disp_det.xy_world[0]), float(disp_det.xy_world[1])
            stone_color = disp_det.color

            ik_disp_hi = self._kin.solve_ik(
                np.array([dx, dy, GOMOKU_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
                q_init=q_ov,
            )
            if not ik_disp_hi.converged:
                msg = f"取子器上方逆解失败 ({dx:.3f}, {dy:.3f})"
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "PRE_PICK", False, msg)
                )
                return GomokuEpisodeResult(False, "PRE_PICK", msg, records, last_img)
            self._backend.move_joints(ik_disp_hi.q, max_vel=0.85 * MAX_JOINT_VEL, settle_sec=0.10)

            ok_desc, q_pick, msg = _move_cartesian_vertical(
                self._backend,
                self._kin,
                (dx, dy),
                [0.045, 0.025, DISPENSER_PICK_TCP_Z],
                q_seed=ik_disp_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.12,
            )
            if not ok_desc:
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "DESCEND_PICK", False, msg)
                )
                return GomokuEpisodeResult(False, "DESCEND_PICK", msg, records, last_img)

            self._backend.set_electromagnet(True, hold_sec=0.18)

            ok_lift, q_lifted, msg = _move_cartesian_vertical(
                self._backend,
                self._kin,
                (dx, dy),
                [0.045, GOMOKU_TRANSIT_Z],
                q_seed=q_pick,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.10,
            )
            if not ok_lift:
                self._backend.set_electromagnet(False, hold_sec=0.06)
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "LIFT_STONE", False, msg)
                )
                return GomokuEpisodeResult(False, "LIFT_STONE", msg, records, last_img)

            if not self._backend.has_grasped_stone():
                self._backend.set_electromagnet(False, hold_sec=0.06)
                msg = f"电磁铁未吸起取子器中的{stone_color}棋子"
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "LIFT_STONE", False, msg)
                )
                return GomokuEpisodeResult(False, "LIFT_STONE", msg, records, last_img)

            ik_dst_hi = self._kin.solve_ik(
                np.array([tx, ty, GOMOKU_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
                q_init=q_lifted,
            )
            if not ik_dst_hi.converged:
                self._backend.set_electromagnet(False, hold_sec=0.06)
                msg = f"目标格点 {coord} 上方逆解失败"
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "MOVE_ABOVE_BOARD", False, msg)
                )
                return GomokuEpisodeResult(False, "MOVE_ABOVE_BOARD", msg, records, last_img)
            self._backend.move_joints(ik_dst_hi.q, max_vel=0.80 * MAX_JOINT_VEL, settle_sec=0.10)

            ok_place, q_place, msg = _move_cartesian_vertical(
                self._backend,
                self._kin,
                (tx, ty),
                [0.038, 0.020, GOMOKU_BOARD_PLACE_TCP_Z],
                q_seed=ik_dst_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.12,
            )
            if not ok_place:
                self._backend.set_electromagnet(False, hold_sec=0.06)
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "DESCEND_BOARD", False, msg)
                )
                return GomokuEpisodeResult(False, "DESCEND_BOARD", msg, records, last_img)

            self._backend.set_electromagnet(False, hold_sec=0.16)

            ok_ret, _, msg = _move_cartesian_vertical(
                self._backend,
                self._kin,
                (tx, ty),
                [0.042, GOMOKU_TRANSIT_Z],
                q_seed=q_place,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.08,
            )
            if not ok_ret:
                records.append(
                    GomokuMoveRecord(coord, stone_color, (tx, ty), disp_det.xy_world.copy(), "RETREAT_BOARD", False, msg)
                )
                return GomokuEpisodeResult(False, "RETREAT_BOARD", msg, records, last_img)

            records.append(
                GomokuMoveRecord(
                    board_coord=coord,
                    stone_color=stone_color,
                    target_xy=(tx, ty),
                    detected_dispenser_xy=disp_det.xy_world.copy(),
                    stage_reached="PLACED",
                    success=True,
                    reason="ok",
                )
            )

        # Final overview scan refreshes annotated wrist view with all newly placed stones + auto-refreshed dispenser
        final_scan, _ = self._scan_from_overview()
        return GomokuEpisodeResult(
            success=True,
            stage_reached="COMPLETE",
            reason="ok",
            moves=records,
            detection_annotated_bgr=final_scan.annotated_bgr,
        )


@dataclass
class GomokuTurnResult:
    ok: bool
    reason: str
    detected_human_move: str | None
    ai_decision: AIMoveDecision | None
    game_over: bool
    winner: str | None
    winning_line: list[str]
    scan: GomokuWorkspaceDetectionResult | None


class InteractiveGomokuSession:
    """Persistent vision-guided session for manual-mode pick-and-place and human-vs-AI gameplay."""

    def __init__(
        self,
        backend: MuJoCoArmBackend,
        kinematics: ArmKinematics | None = None,
        on_status: Callable[[str, GomokuWorkspaceDetectionResult | None], None] | None = None,
        difficulty: str = "hard",
        human_color: str = "black",
        ai_seed: int = 42,
    ) -> None:
        self._backend = backend
        self._kin = (
            ArmKinematics(tool_mode="electromagnet") if kinematics is None else kinematics
        )
        if self._kin.tool_mode != "electromagnet":
            self._kin.set_tool_mode("electromagnet")
        self._on_status = on_status
        self._last_scan: GomokuWorkspaceDetectionResult | None = None
        self._dispenser_color: str = "black"
        self._reachable_coords: set[str] = list_reachable_gomoku_coords(self._kin)

        self._ai = GomokuAI(difficulty=difficulty, time_budget_sec=0.35, seed=ai_seed)
        self._human_color: str = "black" if human_color.strip().lower() != "white" else "white"
        self._ai_color: str = "white" if self._human_color == "black" else "black"
        self._known_board: np.ndarray = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self._game_over: bool = False
        self._winner: str | None = None
        self._winning_line: list[str] = []
        self._last_human_move: str | None = None
        self._last_ai_decision: AIMoveDecision | None = None
        self._move_count: int = 0

    @property
    def last_scan(self) -> GomokuWorkspaceDetectionResult | None:
        return self._last_scan

    @property
    def dispenser_color(self) -> str:
        return self._dispenser_color

    @property
    def difficulty(self) -> str:
        return self._ai.difficulty

    @property
    def human_color(self) -> str:
        return self._human_color

    @property
    def ai_color(self) -> str:
        return self._ai_color

    @property
    def game_over(self) -> bool:
        return self._game_over

    @property
    def winner(self) -> str | None:
        return self._winner

    @property
    def winning_line(self) -> list[str]:
        return list(self._winning_line)

    @property
    def last_human_move(self) -> str | None:
        return self._last_human_move

    @property
    def last_ai_decision(self) -> AIMoveDecision | None:
        return self._last_ai_decision

    @property
    def move_count(self) -> int:
        return self._move_count

    @property
    def known_board(self) -> np.ndarray:
        return self._known_board.copy()

    def set_difficulty(self, difficulty: str) -> None:
        self._ai.set_difficulty(difficulty)
        self._emit(f"已切换五子棋 AI 难度: {DIFFICULTY_CN[self._ai.difficulty]} ({self._ai.difficulty})")

    def _configure_match_state(
        self,
        human_color: str,
        difficulty: str | None = None,
    ) -> None:
        hcol = human_color.strip().lower()
        if hcol not in STONE_COLORS:
            raise ValueError(f"Unsupported human_color {human_color!r}")
        if difficulty is not None:
            self._ai.set_difficulty(difficulty)
        self._human_color = hcol
        self._ai_color = "white" if hcol == "black" else "black"
        self._dispenser_color = self._ai_color
        self._game_over = False
        self._winner = None
        self._winning_line = []
        self._last_human_move = None
        self._last_ai_decision = None
        if self._last_scan is not None and self._last_scan.ok:
            self._known_board = detections_to_board_matrix(self._last_scan.board_stones)
        else:
            self._known_board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self._move_count = int(np.count_nonzero(self._known_board != EMPTY))

    def _emit(self, message: str, scan: GomokuWorkspaceDetectionResult | None = None) -> None:
        if self._on_status is not None:
            self._on_status(message, self._last_scan if scan is None else scan)

    def scan_workspace(self) -> GomokuWorkspaceDetectionResult:
        ik_ov = self._kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN)
        if not ik_ov.converged:
            res = GomokuWorkspaceDetectionResult(
                ok=False,
                reason="Gomoku overview IK failed",
                dispenser_stone=None,
                board_stones=[],
                detected_marker_ids=[],
                annotated_bgr=np.zeros((720, 960, 3), dtype=np.uint8),
            )
            self._last_scan = res
            self._emit("五子棋俯拍位逆解失败", res)
            return res

        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.22)
        rgb = self._backend.capture_wrist_rgb()
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        scan = locate_gomoku_stones(rgb, cam_pos, cam_rot)
        self._last_scan = scan
        if scan.ok:
            disp_str = (
                f"取子器={ '黑子' if scan.dispenser_stone.color == 'black' else '白子' }"
                if scan.dispenser_stone is not None
                else "取子器=空"
            )
            self._emit(f"扫描完成: {disp_str} | 盘面棋子={len(scan.board_stones)}", scan)
        else:
            self._emit(f"五子棋视觉扫描失败: {scan.reason}", scan)
        return scan

    def set_dispenser_color(self, color: str) -> GomokuWorkspaceDetectionResult:
        norm = color.strip().lower()
        if norm not in STONE_COLORS:
            raise ValueError(f"Unsupported stone color {color!r}")
        self._dispenser_color = norm
        self._backend.set_dispenser_color(norm, refresh_now=True)
        return self.scan_workspace()

    def reset_board(
        self,
        dispenser_color: str | None = None,
        board_stones: list[tuple[str, tuple[float, float]]] | None = None,
    ) -> GomokuWorkspaceDetectionResult:
        if dispenser_color is not None:
            norm = dispenser_color.strip().lower()
            if norm not in STONE_COLORS:
                raise ValueError(f"Unsupported stone color {dispenser_color!r}")
            self._dispenser_color = norm
        self._backend.reset_gomoku_scene(
            board_stones=board_stones,
            dispenser_color=self._dispenser_color,
            keep_boxes=True,
        )
        scan = self.scan_workspace()
        self._game_over = False
        self._winner = None
        self._winning_line = []
        self._last_human_move = None
        self._last_ai_decision = None
        if scan.ok:
            self._known_board = detections_to_board_matrix(scan.board_stones)
        else:
            self._known_board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self._move_count = int(np.count_nonzero(self._known_board != EMPTY))
        return scan

    def start_new_game(
        self,
        human_color: str = "black",
        difficulty: str | None = None,
        ai_opening_move: bool | None = None,
    ) -> GomokuWorkspaceDetectionResult:
        hcol = human_color.strip().lower()
        if hcol not in STONE_COLORS:
            raise ValueError(f"Unsupported human_color {human_color!r}")
        if difficulty is not None:
            self._ai.set_difficulty(difficulty)
        ai_col = "white" if hcol == "black" else "black"
        self.reset_board(dispenser_color=ai_col, board_stones=None)
        self._configure_match_state(human_color=hcol, difficulty=self._ai.difficulty)

        should_open = (hcol == "white") if ai_opening_move is None else bool(ai_opening_move)
        if should_open and getattr(self._backend, "tool_mode", "gripper") == "electromagnet":
            dec = self._ai.select_move(
                self._known_board, self._ai_color, playable_coords=self._reachable_coords
            )
            self._emit(f"AI 先手开局: 正在吸取{'黑' if self._ai_color == 'black' else '白'}子落 {dec.coord}...")
            runner = GomokuPickPlaceRunner(self._backend, self._kin)
            res = runner.run_moves([dec.coord])
            post_scan = self.scan_workspace()
            if res.success and post_scan.ok:
                self._last_ai_decision = dec
                self._known_board = detections_to_board_matrix(post_scan.board_stones)
                self._move_count = int(np.count_nonzero(self._known_board != EMPTY))
                self._emit(
                    f"AI 已落首子 {dec.coord}（{dec.tactical_note}），请点击棋盘空位落{'白' if hcol == 'white' else '黑'}子",
                    post_scan,
                )
            else:
                self._emit(f"AI 开局落子失败: {res.reason}", post_scan)
            return post_scan

        self._emit(
            f"新对局就绪: 玩家执{'黑' if hcol == 'black' else '白'} | AI({DIFFICULTY_CN[self._ai.difficulty]})执{'黑' if ai_col == 'black' else '白'} | 点击棋盘空位落子",
            self._last_scan,
        )
        return self._last_scan if self._last_scan is not None else self.scan_workspace()

    def trigger_ai_reply_from_vision(self) -> GomokuTurnResult:
        if getattr(self._backend, "tool_mode", "gripper") != "electromagnet":
            msg = "当前已安装平行夹爪，请先手动切换为电磁铁后再进行五子棋对弈"
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, self._game_over, self._winner, list(self._winning_line), self._last_scan)
        if self._game_over:
            msg = f"本局已结束（胜方: {self._winner or '平局'}），请点击新开局重置"
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, True, self._winner, list(self._winning_line), self._last_scan)

        scan = self.scan_workspace()
        if not scan.ok:
            return GomokuTurnResult(False, f"视觉扫描失败: {scan.reason}", None, None, False, None, [], scan)

        curr_board = detections_to_board_matrix(scan.board_stones)
        diff = diff_human_move(self._known_board, curr_board, self._human_color)
        if not diff.ok or diff.new_human_coord is None:
            self._emit(f"盘面检测异常: {diff.reason}", scan)
            return GomokuTurnResult(False, diff.reason, None, None, False, None, [], scan)

        # Strictly trust only visually detected matrix
        self._known_board = curr_board
        self._last_human_move = diff.new_human_coord
        self._move_count = int(np.count_nonzero(self._known_board != EMPTY))

        winner, win_line = check_gomoku_winner(self._known_board)
        if winner is not None:
            self._game_over = True
            self._winner = winner
            self._winning_line = win_line
            msg = f"玩家落子 {diff.new_human_coord} 并达成五连胜！"
            self._emit(msg, scan)
            return GomokuTurnResult(True, msg, diff.new_human_coord, None, True, winner, list(win_line), scan)

        # Check draw (no reachable empty cell left for AI)
        empty_playable = {
            coord for coord in self._reachable_coords
            if int(self._known_board[_VALID_COLS.index(coord[0]), int(coord[1:]) - 1]) == EMPTY
        }
        if not empty_playable:
            self._game_over = True
            self._winner = "draw"
            msg = "棋盘可达格点已满，本局平局"
            self._emit(msg, scan)
            return GomokuTurnResult(True, msg, diff.new_human_coord, None, True, "draw", [], scan)

        dec = self._ai.select_move(
            self._known_board, self._ai_color, playable_coords=self._reachable_coords
        )
        self._emit(
            f"识别玩家落子 {diff.new_human_coord} | AI({DIFFICULTY_CN[self._ai.difficulty]})应子 {dec.coord} ({dec.tactical_note}, {dec.elapsed_ms:.0f}ms)",
            scan,
        )

        runner = GomokuPickPlaceRunner(self._backend, self._kin)
        res = runner.run_moves([dec.coord])
        if not res.success:
            msg = f"AI 物理应子失败 ({res.stage_reached}): {res.reason}"
            self._emit(msg, self._last_scan)
            return GomokuTurnResult(False, msg, diff.new_human_coord, dec, False, None, [], self._last_scan)

        post_scan = self.scan_workspace()
        if post_scan.ok:
            self._known_board = detections_to_board_matrix(post_scan.board_stones)
        self._last_ai_decision = dec
        self._move_count = int(np.count_nonzero(self._known_board != EMPTY))

        winner_ai, win_line_ai = check_gomoku_winner(self._known_board)
        if winner_ai is not None:
            self._game_over = True
            self._winner = winner_ai
            self._winning_line = win_line_ai
            msg = f"AI 落子 {dec.coord} ({dec.tactical_note}) 达成五连胜！"
            self._emit(msg, post_scan)
            return GomokuTurnResult(True, msg, diff.new_human_coord, dec, True, winner_ai, list(win_line_ai), post_scan)

        msg = (
            f"玩家:{diff.new_human_coord} → AI:{dec.coord} ({dec.tactical_note}) | "
            f"AI胜率:{dec.win_prob * 100:.1f}% ({dec.elapsed_ms:.0f}ms)"
        )
        self._emit(msg, post_scan)
        return GomokuTurnResult(True, msg, diff.new_human_coord, dec, False, None, [], post_scan)

    def play_human_stone_and_ai_reply(self, human_coord: str) -> GomokuTurnResult:
        """Spawn a human stone directly on the chessboard, then let the robot discover it via vision and reply physically."""
        if getattr(self._backend, "tool_mode", "gripper") != "electromagnet":
            msg = "当前已安装平行夹爪，请先手动切换为电磁铁后再进行五子棋对弈"
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, self._game_over, self._winner, list(self._winning_line), self._last_scan)
        if self._game_over:
            msg = f"本局已结束（胜方: {self._winner or '平局'}），请点击新开局重置"
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, True, self._winner, list(self._winning_line), self._last_scan)

        norm_coord = human_coord.strip().upper()
        try:
            target_xy = chessboard_coord_to_world_xy(norm_coord)
        except ValueError as exc:
            msg = str(exc)
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, False, None, [], self._last_scan)

        try:
            # ONLY used to physically materialize the human stone; NEVER leaked to known_board or AI!
            self._backend.spawn_human_gomoku_stone(self._human_color, target_xy)
        except ValueError:
            msg = f"格点 {norm_coord} 已有棋子，请选择空位"
            self._emit(msg)
            return GomokuTurnResult(False, msg, None, None, False, None, [], self._last_scan)

        return self.trigger_ai_reply_from_vision()

    def execute_moves(self, spec: str | list[str]) -> GomokuEpisodeResult:
        last_img = self._last_scan.annotated_bgr if self._last_scan is not None else None
        if getattr(self._backend, "tool_mode", "gripper") != "electromagnet":
            msg = "当前已安装平行夹爪，请先手动切换为电磁铁后再执行五子棋抓放"
            self._emit(msg)
            return GomokuEpisodeResult(False, "WRONG_TOOL_MODE", msg, [], last_img)

        runner = GomokuPickPlaceRunner(self._backend, self._kin)
        self._emit("正在执行五子棋电磁铁取放...")
        res = runner.run_moves(spec)
        if res.detection_annotated_bgr is not None:
            self._last_scan = self.scan_workspace() if res.success else self._last_scan
        if res.success:
            coords = ",".join(m.board_coord for m in res.moves)
            self._emit(f"已完成落子: {coords}（取子器已自动补子）", self._last_scan)
        else:
            self._emit(f"落子中止 ({res.stage_reached}): {res.reason}", self._last_scan)
        return res
