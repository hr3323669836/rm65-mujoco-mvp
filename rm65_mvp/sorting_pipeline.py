"""15x15 chessboard coordinate demand parser and multi-color cylinder sorting state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from rm65_mvp.config import (
    BOARD_GRASP_TCP_Z,
    BOARD_PLACE_TCP_Z,
    BOX_GRASP_TCP_Z,
    BOX_PLACE_TCP_Z,
    CHESSBOARD_SIZE,
    CYLINDER_COLORS,
    GRIPPER_BOARD_RELEASE,
    GRIPPER_BOX_PREOPEN,
    GRIPPER_MAX_OPENING,
    MAX_JOINT_VEL,
    R_DOWN,
    SORTING_OVERVIEW_TCP_POS,
    SORTING_TRANSIT_Z,
    SORTING_WORKMAT_CENTER_XY,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_SPAWN_JITTER,
)
from rm65_mvp.hal import ArmBackend, MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import (
    WorkspaceDetectionResult,
    locate_cylinders_in_supply_boxes,
    locate_workspace_cylinders,
)

_VALID_COLS: str = "ABCDEFGHIJKLMNO"  # 15 columns: A(0) .. H(7) .. O(14)


@dataclass(frozen=True)
class PickOrderItem:
    color: str
    board_coord: str
    target_xy: tuple[float, float]


@dataclass
class ItemExecutionRecord:
    color: str
    board_coord: str
    target_xy: tuple[float, float]
    detected_box_index: int | None
    detected_xy: np.ndarray | None
    stage_reached: str
    success: bool
    reason: str


@dataclass
class SortingEpisodeResult:
    success: bool
    stage_reached: str
    reason: str
    items: list[ItemExecutionRecord]
    all_detected: dict[str, np.ndarray]
    detection_annotated_bgr: np.ndarray | None


def chessboard_coord_to_world_xy(coord: str) -> tuple[float, float]:
    """Convert 15x15 Gomoku coordinate ('A1'..'O15', center 'H8') to world (X, Y) meters."""
    token = coord.strip().upper()
    if len(token) < 2 or len(token) > 3:
        raise ValueError(f"Invalid chessboard coordinate {coord!r}; expected 'A1'..'O15'")
    col_ch = token[0]
    row_str = token[1:]
    if col_ch not in _VALID_COLS or not row_str.isdigit():
        raise ValueError(f"Invalid chessboard coordinate {coord!r}; expected 'A1'..'O15'")
    row_num = int(row_str)
    if not (1 <= row_num <= 15):
        raise ValueError(f"Row {row_num} out of 1..15 range in {coord!r}")

    col_idx = _VALID_COLS.index(col_ch)
    row_idx = row_num - 1
    half_board = 0.5 * CHESSBOARD_SIZE
    step = CHESSBOARD_SIZE / 14.0
    cx, cy = SORTING_WORKMAT_CENTER_XY

    wx = float(cx - half_board + row_idx * step)
    wy = float(cy + half_board - col_idx * step)
    return (wx, wy)


def _is_board_xy_reachable(kin: ArmKinematics, xy: tuple[float, float]) -> bool:
    for z_val in (BOARD_PLACE_TCP_Z, SORTING_TRANSIT_Z):
        res = kin.solve_ik(np.array([xy[0], xy[1], z_val], dtype=np.float64), R_DOWN)
        if not res.converged:
            return False
    return True


def parse_sorting_order(
    spec: str,
    kinematics: ArmKinematics | None = None,
    min_target_separation: float = 0.055,
) -> list[PickOrderItem]:
    """Parse demand spec like 'red:H8,yellow:D4,blue:L12' and validate reachability & spacing."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Sorting order specification cannot be empty")

    entries = [part.strip() for part in raw.split(",") if part.strip()]
    if not entries or len(entries) > len(CYLINDER_COLORS):
        raise ValueError(f"Expected 1..{len(CYLINDER_COLORS)} items in order spec, got {len(entries)}")

    items: list[PickOrderItem] = []
    seen_colors: set[str] = set()

    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"Invalid order item {entry!r}; expected '<color>:<A1..O15>'")
        color_part, coord_part = entry.split(":", 1)
        color = color_part.strip().lower()
        if color not in CYLINDER_COLORS:
            raise ValueError(f"Unsupported color {color!r}; expected one of {CYLINDER_COLORS}")
        if color in seen_colors:
            raise ValueError(f"Duplicate color {color!r} in single sorting order")

        norm_coord = coord_part.strip().upper()
        target_xy = chessboard_coord_to_world_xy(norm_coord)

        if kinematics is not None and not _is_board_xy_reachable(kinematics, target_xy):
            raise ValueError(
                f"Chessboard target {norm_coord} ({target_xy[0]:.3f}, {target_xy[1]:.3f})m is outside RM65 vertical reach"
            )

        for prev in items:
            dist = float(np.hypot(target_xy[0] - prev.target_xy[0], target_xy[1] - prev.target_xy[1]))
            if dist < min_target_separation:
                raise ValueError(
                    f"Targets {prev.board_coord} and {norm_coord} are too close ({dist * 1000:.1f} mm < {min_target_separation * 1000:.1f} mm)"
                )

        seen_colors.add(color)
        items.append(PickOrderItem(color=color, board_coord=norm_coord, target_xy=target_xy))

    return items


def sample_random_sorting_order(
    rng: np.random.Generator,
    kinematics: ArmKinematics,
    count: int = 3,
    min_separation: float = 0.075,
) -> list[PickOrderItem]:
    """Sample `count` random cylinder colors and mutually well-separated reachable chessboard intersections."""
    if not (1 <= count <= len(CYLINDER_COLORS)):
        raise ValueError(f"count must be in 1..{len(CYLINDER_COLORS)}")

    reachable_cells: list[tuple[str, tuple[float, float]]] = []
    # Exclude outermost 1-grid border so placed 30 mm cylinders sit cleanly inside the grid
    for col_ch in _VALID_COLS[1:-1]:
        for row_num in range(2, 15):
            coord = f"{col_ch}{row_num}"
            xy = chessboard_coord_to_world_xy(coord)
            if _is_board_xy_reachable(kinematics, xy):
                reachable_cells.append((coord, xy))

    colors = list(CYLINDER_COLORS)
    rng.shuffle(colors)
    chosen_colors = colors[:count]

    for _ in range(200):
        perm = rng.permutation(len(reachable_cells))
        picked: list[tuple[str, tuple[float, float]]] = []
        for idx in perm:
            coord, xy = reachable_cells[int(idx)]
            if all(
                np.hypot(xy[0] - p_xy[0], xy[1] - p_xy[1]) >= min_separation
                for _, p_xy in picked
            ):
                picked.append((coord, xy))
                if len(picked) == count:
                    return [
                        PickOrderItem(
                            color=chosen_colors[i],
                            board_coord=picked[i][0],
                            target_xy=picked[i][1],
                        )
                        for i in range(count)
                    ]

    raise RuntimeError("Failed to sample mutually separated reachable chessboard coordinates")


def is_cylinder_at_board_target(
    cyl_pos_world: np.ndarray,
    target_xy: tuple[float, float],
    xy_tol: float = 0.015,
) -> bool:
    """Evaluation check: verify settled cylinder stands upright on the chessboard within xy_tol."""
    pos = np.asarray(cyl_pos_world, dtype=np.float64).reshape(3)
    xy_err = float(np.hypot(float(pos[0]) - target_xy[0], float(pos[1]) - target_xy[1]))
    # Upright COM on Z_MAT=0.001 is Z=0.021 m (toppled cylinder COM drops to Z=0.016 m)
    return xy_err <= xy_tol and (0.0185 < float(pos[2]) < 0.026)


class MultiColorSortingRunner:
    """Executes pure-2D-vision multi-color supply-box picking and chessboard grid placement."""

    def __init__(
        self,
        backend: ArmBackend,
        kinematics: ArmKinematics | None = None,
    ) -> None:
        self._backend = backend
        self._kin = ArmKinematics() if kinematics is None else kinematics

    def _move_cartesian_vertical(
        self,
        xy: tuple[float, float],
        z_waypoints: list[float],
        q_seed: np.ndarray,
        max_vel: float,
        settle_last: float = 0.15,
    ) -> tuple[bool, np.ndarray, str]:
        q_cur = q_seed.copy()
        for idx, z_val in enumerate(z_waypoints):
            target = np.array([xy[0], xy[1], z_val], dtype=np.float64)
            ik = self._kin.solve_ik(target, R_DOWN, q_init=q_cur)
            if not ik.converged:
                return False, q_cur, f"IK failed at {target.tolist()} (err={ik.pos_err:.4f}m)"
            is_last = idx == len(z_waypoints) - 1
            self._backend.move_joints(
                ik.q,
                max_vel=max_vel,
                settle_sec=settle_last if is_last else 0.03,
            )
            q_cur = ik.q
        return True, q_cur, "ok"

    def run_episode(self, order: list[PickOrderItem]) -> SortingEpisodeResult:
        if getattr(self._backend, "tool_mode", "gripper") != "gripper":
            return SortingEpisodeResult(
                False,
                "WRONG_TOOL_MODE",
                "当前已安装电磁铁，请先手动切换为平行夹爪后再执行积木分拣",
                [],
                {},
                None,
            )
        if not order:
            return SortingEpisodeResult(
                False, "VALIDATE_ORDER", "empty sorting order", [], {}, None
            )

        # 1. MOVE_OVERVIEW
        self._backend.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.10)
        ik_ov = self._kin.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN)
        if not ik_ov.converged:
            return SortingEpisodeResult(
                False, "MOVE_OVERVIEW", "sorting overview IK failed", [], {}, None
            )
        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.25)

        # 2. DETECT all cylinders present in the 3 supply boxes from a single wrist frame
        rgb = self._backend.capture_wrist_rgb()
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        det_res = locate_cylinders_in_supply_boxes(rgb, cam_pos, cam_rot)
        all_detected = {
            c: d.xy_world.copy() for c, d in det_res.detections.items()
        }

        if not det_res.ok:
            return SortingEpisodeResult(
                False,
                "DETECT",
                det_res.reason,
                [],
                all_detected,
                det_res.annotated_bgr,
            )

        missing = [it.color for it in order if it.color not in det_res.detections]
        if missing:
            return SortingEpisodeResult(
                False,
                "DETECT",
                f"demanded color(s) not detected in supply boxes: {missing}",
                [],
                all_detected,
                det_res.annotated_bgr,
            )

        item_records: list[ItemExecutionRecord] = []

        # 3. Sequential pick-from-box -> place-on-chessboard loop
        for item in order:
            det = det_res.detections[item.color]
            dx, dy = float(det.xy_world[0]), float(det.xy_world[1])
            tx, ty = item.target_xy

            self._backend.set_gripper(GRIPPER_BOX_PREOPEN, hold_sec=0.12)
            ik_box_hi = self._kin.solve_ik(
                np.array([dx, dy, SORTING_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
            )
            if not ik_box_hi.converged:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "PRE_GRASP_BOX", False, "box pre-grasp IK failed",
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "PRE_GRASP_BOX", rec.reason, item_records, all_detected, det_res.annotated_bgr
                )
            self._backend.move_joints(
                ik_box_hi.q, max_vel=0.85 * MAX_JOINT_VEL, settle_sec=0.15
            )

            ok_desc, q_grasp, msg = self._move_cartesian_vertical(
                (dx, dy),
                [0.075, 0.045, BOX_GRASP_TCP_Z],
                q_seed=ik_box_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.18,
            )
            if not ok_desc:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "DESCEND_BOX", False, msg,
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "DESCEND_BOX", msg, item_records, all_detected, det_res.annotated_bgr
                )

            self._backend.set_gripper(0.008, hold_sec=0.45)

            ok_lift, _, msg = self._move_cartesian_vertical(
                (dx, dy),
                [0.070, SORTING_TRANSIT_Z],
                q_seed=q_grasp,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.15,
            )
            if not ok_lift:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "LIFT_BOX", False, msg,
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "LIFT_BOX", msg, item_records, all_detected, det_res.annotated_bgr
                )

            if self._backend.get_gripper_opening() < 0.020:
                reason = f"gripper closed empty after lifting {item.color} cylinder"
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "LIFT_BOX", False, reason,
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "LIFT_BOX", reason, item_records, all_detected, det_res.annotated_bgr
                )

            ik_board_hi = self._kin.solve_ik(
                np.array([tx, ty, SORTING_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
            )
            if not ik_board_hi.converged:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "MOVE_ABOVE_BOARD", False, "board transit IK failed",
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "MOVE_ABOVE_BOARD", rec.reason, item_records, all_detected, det_res.annotated_bgr
                )
            self._backend.move_joints(
                ik_board_hi.q, max_vel=0.80 * MAX_JOINT_VEL, settle_sec=0.15
            )

            ok_place, q_place, msg = self._move_cartesian_vertical(
                (tx, ty),
                [0.070, 0.042, BOARD_PLACE_TCP_Z],
                q_seed=ik_board_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.18,
            )
            if not ok_place:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "DESCEND_BOARD", False, msg,
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "DESCEND_BOARD", msg, item_records, all_detected, det_res.annotated_bgr
                )

            self._backend.set_gripper(GRIPPER_BOARD_RELEASE, hold_sec=0.45)

            ok_ret, _, msg = self._move_cartesian_vertical(
                (tx, ty),
                [0.065, SORTING_TRANSIT_Z],
                q_seed=q_place,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.12,
            )
            if not ok_ret:
                rec = ItemExecutionRecord(
                    item.color, item.board_coord, item.target_xy, det.box_index, det.xy_world.copy(),
                    "RETREAT_BOARD", False, msg,
                )
                item_records.append(rec)
                return SortingEpisodeResult(
                    False, "RETREAT_BOARD", msg, item_records, all_detected, det_res.annotated_bgr
                )

            item_records.append(
                ItemExecutionRecord(
                    color=item.color,
                    board_coord=item.board_coord,
                    target_xy=item.target_xy,
                    detected_box_index=det.box_index,
                    detected_xy=det.xy_world.copy(),
                    stage_reached="PLACED",
                    success=True,
                    reason="ok",
                )
            )

        # 4. RETURN_OVERVIEW
        self._backend.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.10)
        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.20)

        return SortingEpisodeResult(
            success=True,
            stage_reached="COMPLETE",
            reason="ok",
            items=item_records,
            all_detected=all_detected,
            detection_annotated_bgr=det_res.annotated_bgr,
        )


def world_xy_to_nearest_chessboard_coord(
    xy: tuple[float, float] | np.ndarray,
    max_snap_m: float = 0.015,
) -> str | None:
    """Return nearest 'A1'..'O15' intersection label if within max_snap_m, else None."""
    arr = np.asarray(xy, dtype=np.float64).reshape(2)
    wx, wy = float(arr[0]), float(arr[1])
    half_board = 0.5 * CHESSBOARD_SIZE
    step = CHESSBOARD_SIZE / 14.0
    cx, cy = SORTING_WORKMAT_CENTER_XY

    row_idx = int(round((wx - (cx - half_board)) / step))
    col_idx = int(round(((cy + half_board) - wy) / step))
    if not (0 <= row_idx < 15 and 0 <= col_idx < 15):
        return None
    snap_x = cx - half_board + row_idx * step
    snap_y = cy + half_board - col_idx * step
    if float(np.hypot(wx - snap_x, wy - snap_y)) > max_snap_m:
        return None
    return f"{_VALID_COLS[col_idx]}{row_idx + 1}"


def list_reachable_chessboard_coords(kinematics: ArmKinematics) -> set[str]:
    """Return all 'A1'..'O15' intersections where vertical place/lift IK converges."""
    reachable: set[str] = set()
    for col_ch in _VALID_COLS:
        for row_num in range(1, 16):
            coord = f"{col_ch}{row_num}"
            xy = chessboard_coord_to_world_xy(coord)
            if _is_board_xy_reachable(kinematics, xy):
                reachable.add(coord)
    return reachable


@dataclass(frozen=True)
class InteractiveActionItem:
    color: str
    dest_kind: str   # "board" or "box"
    dest_label: str  # "A1".."O15", or "BOX" | "B0" | "B1" | "B2"
    target_xy: tuple[float, float] | None


def parse_interactive_command(
    spec: str,
    kinematics: ArmKinematics | None = None,
    min_target_separation: float = 0.055,
) -> list[InteractiveActionItem]:
    """Parse bidirectional command spec, e.g. 'red:H8, blue:BOX, yellow:B1'."""
    raw = spec.strip()
    if not raw:
        raise ValueError("指令不能为空，例如: red:H8 或 blue:D4,red:BOX")

    entries = [part.strip() for part in raw.split(",") if part.strip()]
    if not entries or len(entries) > len(CYLINDER_COLORS):
        raise ValueError(f"单次指令支持 1..{len(CYLINDER_COLORS)} 项，当前为 {len(entries)} 项")

    items: list[InteractiveActionItem] = []
    seen_colors: set[str] = set()
    seen_boxes: set[str] = set()

    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"无效指令格式 {entry!r}，应为 '<color>:<A1..O15|BOX|B0..B2>'")
        color_part, dest_part = entry.split(":", 1)
        color = color_part.strip().lower()
        if color not in CYLINDER_COLORS:
            raise ValueError(f"不支持的颜色 {color!r}，可选: {CYLINDER_COLORS}")
        if color in seen_colors:
            raise ValueError(f"单次指令中颜色 {color!r} 重复")

        dest = dest_part.strip().upper()
        if dest in ("BOX", "B0", "B1", "B2"):
            if dest in ("B0", "B1", "B2"):
                if dest in seen_boxes:
                    raise ValueError(f"单次指令中多个圆柱不能同时指定放入同一放置盒 {dest}")
                seen_boxes.add(dest)
                box_xy = SUPPLY_BOX_CENTERS_XY[int(dest[1])]
                items.append(InteractiveActionItem(color, "box", dest, box_xy))
            else:
                items.append(InteractiveActionItem(color, "box", "BOX", None))
        else:
            target_xy = chessboard_coord_to_world_xy(dest)
            if kinematics is not None and not _is_board_xy_reachable(kinematics, target_xy):
                raise ValueError(
                    f"棋盘格点 {dest} ({target_xy[0]:.3f}, {target_xy[1]:.3f})m 超出 RM65 垂直可达范围"
                )
            for prev in items:
                if prev.dest_kind == "board" and prev.target_xy is not None:
                    dist = float(
                        np.hypot(target_xy[0] - prev.target_xy[0], target_xy[1] - prev.target_xy[1])
                    )
                    if dist < min_target_separation:
                        raise ValueError(
                            f"目标格点 {prev.dest_label} 与 {dest} 间距过近 "
                            f"({dist * 1000:.1f} mm < {min_target_separation * 1000:.1f} mm)"
                        )
            items.append(InteractiveActionItem(color, "board", dest, target_xy))

        seen_colors.add(color)

    return items


class InteractiveSortingSession:
    """Persistent vision-guided session supporting box<->board picks, board repositioning, and resets."""

    def __init__(
        self,
        backend: MuJoCoArmBackend,
        kinematics: ArmKinematics | None = None,
        seed: int = 42,
        on_status: Callable[[str, WorkspaceDetectionResult | None], None] | None = None,
    ) -> None:
        self._backend = backend
        self._kin = ArmKinematics() if kinematics is None else kinematics
        self._rng = np.random.default_rng(seed)
        self._on_status = on_status
        self._last_scan: WorkspaceDetectionResult | None = None

    @property
    def last_scan(self) -> WorkspaceDetectionResult | None:
        return self._last_scan

    def _emit(self, message: str, scan: WorkspaceDetectionResult | None = None) -> None:
        if self._on_status is not None:
            self._on_status(message, self._last_scan if scan is None else scan)

    def _move_cartesian_vertical(
        self,
        xy: tuple[float, float],
        z_waypoints: list[float],
        q_seed: np.ndarray,
        max_vel: float,
        settle_last: float = 0.15,
    ) -> tuple[bool, np.ndarray, str]:
        q_cur = q_seed.copy()
        for idx, z_val in enumerate(z_waypoints):
            target = np.array([xy[0], xy[1], z_val], dtype=np.float64)
            ik = self._kin.solve_ik(target, R_DOWN, q_init=q_cur)
            if not ik.converged:
                return False, q_cur, f"IK failed at {target.tolist()} (err={ik.pos_err:.4f}m)"
            is_last = idx == len(z_waypoints) - 1
            self._backend.move_joints(
                ik.q,
                max_vel=max_vel,
                settle_sec=settle_last if is_last else 0.03,
            )
            q_cur = ik.q
        return True, q_cur, "ok"

    def scan_workspace(self) -> WorkspaceDetectionResult:
        self._backend.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.08)
        ik_ov = self._kin.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN)
        if not ik_ov.converged:
            res = WorkspaceDetectionResult(
                ok=False,
                reason="sorting overview IK failed",
                detections={},
                detected_marker_ids=[],
                annotated_bgr=np.zeros((720, 960, 3), dtype=np.uint8),
            )
            self._last_scan = res
            self._emit("俯拍位逆解失败", res)
            return res

        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.22)
        rgb = self._backend.capture_wrist_rgb()
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        scan = locate_workspace_cylinders(rgb, cam_pos, cam_rot)
        self._last_scan = scan
        if scan.ok:
            summary_parts = []
            for color in CYLINDER_COLORS:
                det = scan.detections.get(color)
                if det is None:
                    continue
                if det.zone == "box":
                    summary_parts.append(f"{color}@B{det.box_index}")
                else:
                    coord = world_xy_to_nearest_chessboard_coord(det.xy_world) or "棋盘"
                    summary_parts.append(f"{color}@{coord}")
            self._emit(f"扫描完成: {', '.join(summary_parts) or '未检测到圆柱'}", scan)
        else:
            self._emit(f"视觉扫描失败: {scan.reason}", scan)
        return scan

    def reset_random_boxes(self) -> WorkspaceDetectionResult:
        box_colors = list(CYLINDER_COLORS)
        self._rng.shuffle(box_colors)
        spawn_map: dict[str, tuple[float, float]] = {}
        for box_idx, color in enumerate(box_colors):
            bx, by = SUPPLY_BOX_CENTERS_XY[box_idx]
            dx = float(self._rng.uniform(-SUPPLY_BOX_SPAWN_JITTER, SUPPLY_BOX_SPAWN_JITTER))
            dy = float(self._rng.uniform(-SUPPLY_BOX_SPAWN_JITTER, SUPPLY_BOX_SPAWN_JITTER))
            spawn_map[color] = (bx + dx, by + dy)

        self._backend.reset_sorting_scene(spawn_map)
        return self.scan_workspace()

    def execute_spec(self, spec: str) -> SortingEpisodeResult:
        last_img = self._last_scan.annotated_bgr if self._last_scan is not None else None
        if getattr(self._backend, "tool_mode", "gripper") != "gripper":
            msg = "当前已安装电磁铁，请先手动切换为平行夹爪后再执行积木分拣"
            self._emit(msg)
            return SortingEpisodeResult(False, "WRONG_TOOL_MODE", msg, [], {}, last_img)
        try:
            actions = parse_interactive_command(spec, self._kin)
        except ValueError as exc:
            self._emit(f"指令校验失败: {exc}")
            return SortingEpisodeResult(False, "VALIDATE_ORDER", str(exc), [], {}, last_img)

        self._emit("正在进行腕部视觉扫描...")
        scan = self.scan_workspace()
        all_detected = {c: d.xy_world.copy() for c, d in scan.detections.items()}
        if not scan.ok:
            return SortingEpisodeResult(False, "DETECT", scan.reason, [], all_detected, scan.annotated_bgr)

        # Live workspace belief derived purely from wrist vision (updated after each placed step)
        live_state: dict[str, tuple[str, np.ndarray, int | None]] = {
            c: (d.zone, d.xy_world.copy(), d.box_index)
            for c, d in scan.detections.items()
        }

        missing = [act.color for act in actions if act.color not in live_state]
        if missing:
            msg = f"未在工作区检测到颜色: {missing}"
            self._emit(msg, scan)
            return SortingEpisodeResult(False, "DETECT", msg, [], all_detected, scan.annotated_bgr)

        item_records: list[ItemExecutionRecord] = []

        for act in actions:
            src_zone, src_xy_arr, src_box_idx = live_state[act.color]
            sx, sy = float(src_xy_arr[0]), float(src_xy_arr[1])

            if act.dest_kind == "board":
                assert act.target_xy is not None
                dst_xy = act.target_xy
                dst_place_z = BOARD_PLACE_TCP_Z
                dst_box_idx: int | None = None

                if src_zone == "board" and float(np.hypot(sx - dst_xy[0], sy - dst_xy[1])) < 0.008:
                    item_records.append(
                        ItemExecutionRecord(
                            act.color, act.dest_label, dst_xy, src_box_idx, src_xy_arr.copy(),
                            "PLACED", True, "already at target",
                        )
                    )
                    continue

                for other_color, (other_zone, other_xy, _) in live_state.items():
                    if other_color == act.color or other_zone != "board":
                        continue
                    dist = float(np.hypot(float(other_xy[0]) - dst_xy[0], float(other_xy[1]) - dst_xy[1]))
                    if dist < 0.055:
                        msg = (
                            f"碰撞保护: {act.color}->{act.dest_label} 距棋盘上已有 "
                            f"{other_color} 过近 ({dist * 1000:.1f} mm < 55 mm)"
                        )
                        self._emit(msg, scan)
                        rec = ItemExecutionRecord(
                            act.color, act.dest_label, dst_xy, src_box_idx, src_xy_arr.copy(),
                            "COLLISION_GUARD", False, msg,
                        )
                        item_records.append(rec)
                        return SortingEpisodeResult(
                            False, "COLLISION_GUARD", msg, item_records, all_detected, scan.annotated_bgr
                        )
            else:
                occupied_boxes = {
                    b
                    for c, (z, _, b) in live_state.items()
                    if z == "box" and c != act.color and b is not None
                }
                if act.dest_label == "BOX":
                    if src_zone == "box":
                        target_b = src_box_idx if src_box_idx is not None else 0
                        item_records.append(
                            ItemExecutionRecord(
                                act.color, f"B{target_b}", SUPPLY_BOX_CENTERS_XY[target_b],
                                src_box_idx, src_xy_arr.copy(), "PLACED", True, "already in box",
                            )
                        )
                        continue
                    free_boxes = [idx for idx in range(len(SUPPLY_BOX_CENTERS_XY)) if idx not in occupied_boxes]
                    if not free_boxes:
                        msg = "没有空闲放置盒可放回"
                        self._emit(msg, scan)
                        rec = ItemExecutionRecord(
                            act.color, act.dest_label, (0.0, 0.0), src_box_idx, src_xy_arr.copy(),
                            "COLLISION_GUARD", False, msg,
                        )
                        item_records.append(rec)
                        return SortingEpisodeResult(
                            False, "COLLISION_GUARD", msg, item_records, all_detected, scan.annotated_bgr
                        )
                    dst_box_idx = free_boxes[0]
                else:
                    dst_box_idx = int(act.dest_label[1])
                    if src_zone == "box" and src_box_idx == dst_box_idx:
                        item_records.append(
                            ItemExecutionRecord(
                                act.color, act.dest_label, SUPPLY_BOX_CENTERS_XY[dst_box_idx],
                                src_box_idx, src_xy_arr.copy(), "PLACED", True, "already in box",
                            )
                        )
                        continue
                    if dst_box_idx in occupied_boxes:
                        msg = f"碰撞保护: 放置盒 B{dst_box_idx} 已有其他圆柱"
                        self._emit(msg, scan)
                        rec = ItemExecutionRecord(
                            act.color, act.dest_label, SUPPLY_BOX_CENTERS_XY[dst_box_idx],
                            src_box_idx, src_xy_arr.copy(), "COLLISION_GUARD", False, msg,
                        )
                        item_records.append(rec)
                        return SortingEpisodeResult(
                            False, "COLLISION_GUARD", msg, item_records, all_detected, scan.annotated_bgr
                        )

                dst_xy = SUPPLY_BOX_CENTERS_XY[dst_box_idx]
                dst_place_z = BOX_PLACE_TCP_Z

            src_grasp_z = BOX_GRASP_TCP_Z if src_zone == "box" else BOARD_GRASP_TCP_Z
            dst_disp = act.dest_label if act.dest_kind == "board" else f"B{dst_box_idx}"
            self._emit(f"正在抓取 {act.color} -> {dst_disp} ...", scan)

            self._backend.set_gripper(GRIPPER_BOX_PREOPEN, hold_sec=0.10)
            ik_src_hi = self._kin.solve_ik(
                np.array([sx, sy, SORTING_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
            )
            if not ik_src_hi.converged:
                msg = f"源位置预抓取逆解失败 ({sx:.3f}, {sy:.3f})"
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "PRE_GRASP", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "PRE_GRASP", msg, item_records, all_detected, scan.annotated_bgr
                )
            self._backend.move_joints(ik_src_hi.q, max_vel=0.85 * MAX_JOINT_VEL, settle_sec=0.12)

            ok_desc, q_grasp, msg = self._move_cartesian_vertical(
                (sx, sy),
                [0.075, 0.045, src_grasp_z],
                q_seed=ik_src_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.16,
            )
            if not ok_desc:
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "DESCEND_SRC", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "DESCEND_SRC", msg, item_records, all_detected, scan.annotated_bgr
                )

            self._backend.set_gripper(0.008, hold_sec=0.45)

            ok_lift, _, msg = self._move_cartesian_vertical(
                (sx, sy),
                [0.070, SORTING_TRANSIT_Z],
                q_seed=q_grasp,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.12,
            )
            if not ok_lift:
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "LIFT_SRC", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "LIFT_SRC", msg, item_records, all_detected, scan.annotated_bgr
                )

            if self._backend.get_gripper_opening() < 0.020:
                msg = f"夹爪空夹: 未抓起 {act.color} 圆柱"
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "LIFT_SRC", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "LIFT_SRC", msg, item_records, all_detected, scan.annotated_bgr
                )

            ik_dst_hi = self._kin.solve_ik(
                np.array([dst_xy[0], dst_xy[1], SORTING_TRANSIT_Z], dtype=np.float64),
                R_DOWN,
            )
            if not ik_dst_hi.converged:
                msg = f"目标位上方逆解失败 ({dst_xy[0]:.3f}, {dst_xy[1]:.3f})"
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "MOVE_ABOVE_DST", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "MOVE_ABOVE_DST", msg, item_records, all_detected, scan.annotated_bgr
                )
            self._backend.move_joints(ik_dst_hi.q, max_vel=0.80 * MAX_JOINT_VEL, settle_sec=0.12)

            ok_place, q_place, msg = self._move_cartesian_vertical(
                dst_xy,
                [0.070, 0.042, dst_place_z],
                q_seed=ik_dst_hi.q,
                max_vel=0.45 * MAX_JOINT_VEL,
                settle_last=0.16,
            )
            if not ok_place:
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "DESCEND_DST", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "DESCEND_DST", msg, item_records, all_detected, scan.annotated_bgr
                )

            self._backend.set_gripper(GRIPPER_BOARD_RELEASE, hold_sec=0.45)

            ok_ret, _, msg = self._move_cartesian_vertical(
                dst_xy,
                [0.065, SORTING_TRANSIT_Z],
                q_seed=q_place,
                max_vel=0.60 * MAX_JOINT_VEL,
                settle_last=0.12,
            )
            if not ok_ret:
                rec = ItemExecutionRecord(
                    act.color, dst_disp, dst_xy, src_box_idx, src_xy_arr.copy(),
                    "RETREAT_DST", False, msg,
                )
                item_records.append(rec)
                self._emit(msg, scan)
                return SortingEpisodeResult(
                    False, "RETREAT_DST", msg, item_records, all_detected, scan.annotated_bgr
                )

            live_state[act.color] = (
                act.dest_kind,
                np.array([dst_xy[0], dst_xy[1]], dtype=np.float64),
                dst_box_idx,
            )
            item_records.append(
                ItemExecutionRecord(
                    color=act.color,
                    board_coord=dst_disp,
                    target_xy=dst_xy,
                    detected_box_index=src_box_idx,
                    detected_xy=src_xy_arr.copy(),
                    stage_reached="PLACED",
                    success=True,
                    reason="ok",
                )
            )

        # Return to overview and refresh visual scan so UI always reflects actual camera state
        post_scan = self.scan_workspace()
        post_detected = {c: d.xy_world.copy() for c, d in post_scan.detections.items()}
        done_desc = ", ".join(f"{r.color}->{r.board_coord}" for r in item_records)
        self._emit(f"已完成: {done_desc}", post_scan)
        return SortingEpisodeResult(
            success=True,
            stage_reached="COMPLETE",
            reason="ok",
            items=item_records,
            all_detected=post_detected,
            detection_annotated_bgr=post_scan.annotated_bgr,
        )

    def return_all_to_boxes(self) -> SortingEpisodeResult:
        scan = self._last_scan if self._last_scan is not None else self.scan_workspace()
        on_board = [c for c in CYLINDER_COLORS if c in scan.detections and scan.detections[c].zone == "board"]
        if not on_board:
            self._emit("所有圆柱已在放置盒内", scan)
            return SortingEpisodeResult(
                True,
                "COMPLETE",
                "所有圆柱已在放置盒内",
                [],
                {c: d.xy_world.copy() for c, d in scan.detections.items()},
                scan.annotated_bgr,
            )
        spec = ",".join(f"{c}:BOX" for c in on_board)
        return self.execute_spec(spec)
