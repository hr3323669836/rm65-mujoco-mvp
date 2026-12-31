"""Hardware-agnostic manual teach-pendant controller (single-joint, Cartesian, end-effector)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rm65_mvp.config import (
    GOMOKU_OVERVIEW_TCP_POS,
    GRIPPER_BOX_PREOPEN,
    GRIPPER_MAX_OPENING,
    JOINT_LOWER,
    JOINT_UPPER,
    MAX_JOINT_VEL,
    R_DOWN,
    SORTING_OVERVIEW_TCP_POS,
    WRIST_CAM_FOVY_DEG,
)
from rm65_mvp.hal import ArmBackend
from rm65_mvp.kinematics import ArmKinematics

JOINT_LABELS_CN: tuple[str, ...] = (
    "J1 腰转",
    "J2 肩部",
    "J3 肘部",
    "J4 腕转",
    "J5 腕摆",
    "J6 工具转",
)
JOINT_SHORT_NAMES_CN: tuple[str, ...] = (
    "腰转",
    "肩部",
    "肘部",
    "腕转",
    "腕摆",
    "工具转",
)

# (joint_step_rad, cartesian_step_m, label_cn) — retained for discrete scripted helpers
STEP_PRESETS: dict[str, tuple[float, float, str]] = {
    "fine": (float(np.deg2rad(1.0)), 0.002, "精细 1°/2mm"),
    "normal": (float(np.deg2rad(5.0)), 0.010, "标准 5°/10mm"),
    "fast": (float(np.deg2rad(15.0)), 0.030, "快速 15°/30mm"),
}

# (joint_vel_rad_s, cartesian_vel_m_s, label_cn) — used by continuous press-and-hold jogging
JOG_SPEED_PRESETS: dict[str, tuple[float, float, str]] = {
    "fine": (0.20, 0.025, "慢速 · 精细"),
    "normal": (0.55, 0.075, "标准 · 中速"),
    "fast": (1.10, 0.150, "快速 · 高速"),
}

# Finger pads extend 15 mm below tcp_site (0.095 - 0.080 m in Link6); magnet_tcp_site is the pole face.
MIN_CARTESIAN_TCP_Z: dict[str, float] = {
    "gripper": 0.018,
    "electromagnet": 0.0075,
}
MAX_CARTESIAN_TCP_Z: float = 0.420
MIN_TIP_WORLD_Z: float = 0.003
GRIPPER_GRASP_TARGET: float = 0.008


@dataclass
class ManualTelemetry:
    tool_mode: str
    q_rad: np.ndarray
    q_deg: np.ndarray
    joint_near_limit: tuple[bool, ...]
    tcp_pos: np.ndarray
    tcp_rot: np.ndarray
    tilt_from_vertical_deg: float
    gripper_opening_m: float
    electromagnet_on: bool
    has_stone: bool


@dataclass
class ManualJogResult:
    ok: bool
    stage: str
    limit_hit: bool
    message: str
    telemetry: ManualTelemetry


class ManualJogController:
    """Executes safe manual joint jogs, Cartesian jogs, and tool actuation via ArmBackend."""

    def __init__(
        self,
        backend: ArmBackend,
        kinematics: ArmKinematics | None = None,
    ) -> None:
        self._backend = backend
        self._kin = (
            ArmKinematics(tool_mode=backend.tool_mode)
            if kinematics is None
            else kinematics
        )
        self._last_cartesian_q: np.ndarray | None = None
        self._cartesian_ref_pos: np.ndarray | None = None
        self._cartesian_ref_rot: np.ndarray | None = None
        self._cont_joint_q_cmd: np.ndarray | None = None
        self._cont_joint_idx: int | None = None
        self._sync_kin_tool()

    def _sync_kin_tool(self) -> str:
        mode = self._backend.tool_mode
        if self._kin.tool_mode != mode:
            self._kin.set_tool_mode(mode)
            self._last_cartesian_q = None
            self._cartesian_ref_pos = None
            self._cartesian_ref_rot = None
            self._cont_joint_q_cmd = None
            self._cont_joint_idx = None
        return mode

    def invalidate_orientation_lock(self) -> None:
        """Clear cached Cartesian pose/orientation lock after external or single-joint moves."""
        self._last_cartesian_q = None
        self._cartesian_ref_pos = None
        self._cartesian_ref_rot = None
        self._cont_joint_q_cmd = None
        self._cont_joint_idx = None

    def get_telemetry(self) -> ManualTelemetry:
        mode = self._sync_kin_tool()
        q = self._backend.get_joint_positions()
        q_deg = np.rad2deg(q)
        margin = float(np.deg2rad(2.0))
        near_limit = tuple(
            bool((q[i] - JOINT_LOWER[i] <= margin) or (JOINT_UPPER[i] - q[i] <= margin))
            for i in range(6)
        )
        tcp_pos, tcp_rot = self._kin.forward_tcp(q)
        down_dot = float(np.dot(tcp_rot[:, 2], np.array([0.0, 0.0, -1.0], dtype=np.float64)))
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(down_dot, -1.0, 1.0))))
        return ManualTelemetry(
            tool_mode=mode,
            q_rad=q.copy(),
            q_deg=q_deg.copy(),
            joint_near_limit=near_limit,
            tcp_pos=tcp_pos.copy(),
            tcp_rot=tcp_rot.copy(),
            tilt_from_vertical_deg=tilt_deg,
            gripper_opening_m=float(self._backend.get_gripper_opening()),
            electromagnet_on=bool(self._backend.is_electromagnet_energized()),
            has_stone=bool(self._backend.has_grasped_stone()),
        )

    def jog_joint(
        self,
        joint_index: int,
        delta_rad: float,
        max_vel: float = 0.70 * MAX_JOINT_VEL,
    ) -> ManualJogResult:
        if not (0 <= joint_index < 6):
            raise ValueError(f"joint_index must be in 0..5, got {joint_index}")

        mode = self._sync_kin_tool()
        self.invalidate_orientation_lock()

        q_cur = self._backend.get_joint_positions()
        q_raw = float(q_cur[joint_index]) + float(delta_rad)
        q_clamped = float(np.clip(q_raw, JOINT_LOWER[joint_index], JOINT_UPPER[joint_index]))
        limit_hit = abs(q_clamped - q_raw) > 1e-6

        if abs(q_clamped - float(q_cur[joint_index])) < 3e-3:
            return ManualJogResult(
                ok=False,
                stage="SOFT_LIMIT",
                limit_hit=True,
                message=f"{JOINT_LABELS_CN[joint_index]} 已达软限位 ({np.rad2deg(q_clamped):+.1f}°)，已停止",
                telemetry=self.get_telemetry(),
            )

        q_target = q_cur.copy()
        q_target[joint_index] = q_clamped

        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)
        cand_pos, cand_rot = self._kin.forward_tcp(q_target)
        tip_ext = 0.015 if mode == "gripper" else 0.0
        cur_tip_z = float(cur_pos[2] + tip_ext * cur_rot[2, 2])
        cand_tip_z = float(cand_pos[2] + tip_ext * cand_rot[2, 2])
        if cand_tip_z < MIN_TIP_WORLD_Z and cand_tip_z < cur_tip_z:
            return ManualJogResult(
                ok=False,
                stage="TABLE_GUARD",
                limit_hit=True,
                message=f"桌面防撞保护: 末端最低点过低 ({cand_tip_z * 1000.0:.1f}mm)，已阻止下压",
                telemetry=self.get_telemetry(),
            )

        self._backend.move_joints(
            q_target,
            max_vel=min(float(max_vel), MAX_JOINT_VEL),
            settle_sec=0.25,
        )
        tel = self.get_telemetry()
        suffix = "（已触发软限位截断）" if limit_hit else ""
        return ManualJogResult(
            ok=True,
            stage="SOFT_LIMIT" if limit_hit else "JOG_JOINT",
            limit_hit=limit_hit,
            message=f"{JOINT_LABELS_CN[joint_index]} 点动至 {tel.q_deg[joint_index]:+.1f}°{suffix}",
            telemetry=tel,
        )

    def jog_cartesian(
        self,
        dx: float,
        dy: float,
        dz: float,
        max_vel: float = 0.65 * MAX_JOINT_VEL,
    ) -> ManualJogResult:
        mode = self._sync_kin_tool()
        q_cur = self._backend.get_joint_positions()
        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)

        if (
            self._last_cartesian_q is None
            or self._cartesian_ref_pos is None
            or self._cartesian_ref_rot is None
            or float(np.max(np.abs(q_cur - self._last_cartesian_q))) > 0.035
        ):
            rot_diff = float(np.linalg.norm(Rotation.from_matrix(R_DOWN @ cur_rot.T).as_rotvec()))
            self._cartesian_ref_pos = cur_pos.copy()
            self._cartesian_ref_rot = R_DOWN.copy() if rot_diff < 0.035 else cur_rot.copy()

        delta = np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
        target_pos = self._cartesian_ref_pos + delta

        z_min = MIN_CARTESIAN_TCP_Z[mode]
        limit_hit = False
        stage = "JOG_CARTESIAN"

        if dz < 0.0 and float(target_pos[2]) < z_min:
            if float(self._cartesian_ref_pos[2]) <= z_min + 2e-4:
                return ManualJogResult(
                    ok=False,
                    stage="Z_FLOOR",
                    limit_hit=True,
                    message=f"已达安全高度下限 Z={z_min * 1000.0:.1f}mm，已阻止碰撞桌面",
                    telemetry=self.get_telemetry(),
                )
            target_pos[2] = z_min
            limit_hit = True
            stage = "Z_FLOOR"

        if dz > 0.0 and float(target_pos[2]) > MAX_CARTESIAN_TCP_Z:
            if float(self._cartesian_ref_pos[2]) >= MAX_CARTESIAN_TCP_Z - 2e-4:
                return ManualJogResult(
                    ok=False,
                    stage="Z_CEILING",
                    limit_hit=True,
                    message=f"已达高度上限 Z={MAX_CARTESIAN_TCP_Z * 1000.0:.0f}mm",
                    telemetry=self.get_telemetry(),
                )
            target_pos[2] = MAX_CARTESIAN_TCP_Z
            limit_hit = True
            stage = "Z_CEILING"

        ik = self._kin.solve_ik(target_pos, self._cartesian_ref_rot, q_init=q_cur)
        step_len = float(np.linalg.norm(target_pos - self._cartesian_ref_pos))
        max_jump = max(0.95, 18.0 * step_len)
        if (not ik.converged) or float(np.max(np.abs(ik.q - q_cur))) > max_jump:
            return ManualJogResult(
                ok=False,
                stage="IK_LIMIT",
                limit_hit=True,
                message=(
                    f"目标位置 ({target_pos[0]*1000:.0f}, {target_pos[1]*1000:.0f}, "
                    f"{target_pos[2]*1000:.0f})mm 超出当前姿态连续可达空间，已安全拦截"
                ),
                telemetry=self.get_telemetry(),
            )

        self._backend.move_joints(
            ik.q,
            max_vel=min(float(max_vel), MAX_JOINT_VEL),
            settle_sec=0.35,
        )
        self._cartesian_ref_pos = target_pos.copy()
        self._last_cartesian_q = self._backend.get_joint_positions().copy()
        tel = self.get_telemetry()
        p_mm = tel.tcp_pos * 1000.0
        suffix = "（已达高度边界截断）" if limit_hit else ""
        return ManualJogResult(
            ok=True,
            stage=stage,
            limit_hit=limit_hit,
            message=f"笛卡尔联动至 ({p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}) mm{suffix}",
            telemetry=tel,
        )

    def step_joint_continuous(
        self,
        joint_index: int,
        direction: float,
        preset: str = "normal",
        dt_sec: float = 0.04,
    ) -> ManualJogResult:
        if not (0 <= joint_index < 6):
            raise ValueError(f"joint_index must be in 0..5, got {joint_index}")
        if preset not in JOG_SPEED_PRESETS:
            raise ValueError(f"preset must be one of {tuple(JOG_SPEED_PRESETS)}, got {preset!r}")
        if dt_sec <= 0.0:
            raise ValueError(f"dt_sec must be > 0, got {dt_sec}")

        mode = self._sync_kin_tool()
        self._last_cartesian_q = None
        self._cartesian_ref_pos = None
        self._cartesian_ref_rot = None

        j_vel, _, _ = JOG_SPEED_PRESETS[preset]
        sign = 1.0 if float(direction) >= 0.0 else -1.0
        q_cur = self._backend.get_joint_positions()

        max_lead = 0.16  # Accommodates (kv + damping)/kp * 1.10 rad/s (~0.11 rad) + 1 slice (0.044 rad); J3-J6 saturate safely on forcerange first
        if (
            self._cont_joint_q_cmd is None
            or self._cont_joint_idx != joint_index
            or float(abs(self._cont_joint_q_cmd[joint_index] - q_cur[joint_index])) > max_lead
        ):
            self._cont_joint_q_cmd = q_cur.copy()
            self._cont_joint_idx = joint_index

        q_base = float(self._cont_joint_q_cmd[joint_index])
        q_raw = q_base + sign * j_vel * float(dt_sec)
        q_clamped = float(np.clip(q_raw, JOINT_LOWER[joint_index], JOINT_UPPER[joint_index]))
        # Bound command lead ahead of measured encoder angle to prevent windup under load.
        q_clamped = float(
            np.clip(
                q_clamped,
                float(q_cur[joint_index]) - max_lead,
                float(q_cur[joint_index]) + max_lead,
            )
        )
        limit_hit = abs(q_clamped - q_raw) > 1e-6 and (
            q_raw <= float(JOINT_LOWER[joint_index]) or q_raw >= float(JOINT_UPPER[joint_index])
        )

        at_lower = sign < 0.0 and float(q_cur[joint_index]) <= float(JOINT_LOWER[joint_index]) + 3e-3
        at_upper = sign > 0.0 and float(q_cur[joint_index]) >= float(JOINT_UPPER[joint_index]) - 3e-3
        if at_lower or at_upper or (limit_hit and abs(q_clamped - float(q_cur[joint_index])) < 3e-3):
            self._backend.stop_motion(settle_sec=0.03)
            self._cont_joint_q_cmd = None
            self._cont_joint_idx = None
            return ManualJogResult(
                ok=False,
                stage="SOFT_LIMIT",
                limit_hit=True,
                message=f"{JOINT_LABELS_CN[joint_index]} 已达软限位 ({np.rad2deg(q_clamped):+.1f}°)，已停止",
                telemetry=self.get_telemetry(),
            )

        q_target = self._cont_joint_q_cmd.copy()
        q_target[joint_index] = q_clamped

        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)
        cand_pos, cand_rot = self._kin.forward_tcp(q_target)
        tip_ext = 0.015 if mode == "gripper" else 0.0
        cur_tip_z = float(cur_pos[2] + tip_ext * cur_rot[2, 2])
        cand_tip_z = float(cand_pos[2] + tip_ext * cand_rot[2, 2])
        if cand_tip_z < MIN_TIP_WORLD_Z and cand_tip_z < cur_tip_z:
            self._backend.stop_motion(settle_sec=0.03)
            self._cont_joint_q_cmd = None
            self._cont_joint_idx = None
            return ManualJogResult(
                ok=False,
                stage="TABLE_GUARD",
                limit_hit=True,
                message=f"桌面防撞保护: 末端最低点过低 ({cand_tip_z * 1000.0:.1f}mm)，已停止",
                telemetry=self.get_telemetry(),
            )

        self._backend.stream_joint_target(q_target, duration_sec=float(dt_sec), max_vel=j_vel)
        self._cont_joint_q_cmd = q_target.copy()
        tel = self.get_telemetry()
        return ManualJogResult(
            ok=True,
            stage="SOFT_LIMIT" if limit_hit else "JOG_JOINT",
            limit_hit=limit_hit,
            message=f"{JOINT_LABELS_CN[joint_index]} 连续{'正向' if sign > 0 else '反向'}运动: {tel.q_deg[joint_index]:+.1f}°",
            telemetry=tel,
        )

    def step_cartesian_continuous(
        self,
        dx_dir: float,
        dy_dir: float,
        dz_dir: float,
        preset: str = "normal",
        dt_sec: float = 0.04,
    ) -> ManualJogResult:
        if preset not in JOG_SPEED_PRESETS:
            raise ValueError(f"preset must be one of {tuple(JOG_SPEED_PRESETS)}, got {preset!r}")
        if dt_sec <= 0.0:
            raise ValueError(f"dt_sec must be > 0, got {dt_sec}")

        dir_vec = np.array([float(dx_dir), float(dy_dir), float(dz_dir)], dtype=np.float64)
        dir_norm = float(np.linalg.norm(dir_vec))
        if dir_norm < 1e-9:
            raise ValueError("Cartesian continuous jog direction cannot be zero")
        unit_dir = dir_vec / dir_norm

        mode = self._sync_kin_tool()
        self._cont_joint_q_cmd = None
        self._cont_joint_idx = None

        _, c_vel, _ = JOG_SPEED_PRESETS[preset]
        step_m = c_vel * float(dt_sec)
        q_cur = self._backend.get_joint_positions()
        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)

        if (
            self._last_cartesian_q is None
            or self._cartesian_ref_pos is None
            or self._cartesian_ref_rot is None
            or float(np.max(np.abs(q_cur - self._last_cartesian_q))) > 0.16
        ):
            rot_diff = float(np.linalg.norm(Rotation.from_matrix(R_DOWN @ cur_rot.T).as_rotvec()))
            self._cartesian_ref_pos = cur_pos.copy()
            self._cartesian_ref_rot = R_DOWN.copy() if rot_diff < 0.035 else cur_rot.copy()
        else:
            ref_err = self._cartesian_ref_pos - cur_pos
            err_norm = float(np.linalg.norm(ref_err))
            if err_norm > 0.015:
                self._cartesian_ref_pos = cur_pos + ref_err * (0.015 / err_norm)

        target_pos = self._cartesian_ref_pos + unit_dir * step_m
        z_min = MIN_CARTESIAN_TCP_Z[mode]
        limit_hit = False
        stage = "JOG_CARTESIAN"

        if unit_dir[2] < 0.0 and float(target_pos[2]) < z_min:
            if float(cur_pos[2]) <= z_min + 1.5e-3 or float(self._cartesian_ref_pos[2]) <= z_min + 2e-4:
                self._backend.stop_motion(settle_sec=0.03)
                return ManualJogResult(
                    ok=False,
                    stage="Z_FLOOR",
                    limit_hit=True,
                    message=f"已达安全高度下限 Z={z_min * 1000.0:.1f}mm，已停止",
                    telemetry=self.get_telemetry(),
                )
            target_pos[2] = z_min
            limit_hit = True
            stage = "Z_FLOOR"

        if unit_dir[2] > 0.0 and float(target_pos[2]) > MAX_CARTESIAN_TCP_Z:
            if float(cur_pos[2]) >= MAX_CARTESIAN_TCP_Z - 1.5e-3 or float(self._cartesian_ref_pos[2]) >= MAX_CARTESIAN_TCP_Z - 2e-4:
                self._backend.stop_motion(settle_sec=0.03)
                return ManualJogResult(
                    ok=False,
                    stage="Z_CEILING",
                    limit_hit=True,
                    message=f"已达高度上限 Z={MAX_CARTESIAN_TCP_Z * 1000.0:.0f}mm，已停止",
                    telemetry=self.get_telemetry(),
                )
            target_pos[2] = MAX_CARTESIAN_TCP_Z
            limit_hit = True
            stage = "Z_CEILING"

        ik = self._kin.solve_ik(target_pos, self._cartesian_ref_rot, q_init=q_cur)
        max_jump = max(0.35, 18.0 * step_m)
        if (not ik.converged) or float(np.max(np.abs(ik.q - q_cur))) > max_jump:
            self._backend.stop_motion(settle_sec=0.03)
            return ManualJogResult(
                ok=False,
                stage="IK_LIMIT",
                limit_hit=True,
                message=(
                    f"目标位置 ({target_pos[0]*1000:.0f}, {target_pos[1]*1000:.0f}, "
                    f"{target_pos[2]*1000:.0f})mm 超出连续可达空间，已停止"
                ),
                telemetry=self.get_telemetry(),
            )

        self._backend.stream_joint_target(ik.q, duration_sec=float(dt_sec), max_vel=0.85 * MAX_JOINT_VEL)
        self._cartesian_ref_pos = target_pos.copy()
        self._last_cartesian_q = ik.q.copy()
        tel = self.get_telemetry()
        p_mm = tel.tcp_pos * 1000.0
        return ManualJogResult(
            ok=True,
            stage=stage,
            limit_hit=limit_hit,
            message=f"笛卡尔连续运动: ({p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}) mm",
            telemetry=tel,
        )

    def stop_continuous_jog(self, settle_sec: float = 0.05) -> ManualJogResult:
        self._sync_kin_tool()
        self._cont_joint_q_cmd = None
        self._cont_joint_idx = None
        self._backend.stop_motion(settle_sec=settle_sec)
        q_stopped = self._backend.get_joint_positions()
        if self._cartesian_ref_rot is not None:
            stopped_pos, _ = self._kin.forward_tcp(q_stopped)
            self._cartesian_ref_pos = stopped_pos.copy()
            self._last_cartesian_q = q_stopped.copy()
        return ManualJogResult(
            ok=True,
            stage="JOG_STOPPED",
            limit_hit=False,
            message="手动连续运动已停止",
            telemetry=self.get_telemetry(),
        )

    def move_to_overview(self, max_vel: float = 0.85 * MAX_JOINT_VEL) -> ManualJogResult:
        mode = self._sync_kin_tool()
        q_cur = self._backend.get_joint_positions()
        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)
        if float(cur_pos[2]) < 0.060:
            lift_pos = np.array([float(cur_pos[0]), float(cur_pos[1]), 0.080], dtype=np.float64)
            ik_lift = self._kin.solve_ik(lift_pos, R_DOWN, q_init=q_cur)
            if not ik_lift.converged:
                ik_lift = self._kin.solve_ik(lift_pos, cur_rot, q_init=q_cur)
            if ik_lift.converged:
                self._backend.move_joints(
                    ik_lift.q,
                    max_vel=min(0.65 * MAX_JOINT_VEL, float(max_vel)),
                    settle_sec=0.04,
                )

        ov_pos = SORTING_OVERVIEW_TCP_POS if mode == "gripper" else GOMOKU_OVERVIEW_TCP_POS
        ik = self._kin.solve_ik(ov_pos, R_DOWN, q_init=self._backend.get_joint_positions())
        if not ik.converged:
            return ManualJogResult(
                ok=False,
                stage="IK_LIMIT",
                limit_hit=True,
                message="俯拍位逆解失败，未移动机械臂",
                telemetry=self.get_telemetry(),
            )

        self._backend.move_joints(
            ik.q,
            max_vel=min(float(max_vel), MAX_JOINT_VEL),
            settle_sec=0.18,
        )
        self._cartesian_ref_pos = ov_pos.copy()
        self._cartesian_ref_rot = R_DOWN.copy()
        self._last_cartesian_q = self._backend.get_joint_positions().copy()
        tel = self.get_telemetry()
        return ManualJogResult(
            ok=True,
            stage="MOVE_OVERVIEW",
            limit_hit=False,
            message=f"已回到俯拍位 ({'夹爪' if mode == 'gripper' else '电磁铁'}模式)",
            telemetry=tel,
        )

    def move_above_xy(
        self,
        xy: tuple[float, float],
        hover_z: float = 0.080,
        label: str = "",
        max_vel: float = 0.80 * MAX_JOINT_VEL,
    ) -> ManualJogResult:
        self._sync_kin_tool()
        tx, ty = float(xy[0]), float(xy[1])
        hz = float(hover_z)

        q_cur = self._backend.get_joint_positions()
        cur_pos, cur_rot = self._kin.forward_tcp(q_cur)
        if float(cur_pos[2]) < hz - 0.005:
            lift_pos = np.array([float(cur_pos[0]), float(cur_pos[1]), hz], dtype=np.float64)
            ik_lift = self._kin.solve_ik(lift_pos, R_DOWN, q_init=q_cur)
            if not ik_lift.converged:
                ik_lift = self._kin.solve_ik(lift_pos, cur_rot, q_init=q_cur)
            if ik_lift.converged:
                self._backend.move_joints(
                    ik_lift.q,
                    max_vel=min(0.65 * MAX_JOINT_VEL, float(max_vel)),
                    settle_sec=0.04,
                )

        target_pos = np.array([tx, ty, hz], dtype=np.float64)
        ik = self._kin.solve_ik(target_pos, R_DOWN, q_init=self._backend.get_joint_positions())
        if not ik.converged:
            name_txt = f"{label} " if label else ""
            return ManualJogResult(
                ok=False,
                stage="IK_LIMIT",
                limit_hit=True,
                message=f"目标 {name_txt}({tx*1000:.0f}, {ty*1000:.0f}, {hz*1000:.0f})mm 垂直悬停逆解不可达",
                telemetry=self.get_telemetry(),
            )

        self._backend.move_joints(
            ik.q,
            max_vel=min(float(max_vel), MAX_JOINT_VEL),
            settle_sec=0.25,
        )
        self._cartesian_ref_pos = target_pos.copy()
        self._cartesian_ref_rot = R_DOWN.copy()
        self._last_cartesian_q = self._backend.get_joint_positions().copy()
        tel = self.get_telemetry()
        p_mm = tel.tcp_pos * 1000.0
        name_txt = f"{label} " if label else ""
        return ManualJogResult(
            ok=True,
            stage="MOVE_ABOVE",
            limit_hit=False,
            message=f"已移至 {name_txt}上方，TCP=({p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}) mm",
            telemetry=tel,
        )

    def command_gripper(self, opening_m: float, hold_sec: float = 0.35) -> ManualJogResult:
        mode = self._sync_kin_tool()
        if mode != "gripper":
            return ManualJogResult(
                ok=False,
                stage="WRONG_TOOL_MODE",
                limit_hit=False,
                message="当前已安装电磁铁，请先点击“手动更换末端”切回平行夹爪后再操作夹爪",
                telemetry=self.get_telemetry(),
            )
        clamped = float(np.clip(opening_m, 0.0, GRIPPER_MAX_OPENING))
        self._backend.set_gripper(clamped, hold_sec=hold_sec)
        tel = self.get_telemetry()
        return ManualJogResult(
            ok=True,
            stage="GRIPPER",
            limit_hit=False,
            message=f"夹爪已动作，当前开度 {tel.gripper_opening_m * 1000.0:.1f} mm",
            telemetry=tel,
        )

    def open_gripper_full(self) -> ManualJogResult:
        return self.command_gripper(GRIPPER_MAX_OPENING, hold_sec=0.28)

    def open_gripper_box(self) -> ManualJogResult:
        return self.command_gripper(GRIPPER_BOX_PREOPEN, hold_sec=0.28)

    def close_gripper_grasp(self) -> ManualJogResult:
        return self.command_gripper(GRIPPER_GRASP_TARGET, hold_sec=0.45)

    def command_electromagnet(self, energized: bool, hold_sec: float = 0.22) -> ManualJogResult:
        mode = self._sync_kin_tool()
        if mode != "electromagnet":
            return ManualJogResult(
                ok=False,
                stage="WRONG_TOOL_MODE",
                limit_hit=False,
                message="当前已安装平行夹爪，请先点击“手动更换末端”切换为电磁铁后再控制吸放",
                telemetry=self.get_telemetry(),
            )
        self._backend.set_electromagnet(bool(energized), hold_sec=hold_sec)
        tel = self.get_telemetry()
        if energized:
            msg = "电磁铁已通电，已吸合棋子" if tel.has_stone else "电磁铁已通电（当前未检测到磁极吸附棋子）"
        else:
            msg = "电磁铁已断电释放"
        return ManualJogResult(
            ok=True,
            stage="ELECTROMAGNET",
            limit_hit=False,
            message=msg,
            telemetry=tel,
        )

    def capture_annotated_wrist_bgr(self) -> np.ndarray:
        """Capture live wrist RGB frame annotated with optical reticle, projected TCP marker, and ASCII HUD."""
        tel = self.get_telemetry()
        rgb = self._backend.capture_wrist_rgb()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        # Subtle optical-center crosshair
        cx, cy = w // 2, h // 2
        cv2.line(bgr, (cx - 18, cy), (cx + 18, cy), (180, 190, 200), 1, cv2.LINE_AA)
        cv2.line(bgr, (cx, cy - 18), (cx, cy + 18), (180, 190, 200), 1, cv2.LINE_AA)

        # Project grasp-height reference point directly below TCP into wrist_cam
        z_ref = 0.022 if tel.tool_mode == "gripper" else 0.009
        p_ref = np.array([float(tel.tcp_pos[0]), float(tel.tcp_pos[1]), z_ref], dtype=np.float64)
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        p_cam = cam_rot.T @ (p_ref - cam_pos)
        depth = -float(p_cam[2])
        if depth > 0.020:
            fy = (0.5 * h) / float(np.tan(0.5 * np.deg2rad(WRIST_CAM_FOVY_DEG)))
            u = int(round(0.5 * w + fy * (float(p_cam[0]) / depth)))
            v = int(round(0.5 * h - fy * (float(p_cam[1]) / depth)))
            if 0 <= u < w and 0 <= v < h:
                col_tcp = (80, 245, 110)
                cv2.circle(bgr, (u, v), 14, col_tcp, 2, cv2.LINE_AA)
                cv2.line(bgr, (u - 22, v), (u + 22, v), col_tcp, 2, cv2.LINE_AA)
                cv2.line(bgr, (u, v - 22), (u, v + 22), col_tcp, 2, cv2.LINE_AA)
                cv2.putText(
                    bgr,
                    "TCP",
                    (min(w - 50, u + 16), max(46, v - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col_tcp,
                    2,
                    cv2.LINE_AA,
                )

        # Semi-opaque top HUD bar (ASCII only for OpenCV hershey font)
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (16, 20, 28), -1)
        cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0.0, bgr)

        p_mm = tel.tcp_pos * 1000.0
        if tel.tool_mode == "gripper":
            tool_txt = f"GRIP:{tel.gripper_opening_m * 1000.0:.1f}mm"
        else:
            mag_state = "HOLD" if tel.has_stone else ("ON" if tel.electromagnet_on else "OFF")
            tool_txt = f"MAG:{mag_state}"
        hud = (
            f"MANUAL LIVE | TCP(mm): ({p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}) "
            f"| {tool_txt}"
        )
        cv2.putText(
            bgr,
            hud,
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (225, 240, 252),
            1,
            cv2.LINE_AA,
        )
        return bgr
