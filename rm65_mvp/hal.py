"""Hardware Abstraction Layer (HAL) and MuJoCo simulation backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time
from typing import Callable
import mujoco
import numpy as np

from rm65_mvp.config import (
    CYLINDER_COLORS,
    CYLINDER_HEIGHT,
    DISPENSER_CENTER_XY,
    DISPENSER_FLOOR_Z,
    GRIPPER_MAX_OPENING,
    JOINT_LOWER,
    JOINT_UPPER,
    MAX_JOINT_VEL,
    R_DOWN,
    SCENE_XML,
    STONE_COLORS,
    STONE_HEIGHT,
    STONE_POOL_PER_COLOR,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
    TOOL_CHANGE_TCP_POS,
    TOOL_MODES,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_WIDTH,
    Z_MAT,
)
from rm65_mvp.kinematics import ArmKinematics, plan_joint_trajectory

_INNER_PAD_MIN_GAP: float = 0.008  # physical inner pad distance when slide joints = 0


class ArmBackend(ABC):
    """Hardware-agnostic interface shared across MuJoCo, RM65 real arm, and RDK X5."""

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        """Return measured 6-joint angles (rad)."""

    @abstractmethod
    def move_joints(
        self,
        q_target: np.ndarray,
        max_vel: float = MAX_JOINT_VEL,
        settle_sec: float = 0.15,
    ) -> None:
        """Execute a smooth speed-limited joint move and settle."""

    def stream_joint_target(
        self,
        q_target: np.ndarray,
        duration_sec: float,
        max_vel: float = MAX_JOINT_VEL,
    ) -> None:
        """Stream a continuous constant-velocity slice toward q_target without inter-slice settling."""
        self.move_joints(q_target, max_vel=max_vel, settle_sec=0.0)

    def stop_motion(self, settle_sec: float = 0.05) -> None:
        """Smoothly halt active motion and hold the current measured joint configuration."""
        self.move_joints(self.get_joint_positions(), max_vel=MAX_JOINT_VEL, settle_sec=settle_sec)

    @abstractmethod
    def set_gripper(self, opening_m: float, hold_sec: float = 0.35) -> None:
        """Command parallel jaw opening width (m) in [0.0, 0.060] and hold."""

    @abstractmethod
    def get_gripper_opening(self) -> float:
        """Return measured parallel jaw inner pad separation (m)."""

    @abstractmethod
    def capture_wrist_rgb(self) -> np.ndarray:
        """Capture an RGB uint8 (480, 640, 3) image from the wrist 2D camera."""

    @abstractmethod
    def get_camera_pose_from_fk(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute wrist camera (pos_3, rot_3x3) in world frame solely from joint encoders."""

    @property
    @abstractmethod
    def tool_mode(self) -> str:
        """Return currently mounted end-effector tool ('gripper' | 'electromagnet')."""

    @abstractmethod
    def switch_tool(self, tool_mode: str, park_first: bool = True) -> None:
        """Perform manual tool swap ('gripper' <-> 'electromagnet') with safe park motion."""

    @abstractmethod
    def set_electromagnet(self, energized: bool, hold_sec: float = 0.25) -> None:
        """Energize or de-energize the electromagnet end-effector and hold."""

    @abstractmethod
    def is_electromagnet_energized(self) -> bool:
        """Return whether the electromagnet coil is currently energized."""

    @abstractmethod
    def has_grasped_stone(self) -> bool:
        """Return whether a Gomoku stone is currently magnetically held on the pole face."""


class MuJoCoArmBackend(ArmBackend):
    """MuJoCo physics + offscreen wrist camera implementation of ArmBackend."""

    def __init__(
        self,
        xml_path: Path = SCENE_XML,
        enable_viewer: bool = False,
        realtime_viewer: bool = True,
        step_callback: Callable[[], None] | None = None,
        initial_tool_mode: str = "gripper",
        dispenser_color: str = "black",
    ) -> None:
        mode = initial_tool_mode.strip().lower()
        if mode not in TOOL_MODES:
            raise ValueError(f"Unsupported tool_mode {initial_tool_mode!r}; expected one of {TOOL_MODES}")
        dcol = dispenser_color.strip().lower()
        if dcol not in STONE_COLORS:
            raise ValueError(f"Unsupported dispenser_color {dispenser_color!r}; expected one of {STONE_COLORS}")

        self._model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data = mujoco.MjData(self._model)
        self._kin = ArmKinematics(tool_mode=mode)
        self._dt = float(self._model.opt.timestep)
        self._step_callback = step_callback
        self._realtime_viewer = realtime_viewer
        self._tool_mode: str = mode
        self._electromagnet_on: bool = False
        self._captured_stone_id: tuple[str, int] | None = None
        self._dispenser_color: str = dcol
        self._dispenser_enabled: bool = False
        self._active_dispenser_stone: tuple[str, int] | None = None
        self._stone_pool_cursor: dict[str, int] = {c: 0 for c in STONE_COLORS}
        self._jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self._model.nv), dtype=np.float64)

        self._joint_qadr = np.array(
            [
                self._model.jnt_qposadr[
                    mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
                ]
                for i in range(6)
            ],
            dtype=np.int32,
        )
        self._joint_vadr = np.array(
            [
                self._model.jnt_dofadr[
                    mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
                ]
                for i in range(6)
            ],
            dtype=np.int32,
        )
        self._act_ids = np.array(
            [
                mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_joint{i + 1}"
                )
                for i in range(6)
            ],
            dtype=np.int32,
        )
        self._left_finger_qadr = int(
            self._model.jnt_qposadr[
                mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_joint"
                )
            ]
        )
        self._right_finger_qadr = int(
            self._model.jnt_qposadr[
                mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_joint"
                )
            ]
        )
        self._gripper_act_id = int(
            mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_actuator"
            )
        )
        self._link6_bid = int(
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "Link6")
        )
        self._magnet_tcp_sid = int(
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "magnet_tcp_site")
        )

        # Toggleable tool geom IDs (compiled with contype 1 or 4 so broadphase stays active)
        self._gripper_geom_ids: list[int] = []
        for gname in (
            "gripper_base",
            "left_finger_bar",
            "left_finger_pad",
            "right_finger_bar",
            "right_finger_pad",
        ):
            gid = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname))
            if gid >= 0:
                self._gripper_geom_ids.append(gid)

        self._magnet_geom_ids: list[int] = []
        for gname in ("magnet_adapter", "magnet_coil", "magnet_pole"):
            gid = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname))
            if gid >= 0:
                self._magnet_geom_ids.append(gid)

        self._magnet_led_gid = int(
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "magnet_led")
        )

        if self._tool_mode == "electromagnet" and not self._magnet_geom_ids:
            raise RuntimeError(
                f"Scene {xml_path} does not contain electromagnet tool geometry"
            )

        self._cyl_body_id = int(
            mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, "target_cylinder"
            )
        )
        if self._cyl_body_id >= 0:
            cyl_jid = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_JOINT, "target_cylinder_joint"
            )
            self._cyl_jnt_qadr = int(self._model.jnt_qposadr[cyl_jid])
            self._cyl_jnt_vadr = int(self._model.jnt_dofadr[cyl_jid])
        else:
            self._cyl_jnt_qadr = -1
            self._cyl_jnt_vadr = -1

        self._multi_cyl_ids: dict[str, tuple[int, int, int]] = {}
        for color in CYLINDER_COLORS:
            bid = int(
                mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_BODY, f"cylinder_{color}"
                )
            )
            if bid >= 0:
                jid = mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, f"cylinder_{color}_joint"
                )
                self._multi_cyl_ids[color] = (
                    bid,
                    int(self._model.jnt_qposadr[jid]),
                    int(self._model.jnt_dofadr[jid]),
                )

        # Pre-allocated Gomoku stone pools (black/white)
        self._stone_pools: dict[str, list[tuple[int, int, int, tuple[float, float, float]]]] = {
            c: [] for c in STONE_COLORS
        }
        for color in STONE_COLORS:
            park_y = -2.30 if color == "black" else -2.45
            for idx in range(STONE_POOL_PER_COLOR):
                bname = f"stone_{color}_{idx:02d}"
                bid = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, bname))
                if bid >= 0:
                    jid = mujoco.mj_name2id(
                        self._model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_joint"
                    )
                    park_xyz = (-2.0 - 0.045 * idx, park_y, 0.010)
                    self._stone_pools[color].append(
                        (
                            bid,
                            int(self._model.jnt_qposadr[jid]),
                            int(self._model.jnt_dofadr[jid]),
                            park_xyz,
                        )
                    )
        self._has_gomoku_stones = any(len(v) > 0 for v in self._stone_pools.values())

        self._renderer = mujoco.Renderer(
            self._model, height=WRIST_CAM_HEIGHT, width=WRIST_CAM_WIDTH
        )
        self._viewer = None
        self._step_counter = 0
        if enable_viewer:
            from mujoco import viewer as mj_viewer
            self._viewer = mj_viewer.launch_passive(self._model, self._data)

        self._apply_tool_visuals_and_collisions(self._tool_mode)
        self.reset_scene()

    @property
    def tool_mode(self) -> str:
        return self._tool_mode

    def _apply_tool_visuals_and_collisions(self, mode: str) -> None:
        if not self._magnet_geom_ids:
            # Legacy single-tool scenes keep gripper always enabled
            return
        grip_active = mode == "gripper"
        for gid in self._gripper_geom_ids:
            self._model.geom_contype[gid] = 1 if grip_active else 4
            self._model.geom_conaffinity[gid] = 1 if grip_active else 4
            self._model.geom_rgba[gid, 3] = 1.0 if grip_active else 0.0
        for gid in self._magnet_geom_ids:
            self._model.geom_contype[gid] = 4 if grip_active else 1
            self._model.geom_conaffinity[gid] = 4 if grip_active else 1
            self._model.geom_rgba[gid, 3] = 0.0 if grip_active else 1.0
        if self._magnet_led_gid >= 0:
            self._model.geom_rgba[self._magnet_led_gid, 3] = 0.0 if grip_active else 1.0
            self._update_magnet_led_color()

    def _update_magnet_led_color(self) -> None:
        if self._magnet_led_gid < 0:
            return
        if self._electromagnet_on:
            self._model.geom_rgba[self._magnet_led_gid, :3] = np.array([0.15, 0.92, 0.45])
        else:
            self._model.geom_rgba[self._magnet_led_gid, :3] = np.array([0.15, 0.30, 0.22])

    def _clear_magnetic_wrenches(self) -> None:
        if self._link6_bid >= 0:
            self._data.xfrc_applied[self._link6_bid] = 0.0
        for pool in self._stone_pools.values():
            for bid, _, _, _ in pool:
                self._data.xfrc_applied[bid] = 0.0

    def _apply_electromagnet_wrench(self) -> None:
        if not self._has_gomoku_stones:
            return
        self._clear_magnetic_wrenches()
        if (
            self._tool_mode != "electromagnet"
            or not self._electromagnet_on
            or self._magnet_tcp_sid < 0
            or self._link6_bid < 0
        ):
            self._captured_stone_id = None
            return

        pole_p = self._data.site_xpos[self._magnet_tcp_sid]
        pole_rot = self._data.site_xmat[self._magnet_tcp_sid].reshape(3, 3)
        pole_out = pole_rot[:, 2]  # points straight down [0, 0, -1] for R_DOWN
        mujoco.mj_jacSite(self._model, self._data, self._jacp, self._jacr, self._magnet_tcp_sid)
        v_pole = self._jacp[:, self._joint_vadr] @ self._data.qvel[self._joint_vadr]
        w_pole = self._jacr[:, self._joint_vadr] @ self._data.qvel[self._joint_vadr]

        half_h = 0.5 * STONE_HEIGHT
        best = None
        for color, pool in self._stone_pools.items():
            # Only inspect allocated stones (active dispenser + board) to keep 120-stone stepping fast
            allocated = self._stone_pool_cursor[color]
            for idx, (bid, _, vadr, _) in enumerate(pool[:allocated]):
                st_p = self._data.xpos[bid]
                st_rot = self._data.xmat[bid].reshape(3, 3)
                st_up = st_rot[:, 2] if float(np.dot(st_rot[:, 2], -pole_out)) >= 0.0 else -st_rot[:, 2]
                st_top = st_p + st_up * half_h
                diff = pole_p - st_top
                axial = float(np.dot(diff, -pole_out))
                radial_vec = diff - axial * (-pole_out)
                radial = float(np.linalg.norm(radial_vec))
                if -0.003 <= axial <= 0.006 and radial <= 0.011:
                    score = radial + abs(axial)
                    if best is None or score < best[0]:
                        best = (score, color, idx, bid, vadr, axial, radial_vec, st_rot, st_up)

        if best is None:
            self._captured_stone_id = None
            return

        _, color, idx, bid, vadr, axial, radial_vec, st_rot, st_up = best
        v_st = self._data.qvel[vadr : vadr + 3]
        # Freejoint qvel[3:6] is in body-local frame -> rotate into world frame
        w_st_world = st_rot @ self._data.qvel[vadr + 3 : vadr + 6]
        rel_v = v_st - v_pole
        rel_w = w_st_world - w_pole

        f_axial = (2.2 + 80.0 * max(0.0, axial)) * (-pole_out)
        f_rad = 110.0 * radial_vec
        f_damp = -1.6 * rel_v
        f_total = f_axial + f_rad + f_damp
        tau_align = 0.030 * np.cross(st_up, -pole_out) - 2.0e-4 * rel_w

        self._data.xfrc_applied[bid, :3] = f_total
        self._data.xfrc_applied[bid, 3:] = tau_align
        self._data.xfrc_applied[self._link6_bid, :3] = -f_total
        self._captured_stone_id = (color, idx)

    def _auto_refresh_dispenser(self, force: bool = False) -> None:
        if not self._has_gomoku_stones or not self._dispenser_enabled:
            return
        dx, dy = DISPENSER_CENTER_XY
        if not force and self._active_dispenser_stone is not None:
            a_col, a_idx = self._active_dispenser_stone
            bid, _, _, _ = self._stone_pools[a_col][a_idx]
            pos = self._data.xpos[bid]
            if float(pos[2]) <= 0.035 and float(np.hypot(pos[0] - dx, pos[1] - dy)) <= 0.032:
                return

        color = self._dispenser_color
        pool = self._stone_pools[color]
        cursor = self._stone_pool_cursor[color]
        if cursor >= len(pool):
            self._active_dispenser_stone = None
            return

        _, qadr, vadr, _ = pool[cursor]
        self._stone_pool_cursor[color] = cursor + 1
        sz = DISPENSER_FLOOR_Z + 0.5 * STONE_HEIGHT
        self._data.qpos[qadr : qadr + 7] = np.array(
            [dx, dy, sz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._data.qvel[vadr : vadr + 6] = 0.0
        self._active_dispenser_stone = (color, cursor)
        mujoco.mj_forward(self._model, self._data)

    def set_dispenser_color(self, color: str, refresh_now: bool = True) -> None:
        norm = color.strip().lower()
        if norm not in STONE_COLORS:
            raise ValueError(f"Unsupported dispenser color {color!r}; expected one of {STONE_COLORS}")
        dx, dy = DISPENSER_CENTER_XY
        if refresh_now and self._active_dispenser_stone is not None and self._has_gomoku_stones:
            a_col, a_idx = self._active_dispenser_stone
            bid, qadr, vadr, park_xyz = self._stone_pools[a_col][a_idx]
            pos = self._data.xpos[bid]
            if float(pos[2]) <= 0.035 and float(np.hypot(pos[0] - dx, pos[1] - dy)) <= 0.032:
                self._data.qpos[qadr : qadr + 7] = np.array(
                    [park_xyz[0], park_xyz[1], park_xyz[2], 1.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
                self._data.qvel[vadr : vadr + 6] = 0.0
                self._active_dispenser_stone = None
                mujoco.mj_forward(self._model, self._data)
        self._dispenser_color = norm
        if refresh_now and self._has_gomoku_stones:
            self._dispenser_enabled = True
            self._auto_refresh_dispenser(force=True)
            self._step_physics(int(round(0.03 / self._dt)))

    def switch_tool(self, tool_mode: str, park_first: bool = True) -> None:
        mode = tool_mode.strip().lower()
        if mode not in TOOL_MODES:
            raise ValueError(f"Unsupported tool_mode {tool_mode!r}; expected one of {TOOL_MODES}")
        if mode == "electromagnet" and not self._magnet_geom_ids:
            raise RuntimeError("Loaded MJCF scene does not contain electromagnet tool geometry")

        if park_first:
            if self._tool_mode == "gripper":
                self.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.08)
            else:
                self.set_electromagnet(False, hold_sec=0.08)
            ik_park = self._kin.solve_ik(
                TOOL_CHANGE_TCP_POS, R_DOWN, q_init=self.get_joint_positions()
            )
            if ik_park.converged:
                self.move_joints(ik_park.q, max_vel=0.80 * MAX_JOINT_VEL, settle_sec=0.15)

        self._electromagnet_on = False
        self._captured_stone_id = None
        self._clear_magnetic_wrenches()
        self._tool_mode = mode
        self._kin.set_tool_mode(mode)
        self._apply_tool_visuals_and_collisions(mode)
        mujoco.mj_forward(self._model, self._data)
        self._step_physics(int(round(0.05 / self._dt)))

    @staticmethod
    def _opening_to_slide_ctrl(opening_m: float) -> float:
        clamped = float(np.clip(opening_m, 0.0, GRIPPER_MAX_OPENING))
        return float(np.clip((clamped - _INNER_PAD_MIN_GAP) * 0.5, 0.0, 0.030))

    def _step_physics(self, n_steps: int) -> None:
        for _ in range(max(0, n_steps)):
            self._apply_electromagnet_wrench()
            mujoco.mj_step(self._model, self._data)
            self._auto_refresh_dispenser()
            self._step_counter += 1
            if self._step_callback is not None:
                self._step_callback()
            if self._viewer is not None and self._step_counter % 8 == 0:
                if self._viewer.is_running():
                    self._viewer.sync()
                    if self._realtime_viewer:
                        time.sleep(8 * self._dt)

    def _park_all_gomoku_stones(self) -> None:
        for color, pool in self._stone_pools.items():
            for _, qadr, vadr, (px, py, pz) in pool:
                self._data.qpos[qadr : qadr + 7] = np.array(
                    [px, py, pz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
                self._data.qvel[vadr : vadr + 6] = 0.0
            self._stone_pool_cursor[color] = 0
        self._active_dispenser_stone = None

    def reset_scene(
        self,
        q_init: np.ndarray | None = None,
        cylinder_xy: tuple[float, float] | None = (0.34, 0.00),
    ) -> None:
        mujoco.mj_resetData(self._model, self._data)
        self._electromagnet_on = False
        self._captured_stone_id = None
        self._data.xfrc_applied[:] = 0.0
        self._apply_tool_visuals_and_collisions(self._tool_mode)

        q0 = (
            np.zeros(6, dtype=np.float64)
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER)
        )
        self._data.qpos[self._joint_qadr] = q0
        self._data.ctrl[self._act_ids] = q0

        open_slide = self._opening_to_slide_ctrl(GRIPPER_MAX_OPENING)
        self._data.qpos[self._left_finger_qadr] = open_slide
        self._data.qpos[self._right_finger_qadr] = open_slide
        self._data.ctrl[self._gripper_act_id] = open_slide

        if self._cyl_body_id >= 0:
            if cylinder_xy is None:
                cx, cy, cz = -2.0, -2.0, 0.020
            else:
                cx, cy = float(cylinder_xy[0]), float(cylinder_xy[1])
                cz = Z_MAT + 0.5 * CYLINDER_HEIGHT

            self._data.qpos[self._cyl_jnt_qadr : self._cyl_jnt_qadr + 7] = np.array(
                [cx, cy, cz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
            self._data.qvel[self._cyl_jnt_vadr : self._cyl_jnt_vadr + 6] = 0.0
        elif self._multi_cyl_ids:
            for idx, color in enumerate(CYLINDER_COLORS):
                if color not in self._multi_cyl_ids:
                    continue
                _, qadr, vadr = self._multi_cyl_ids[color]
                bx, by = SUPPLY_BOX_CENTERS_XY[idx % len(SUPPLY_BOX_CENTERS_XY)]
                bz = SUPPLY_BOX_FLOOR_Z + 0.5 * CYLINDER_HEIGHT
                self._data.qpos[qadr : qadr + 7] = np.array(
                    [bx, by, bz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
                self._data.qvel[vadr : vadr + 6] = 0.0

        if self._has_gomoku_stones:
            self._park_all_gomoku_stones()
            self._dispenser_enabled = self._tool_mode == "electromagnet"
            if self._dispenser_enabled:
                self._auto_refresh_dispenser(force=True)

        mujoco.mj_forward(self._model, self._data)
        self._step_physics(int(round(0.05 / self._dt)))

    def reset_sorting_scene(
        self,
        cylinder_placements: dict[str, tuple[float, float] | None],
        q_init: np.ndarray | None = None,
        z_support: float = SUPPLY_BOX_FLOOR_Z,
    ) -> None:
        if not self._multi_cyl_ids:
            raise RuntimeError("Loaded MJCF scene does not contain multi-color cylinders")
        mujoco.mj_resetData(self._model, self._data)
        self._electromagnet_on = False
        self._captured_stone_id = None
        self._data.xfrc_applied[:] = 0.0
        self._apply_tool_visuals_and_collisions(self._tool_mode)

        q0 = (
            np.zeros(6, dtype=np.float64)
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER)
        )
        self._data.qpos[self._joint_qadr] = q0
        self._data.ctrl[self._act_ids] = q0

        open_slide = self._opening_to_slide_ctrl(GRIPPER_MAX_OPENING)
        self._data.qpos[self._left_finger_qadr] = open_slide
        self._data.qpos[self._right_finger_qadr] = open_slide
        self._data.ctrl[self._gripper_act_id] = open_slide

        for idx, color in enumerate(CYLINDER_COLORS):
            if color not in self._multi_cyl_ids:
                continue
            _, qadr, vadr = self._multi_cyl_ids[color]
            xy = cylinder_placements.get(color)
            if xy is None:
                # Distinct off-table coordinates prevent parked free-body overlap
                cx, cy, cz = -2.0 - 0.15 * idx, -2.0, 0.020
            else:
                cx, cy = float(xy[0]), float(xy[1])
                cz = float(z_support) + 0.5 * CYLINDER_HEIGHT
            self._data.qpos[qadr : qadr + 7] = np.array(
                [cx, cy, cz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
            self._data.qvel[vadr : vadr + 6] = 0.0

        if self._has_gomoku_stones:
            self._park_all_gomoku_stones()
            self._dispenser_enabled = False

        mujoco.mj_forward(self._model, self._data)
        self._step_physics(int(round(0.05 / self._dt)))

    def reset_gomoku_scene(
        self,
        board_stones: list[tuple[str, tuple[float, float]]] | None = None,
        dispenser_color: str = "black",
        keep_boxes: bool = True,
        q_init: np.ndarray | None = None,
    ) -> None:
        if not self._has_gomoku_stones:
            raise RuntimeError("Loaded MJCF scene does not contain Gomoku stone pools")
        dcol = dispenser_color.strip().lower()
        if dcol not in STONE_COLORS:
            raise ValueError(f"Unsupported dispenser_color {dispenser_color!r}; expected one of {STONE_COLORS}")

        mujoco.mj_resetData(self._model, self._data)
        self._electromagnet_on = False
        self._captured_stone_id = None
        self._data.xfrc_applied[:] = 0.0
        self._apply_tool_visuals_and_collisions(self._tool_mode)

        q0 = (
            np.zeros(6, dtype=np.float64)
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER)
        )
        self._data.qpos[self._joint_qadr] = q0
        self._data.ctrl[self._act_ids] = q0

        open_slide = self._opening_to_slide_ctrl(GRIPPER_MAX_OPENING)
        self._data.qpos[self._left_finger_qadr] = open_slide
        self._data.qpos[self._right_finger_qadr] = open_slide
        self._data.ctrl[self._gripper_act_id] = open_slide

        for idx, color in enumerate(CYLINDER_COLORS):
            if color not in self._multi_cyl_ids:
                continue
            _, qadr, vadr = self._multi_cyl_ids[color]
            if keep_boxes:
                bx, by = SUPPLY_BOX_CENTERS_XY[idx % len(SUPPLY_BOX_CENTERS_XY)]
                bz = SUPPLY_BOX_FLOOR_Z + 0.5 * CYLINDER_HEIGHT
            else:
                bx, by, bz = -2.0 - 0.15 * idx, -2.0, 0.020
            self._data.qpos[qadr : qadr + 7] = np.array(
                [bx, by, bz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
            self._data.qvel[vadr : vadr + 6] = 0.0

        self._park_all_gomoku_stones()
        if board_stones:
            sz = Z_MAT + 0.5 * STONE_HEIGHT
            for col_raw, (wx, wy) in board_stones:
                col = col_raw.strip().lower()
                if col not in STONE_COLORS:
                    raise ValueError(f"Unsupported stone color {col_raw!r}")
                cursor = self._stone_pool_cursor[col]
                pool = self._stone_pools[col]
                if cursor >= len(pool):
                    raise RuntimeError(f"Stone pool exhausted for color {col!r}")
                _, qadr, vadr, _ = pool[cursor]
                self._stone_pool_cursor[col] = cursor + 1
                self._data.qpos[qadr : qadr + 7] = np.array(
                    [float(wx), float(wy), sz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
                self._data.qvel[vadr : vadr + 6] = 0.0

        self._dispenser_color = dcol
        self._dispenser_enabled = True
        self._auto_refresh_dispenser(force=True)
        mujoco.mj_forward(self._model, self._data)
        self._step_physics(int(round(0.05 / self._dt)))

    def get_joint_positions(self) -> np.ndarray:
        return self._data.qpos[self._joint_qadr].copy()

    def move_joints(
        self,
        q_target: np.ndarray,
        max_vel: float = MAX_JOINT_VEL,
        settle_sec: float = 0.15,
    ) -> None:
        q_start = self.get_joint_positions()
        traj = plan_joint_trajectory(
            q_start, q_target, dt=self._dt, max_vel=max_vel
        )
        for q_cmd in traj[1:]:
            self._data.ctrl[self._act_ids] = q_cmd
            self._step_physics(1)
        self._data.ctrl[self._act_ids] = traj[-1]
        self._step_physics(int(round(settle_sec / self._dt)))

    def stream_joint_target(
        self,
        q_target: np.ndarray,
        duration_sec: float,
        max_vel: float = MAX_JOINT_VEL,
    ) -> None:
        q_goal = np.clip(
            np.asarray(q_target, dtype=np.float64).reshape(6),
            JOINT_LOWER,
            JOINT_UPPER,
        )
        q_meas = self.get_joint_positions()
        q_ctrl = self._data.ctrl[self._act_ids].copy()
        # Continue from the previous ctrl setpoint when tracking closely to avoid 25 Hz PD-lag ripple.
        q_cmd_start = q_ctrl if float(np.max(np.abs(q_ctrl - q_meas))) <= 0.16 else q_meas
        vel_cap = min(max(float(max_vel), 1e-3), MAX_JOINT_VEL)
        max_delta = float(np.max(np.abs(q_goal - q_cmd_start)))
        eff_dur = max(
            float(duration_sec),
            (max_delta / vel_cap) if max_delta > 1e-9 else 0.0,
            self._dt,
        )
        n_steps = max(1, int(round(eff_dur / self._dt)))
        for i in range(1, n_steps + 1):
            alpha = i / n_steps
            self._data.ctrl[self._act_ids] = (1.0 - alpha) * q_cmd_start + alpha * q_goal
            self._step_physics(1)

    def stop_motion(self, settle_sec: float = 0.05) -> None:
        # Latch measured position without zeroing qvel so PD damping stops smoothly with no drop impulse.
        q_hold = np.clip(self.get_joint_positions(), JOINT_LOWER, JOINT_UPPER)
        self._data.ctrl[self._act_ids] = q_hold
        n_steps = max(1, int(round(max(0.0, float(settle_sec)) / self._dt)))
        self._step_physics(n_steps)

    def set_gripper(self, opening_m: float, hold_sec: float = 0.35) -> None:
        if self._tool_mode != "gripper":
            raise RuntimeError(
                "Cannot operate parallel gripper while electromagnet tool is mounted"
            )
        target_slide = self._opening_to_slide_ctrl(opening_m)
        cur_slide = float(self._data.ctrl[self._gripper_act_id])
        n_steps = max(1, int(round(hold_sec / self._dt)))
        ramp_steps = max(1, n_steps // 2)
        for i in range(1, ramp_steps + 1):
            alpha = i / ramp_steps
            self._data.ctrl[self._gripper_act_id] = (
                (1.0 - alpha) * cur_slide + alpha * target_slide
            )
            self._step_physics(1)
        self._data.ctrl[self._gripper_act_id] = target_slide
        self._step_physics(n_steps - ramp_steps)

    def get_gripper_opening(self) -> float:
        left_s = float(self._data.qpos[self._left_finger_qadr])
        right_s = float(self._data.qpos[self._right_finger_qadr])
        return _INNER_PAD_MIN_GAP + left_s + right_s

    def set_electromagnet(self, energized: bool, hold_sec: float = 0.25) -> None:
        if self._tool_mode != "electromagnet":
            raise RuntimeError(
                "Cannot operate electromagnet while parallel gripper tool is mounted"
            )
        self._electromagnet_on = bool(energized)
        if not self._electromagnet_on:
            self._captured_stone_id = None
            self._clear_magnetic_wrenches()
        self._update_magnet_led_color()
        self._step_physics(max(1, int(round(hold_sec / self._dt))))

    def is_electromagnet_energized(self) -> bool:
        return self._electromagnet_on

    def has_grasped_stone(self) -> bool:
        return self._electromagnet_on and self._captured_stone_id is not None

    def capture_wrist_rgb(self) -> np.ndarray:
        self._renderer.update_scene(self._data, camera="wrist_cam")
        return self._renderer.render().copy()

    def get_camera_pose_from_fk(self) -> tuple[np.ndarray, np.ndarray]:
        return self._kin.forward_camera(self.get_joint_positions())

    def get_eval_cylinder_pose(self) -> np.ndarray:
        """Return true cylinder COM [x, y, z] strictly for tests/evaluation metrics."""
        if self._cyl_body_id < 0:
            raise RuntimeError("Loaded MJCF scene does not contain target_cylinder")
        return self._data.xpos[self._cyl_body_id].copy()

    def get_eval_multicolor_poses(self) -> dict[str, np.ndarray]:
        """Return true {color: [x, y, z]} COMs strictly for tests/evaluation metrics."""
        if not self._multi_cyl_ids:
            raise RuntimeError("Loaded MJCF scene does not contain multi-color cylinders")
        return {
            color: self._data.xpos[bid].copy()
            for color, (bid, _, _) in self._multi_cyl_ids.items()
        }

    def spawn_human_gomoku_stone(
        self,
        color: str,
        board_xy: tuple[float, float],
        settle_sec: float = 0.04,
    ) -> None:
        """Directly materialize a physical human stone onto the chessboard without stealing the dispenser stone."""
        if not self._has_gomoku_stones:
            raise RuntimeError("Loaded MJCF scene does not contain Gomoku stone pools")
        norm = color.strip().lower()
        if norm not in STONE_COLORS:
            raise ValueError(f"Unsupported stone color {color!r}; expected one of {STONE_COLORS}")

        wx, wy = float(board_xy[0]), float(board_xy[1])
        for pool in self._stone_pools.values():
            for bid, _, _, _ in pool:
                pos = self._data.xpos[bid]
                if float(pos[0]) > 0.0 and float(pos[2]) < 0.030:
                    if float(np.hypot(pos[0] - wx, pos[1] - wy)) < 0.012:
                        raise ValueError(
                            f"Board position ({wx:.3f}, {wy:.3f}) m is already occupied"
                        )

        pool = self._stone_pools[norm]
        cursor = self._stone_pool_cursor[norm]
        if cursor >= len(pool):
            raise RuntimeError(f"Stone pool exhausted for color {norm!r}")

        _, qadr, vadr, _ = pool[cursor]
        self._stone_pool_cursor[norm] = cursor + 1
        sz = Z_MAT + 0.5 * STONE_HEIGHT
        self._data.qpos[qadr : qadr + 7] = np.array(
            [wx, wy, sz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._step_physics(max(1, int(round(settle_sec / self._dt))))

    def get_eval_gomoku_stones(self) -> dict[str, list[tuple[np.ndarray, float]]]:
        """Return true {color: [(pos_3, z_up), ...]} strictly for tests/evaluation metrics."""
        if not self._has_gomoku_stones:
            raise RuntimeError("Loaded MJCF scene does not contain Gomoku stone pools")
        out: dict[str, list[tuple[np.ndarray, float]]] = {}
        for color, pool in self._stone_pools.items():
            entries: list[tuple[np.ndarray, float]] = []
            for bid, _, _, _ in pool:
                pos = self._data.xpos[bid].copy()
                z_up = float(abs(self._data.xmat[bid].reshape(3, 3)[2, 2]))
                entries.append((pos, z_up))
            out[color] = entries
        return out

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
