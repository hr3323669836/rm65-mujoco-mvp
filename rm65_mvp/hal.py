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
    GRIPPER_MAX_OPENING,
    JOINT_LOWER,
    JOINT_UPPER,
    MAX_JOINT_VEL,
    SCENE_XML,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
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


class MuJoCoArmBackend(ArmBackend):
    """MuJoCo physics + offscreen wrist camera implementation of ArmBackend."""

    def __init__(
        self,
        xml_path: Path = SCENE_XML,
        enable_viewer: bool = False,
        realtime_viewer: bool = True,
        step_callback: Callable[[], None] | None = None,
    ) -> None:
        self._model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data = mujoco.MjData(self._model)
        self._kin = ArmKinematics()
        self._dt = float(self._model.opt.timestep)
        self._step_callback = step_callback
        self._realtime_viewer = realtime_viewer

        self._joint_qadr = np.array(
            [
                self._model.jnt_qposadr[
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

        self._renderer = mujoco.Renderer(
            self._model, height=WRIST_CAM_HEIGHT, width=WRIST_CAM_WIDTH
        )
        self._viewer = None
        self._step_counter = 0
        if enable_viewer:
            from mujoco import viewer as mj_viewer
            self._viewer = mj_viewer.launch_passive(self._model, self._data)

        self.reset_scene()

    @staticmethod
    def _opening_to_slide_ctrl(opening_m: float) -> float:
        clamped = float(np.clip(opening_m, 0.0, GRIPPER_MAX_OPENING))
        return float(np.clip((clamped - _INNER_PAD_MIN_GAP) * 0.5, 0.0, 0.030))

    def _step_physics(self, n_steps: int) -> None:
        for _ in range(max(0, n_steps)):
            mujoco.mj_step(self._model, self._data)
            self._step_counter += 1
            if self._step_callback is not None:
                self._step_callback()
            if self._viewer is not None and self._step_counter % 8 == 0:
                if self._viewer.is_running():
                    self._viewer.sync()
                    if self._realtime_viewer:
                        time.sleep(8 * self._dt)

    def reset_scene(
        self,
        q_init: np.ndarray | None = None,
        cylinder_xy: tuple[float, float] | None = (0.34, 0.00),
    ) -> None:
        mujoco.mj_resetData(self._model, self._data)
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

    def set_gripper(self, opening_m: float, hold_sec: float = 0.35) -> None:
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

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
