"""Guarded 9-stage vision-guided pick-and-place state machine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from rm65_mvp.config import (
    BOX_HIGH_Z,
    BOX_RELEASE_Z,
    GRASP_TCP_Z,
    GRIPPER_MAX_OPENING,
    LIFT_Z,
    MAX_JOINT_VEL,
    OVERVIEW_TCP_POS,
    PLACE_BOX_CENTER_XY,
    PRE_GRASP_Z,
    R_DOWN,
)
from rm65_mvp.hal import ArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import locate_cylinder_from_wrist_frame


@dataclass
class PickEpisodeResult:
    success: bool
    stage_reached: str
    reason: str
    detected_xy: np.ndarray | None
    detection_annotated_bgr: np.ndarray | None


def is_cylinder_in_place_box(cyl_pos_world: np.ndarray) -> bool:
    """Evaluation check: verify settled cylinder COM lies inside the open-top place_box."""
    pos = np.asarray(cyl_pos_world, dtype=np.float64).reshape(3)
    bx, by = PLACE_BOX_CENTER_XY
    return (
        abs(float(pos[0]) - bx) < 0.055
        and abs(float(pos[1]) - by) < 0.055
        and 0.015 < float(pos[2]) < 0.045
    )


class PickAndPlaceRunner:
    """Executes top-down visual localization, physical grasping, and box placement."""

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

    def run_episode(self) -> PickEpisodeResult:
        # 1. MOVE_OVERVIEW
        self._backend.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.10)
        ik_ov = self._kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN)
        if not ik_ov.converged:
            return PickEpisodeResult(
                False, "MOVE_OVERVIEW", "overview IK failed", None, None
            )
        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.25)

        # 2. DETECT (purely from wrist RGB + joint-encoder FK camera pose)
        rgb = self._backend.capture_wrist_rgb()
        cam_pos, cam_rot = self._backend.get_camera_pose_from_fk()
        det = locate_cylinder_from_wrist_frame(rgb, cam_pos, cam_rot)
        if not det.ok or det.xy_world is None:
            return PickEpisodeResult(
                False,
                "DETECT",
                det.reason,
                det.xy_world,
                det.annotated_bgr,
            )

        tx, ty = float(det.xy_world[0]), float(det.xy_world[1])

        # 3. PRE_GRASP
        ik_pre = self._kin.solve_ik(
            np.array([tx, ty, PRE_GRASP_Z], dtype=np.float64),
            R_DOWN,
            q_init=ik_ov.q,
        )
        if not ik_pre.converged:
            return PickEpisodeResult(
                False, "PRE_GRASP", "pre-grasp IK failed", det.xy_world, det.annotated_bgr
            )
        self._backend.move_joints(ik_pre.q, max_vel=0.85 * MAX_JOINT_VEL, settle_sec=0.15)

        # 4. DESCEND (strictly vertical waypoints so open jaws clear cylinder top cleanly)
        ok_desc, q_grasp, msg = self._move_cartesian_vertical(
            (tx, ty),
            [0.075, 0.042, GRASP_TCP_Z],
            q_seed=ik_pre.q,
            max_vel=0.45 * MAX_JOINT_VEL,
            settle_last=0.18,
        )
        if not ok_desc:
            return PickEpisodeResult(
                False, "DESCEND", msg, det.xy_world, det.annotated_bgr
            )

        # 5. GRASP (command full inward preload against 30 mm cylinder)
        self._backend.set_gripper(0.008, hold_sec=0.45)

        # 6. LIFT & real jaw-separation verification
        ok_lift, q_lift, msg = self._move_cartesian_vertical(
            (tx, ty),
            [0.065, 0.115, LIFT_Z],
            q_seed=q_grasp,
            max_vel=0.60 * MAX_JOINT_VEL,
            settle_last=0.15,
        )
        if not ok_lift:
            return PickEpisodeResult(
                False, "LIFT", msg, det.xy_world, det.annotated_bgr
            )

        if self._backend.get_gripper_opening() < 0.020:
            return PickEpisodeResult(
                False,
                "LIFT",
                "gripper closed empty after lift (grasp missed or slipped)",
                det.xy_world,
                det.annotated_bgr,
            )

        # 7. MOVE_TO_BOX
        bx, by = PLACE_BOX_CENTER_XY
        ik_box_hi = self._kin.solve_ik(
            np.array([bx, by, BOX_HIGH_Z], dtype=np.float64),
            R_DOWN,
            q_init=q_lift,
        )
        if not ik_box_hi.converged:
            return PickEpisodeResult(
                False, "MOVE_TO_BOX", "box-high IK failed", det.xy_world, det.annotated_bgr
            )
        self._backend.move_joints(
            ik_box_hi.q, max_vel=0.75 * MAX_JOINT_VEL, settle_sec=0.15
        )

        ok_rel, q_rel, msg = self._move_cartesian_vertical(
            (bx, by),
            [0.120, BOX_RELEASE_Z],
            q_seed=ik_box_hi.q,
            max_vel=0.50 * MAX_JOINT_VEL,
            settle_last=0.15,
        )
        if not ok_rel:
            return PickEpisodeResult(
                False, "MOVE_TO_BOX", msg, det.xy_world, det.annotated_bgr
            )

        # 8. RELEASE
        self._backend.set_gripper(GRIPPER_MAX_OPENING, hold_sec=0.55)

        # 9. RETURN_OVERVIEW (vertical retreat first)
        self._backend.move_joints(
            ik_box_hi.q, max_vel=0.75 * MAX_JOINT_VEL, settle_sec=0.10
        )
        self._backend.move_joints(ik_ov.q, max_vel=MAX_JOINT_VEL, settle_sec=0.15)

        return PickEpisodeResult(
            True,
            "COMPLETE",
            "ok",
            det.xy_world,
            det.annotated_bgr,
        )
