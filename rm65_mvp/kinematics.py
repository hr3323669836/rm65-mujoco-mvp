"""6-DoF forward/inverse kinematics and 50%-speed-limited trajectory generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rm65_mvp.config import (
    ARM_ONLY_XML,
    JOINT_LOWER,
    JOINT_UPPER,
    MAX_JOINT_VEL,
    R_DOWN,
    TOOL_MODES,
)


@dataclass
class IKResult:
    q: np.ndarray
    converged: bool
    pos_err: float
    rot_err: float


class ArmKinematics:
    """Kinematics solver operating on the isolated 6-DoF arm model (no scene objects)."""

    def __init__(self, xml_path: Path = ARM_ONLY_XML, tool_mode: str = "gripper") -> None:
        self._model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data = mujoco.MjData(self._model)
        self._tcp_sites = {
            "gripper": mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site"
            ),
            "electromagnet": mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_SITE, "magnet_tcp_site"
            ),
        }
        self._cam_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
        )
        if self._tcp_sites["gripper"] < 0 or self._cam_id < 0:
            raise ValueError("ARM_ONLY_XML must define tcp_site and wrist_cam")
        if self._tcp_sites["electromagnet"] < 0:
            self._tcp_sites["electromagnet"] = self._tcp_sites["gripper"]
        self._tool_mode = "gripper"
        self._tcp_id = self._tcp_sites["gripper"]
        self.set_tool_mode(tool_mode)

    @property
    def tool_mode(self) -> str:
        return self._tool_mode

    def set_tool_mode(self, tool_mode: str) -> None:
        mode = tool_mode.strip().lower()
        if mode not in TOOL_MODES:
            raise ValueError(f"Unsupported tool_mode {tool_mode!r}; expected one of {TOOL_MODES}")
        self._tool_mode = mode
        self._tcp_id = self._tcp_sites[mode]

    def _set_q(self, q: np.ndarray) -> None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(6)
        self._data.qpos[:6] = np.clip(q_arr, JOINT_LOWER, JOINT_UPPER)
        mujoco.mj_forward(self._model, self._data)

    def forward_tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set_q(q)
        pos = self._data.site_xpos[self._tcp_id].copy()
        rot = self._data.site_xmat[self._tcp_id].reshape(3, 3).copy()
        return pos, rot

    def forward_camera(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set_q(q)
        pos = self._data.cam_xpos[self._cam_id].copy()
        rot = self._data.cam_xmat[self._cam_id].reshape(3, 3).copy()
        return pos, rot

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray = R_DOWN,
        q_init: np.ndarray | None = None,
        pos_tol: float = 5e-4,
        rot_tol: float = 5e-3,
    ) -> IKResult:
        target_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_r = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)

        yaw = float(np.arctan2(-target_p[1], max(target_p[0], 1e-3)))
        seeds: list[np.ndarray] = []
        if q_init is not None:
            seeds.append(np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER))
        seeds.extend(
            [
                np.clip(
                    np.array([yaw, -0.45, -1.10, 0.0, -1.59, -yaw], dtype=np.float64),
                    JOINT_LOWER,
                    JOINT_UPPER,
                ),
                np.clip(
                    np.array([yaw, -0.85, -0.95, 0.0, -1.34, -yaw], dtype=np.float64),
                    JOINT_LOWER,
                    JOINT_UPPER,
                ),
                np.clip(
                    np.array([yaw, -0.30, -1.40, 0.0, -1.44, -yaw], dtype=np.float64),
                    JOINT_LOWER,
                    JOINT_UPPER,
                ),
            ]
        )

        best_res: IKResult | None = None
        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        jacr = np.zeros((3, self._model.nv), dtype=np.float64)
        damping = 1e-3 * np.eye(6, dtype=np.float64)

        for seed in seeds:
            q = seed.copy()
            for _ in range(160):
                self._data.qpos[:6] = q
                mujoco.mj_forward(self._model, self._data)

                cur_p = self._data.site_xpos[self._tcp_id]
                cur_r = self._data.site_xmat[self._tcp_id].reshape(3, 3)

                pos_err_vec = target_p - cur_p
                rot_err_vec = Rotation.from_matrix(target_r @ cur_r.T).as_rotvec()

                p_norm = float(np.linalg.norm(pos_err_vec))
                r_norm = float(np.linalg.norm(rot_err_vec))
                if p_norm <= pos_tol and r_norm <= rot_tol:
                    return IKResult(
                        q=q.copy(),
                        converged=True,
                        pos_err=p_norm,
                        rot_err=r_norm,
                    )

                mujoco.mj_jacSite(self._model, self._data, jacp, jacr, self._tcp_id)
                J = np.vstack([jacp[:, :6], jacr[:, :6]])
                err6 = np.concatenate([pos_err_vec, rot_err_vec])
                dq = J.T @ np.linalg.solve(J @ J.T + damping, err6)
                dq_norm = float(np.linalg.norm(dq))
                if dq_norm > 0.25:
                    dq *= 0.25 / dq_norm
                q = np.clip(q + dq, JOINT_LOWER, JOINT_UPPER)

            self._data.qpos[:6] = q
            mujoco.mj_forward(self._model, self._data)
            p_norm = float(np.linalg.norm(target_p - self._data.site_xpos[self._tcp_id]))
            cur_r = self._data.site_xmat[self._tcp_id].reshape(3, 3)
            r_norm = float(
                np.linalg.norm(Rotation.from_matrix(target_r @ cur_r.T).as_rotvec())
            )
            candidate = IKResult(q=q.copy(), converged=False, pos_err=p_norm, rot_err=r_norm)
            if best_res is None or (p_norm + 0.1 * r_norm) < (
                best_res.pos_err + 0.1 * best_res.rot_err
            ):
                best_res = candidate

        assert best_res is not None
        return best_res


def plan_joint_trajectory(
    q_start: np.ndarray,
    q_end: np.ndarray,
    dt: float = 0.01,
    max_vel: float = MAX_JOINT_VEL,
) -> np.ndarray:
    """Generate a smooth quintic joint trajectory strictly obeying max_vel (rad/s)."""
    if dt <= 0.0 or max_vel <= 0.0:
        raise ValueError("dt and max_vel must be positive")

    q0 = np.clip(np.asarray(q_start, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER)
    q1 = np.clip(np.asarray(q_end, dtype=np.float64).reshape(6), JOINT_LOWER, JOINT_UPPER)

    max_delta = float(np.max(np.abs(q1 - q0)))
    if max_delta < 1e-9:
        return np.vstack([q0, q1])

    # Peak derivative of 10*tau^3 - 15*tau^4 + 6*tau^5 on [0, 1] is 1.875 at tau = 0.5
    min_duration = 1.875 * max_delta / max_vel
    n_steps = max(1, int(np.ceil(min_duration / dt)))
    tau = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)[:, None]
    s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
    return q0[None, :] + s * (q1 - q0)[None, :]
