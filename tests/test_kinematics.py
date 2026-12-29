import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    BOX_HIGH_Z,
    BOX_RELEASE_Z,
    GRASP_TCP_Z,
    JOINT_LOWER,
    JOINT_UPPER,
    MAX_JOINT_VEL,
    OVERVIEW_TCP_POS,
    PLACE_BOX_CENTER_XY,
    R_DOWN,
    SPAWN_X,
    SPAWN_Y,
)
from rm65_mvp.kinematics import ArmKinematics, plan_joint_trajectory


class TestKinematics(unittest.TestCase):
    def setUp(self):
        self.kin = ArmKinematics()

    def test_ik_converges_on_overview_workspace_corners_and_box(self):
        waypoints = [
            OVERVIEW_TCP_POS,
            np.array([SPAWN_X[0], SPAWN_Y[0], GRASP_TCP_Z]),
            np.array([SPAWN_X[0], SPAWN_Y[1], GRASP_TCP_Z]),
            np.array([SPAWN_X[1], SPAWN_Y[0], GRASP_TCP_Z]),
            np.array([SPAWN_X[1], SPAWN_Y[1], GRASP_TCP_Z]),
            np.array([PLACE_BOX_CENTER_XY[0], PLACE_BOX_CENTER_XY[1], BOX_HIGH_Z]),
            np.array([PLACE_BOX_CENTER_XY[0], PLACE_BOX_CENTER_XY[1], BOX_RELEASE_Z]),
        ]
        for wp in waypoints:
            res = self.kin.solve_ik(wp, R_DOWN)
            self.assertTrue(res.converged, f"IK failed for {wp}: pos_err={res.pos_err}")
            self.assertLess(res.pos_err, 5e-4)
            self.assertLess(res.rot_err, 5e-3)
            self.assertTrue(np.all(res.q >= JOINT_LOWER - 1e-6))
            self.assertTrue(np.all(res.q <= JOINT_UPPER + 1e-6))
            fk_pos, fk_rot = self.kin.forward_tcp(res.q)
            np.testing.assert_allclose(fk_pos, wp, atol=5e-4)
            np.testing.assert_allclose(fk_rot, R_DOWN, atol=5e-3)

    def test_forward_camera_matches_overview_geometry(self):
        res = self.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN)
        self.assertTrue(res.converged)
        cam_pos, _ = self.kin.forward_camera(res.q)
        np.testing.assert_allclose(cam_pos, np.array([0.340, 0.000, 0.325]), atol=1e-3)

    def test_ik_rejects_unreachable_target(self):
        res = self.kin.solve_ik(np.array([1.20, 0.0, 0.50]), R_DOWN)
        self.assertFalse(res.converged)

    def test_trajectory_respects_half_speed_limit_and_zero_move(self):
        q0 = np.zeros(6)
        q1 = self.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        dt = 0.01
        traj = plan_joint_trajectory(q0, q1, dt=dt, max_vel=MAX_JOINT_VEL)
        np.testing.assert_allclose(traj[0], q0, atol=1e-7)
        np.testing.assert_allclose(traj[-1], q1, atol=1e-7)
        peak_vel = np.max(np.abs(np.diff(traj, axis=0)) / dt)
        self.assertLessEqual(peak_vel, MAX_JOINT_VEL + 1e-5)

        same_traj = plan_joint_trajectory(q1, q1, dt=dt, max_vel=MAX_JOINT_VEL)
        self.assertGreaterEqual(len(same_traj), 1)
        np.testing.assert_allclose(same_traj[-1], q1, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
