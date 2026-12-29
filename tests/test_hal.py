import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import OVERVIEW_TCP_POS, R_DOWN
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics


class TestMuJoCoHAL(unittest.TestCase):
    def setUp(self):
        self.kin = ArmKinematics()
        self.backend = MuJoCoArmBackend(enable_viewer=False)

    def tearDown(self):
        self.backend.close()

    def test_move_joints_gripper_and_capture_wrist_rgb(self):
        q_ov = self.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        self.backend.reset_scene(cylinder_xy=(0.34, 0.00))
        self.backend.move_joints(q_ov)
        q_meas = self.backend.get_joint_positions()
        np.testing.assert_allclose(q_meas, q_ov, atol=0.015)

        tcp_pos, _ = self.kin.forward_tcp(q_meas)
        self.assertLess(np.linalg.norm(tcp_pos - OVERVIEW_TCP_POS), 0.002)

        self.backend.set_gripper(0.060)
        self.assertAlmostEqual(self.backend.get_gripper_opening(), 0.060, delta=0.004)

        self.backend.set_gripper(0.000)
        self.assertLess(self.backend.get_gripper_opening(), 0.012)

        self.backend.set_gripper(0.060)
        rgb = self.backend.capture_wrist_rgb()
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        cam_pos, _ = self.backend.get_camera_pose_from_fk()
        np.testing.assert_allclose(cam_pos, np.array([0.340, 0.000, 0.325]), atol=0.003)


if __name__ == "__main__":
    unittest.main()
