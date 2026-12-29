import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    FIDUCIAL_DOT_DIAMETER,
    OVERVIEW_TCP_POS,
    R_DOWN,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_WIDTH,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import (
    compensate_cylinder_parallax,
    locate_cylinder_from_wrist_frame,
)


class TestPerception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics()
        cls.q_ov = cls.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(enable_viewer=False)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_parallax_math_exact(self):
        cam = np.array([0.34, 0.00, 0.325])
        true_xy = np.array([0.42, -0.10])
        scale = (0.325 - 0.001) / (0.325 - 0.041)
        xy_app = cam[:2] + scale * (true_xy - cam[:2])
        recovered = compensate_cylinder_parallax(
            xy_app, cam, z_mat=0.001, cyl_height=0.040
        )
        np.testing.assert_allclose(recovered, true_xy, atol=1e-6)

    def test_rendered_localization_center_quadrants_and_edge_parallax(self):
        self.assertAlmostEqual(FIDUCIAL_DOT_DIAMETER, 0.006, places=6)
        for target_xy in [(0.34, 0.00), (0.40, 0.08), (0.42, -0.10), (0.25, -0.09)]:
            self.backend.reset_scene(q_init=self.q_ov, cylinder_xy=target_xy)
            self.backend.set_gripper(0.060, hold_sec=0.05)
            rgb = self.backend.capture_wrist_rgb()
            cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
            det = locate_cylinder_from_wrist_frame(rgb, cam_pos, cam_rot)
            self.assertTrue(det.ok, f"Detection failed at {target_xy}: {det.reason}")
            self.assertEqual(sorted(det.detected_marker_ids), [0, 1, 2, 3])
            err_mm = float(np.linalg.norm(det.xy_world - np.array(target_xy)) * 1000.0)
            self.assertLessEqual(
                err_mm, 1.5, f"Error {err_mm:.2f} mm > 1.5 mm at {target_xy}"
            )
            if target_xy == (0.42, -0.10):
                raw_err_mm = float(
                    np.linalg.norm(det.xy_apparent - np.array(target_xy)) * 1000.0
                )
                self.assertGreater(raw_err_mm, err_mm + 5.0)

    def test_rotated_wrist_yaw_still_identifies_corner_dots_accurately(self):
        q_rot = self.q_ov.copy()
        q_rot[5] += 0.65  # rotate wrist yaw ~37 deg; FK orientation resolves 4 unencoded dots
        self.backend.reset_scene(q_init=q_rot, cylinder_xy=(0.36, 0.06))
        rgb = self.backend.capture_wrist_rgb()
        cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
        det = locate_cylinder_from_wrist_frame(rgb, cam_pos, cam_rot)
        self.assertTrue(det.ok, f"Rotated yaw detection failed: {det.reason}")
        self.assertEqual(sorted(det.detected_marker_ids), [0, 1, 2, 3])
        err_mm = float(np.linalg.norm(det.xy_world - np.array([0.36, 0.06])) * 1000.0)
        self.assertLessEqual(err_mm, 1.5)

    def test_rejects_empty_table_blank_frame_and_out_of_bounds(self):
        self.backend.reset_scene(q_init=self.q_ov, cylinder_xy=None)
        rgb = self.backend.capture_wrist_rgb()
        cam_pos, _ = self.backend.get_camera_pose_from_fk()
        det_empty = locate_cylinder_from_wrist_frame(rgb, cam_pos)
        self.assertFalse(det_empty.ok)

        det_blank = locate_cylinder_from_wrist_frame(
            np.zeros((WRIST_CAM_HEIGHT, WRIST_CAM_WIDTH, 3), dtype=np.uint8), cam_pos
        )
        self.assertFalse(det_blank.ok)

        # Out of SAFE_PICK_X (0.210..0.460)
        self.backend.reset_scene(q_init=self.q_ov, cylinder_xy=(0.175, 0.00))
        rgb_oob = self.backend.capture_wrist_rgb()
        det_oob = locate_cylinder_from_wrist_frame(rgb_oob, cam_pos)
        self.assertFalse(det_oob.ok)


if __name__ == "__main__":
    unittest.main()
