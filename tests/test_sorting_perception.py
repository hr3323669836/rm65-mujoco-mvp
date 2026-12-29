import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    R_DOWN,
    SORTING_OVERVIEW_TCP_POS,
    SORTING_SCENE_XML,
    SUPPLY_BOX_CENTERS_XY,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import locate_cylinders_in_supply_boxes


class TestSortingPerception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics()
        cls.q_ov = cls.kin.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(xml_path=SORTING_SCENE_XML, enable_viewer=False)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_multicolor_box_localization_accuracy_and_rotated_yaw(self):
        # Shuffled color-to-box assignment with off-center jitter inside each box
        gt = {
            "blue": (SUPPLY_BOX_CENTERS_XY[0][0] + 0.010, SUPPLY_BOX_CENTERS_XY[0][1] - 0.008),
            "yellow": (SUPPLY_BOX_CENTERS_XY[1][0] - 0.009, SUPPLY_BOX_CENTERS_XY[1][1] + 0.011),
            "red": (SUPPLY_BOX_CENTERS_XY[2][0] + 0.008, SUPPLY_BOX_CENTERS_XY[2][1] + 0.007),
        }
        expected_box = {"blue": 0, "yellow": 1, "red": 2}

        for yaw_offset in (0.0, 0.35):
            q = self.q_ov.copy()
            q[5] += yaw_offset
            self.backend.reset_sorting_scene(gt, q_init=q)
            rgb = self.backend.capture_wrist_rgb()
            cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
            res = locate_cylinders_in_supply_boxes(rgb, cam_pos, cam_rot)

            self.assertTrue(res.ok, f"yaw={yaw_offset}: {res.reason}")
            self.assertEqual(sorted(res.detected_marker_ids), [0, 1, 2, 3])
            self.assertEqual(set(res.detections.keys()), {"red", "yellow", "blue"})
            for color, true_xy in gt.items():
                det = res.detections[color]
                self.assertEqual(det.box_index, expected_box[color])
                err_mm = float(np.linalg.norm(det.xy_world - np.array(true_xy)) * 1000.0)
                self.assertLessEqual(err_mm, 2.5, f"{color} err={err_mm:.2f}mm (yaw={yaw_offset})")

    def test_empty_or_partial_boxes_never_false_trigger_yellow_on_wood_workmat(self):
        self.backend.reset_sorting_scene(
            {"red": SUPPLY_BOX_CENTERS_XY[1], "yellow": None, "blue": None},
            q_init=self.q_ov,
        )
        rgb = self.backend.capture_wrist_rgb()
        cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
        res = locate_cylinders_in_supply_boxes(rgb, cam_pos, cam_rot)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(set(res.detections.keys()), {"red"})
        self.assertNotIn("yellow", res.detections)
        self.assertNotIn("blue", res.detections)


if __name__ == "__main__":
    unittest.main()
