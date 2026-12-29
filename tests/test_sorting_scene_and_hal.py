import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import mujoco
import numpy as np

from rm65_mvp.config import (
    CYLINDER_COLORS,
    CYLINDER_HEIGHT,
    R_DOWN,
    SORTING_FIDUCIAL_WORLD_XY,
    SORTING_OVERVIEW_TCP_POS,
    SORTING_SCENE_XML,
    SORTING_WORKMAT_CENTER_XY,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
    SUPPLY_BOX_OUTER_SIZE,
    WORKMAT_HALF_EXTENT,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from scripts.build_assets import build_all_assets


class TestSortingSceneAndHAL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_all_assets()
        cls.kin = ArmKinematics()

    def test_sorting_scene_geometry_touching_boxes_and_overview_camera(self):
        self.assertTrue(SORTING_SCENE_XML.exists())
        self.assertAlmostEqual(SUPPLY_BOX_OUTER_SIZE, 0.100, places=6)
        self.assertEqual(len(SUPPLY_BOX_CENTERS_XY), 3)

        # 3 boxes must touch yellow workmat right edge (cy - 0.161 = -0.111) and span 300 mm seamlessly
        mat_right_edge_y = SORTING_WORKMAT_CENTER_XY[1] - WORKMAT_HALF_EXTENT
        for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
            self.assertAlmostEqual(by + 0.5 * SUPPLY_BOX_OUTER_SIZE, mat_right_edge_y, places=6)
            expected_x = SORTING_WORKMAT_CENTER_XY[0] - 0.100 + idx * 0.100
            self.assertAlmostEqual(bx, expected_x, places=6)

        self.assertEqual(
            SORTING_FIDUCIAL_WORLD_XY,
            {0: (0.445, 0.205), 1: (0.445, -0.105), 2: (0.135, -0.105), 3: (0.135, 0.205)},
        )

        ik_ov = self.kin.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN)
        self.assertTrue(ik_ov.converged)
        cam_p, _ = self.kin.forward_camera(ik_ov.q)
        np.testing.assert_allclose(cam_p, np.array([0.290, 0.000, 0.350]), atol=1e-3)

        # Also verify MJCF bodies exist in sorting_scene.xml
        model = mujoco.MjModel.from_xml_path(str(SORTING_SCENE_XML))
        for bname in ("supply_box_0", "supply_box_1", "supply_box_2", "cylinder_red", "cylinder_yellow", "cylinder_blue"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            self.assertGreaterEqual(bid, 0, f"Missing body {bname}")

    def test_reset_sorting_scene_handles_partial_and_empty_boxes_without_overlap(self):
        backend = MuJoCoArmBackend(xml_path=SORTING_SCENE_XML, enable_viewer=False)
        try:
            placements = {
                "blue": SUPPLY_BOX_CENTERS_XY[0],
                "red": None,
                "yellow": None,
            }
            backend.reset_sorting_scene(placements)
            poses = backend.get_eval_multicolor_poses()
            self.assertEqual(set(poses.keys()), set(CYLINDER_COLORS))
            np.testing.assert_allclose(
                poses["blue"][:2], np.array(SUPPLY_BOX_CENTERS_XY[0]), atol=1e-3
            )
            self.assertAlmostEqual(
                float(poses["blue"][2]), SUPPLY_BOX_FLOOR_Z + 0.5 * CYLINDER_HEIGHT, delta=2e-3
            )
            # Two omitted cylinders must not overlap off-table
            dist_parked = float(np.linalg.norm(poses["red"] - poses["yellow"]))
            self.assertGreater(dist_parked, 0.08)
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
