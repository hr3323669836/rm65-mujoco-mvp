import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import mujoco
import numpy as np

from rm65_mvp.config import (
    ARM_ONLY_XML,
    ARUCO_MARKER_SIZE,
    ARUCO_WHITE_PAD,
    ARUCO_WORLD_XY,
    ASSETS_DIR,
    CHESSBOARD_SIZE,
    JOINT_LOWER,
    JOINT_UPPER,
    SCENE_XML,
    WORKMAT_HALF_EXTENT,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_WIDTH,
)
from scripts.build_assets import build_all_assets


class TestAssetsAndScene(unittest.TestCase):
    def test_scene_builds_and_loads_with_fixed_link6_inertia_and_camera(self):
        build_all_assets()
        self.assertTrue(SCENE_XML.exists())
        self.assertTrue(ARM_ONLY_XML.exists())
        self.assertTrue((ASSETS_DIR / "textures" / "workmat_chess_aruco.png").exists())

        for mesh_name in [
            "base_link.STL",
            "link1.STL",
            "link2.STL",
            "link3.STL",
            "link4.STL",
            "link5.STL",
            "link6_6fb.STL",
        ]:
            self.assertTrue((ASSETS_DIR / "meshes" / mesh_name).exists(), mesh_name)

        arm_model = mujoco.MjModel.from_xml_path(str(ARM_ONLY_XML))
        self.assertEqual(arm_model.nq, 6)

        model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        link6_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link6")
        self.assertGreaterEqual(link6_id, 0)
        self.assertLess(model.body_mass[link6_id], 0.35)
        self.assertGreater(model.body_mass[link6_id], 0.10)

        for idx in range(6):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{idx + 1}")
            self.assertGreaterEqual(jid, 0)
            np.testing.assert_allclose(
                model.jnt_range[jid],
                [JOINT_LOWER[idx], JOINT_UPPER[idx]],
                atol=1e-4,
            )

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.assertGreaterEqual(cam_id, 0)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self.assertGreaterEqual(tcp_id, 0)
        cyl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cylinder")
        self.assertGreaterEqual(cyl_id, 0)

        self.assertAlmostEqual(CHESSBOARD_SIZE, 0.300, places=6)
        self.assertAlmostEqual(WORKMAT_HALF_EXTENT, 0.170, places=6)
        self.assertAlmostEqual(ARUCO_MARKER_SIZE, 0.015, places=6)
        self.assertAlmostEqual(ARUCO_WHITE_PAD, 0.002, places=6)
        self.assertEqual(
            ARUCO_WORLD_XY,
            {
                0: (0.4945, 0.1595),
                1: (0.4945, -0.1595),
                2: (0.1755, -0.1595),
                3: (0.1755, 0.1595),
            },
        )

        renderer = mujoco.Renderer(model, height=WRIST_CAM_HEIGHT, width=WRIST_CAM_WIDTH)
        renderer.update_scene(data, camera="wrist_cam")
        rgb = renderer.render()
        renderer.close()
        self.assertEqual(rgb.shape, (720, 960, 3))
        self.assertGreater(int(rgb.max()), 30)


if __name__ == "__main__":
    unittest.main()
