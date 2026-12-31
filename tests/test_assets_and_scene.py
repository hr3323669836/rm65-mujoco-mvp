import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import mujoco
import numpy as np

from rm65_mvp.config import (
    ARM_ONLY_XML,
    ASSETS_DIR,
    CHESSBOARD_SIZE,
    FIDUCIAL_DOT_DIAMETER,
    FIDUCIAL_HALO_PAD,
    FIDUCIAL_WORLD_XY,
    JOINT_LOWER,
    JOINT_UPPER,
    SCENE_XML,
    WORKMAT_HALF_EXTENT,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_WIDTH,
)
from scripts.build_assets import build_all_assets, copy_meshes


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
        self.assertAlmostEqual(WORKMAT_HALF_EXTENT, 0.161, places=6)
        self.assertAlmostEqual(FIDUCIAL_DOT_DIAMETER, 0.006, places=6)
        self.assertAlmostEqual(FIDUCIAL_HALO_PAD, 0.0015, places=6)
        self.assertEqual(
            FIDUCIAL_WORLD_XY,
            {
                0: (0.490, 0.155),
                1: (0.490, -0.155),
                2: (0.180, -0.155),
                3: (0.180, 0.155),
            },
        )

        renderer = mujoco.Renderer(model, height=WRIST_CAM_HEIGHT, width=WRIST_CAM_WIDTH)
        renderer.update_scene(data, camera="wrist_cam")
        rgb = renderer.render()
        renderer.close()
        self.assertEqual(rgb.shape, (720, 960, 3))
        self.assertGreater(int(rgb.max()), 30)

    def test_copy_meshes_succeeds_without_external_ros2_dir_and_errors_if_both_missing(self):
        with patch("scripts.build_assets.SOURCE_MESH_DIR", Path("/nonexistent/ros2_rm_robot/meshes")):
            copy_meshes(ASSETS_DIR / "meshes")
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(FileNotFoundError):
                    copy_meshes(Path(tmpdir) / "empty_meshes")


if __name__ == "__main__":
    unittest.main()
