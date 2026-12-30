import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    CYLINDER_HEIGHT,
    R_DOWN,
    SORTING_OVERVIEW_TCP_POS,
    SORTING_SCENE_XML,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
    Z_MAT,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.interactive_gui import BoardMapRenderer
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.perception import locate_workspace_cylinders
from rm65_mvp.sorting_pipeline import (
    InteractiveSortingSession,
    chessboard_coord_to_world_xy,
    is_cylinder_at_board_target,
    list_reachable_chessboard_coords,
    parse_interactive_command,
    world_xy_to_nearest_chessboard_coord,
)


class TestInteractiveSorting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics()
        cls.q_ov = cls.kin.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(xml_path=SORTING_SCENE_XML, enable_viewer=False)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_locate_workspace_cylinders_across_boxes_and_chessboard(self):
        # Mix of board (yellow@D4, blue@L12) and supply box (red@B2)
        placements = {
            "yellow": chessboard_coord_to_world_xy("D4"),
            "blue": chessboard_coord_to_world_xy("L12"),
            "red": (SUPPLY_BOX_CENTERS_XY[2][0] + 0.008, SUPPLY_BOX_CENTERS_XY[2][1] - 0.007),
        }
        # Set each cylinder at its exact physical support height
        self.backend.reset_sorting_scene(placements, q_init=self.q_ov, z_support=Z_MAT)
        # Re-seat red on box floor (0.002 m) instead of mat (0.001 m)
        _, qadr, vadr = self.backend._multi_cyl_ids["red"]
        rx, ry = placements["red"]
        self.backend._data.qpos[qadr : qadr + 7] = np.array(
            [rx, ry, SUPPLY_BOX_FLOOR_Z + 0.5 * CYLINDER_HEIGHT, 1.0, 0.0, 0.0, 0.0]
        )
        self.backend._data.qvel[vadr : vadr + 6] = 0.0
        self.backend._step_physics(10)

        rgb = self.backend.capture_wrist_rgb()
        cam_pos, cam_rot = self.backend.get_camera_pose_from_fk()
        scan = locate_workspace_cylinders(rgb, cam_pos, cam_rot)

        self.assertTrue(scan.ok, scan.reason)
        self.assertEqual(set(scan.detections.keys()), {"red", "yellow", "blue"})
        self.assertEqual(scan.detections["red"].zone, "box")
        self.assertEqual(scan.detections["red"].box_index, 2)
        self.assertEqual(scan.detections["yellow"].zone, "board")
        self.assertIsNone(scan.detections["yellow"].box_index)
        self.assertEqual(scan.detections["blue"].zone, "board")
        self.assertIsNone(scan.detections["blue"].box_index)

        for color, true_xy in placements.items():
            err_mm = float(np.linalg.norm(scan.detections[color].xy_world - np.array(true_xy)) * 1000.0)
            self.assertLessEqual(err_mm, 2.5, f"{color} err={err_mm:.2f}mm")

        self.assertEqual(world_xy_to_nearest_chessboard_coord(scan.detections["yellow"].xy_world), "D4")
        self.assertEqual(world_xy_to_nearest_chessboard_coord(scan.detections["blue"].xy_world), "L12")

    def test_parse_interactive_command_board_and_box_specs(self):
        actions = parse_interactive_command("red:H8, blue:BOX, yellow:B1", self.kin)
        self.assertEqual([a.color for a in actions], ["red", "blue", "yellow"])
        self.assertEqual([a.dest_kind for a in actions], ["board", "box", "box"])
        self.assertEqual([a.dest_label for a in actions], ["H8", "BOX", "B1"])

        for bad in [
            "",
            "green:H8",
            "red:H8,red:D4",
            "red:P8",
            "red:H1",          # unreachable inner dead-zone
            "red:H8,blue:H9",  # < 55 mm spacing
            "red:B0,blue:B0",  # duplicate explicit box
            "red:B16",         # invalid row > 15
            "red:BOX1",        # invalid box keyword
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                parse_interactive_command(bad, self.kin)

    def test_interactive_session_pick_collision_guard_reposition_and_return_to_box(self):
        session = InteractiveSortingSession(self.backend, kinematics=self.kin, seed=42)
        scan0 = session.reset_random_boxes()
        self.assertTrue(scan0.ok, scan0.reason)
        self.assertEqual(set(scan0.detections.keys()), {"red", "yellow", "blue"})

        # 1. Pick red from box -> H8
        res1 = session.execute_spec("red:H8")
        self.assertTrue(res1.success, res1.reason)
        poses1 = self.backend.get_eval_multicolor_poses()
        self.assertTrue(is_cylinder_at_board_target(poses1["red"], chessboard_coord_to_world_xy("H8")))

        # 2. Collision guard: blue -> H9 (< 55 mm from red on H8) must abort safely without disturbing red
        res_col = session.execute_spec("blue:H9")
        self.assertFalse(res_col.success)
        self.assertEqual(res_col.stage_reached, "COLLISION_GUARD")
        poses_after_guard = self.backend.get_eval_multicolor_poses()
        np.testing.assert_allclose(poses_after_guard["red"][:2], poses1["red"][:2], atol=0.002)

        # 3. Board-to-board reposition: red H8 -> D4
        res_move = session.execute_spec("red:D4")
        self.assertTrue(res_move.success, res_move.reason)
        poses_moved = self.backend.get_eval_multicolor_poses()
        self.assertTrue(is_cylinder_at_board_target(poses_moved["red"], chessboard_coord_to_world_xy("D4")))

        # 4. Return all board cylinders back into empty supply boxes
        res_ret = session.return_all_to_boxes()
        self.assertTrue(res_ret.success, res_ret.reason)
        poses_end = self.backend.get_eval_multicolor_poses()
        red_xy = poses_end["red"][:2]
        in_some_box = any(
            abs(float(red_xy[0]) - bx) <= 0.045 and abs(float(red_xy[1]) - by) <= 0.045
            for bx, by in SUPPLY_BOX_CENTERS_XY
        )
        self.assertTrue(in_some_box, f"red not returned into a box: {poses_end['red']}")
        self.assertTrue(0.019 < float(poses_end["red"][2]) < 0.026, f"red not upright: {poses_end['red']}")

    def test_board_map_renderer_cjk_and_hit_testing(self):
        reachable = list_reachable_chessboard_coords(self.kin)
        renderer = BoardMapRenderer(width=520, height=620, reachable_coords=reachable)
        img = renderer.render(scan=None, selected_color="blue", selected_target="H8")
        self.assertEqual(img.size, (520, 620))
        self.assertEqual(img.mode, "RGB")

        hx, hy = renderer._coord_to_px(7, 7)  # H8
        self.assertEqual(renderer.hit_test(int(round(hx)), int(round(hy))), ("board", "H8"))

        dx, dy = renderer._coord_to_px(3, 3)  # D4
        self.assertEqual(renderer.hit_test(int(round(dx)), int(round(dy))), ("board", "D4"))

        ux, uy = renderer._coord_to_px(7, 0)  # H1 (unreachable inner dead-zone)
        self.assertEqual(renderer.hit_test(int(round(ux)), int(round(uy))), ("unreachable", "H1"))

        for b_idx in range(3):
            x0, y0, x1, y1 = renderer._box_rect(b_idx)
            self.assertEqual(
                renderer.hit_test(int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))),
                ("box", f"B{b_idx}"),
            )


if __name__ == "__main__":
    unittest.main()
