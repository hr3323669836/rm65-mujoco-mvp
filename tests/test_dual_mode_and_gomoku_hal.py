import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import mujoco
import numpy as np

from rm65_mvp.config import (
    DISPENSER_CENTER_XY,
    DISPENSER_FLOOR_Z,
    DISPENSER_PICK_TCP_Z,
    ELECTROMAGNET_TCP_LOCAL_POS,
    GOMOKU_BOARD_PLACE_TCP_Z,
    GOMOKU_OVERVIEW_TCP_POS,
    GOMOKU_SCENE_XML,
    GOMOKU_TRANSIT_Z,
    MAX_JOINT_VEL,
    R_DOWN,
    SORTING_WORKMAT_CENTER_XY,
    STONE_HEIGHT,
    STONE_POOL_PER_COLOR,
    TCP_SITE_LOCAL_POS,
    WORKMAT_HALF_EXTENT,
    Z_MAT,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.sorting_pipeline import chessboard_coord_to_world_xy
from scripts.build_assets import build_all_assets


class TestDualModeAndGomokuHAL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_all_assets()

    def test_camera_invariant_and_tcp_offset_switches_between_gripper_and_electromagnet(self):
        kin = ArmKinematics(tool_mode="gripper")
        self.assertEqual(kin.tool_mode, "gripper")
        q_ov = kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN).q
        cam_p_grip, cam_r_grip = kin.forward_camera(q_ov)
        tcp_p_grip, tcp_r_grip = kin.forward_tcp(q_ov)

        kin.set_tool_mode("electromagnet")
        self.assertEqual(kin.tool_mode, "electromagnet")
        cam_p_mag, cam_r_mag = kin.forward_camera(q_ov)
        tcp_p_mag, tcp_r_mag = kin.forward_tcp(q_ov)

        # Wrist camera is mounted before quick-change interface -> strictly invariant
        np.testing.assert_allclose(cam_p_grip, cam_p_mag, atol=1e-9)
        np.testing.assert_allclose(cam_r_grip, cam_r_mag, atol=1e-9)

        # TCP shifts by exact flange local offset difference (4 mm along Link6 +Z = world -Z for R_DOWN)
        expected_shift_z = TCP_SITE_LOCAL_POS[2] - ELECTROMAGNET_TCP_LOCAL_POS[2]
        np.testing.assert_allclose(tcp_r_grip, tcp_r_mag, atol=1e-9)
        np.testing.assert_allclose(
            tcp_p_mag - tcp_p_grip,
            tcp_r_grip @ np.array([0.0, 0.0, -expected_shift_z]),
            atol=1e-6,
        )

        with self.assertRaises(ValueError):
            kin.set_tool_mode("vacuum")

    def test_manual_tool_switch_locks_incompatible_actuators_and_toggles_collisions(self):
        self.assertTrue(GOMOKU_SCENE_XML.exists())
        # Dispenser must sit flush against yellow workmat +Y edge (0.050 + 0.161 = 0.211 m)
        mat_plus_y_edge = SORTING_WORKMAT_CENTER_XY[1] + WORKMAT_HALF_EXTENT
        self.assertAlmostEqual(DISPENSER_CENTER_XY[1] - 0.022, mat_plus_y_edge, places=6)

        backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="gripper",
        )
        try:
            self.assertEqual(backend.tool_mode, "gripper")
            # Electromagnet forbidden while gripper is mounted
            with self.assertRaises(RuntimeError):
                backend.set_electromagnet(True)

            # Check initial collision masks: gripper active (1), magnet idle (4)
            lf_gid = mujoco.mj_name2id(backend._model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
            mp_gid = mujoco.mj_name2id(backend._model, mujoco.mjtObj.mjOBJ_GEOM, "magnet_pole")
            mc_gid = mujoco.mj_name2id(backend._model, mujoco.mjtObj.mjOBJ_GEOM, "magnet_coil")
            self.assertEqual(int(backend._model.geom_contype[lf_gid]), 1)
            self.assertEqual(int(backend._model.geom_contype[mp_gid]), 4)
            self.assertEqual(int(backend._model.geom_contype[mc_gid]), 4)
            self.assertAlmostEqual(float(backend._model.geom_rgba[mp_gid, 3]), 0.0, places=5)

            # Manual swap to electromagnet
            backend.switch_tool("electromagnet", park_first=True)
            self.assertEqual(backend.tool_mode, "electromagnet")
            self.assertEqual(int(backend._model.geom_contype[lf_gid]), 4)
            self.assertAlmostEqual(float(backend._model.geom_rgba[lf_gid, 3]), 0.0, places=5)
            self.assertEqual(int(backend._model.geom_contype[mp_gid]), 1)
            self.assertEqual(int(backend._model.geom_contype[mc_gid]), 1)
            self.assertAlmostEqual(float(backend._model.geom_rgba[mp_gid, 3]), 1.0, places=5)

            # Gripper forbidden while electromagnet is mounted
            with self.assertRaises(RuntimeError):
                backend.set_gripper(0.020)

            # Energizing/de-energizing electromagnet succeeds and toggles LED indicator
            led_gid = mujoco.mj_name2id(backend._model, mujoco.mjtObj.mjOBJ_GEOM, "magnet_led")
            backend.set_electromagnet(True, hold_sec=0.04)
            self.assertTrue(backend.is_electromagnet_energized())
            rgb_on = backend._model.geom_rgba[led_gid, :3].copy()
            backend.set_electromagnet(False, hold_sec=0.04)
            self.assertFalse(backend.is_electromagnet_energized())
            rgb_off = backend._model.geom_rgba[led_gid, :3].copy()
            self.assertFalse(np.allclose(rgb_on, rgb_off))

            # Switch back to gripper verifies full round-trip
            backend.switch_tool("gripper", park_first=True)
            self.assertEqual(backend.tool_mode, "gripper")
            self.assertEqual(int(backend._model.geom_contype[lf_gid]), 1)
            self.assertEqual(int(backend._model.geom_contype[mp_gid]), 4)
        finally:
            backend.close()

    def test_dispenser_auto_refreshes_only_after_stone_lifted_clear_and_switches_color(self):
        backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="electromagnet",
            dispenser_color="black",
        )
        try:
            kin = ArmKinematics(tool_mode="electromagnet")
            q_ov = kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN).q
            backend.reset_gomoku_scene(dispenser_color="black", q_init=q_ov)
            stones0 = backend.get_eval_gomoku_stones()
            self.assertEqual(len(stones0["black"]) + len(stones0["white"]), 2 * STONE_POOL_PER_COLOR)

            def count_in_dispenser(st_dict):
                out = []
                for color in ("black", "white"):
                    for idx, (pos, _) in enumerate(st_dict[color]):
                        if (
                            np.hypot(pos[0] - DISPENSER_CENTER_XY[0], pos[1] - DISPENSER_CENTER_XY[1]) <= 0.025
                            and pos[2] < 0.030
                        ):
                            out.append((color, idx, pos))
                return out

            in_d0 = count_in_dispenser(stones0)
            self.assertEqual(len(in_d0), 1)
            self.assertEqual(in_d0[0][0], "black")
            first_idx = in_d0[0][1]

            # Switching dispenser color swaps the active slot stone immediately
            backend.set_dispenser_color("white", refresh_now=True)
            in_dw = count_in_dispenser(backend.get_eval_gomoku_stones())
            self.assertEqual(len(in_dw), 1)
            self.assertEqual(in_dw[0][0], "white")

            # Switch back to black for physical lift auto-refresh check
            backend.set_dispenser_color("black", refresh_now=True)
            in_db = count_in_dispenser(backend.get_eval_gomoku_stones())
            self.assertEqual(len(in_db), 1)
            self.assertEqual(in_db[0][0], "black")
            active_idx = in_db[0][1]
            self.assertNotEqual(active_idx, first_idx)

            # Pick stone up with electromagnet and lift high -> next stone must auto-refresh
            dx, dy = DISPENSER_CENTER_XY
            for z_val in (GOMOKU_TRANSIT_Z, 0.035, DISPENSER_PICK_TCP_Z):
                ik = kin.solve_ik(np.array([dx, dy, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.6 * MAX_JOINT_VEL, settle_sec=0.08)

            # Before lifting, only 1 stone in dispenser (no premature double spawn)
            backend.set_electromagnet(True, hold_sec=0.12)
            self.assertEqual(len(count_in_dispenser(backend.get_eval_gomoku_stones())), 1)

            for z_val in (0.045, GOMOKU_TRANSIT_Z):
                ik = kin.solve_ik(np.array([dx, dy, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.6 * MAX_JOINT_VEL, settle_sec=0.10)

            self.assertTrue(backend.has_grasped_stone())
            in_d_after = count_in_dispenser(backend.get_eval_gomoku_stones())
            self.assertEqual(len(in_d_after), 1)
            self.assertEqual(in_d_after[0][0], "black")
            self.assertNotEqual(in_d_after[0][1], active_idx)
        finally:
            backend.close()

    def test_physical_electromagnet_picks_and_places_flat_stone_accurately(self):
        backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="electromagnet",
            dispenser_color="black",
        )
        try:
            kin = ArmKinematics(tool_mode="electromagnet")
            q_ov = kin.solve_ik(GOMOKU_OVERVIEW_TCP_POS, R_DOWN).q
            backend.reset_gomoku_scene(dispenser_color="black", q_init=q_ov)
            dx, dy = DISPENSER_CENTER_XY
            tx, ty = chessboard_coord_to_world_xy("H8")

            for z_val in (GOMOKU_TRANSIT_Z, 0.035, DISPENSER_PICK_TCP_Z):
                ik = kin.solve_ik(np.array([dx, dy, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.6 * MAX_JOINT_VEL, settle_sec=0.10)

            backend.set_electromagnet(True, hold_sec=0.16)
            for z_val in (0.045, GOMOKU_TRANSIT_Z):
                ik = kin.solve_ik(np.array([dx, dy, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.6 * MAX_JOINT_VEL, settle_sec=0.08)

            self.assertTrue(backend.has_grasped_stone())

            ik_hi = kin.solve_ik(np.array([tx, ty, GOMOKU_TRANSIT_Z]), R_DOWN, q_init=backend.get_joint_positions())
            backend.move_joints(ik_hi.q, max_vel=0.8 * MAX_JOINT_VEL, settle_sec=0.10)

            for z_val in (0.035, GOMOKU_BOARD_PLACE_TCP_Z):
                ik = kin.solve_ik(np.array([tx, ty, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.45 * MAX_JOINT_VEL, settle_sec=0.10)

            backend.set_electromagnet(False, hold_sec=0.16)
            self.assertFalse(backend.has_grasped_stone())

            for z_val in (0.040, GOMOKU_TRANSIT_Z):
                ik = kin.solve_ik(np.array([tx, ty, z_val]), R_DOWN, q_init=backend.get_joint_positions())
                backend.move_joints(ik.q, max_vel=0.6 * MAX_JOINT_VEL, settle_sec=0.08)

            stones = backend.get_eval_gomoku_stones()
            board_stones = [
                (pos, z_up)
                for pos, z_up in stones["black"]
                if np.hypot(pos[0] - tx, pos[1] - ty) < 0.050
            ]
            self.assertEqual(len(board_stones), 1)
            st_pos, st_z_up = board_stones[0]
            xy_err_mm = float(np.hypot(st_pos[0] - tx, st_pos[1] - ty) * 1000.0)
            self.assertLessEqual(xy_err_mm, 5.0, f"Placement error too high: {xy_err_mm:.2f} mm")
            self.assertGreater(st_z_up, 0.95, f"Stone tilted: z_up={st_z_up:.4f}")
            self.assertAlmostEqual(float(st_pos[2]), Z_MAT + 0.5 * STONE_HEIGHT, delta=0.0015)
            # Confirm dispenser floor constant is valid
            self.assertAlmostEqual(DISPENSER_FLOOR_Z, 0.002, places=6)
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
