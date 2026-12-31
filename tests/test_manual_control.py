import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from rm65_mvp.config import (
    DISPENSER_CENTER_XY,
    GOMOKU_SCENE_XML,
    JOINT_UPPER,
    R_DOWN,
    SORTING_OVERVIEW_TCP_POS,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
)
from rm65_mvp.gomoku_pipeline import is_stone_at_board_target, list_reachable_gomoku_coords
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.interactive_gui import BoardMapRenderer
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.manual_control import (
    MIN_CARTESIAN_TCP_Z,
    ManualJogController,
)
from rm65_mvp.sorting_pipeline import (
    chessboard_coord_to_world_xy,
    is_cylinder_at_board_target,
)


class TestManualControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin_grip = ArmKinematics(tool_mode="gripper")
        cls.kin_mag = ArmKinematics(tool_mode="electromagnet")
        cls.q_ov_grip = cls.kin_grip.solve_ik(SORTING_OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(
            xml_path=GOMOKU_SCENE_XML,
            enable_viewer=False,
            initial_tool_mode="gripper",
        )
        cls.ctrl = ManualJogController(cls.backend)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def _ensure_gripper_overview(self) -> None:
        if self.backend.tool_mode != "gripper":
            self.backend.switch_tool("gripper", park_first=False)
        self.backend.reset_sorting_scene(
            {
                "red": SUPPLY_BOX_CENTERS_XY[0],
                "yellow": SUPPLY_BOX_CENTERS_XY[1],
                "blue": SUPPLY_BOX_CENTERS_XY[2],
            },
            q_init=self.q_ov_grip,
            z_support=SUPPLY_BOX_FLOOR_Z,
        )
        self.ctrl.invalidate_orientation_lock()

    def test_single_joint_jog_all_six_joints_and_soft_limits(self):
        self._ensure_gripper_overview()
        step_rad = float(np.deg2rad(5.0))

        for j_idx in range(6):
            q_before = self.backend.get_joint_positions()
            res_pos = self.ctrl.jog_joint(j_idx, step_rad)
            self.assertTrue(res_pos.ok, f"J{j_idx+1}+ failed: {res_pos.message}")
            q_after = self.backend.get_joint_positions()
            delta_target_deg = float(np.rad2deg(q_after[j_idx] - q_before[j_idx]))
            self.assertAlmostEqual(delta_target_deg, 5.0, delta=0.5, msg=f"J{j_idx+1}+ drift")
            other_drift = np.max(np.abs(np.delete(q_after - q_before, j_idx)))
            self.assertLess(float(other_drift), float(np.deg2rad(0.4)), f"J{j_idx+1}+ disturbed others")

            res_neg = self.ctrl.jog_joint(j_idx, -step_rad)
            self.assertTrue(res_neg.ok, f"J{j_idx+1}- failed: {res_neg.message}")
            q_back = self.backend.get_joint_positions()
            self.assertAlmostEqual(
                float(np.rad2deg(q_back[j_idx] - q_before[j_idx])),
                0.0,
                delta=0.5,
                msg=f"J{j_idx+1}- return drift",
            )

        # Soft-limit clamping & stop on J1 upper bound
        q_near_max = self.q_ov_grip.copy()
        q_near_max[0] = JOINT_UPPER[0] - float(np.deg2rad(1.0))
        self.backend.move_joints(q_near_max, settle_sec=0.05)
        res_clamp = self.ctrl.jog_joint(0, float(np.deg2rad(5.0)))
        self.assertTrue(res_clamp.ok)
        self.assertTrue(res_clamp.limit_hit)
        self.assertEqual(res_clamp.stage, "SOFT_LIMIT")
        self.assertLessEqual(float(self.backend.get_joint_positions()[0]), float(JOINT_UPPER[0]) + 1e-3)

        # Pushing past upper bound returns ok=False, SOFT_LIMIT
        res_stop = self.ctrl.jog_joint(0, float(np.deg2rad(5.0)))
        self.assertFalse(res_stop.ok)
        self.assertTrue(res_stop.limit_hit)
        self.assertEqual(res_stop.stage, "SOFT_LIMIT")

        # Tabletop downward guard blocks pushing gripper tips below MIN_TIP_WORLD_Z via single-joint jog
        ik_low = self.kin_grip.solve_ik(np.array([0.290, 0.050, 0.020]), R_DOWN, q_init=self.q_ov_grip)
        self.assertTrue(ik_low.converged)
        self.backend.move_joints(ik_low.q, settle_sec=0.06)
        q_low = self.backend.get_joint_positions()
        cur_p, cur_r = self.kin_grip.forward_tcp(q_low)
        cur_tip = float(cur_p[2] + 0.015 * cur_r[2, 2])
        # Pick the joint sign among J2, J3, J5 that drives gripper tip lower than 3 mm
        blocked = False
        for j_idx in (1, 2, 4):
            for sign in (-1.0, 1.0):
                q_cand = q_low.copy()
                q_cand[j_idx] = np.clip(q_low[j_idx] + sign * float(np.deg2rad(10.0)), -2.2, 2.2)
                cp, cr = self.kin_grip.forward_tcp(q_cand)
                cand_tip = float(cp[2] + 0.015 * cr[2, 2])
                if cand_tip < 0.003 and cand_tip < cur_tip:
                    res_guard = self.ctrl.jog_joint(j_idx, sign * float(np.deg2rad(10.0)))
                    self.assertFalse(res_guard.ok)
                    self.assertEqual(res_guard.stage, "TABLE_GUARD")
                    self.assertTrue(res_guard.limit_hit)
                    blocked = True
                    break
            if blocked:
                break
        self.assertTrue(blocked, "Expected at least one downward joint jog near table to trigger TABLE_GUARD")

    def test_cartesian_jog_directions_orientation_lock_and_safety_bounds(self):
        self._ensure_gripper_overview()
        res_start = self.ctrl.move_above_xy((0.290, 0.050), hover_z=0.140, label="H8")
        self.assertTrue(res_start.ok, res_start.message)

        step_m = 0.010
        axes = [
            (1.0, 0.0, 0.0, 0),
            (-1.0, 0.0, 0.0, 0),
            (0.0, 1.0, 0.0, 1),
            (0.0, -1.0, 0.0, 1),
            (0.0, 0.0, 1.0, 2),
            (0.0, 0.0, -1.0, 2),
        ]
        for sx, sy, sz, ax in axes:
            p0 = self.ctrl.get_telemetry().tcp_pos.copy()
            res = self.ctrl.jog_cartesian(sx * step_m, sy * step_m, sz * step_m)
            self.assertTrue(res.ok, res.message)
            p1 = res.telemetry.tcp_pos
            delta = p1 - p0
            expected_sign = (sx, sy, sz)[ax]
            self.assertGreater(expected_sign * float(delta[ax]), 0.90 * step_m, f"axis {ax} delta={delta}")
            cross = np.delete(delta, ax)
            self.assertLess(float(np.max(np.abs(cross))), 0.001, f"cross-axis drift {delta}")

        # Rotating J6 via single-joint jog and then Cartesian -Z preserves rotated yaw (no snap-back)
        res_j6 = self.ctrl.jog_joint(5, float(np.deg2rad(25.0)))
        self.assertTrue(res_j6.ok, res_j6.message)
        rot_before = res_j6.telemetry.tcp_rot.copy()
        res_z = self.ctrl.jog_cartesian(0.0, 0.0, -0.015)
        self.assertTrue(res_z.ok, res_z.message)
        rot_err = float(np.linalg.norm(Rotation.from_matrix(rot_before @ res_z.telemetry.tcp_rot.T).as_rotvec()))
        self.assertLess(rot_err, float(np.deg2rad(2.0)), f"Cartesian jog snapped orientation: err={np.rad2deg(rot_err):.2f} deg")

        # Removed manual helper methods must no longer exist
        self.assertFalse(hasattr(self.ctrl, "align_tcp_vertical"))
        self.assertFalse(hasattr(self.ctrl, "step_gripper"))

        # Tabletop Z_FLOOR guard (gripper = 18 mm)
        res_low = self.ctrl.move_above_xy((0.290, 0.050), hover_z=0.025)
        self.assertTrue(res_low.ok, res_low.message)
        res_floor = self.ctrl.jog_cartesian(0.0, 0.0, -0.020)
        self.assertTrue(res_floor.ok)
        self.assertTrue(res_floor.limit_hit)
        self.assertEqual(res_floor.stage, "Z_FLOOR")
        self.assertAlmostEqual(
            float(res_floor.telemetry.tcp_pos[2]),
            MIN_CARTESIAN_TCP_Z["gripper"],
            delta=0.0015,
        )
        res_floor_stop = self.ctrl.jog_cartesian(0.0, 0.0, -0.010)
        self.assertFalse(res_floor_stop.ok)
        self.assertEqual(res_floor_stop.stage, "Z_FLOOR")

        # Out-of-envelope Cartesian target aborts safely without moving arm
        res_ov = self.ctrl.move_to_overview()
        self.assertTrue(res_ov.ok, res_ov.message)
        q_before_oob = self.backend.get_joint_positions()
        res_oob = self.ctrl.jog_cartesian(0.600, 0.0, 0.0)
        self.assertFalse(res_oob.ok)
        self.assertEqual(res_oob.stage, "IK_LIMIT")
        self.assertTrue(res_oob.limit_hit)
        np.testing.assert_allclose(self.backend.get_joint_positions(), q_before_oob, atol=1e-3)

    def _jog_axis_to(self, target_xyz: tuple[float, float, float], axis: int, step_m: float = 0.015) -> None:
        for _ in range(30):
            cur = float(self.ctrl.get_telemetry().tcp_pos[axis])
            diff = target_xyz[axis] - cur
            if abs(diff) <= 0.001:
                return
            d = float(np.clip(diff, -step_m, step_m))
            delta = [0.0, 0.0, 0.0]
            delta[axis] = d
            res = self.ctrl.jog_cartesian(delta[0], delta[1], delta[2])
            self.assertTrue(res.ok, f"axis {axis} step {d:.4f} failed: {res.message}")

    def test_manual_pick_and_place_cylinder_end_to_end(self):
        self._ensure_gripper_overview()
        box0 = SUPPLY_BOX_CENTERS_XY[0]
        h8 = chessboard_coord_to_world_xy("H8")

        self.assertTrue(self.ctrl.open_gripper_box().ok)
        self.assertTrue(self.ctrl.move_above_xy(box0, hover_z=0.080, label="B0").ok)

        # Descend strictly with manual Cartesian -Z jogs to grasp height (22 mm)
        self._jog_axis_to((box0[0], box0[1], 0.022), axis=2, step_m=0.015)
        self.assertTrue(self.ctrl.close_gripper_grasp().ok)

        # Lift via manual Cartesian +Z jogs
        self._jog_axis_to((box0[0], box0[1], 0.110), axis=2, step_m=0.020)

        # Translate laterally via manual Cartesian +X / +Y jogs to H8
        self._jog_axis_to((h8[0], box0[1], 0.110), axis=0, step_m=0.025)
        self._jog_axis_to((h8[0], h8[1], 0.110), axis=1, step_m=0.025)

        # Lower manually to placement height (24 mm), open gripper, and retract
        self._jog_axis_to((h8[0], h8[1], 0.024), axis=2, step_m=0.020)
        self.assertTrue(self.ctrl.open_gripper_full().ok)
        self._jog_axis_to((h8[0], h8[1], 0.095), axis=2, step_m=0.020)

        poses = self.backend.get_eval_multicolor_poses()
        self.assertTrue(
            is_cylinder_at_board_target(poses["red"], h8),
            f"Manual cylinder pick-and-place missed H8={h8}: red={poses['red']}",
        )

    def test_manual_pick_and_place_gomoku_stone_and_tool_interlocks(self):
        self._ensure_gripper_overview()
        # Cross-tool interlock in gripper mode
        bad_mag = self.ctrl.command_electromagnet(True)
        self.assertFalse(bad_mag.ok)
        self.assertEqual(bad_mag.stage, "WRONG_TOOL_MODE")

        # Switch to electromagnet mode
        self.backend.switch_tool("electromagnet", park_first=False)
        self.backend.reset_gomoku_scene(board_stones=[], dispenser_color="black")
        self.ctrl.invalidate_orientation_lock()

        # Cross-tool interlock in electromagnet mode
        bad_grip = self.ctrl.open_gripper_full()
        self.assertFalse(bad_grip.ok)
        self.assertEqual(bad_grip.stage, "WRONG_TOOL_MODE")

        disp = DISPENSER_CENTER_XY
        h8 = chessboard_coord_to_world_xy("H8")

        self.assertTrue(self.ctrl.move_above_xy(disp, hover_z=0.075, label="取子器").ok)
        self._jog_axis_to((disp[0], disp[1], 0.0095), axis=2, step_m=0.015)

        res_on = self.ctrl.command_electromagnet(True, hold_sec=0.20)
        self.assertTrue(res_on.ok, res_on.message)
        self._jog_axis_to((disp[0], disp[1], 0.105), axis=2, step_m=0.020)
        self.assertTrue(self.backend.has_grasped_stone(), "Electromagnet should hold picked stone")

        # Move to H8 via Cartesian jogs, descend, release, retract
        self._jog_axis_to((h8[0], h8[1], 0.105), axis=1, step_m=0.025)
        self._jog_axis_to((h8[0], h8[1], 0.0085), axis=2, step_m=0.020)
        res_off = self.ctrl.command_electromagnet(False, hold_sec=0.20)
        self.assertTrue(res_off.ok, res_off.message)
        self._jog_axis_to((h8[0], h8[1], 0.085), axis=2, step_m=0.020)

        eval_stones = self.backend.get_eval_gomoku_stones()["black"]
        placed_h8 = any(is_stone_at_board_target(pos, z_up, h8) for pos, z_up in eval_stones)
        self.assertTrue(placed_h8, "Manual electromagnet pick-and-place did not seat a black stone on H8")

        # Confirm dispenser auto-refreshed a replacement black stone
        disp_present = any(
            float(pos[2]) <= 0.025 and float(np.hypot(pos[0] - disp[0], pos[1] - disp[1])) <= 0.015
            for pos, _ in eval_stones
        )
        self.assertTrue(disp_present, "Dispenser should auto-refresh a new black stone after lifting")

    def test_manual_camera_overlay_and_board_map_tcp_marker(self):
        self._ensure_gripper_overview()
        bgr = self.ctrl.capture_annotated_wrist_bgr()
        self.assertEqual(bgr.shape, (720, 960, 3))
        self.assertEqual(bgr.dtype, np.uint8)

        reachable = list_reachable_gomoku_coords(self.kin_mag)
        renderer = BoardMapRenderer(width=520, height=620, reachable_coords=reachable)
        img_board = renderer.render(scan=None, tcp_xyz=(0.290, 0.050, 0.080))
        img_box = renderer.render(scan=None, tcp_xyz=(0.190, -0.161, 0.045))
        self.assertEqual(img_board.size, (520, 620))
        self.assertEqual(img_box.size, (520, 620))

    def test_continuous_joint_and_cartesian_jog_and_immediate_stop_on_release(self):
        self._ensure_gripper_overview()

        # 1. Continuous single-joint forward stream on J1
        q_start = self.backend.get_joint_positions()
        for _ in range(8):
            res_tick = self.ctrl.step_joint_continuous(0, 1.0, preset="normal", dt_sec=0.04)
            self.assertTrue(res_tick.ok, f"Continuous J1+ tick failed: {res_tick.message}")
        q_after = self.backend.get_joint_positions()
        j1_delta_deg = float(np.rad2deg(q_after[0] - q_start[0]))
        self.assertGreater(j1_delta_deg, 7.0, f"Expected J1+ > 7 deg, got {j1_delta_deg:.2f} deg")
        other_drift = float(np.max(np.abs(np.delete(q_after - q_start, 0))))
        self.assertLess(other_drift, float(np.deg2rad(0.4)), f"Other joints drifted: {other_drift:.4f} rad")

        # Immediate stop on release holds position across subsequent physics steps
        res_stop = self.ctrl.stop_continuous_jog()
        self.assertTrue(res_stop.ok)
        self.assertEqual(res_stop.stage, "JOG_STOPPED")
        self.backend._step_physics(100)
        q_settled = self.backend.get_joint_positions()
        self.assertLess(
            float(np.max(np.abs(q_settled - res_stop.telemetry.q_rad))),
            2e-3,
            "Arm kept moving after stop_continuous_jog",
        )

        # 2. Soft-limit auto-stop during continuous J1+ near upper bound
        q_near_max = self.q_ov_grip.copy()
        q_near_max[0] = JOINT_UPPER[0] - float(np.deg2rad(0.5))
        self.backend.move_joints(q_near_max, settle_sec=0.05)
        self.ctrl.invalidate_orientation_lock()
        hit_soft = False
        for _ in range(10):
            r_lim = self.ctrl.step_joint_continuous(0, 1.0, preset="normal", dt_sec=0.04)
            if not r_lim.ok and r_lim.stage == "SOFT_LIMIT" and r_lim.limit_hit:
                hit_soft = True
                break
        self.assertTrue(hit_soft, "Expected SOFT_LIMIT stop during continuous J1+ jog")

        # 3. TABLE_GUARD auto-stop during downward continuous single-joint jog near tabletop
        self._ensure_gripper_overview()
        ik_low = self.kin_grip.solve_ik(np.array([0.290, 0.050, 0.020]), R_DOWN, q_init=self.q_ov_grip)
        self.assertTrue(ik_low.converged)
        self.backend.move_joints(ik_low.q, settle_sec=0.06)
        self.ctrl.invalidate_orientation_lock()
        q_low = self.backend.get_joint_positions()
        cur_p, cur_r = self.kin_grip.forward_tcp(q_low)
        cur_tip = float(cur_p[2] + 0.015 * cur_r[2, 2])
        blocked = False
        for j_idx in (1, 2, 4):
            for sign in (-1.0, 1.0):
                q_cand = q_low.copy()
                q_cand[j_idx] = np.clip(q_low[j_idx] + sign * float(np.deg2rad(5.0)), -2.2, 2.2)
                cp, cr = self.kin_grip.forward_tcp(q_cand)
                cand_tip = float(cp[2] + 0.015 * cr[2, 2])
                if cand_tip < 0.003 and cand_tip < cur_tip:
                    res_guard = self.ctrl.step_joint_continuous(j_idx, sign, preset="fast", dt_sec=0.04)
                    if not res_guard.ok and res_guard.stage == "TABLE_GUARD" and res_guard.limit_hit:
                        blocked = True
                        break
            if blocked:
                break
        self.assertTrue(blocked, "Expected TABLE_GUARD auto-stop during downward continuous joint jog")

        # 4. Continuous Cartesian +X and -Z streaming with preserved orientation
        self._ensure_gripper_overview()
        self.assertTrue(self.ctrl.move_above_xy((0.290, 0.050), hover_z=0.140, label="H8").ok)
        for sx, sy, sz, ax in ((1.0, 0.0, 0.0, 0), (0.0, 0.0, -1.0, 2)):
            p0 = self.ctrl.get_telemetry().tcp_pos.copy()
            r0 = self.ctrl.get_telemetry().tcp_rot.copy()
            prev_val = float(p0[ax])
            expected_sign = (sx, sy, sz)[ax]
            for _ in range(6):
                rc = self.ctrl.step_cartesian_continuous(sx, sy, sz, preset="normal", dt_sec=0.04)
                self.assertTrue(rc.ok, f"Cartesian continuous axis {ax} failed: {rc.message}")
                cur_val = float(rc.telemetry.tcp_pos[ax])
                self.assertGreater(expected_sign * (cur_val - prev_val), 0.0005)
                prev_val = cur_val
            p1 = self.ctrl.get_telemetry().tcp_pos.copy()
            r1 = self.ctrl.get_telemetry().tcp_rot.copy()
            cross = np.delete(p1 - p0, ax)
            self.assertLess(float(np.max(np.abs(cross))), 0.0015, f"Cross-axis drift: {cross}")
            rot_err = float(np.linalg.norm(Rotation.from_matrix(r0 @ r1.T).as_rotvec()))
            self.assertLess(rot_err, float(np.deg2rad(2.0)))

            rc_stop = self.ctrl.stop_continuous_jog()
            self.assertTrue(rc_stop.ok)
            self.backend._step_physics(80)
            p_hold = self.ctrl.get_telemetry().tcp_pos
            self.assertLess(float(np.linalg.norm(p_hold - rc_stop.telemetry.tcp_pos)), 0.0005)

        # 5. Z_FLOOR auto-stop during downward continuous Cartesian jog
        self.assertTrue(self.ctrl.move_above_xy((0.290, 0.050), hover_z=0.022).ok)
        hit_floor = False
        for _ in range(15):
            rf = self.ctrl.step_cartesian_continuous(0.0, 0.0, -1.0, preset="normal", dt_sec=0.04)
            if not rf.ok and rf.stage == "Z_FLOOR" and rf.limit_hit:
                hit_floor = True
                break
        self.assertTrue(hit_floor, "Expected Z_FLOOR auto-stop during continuous Cartesian -Z jog")

        # 6. IK_LIMIT auto-stop when pushing past outer reach envelope
        self.assertTrue(self.ctrl.move_above_xy((0.420, 0.050), hover_z=0.140).ok)
        hit_ik = False
        for _ in range(45):
            ri = self.ctrl.step_cartesian_continuous(1.0, 0.0, 0.0, preset="fast", dt_sec=0.04)
            if not ri.ok and ri.stage == "IK_LIMIT" and ri.limit_hit:
                hit_ik = True
                break
        self.assertTrue(hit_ik, "Expected IK_LIMIT auto-stop during continuous Cartesian +X jog")

    def test_fast_cartesian_continuous_keeps_orientation_lock_under_pd_lag(self):
        self._ensure_gripper_overview()
        self.assertTrue(self.ctrl.move_above_xy((0.230, 0.050), hover_z=0.140, label="start").ok)
        # Rotate J6 away from R_DOWN so any accidental re-latch would drift away from the initial lock
        self.assertTrue(self.ctrl.jog_joint(5, float(np.deg2rad(25.0))).ok)
        rot_initial = self.ctrl.get_telemetry().tcp_rot.copy()
        for _ in range(24):
            res = self.ctrl.step_cartesian_continuous(1.0, 0.0, 0.0, preset="fast", dt_sec=0.04)
            self.assertTrue(res.ok, res.message)
        # Reference orientation matrix must remain strictly locked (not re-latched during fast PD lag)
        np.testing.assert_allclose(self.ctrl._cartesian_ref_rot, rot_initial, atol=1e-4)
        self.assertGreater(
            float(np.max(np.abs(self.backend.get_joint_positions() - self.ctrl._last_cartesian_q))),
            0.0,
        )
        self.assertTrue(self.ctrl.stop_continuous_jog().ok)


if __name__ == "__main__":
    unittest.main()
