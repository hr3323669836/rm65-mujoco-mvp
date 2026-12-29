import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import (
    SORTING_SCENE_XML,
    SORTING_WORKMAT_CENTER_XY,
    SUPPLY_BOX_CENTERS_XY,
)
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.sorting_pipeline import (
    MultiColorSortingRunner,
    chessboard_coord_to_world_xy,
    is_cylinder_at_board_target,
    parse_sorting_order,
)


class TestSortingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics()
        cls.backend = MuJoCoArmBackend(xml_path=SORTING_SCENE_XML, enable_viewer=False)
        cls.runner = MultiColorSortingRunner(cls.backend, cls.kin)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_parse_sorting_order_validates_syntax_reachability_and_spacing(self):
        hx, hy = chessboard_coord_to_world_xy("H8")
        self.assertAlmostEqual(hx, SORTING_WORKMAT_CENTER_XY[0], places=6)
        self.assertAlmostEqual(hy, SORTING_WORKMAT_CENTER_XY[1], places=6)

        order = parse_sorting_order(" Red : h8 , yellow : d4 , blue : l12 ", self.kin)
        self.assertEqual([it.color for it in order], ["red", "yellow", "blue"])
        self.assertEqual([it.board_coord for it in order], ["H8", "D4", "L12"])

        for bad_spec in [
            "",
            "purple:H8",
            "red:H8,red:D4",       # duplicate color
            "red:P8",              # invalid column > O
            "red:H16",             # invalid row > 15
            "red:H0",              # invalid row < 1
            "red-H8",              # missing colon separator
            "red:H1",              # inner dead-zone r=0.149m < 0.185m (IK unreachable)
            "red:H8,blue:H9",      # 21.4mm apart < 55mm collision spacing
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad_spec!r}"):
                parse_sorting_order(bad_spec, self.kin)

    def test_aborts_safely_when_demanded_color_missing_from_boxes(self):
        self.backend.reset_sorting_scene(
            {"red": SUPPLY_BOX_CENTERS_XY[0], "yellow": None, "blue": SUPPLY_BOX_CENTERS_XY[2]}
        )
        order = parse_sorting_order("yellow:H8", self.kin)
        res = self.runner.run_episode(order)
        self.assertFalse(res.success)
        self.assertEqual(res.stage_reached, "DETECT")

    def test_partial_single_color_order_leaves_other_cylinders_in_boxes(self):
        placements = {
            "yellow": SUPPLY_BOX_CENTERS_XY[2],
            "red": SUPPLY_BOX_CENTERS_XY[0],
            "blue": SUPPLY_BOX_CENTERS_XY[1],
        }
        self.backend.reset_sorting_scene(placements)
        order = parse_sorting_order("yellow:H8", self.kin)
        res = self.runner.run_episode(order)
        self.assertTrue(res.success, res.reason)

        poses = self.backend.get_eval_multicolor_poses()
        self.assertTrue(is_cylinder_at_board_target(poses["yellow"], order[0].target_xy))
        # Red and blue must remain undisturbed inside boxes 0 and 1
        np.testing.assert_allclose(poses["red"][:2], SUPPLY_BOX_CENTERS_XY[0], atol=0.005)
        np.testing.assert_allclose(poses["blue"][:2], SUPPLY_BOX_CENTERS_XY[1], atol=0.005)

    def test_full_three_color_shuffled_order_onto_chessboard(self):
        placements = {
            "blue": (SUPPLY_BOX_CENTERS_XY[0][0] + 0.008, SUPPLY_BOX_CENTERS_XY[0][1] - 0.006),
            "red": (SUPPLY_BOX_CENTERS_XY[1][0] - 0.007, SUPPLY_BOX_CENTERS_XY[1][1] + 0.008),
            "yellow": (SUPPLY_BOX_CENTERS_XY[2][0] - 0.006, SUPPLY_BOX_CENTERS_XY[2][1] - 0.007),
        }
        self.backend.reset_sorting_scene(placements)
        order = parse_sorting_order("blue:D4,red:H8,yellow:L12", self.kin)
        res = self.runner.run_episode(order)
        self.assertTrue(res.success, res.reason)

        poses = self.backend.get_eval_multicolor_poses()
        for item in order:
            self.assertTrue(
                is_cylinder_at_board_target(poses[item.color], item.target_xy),
                f"{item.color} failed target {item.board_coord}: pose={poses[item.color]}",
            )


if __name__ == "__main__":
    unittest.main()
