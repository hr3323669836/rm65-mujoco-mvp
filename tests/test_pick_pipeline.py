import os
os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
import numpy as np

from rm65_mvp.config import SPAWN_X, SPAWN_Y
from rm65_mvp.hal import MuJoCoArmBackend
from rm65_mvp.kinematics import ArmKinematics
from rm65_mvp.pick_pipeline import PickAndPlaceRunner, is_cylinder_in_place_box
from scripts.run_demo import build_summary


class TestPickPipeline(unittest.TestCase):
    def setUp(self):
        self.kin = ArmKinematics()
        self.backend = MuJoCoArmBackend(enable_viewer=False)
        self.runner = PickAndPlaceRunner(self.backend, self.kin)

    def tearDown(self):
        self.backend.close()

    def test_aborts_safely_when_table_empty_or_out_of_bounds(self):
        self.backend.reset_scene(cylinder_xy=None)
        res = self.runner.run_episode()
        self.assertFalse(res.success)
        self.assertEqual(res.stage_reached, "DETECT")
        tcp_pos, _ = self.kin.forward_tcp(self.backend.get_joint_positions())
        self.assertGreater(tcp_pos[2], 0.25)

        self.backend.reset_scene(cylinder_xy=(0.175, 0.00))
        res_oob = self.runner.run_episode()
        self.assertFalse(res_oob.success)
        self.assertEqual(res_oob.stage_reached, "DETECT")

    def test_ten_randomized_episodes_meet_ninety_percent_acceptance(self):
        rng = np.random.default_rng(42)
        successes = 0
        for _ in range(10):
            xy = (
                float(rng.uniform(SPAWN_X[0], SPAWN_X[1])),
                float(rng.uniform(SPAWN_Y[0], SPAWN_Y[1])),
            )
            self.backend.reset_scene(cylinder_xy=xy)
            res = self.runner.run_episode()
            final_cyl = self.backend.get_eval_cylinder_pose()
            if res.success and is_cylinder_in_place_box(final_cyl):
                successes += 1
        self.assertGreaterEqual(
            successes, 9, f"Expected >=9/10 successes, got {successes}/10"
        )

    def test_build_summary_produces_strict_json_when_no_detections(self):
        import json
        records = [{"episode": 0, "localization_error_mm": None, "success": False}]
        summary = build_summary(episodes=1, successes=0, records=records)
        self.assertIsNone(summary["mean_localization_error_mm"])
        encoded = json.dumps(summary, allow_nan=False)
        self.assertIn('"mean_localization_error_mm": null', encoded)


if __name__ == "__main__":
    unittest.main()
