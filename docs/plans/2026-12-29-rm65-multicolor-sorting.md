# RM65-6fb Multi-Color Cylinder Sorting onto Chessboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pure-2D-vision multi-color cylinder sorting pipeline in MuJoCo where the RM65-6fb arm identifies randomly arranged red, yellow, and blue cylinders inside three `100×100 mm` shallow boxes touching the yellow workmat edge, and picks/places requested colors onto specified `15×15` chessboard coordinates.

**Architecture:** Extend `rm65_mujoco_mvp` non-destructively (keeping Phase-1 `assets/scene.xml` and all existing tests green) by generating `assets/sorting_scene.xml` with the `[322×322 mm workmat + 3×(100×100 mm) supply boxes]` workzone centered at `Y = 0` (`SORTING_WORKMAT_CENTER_XY = (0.290, 0.050)`). Add multi-body reset/evaluation hooks in `MuJoCoArmBackend`, 3-color HSV top-cap localization with box-floor parallax compensation in `perception.py`, a chessboard coordinate demand parser + guarded sequential pick-and-place runner in `sorting_pipeline.py`, and a `--headless`/`--gui` CLI runner in `scripts/run_sorting_demo.py`.

**Tech Stack:** Python 3.12 (`/home/chen/miniforge3/envs/so101-act-sim/bin/python`), `mujoco 3.11.0` (`MUJOCO_GL=egl` headless), `opencv-python 4.13.0`, `numpy 2.2.6`, `scipy 1.18.1`, standard library `unittest`.

**Spec:** `/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-29-rm65-multicolor-sorting-design.md`

## Global Constraints

- Interpreter fixed to `/home/chen/miniforge3/envs/so101-act-sim/bin/python`; headless commands must run with `MUJOCO_GL=egl`; test runner is `python -m unittest`.
- Zero ground-truth leakage: `rm65_mvp/perception.py` and `rm65_mvp/sorting_pipeline.py` must never read MuJoCo `MjData` cylinder `xpos`/`qpos` or assume fixed box-to-color mapping.
- Physical grasping only: no `weld` or mocap attachment; no teleporting arm joints during execution (`move_joints` must obey `MAX_JOINT_VEL = 1.57 rad/s` and RM65-6fb joint limits).
- Existing Phase-1 `assets/scene.xml`, `scripts/run_demo.py`, and all 5 existing `tests/test_*.py` suites must continue to pass without regression.
- Supply boxes must have `100×100 mm` outer width (`3 × 100 mm = 300 mm` total along `X ∈ [0.140, 0.440] m`) and touch the yellow workmat right edge (`Y = -0.111 m`) with zero gap (`SUPPLY_BOX_CENTERS_XY = ((0.190, -0.161), (0.290, -0.161), (0.390, -0.161))`).

## Review Focus

1. **Multiple omitted cylinders (`None` placement) overlapping off-table:** When resetting `sorting_scene.xml` with 2+ colors set to `None` (e.g., partial-box test), parking every omitted cylinder at the same `(-2.0, -2.0, 0.02)` coordinate causes free-body interpenetration and physics instability; each omitted color must get a distinct off-table coordinate (pinned in Task 1 `test_reset_sorting_scene_handles_partial_and_empty_boxes_without_overlap`).
2. **Warm wood-tone workmat false-triggering yellow HSV detector:** The wood mat (`RGB ≈ (218, 188, 142)`, `S ≈ 89`, `H ≈ 18`) borders `Y = -0.111 m` right next to the 3 boxes; the yellow cylinder threshold and 3-box ROI mask must reject the wood mat with zero false positives even when the yellow box is empty (pinned in Task 2 `test_empty_or_partial_boxes_never_false_trigger_yellow_on_wood_workmat`).
3. **Hardcoded `WORKMAT_CENTER_XY` breaking shifted fiducial ID matching:** `detect_fiducial_homography` previously computed corner direction vectors relative to global `WORKMAT_CENTER_XY = (0.335, 0.000)`; deriving the center from `marker_world_xy` ensures shifted `SORTING_FIDUCIAL_WORLD_XY` centered at `(0.290, 0.050)` resolves IDs `0..3` even under rotated wrist yaw (pinned in Task 2 `test_multicolor_box_localization_accuracy_and_rotated_yaw`).
4. **Invalid, unreachable, or colliding `--order` chessboard specs:** Users can pass lowercase/whitespace specs (`" Red : h8 , blue : d4 "`), duplicate colors (`"red:H8,red:D4"`), out-of-range coordinates (`"red:P9"`, `"red:A16"`), unreachable corners (`"red:A1"` where `r = 0.244 m` vs `"red:A8"` where `X = 0.140, Y = 0.200` vs `"red:H1"` where `r = 0.149 m < 0.185 m`), or adjacent cells `< 55 mm` apart (`"red:H8,blue:H9"` = `21.4 mm` apart causing cylinder/jaw collision); `parse_sorting_order` must normalize valid input and raise `ValueError` on invalid/unreachable/colliding specs (pinned in Task 3 `test_parse_sorting_order_validates_syntax_reachability_and_spacing`).
5. **Summary JSON `NaN` serialization when all detections fail or partial order runs:** `build_sorting_summary` must produce strict `allow_nan=False` JSON (`null` metrics when empty) and verify non-requested cylinders remain inside their original supply boxes during partial orders like `--order "yellow:H8"` (pinned in Task 3 `test_partial_single_color_order_leaves_other_cylinders_in_boxes` and Task 4 `test_sorting_cli_headless_and_empty_summary_strict_json`).

---

### Task 1: Multi-Color Sorting Scene Assets & HAL Multi-Body Extension

**Files:**
- Modify: `rm65_mujoco_mvp/rm65_mvp/config.py`
- Modify: `rm65_mujoco_mvp/scripts/build_assets.py`
- Modify: `rm65_mujoco_mvp/rm65_mvp/hal.py`
- Create: `rm65_mujoco_mvp/tests/test_sorting_scene_and_hal.py`

**Interfaces:**
- Produces in `rm65_mvp.config`:
  - `SORTING_SCENE_XML: Path` (`ASSETS_DIR / "sorting_scene.xml"`)
  - `SORTING_WORKMAT_CENTER_XY: tuple[float, float]` (`(0.290, 0.050)`)
  - `SORTING_FIDUCIAL_WORLD_XY: dict[int, tuple[float, float]]` (`{0: (0.445, 0.205), 1: (0.445, -0.105), 2: (0.135, -0.105), 3: (0.135, 0.205)}`)
  - `SORTING_OVERVIEW_TCP_POS: np.ndarray` (`[0.230, 0.000, 0.305]`)
  - `SUPPLY_BOX_OUTER_SIZE: float` (`0.100`), `SUPPLY_BOX_WALL_THICKNESS: float` (`0.004`), `SUPPLY_BOX_FLOOR_Z: float` (`0.002`), `SUPPLY_BOX_RIM_Z: float` (`0.017`)
  - `SUPPLY_BOX_CENTERS_XY: tuple[tuple[float, float], ...]` (`((0.190, -0.161), (0.290, -0.161), (0.390, -0.161))`)
  - `SUPPLY_BOX_SPAWN_JITTER: float` (`0.012`)
  - `BOX_GRASP_TCP_Z: float` (`0.023`), `BOARD_PLACE_TCP_Z: float` (`0.024`), `SORTING_TRANSIT_Z: float` (`0.125`)
  - `GRIPPER_BOX_PREOPEN: float` (`0.046`), `GRIPPER_BOARD_RELEASE: float` (`0.044`)
  - `CYLINDER_COLORS: tuple[str, ...]` (`("red", "yellow", "blue")`)
  - `CYLINDER_RGBA: dict[str, tuple[float, float, float, float]]`
- Produces in `scripts.build_assets`:
  - `write_sorting_scene_xml(xml_path: Path = SORTING_SCENE_XML) -> None` (also called inside `build_all_assets()`)
- Produces in `rm65_mvp.hal.MuJoCoArmBackend`:
  - `reset_sorting_scene(self, cylinder_placements: dict[str, tuple[float, float] | None], q_init: np.ndarray | None = None, z_support: float = SUPPLY_BOX_FLOOR_Z) -> None`
  - `get_eval_multicolor_poses(self) -> dict[str, np.ndarray]`

- [ ] **Step 1: Write the failing test in `rm65_mujoco_mvp/tests/test_sorting_scene_and_hal.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_sorting_scene_and_hal -v`
Expected: FAIL with `ImportError: cannot import name 'CYLINDER_COLORS' from 'rm65_mvp.config'`

- [ ] **Step 3: Implement sorting constants in `config.py`, `write_sorting_scene_xml` in `build_assets.py`, and multi-cylinder support in `hal.py`**

- In `rm65_mvp/config.py`, add the sorting constants listed in Interfaces (`CYLINDER_RGBA = {"red": (0.90, 0.12, 0.12, 1.0), "yellow": (0.95, 0.88, 0.06, 1.0), "blue": (0.10, 0.38, 0.92, 1.0)}`).
- In `scripts/build_assets.py`, add `write_sorting_scene_xml(xml_path: Path = SORTING_SCENE_XML) -> None` and call it in `build_all_assets()`:
  - `workmat` positioned at `SORTING_WORKMAT_CENTER_XY` (`0.290 0.050 0.0005`), reusing `workmat_mat`;
  - Three static bodies `supply_box_0`, `supply_box_1`, `supply_box_2` at `SUPPLY_BOX_CENTERS_XY`, each with `box_bottom` (`pos="0 0 0.001" size="0.050 0.050 0.001"`) and 4 walls (`wall_px/nx` `pos="±0.048 0 0.0095" size="0.002 0.050 0.0075"`, `wall_py/ny` `pos="0 ±0.048 0.0095" size="0.046 0.002 0.0075"`, `rgba="0.44 0.46 0.49 1"`);
  - Three dynamic bodies `cylinder_red`, `cylinder_yellow`, `cylinder_blue` with `<freejoint name="cylinder_{color}_joint"/>`, `<geom name="cylinder_{color}_geom" type="cylinder" .../>` initially placed at the 3 box centers.
- In `rm65_mvp/hal.py`:
  - Make `self._cyl_body_id` optional (`-1` if `target_cylinder` is absent in `xml_path`), and discover `self._multi_cyl_ids: dict[str, tuple[int, int, int]]` (`(body_id, qpos_adr, qvel_adr)`) for any `cylinder_{color}` bodies present in `self._model`.
  - In `reset_scene()`, if `self._cyl_body_id >= 0` keep existing single-cylinder behavior; otherwise place multi-color cylinders at default `SUPPLY_BOX_CENTERS_XY`.
  - Implement `reset_sorting_scene` (parking `None` cylinders at `(-2.0 - 0.15 * idx, -2.0, 0.020)`) and `get_eval_multicolor_poses`.

- [ ] **Step 4: Run tests to verify new and existing tests pass**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -v`
Expected: PASS (all existing Phase-1 tests + `TestSortingSceneAndHAL` green)

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/config.py rm65_mvp/hal.py scripts/build_assets.py assets/sorting_scene.xml tests/test_sorting_scene_and_hal.py
git commit -m "feat: add 3-box sorting MJCF scene and multi-cylinder HAL support"
```

---

### Task 2: 3-Color Supply-Box Wrist-Camera Perception

**Files:**
- Modify: `rm65_mujoco_mvp/rm65_mvp/perception.py`
- Create: `rm65_mujoco_mvp/tests/test_sorting_perception.py`

**Interfaces:**
- Consumes: `CYLINDER_COLORS`, `CYLINDER_HEIGHT`, `SORTING_FIDUCIAL_WORLD_XY`, `SUPPLY_BOX_CENTERS_XY`, `SUPPLY_BOX_FLOOR_Z`, `SUPPLY_BOX_OUTER_SIZE`, `Z_MAT` from `rm65_mvp.config`.
- Produces in `rm65_mvp.perception`:
  - `@dataclass ColorCylinderDetection`: `color: str`, `xy_world: np.ndarray`, `xy_apparent: np.ndarray`, `pixel_uv: tuple[float, float]`, `box_index: int`
  - `@dataclass MultiColorDetectionResult`: `ok: bool`, `reason: str`, `detections: dict[str, ColorCylinderDetection]`, `detected_marker_ids: list[int]`, `annotated_bgr: np.ndarray`
  - `detect_colored_cylinder_pixel(rgb_img: np.ndarray, roi_mask: np.ndarray, color: str) -> tuple[tuple[float, float] | None, np.ndarray | None, str]`
  - `locate_cylinders_in_supply_boxes(rgb_img: np.ndarray, cam_pos_world: np.ndarray, cam_rot_world: np.ndarray | None = None, marker_world_xy: dict[int, tuple[float, float]] = SORTING_FIDUCIAL_WORLD_XY) -> MultiColorDetectionResult`

- [ ] **Step 1: Write the failing test in `rm65_mujoco_mvp/tests/test_sorting_perception.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_sorting_perception -v`
Expected: FAIL with `ImportError: cannot import name 'locate_cylinders_in_supply_boxes'`

- [ ] **Step 3: Implement generalized fiducial center & 3-color box perception in `rm65_mvp/perception.py`**

- Update `detect_fiducial_homography` to compute `cx_w, cy_w` from `np.mean(list(marker_world_xy.values()), axis=0)` instead of global `WORKMAT_CENTER_XY`.
- Implement `detect_colored_cylinder_pixel(rgb_img, roi_mask, color)` using HSV bands:
  - `"red"`: `H ∈ [0, 12] ∪ [168, 180], S ∈ [120, 255], V ∈ [60, 255]`
  - `"yellow"`: `H ∈ [20, 38], S ∈ [145, 255], V ∈ [90, 255]` (strictly above wood mat `S ≈ 89`)
  - `"blue"`: `H ∈ [98, 130], S ∈ [125, 255], V ∈ [60, 255]`
  followed by the existing bright top-cap isolation (`v_chan >= max(80.0, 0.88 * P90)`), circularity `>= 0.68`, fill ratio `>= 0.75`, and moment centroid `(u_top, v_top)` (refactor `detect_red_cylinder_pixel` to delegate to `detect_colored_cylinder_pixel(..., "red")`).
- Implement `locate_cylinders_in_supply_boxes`:
  - Fit `H` via `detect_fiducial_homography(rgb_img, cam_rot_world=cam_rot_world, marker_world_xy=marker_world_xy)`.
  - Build `boxes_roi_mask` by projecting the 3-box strip bounding polygon expanded by `+0.045 m` parallax margin (`X ∈ [0.095, 0.485], Y ∈ [-0.260, -0.090]`) via `H_inv`.
  - For each `color in CYLINDER_COLORS`, run `detect_colored_cylinder_pixel`; if found, transform `(u_top, v_top)` via `H` to `xy_app`, apply `compensate_cylinder_parallax(xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=SUPPLY_BOX_FLOOR_Z + CYLINDER_HEIGHT - Z_MAT)`, match `box_index` where `|x - bx| <= 0.046` and `|y - by| <= 0.046`, and draw color-coded contour + label (`RED@B2`, etc.) on `annotated_bgr`. Return `ok=True` when `H` succeeded (allowing `0..3` detected cylinders so partial scenes can be queried cleanly; pipeline checks demanded colors).

- [ ] **Step 4: Run tests to verify new and existing perception tests pass**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_perception tests.test_sorting_perception -v`
Expected: PASS (`< 2.5 mm` localization error across all 3 colors and rotated wrist yaw; zero false yellow detection on wood mat)

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/perception.py tests/test_sorting_perception.py
git commit -m "feat: add 3-color supply-box wrist-camera cylinder localization"
```

---

### Task 3: Chessboard Coordinate Demand Parser & Multi-Color Sorting State Machine

**Files:**
- Create: `rm65_mujoco_mvp/rm65_mvp/sorting_pipeline.py`
- Create: `rm65_mujoco_mvp/tests/test_sorting_pipeline.py`

**Interfaces:**
- Consumes: `ArmBackend` (`rm65_mvp.hal`), `ArmKinematics` (`rm65_mvp.kinematics`), `locate_cylinders_in_supply_boxes` (`rm65_mvp.perception`), sorting constants from `rm65_mvp.config`.
- Produces in `rm65_mvp.sorting_pipeline`:
  - `chessboard_coord_to_world_xy(coord: str) -> tuple[float, float]`
  - `@dataclass PickOrderItem`: `color: str`, `board_coord: str`, `target_xy: tuple[float, float]`
  - `parse_sorting_order(spec: str, kinematics: ArmKinematics | None = None, min_target_separation: float = 0.055) -> list[PickOrderItem]`
  - `sample_random_sorting_order(rng: np.random.Generator, kinematics: ArmKinematics, count: int = 3) -> list[PickOrderItem]`
  - `is_cylinder_at_board_target(cyl_pos_world: np.ndarray, target_xy: tuple[float, float], xy_tol: float = 0.015) -> bool`
  - `@dataclass ItemExecutionRecord`: `color: str`, `board_coord: str`, `target_xy: tuple[float, float]`, `detected_box_index: int | None`, `detected_xy: np.ndarray | None`, `stage_reached: str`, `success: bool`, `reason: str`
  - `@dataclass SortingEpisodeResult`: `success: bool`, `stage_reached: str`, `reason: str`, `items: list[ItemExecutionRecord]`, `all_detected: dict[str, np.ndarray]`, `detection_annotated_bgr: np.ndarray | None`
  - `class MultiColorSortingRunner(backend: ArmBackend, kinematics: ArmKinematics | None = None)` with `run_episode(order: list[PickOrderItem]) -> SortingEpisodeResult`

- [ ] **Step 1: Write the failing test in `rm65_mujoco_mvp/tests/test_sorting_pipeline.py`**

```python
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
            "red:H1",              # inner dead-zone r=0.149m < 0.185m (IK unreachable)
            "red:H8,blue:H9",      # 21.4mm apart < 55mm collision spacing
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad_spec!r}"):
                parse_sorting_order(bad_spec, self.kin)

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_sorting_pipeline -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rm65_mvp.sorting_pipeline'`

- [ ] **Step 3: Implement `rm65_mvp/sorting_pipeline.py`**

- `chessboard_coord_to_world_xy(coord: str) -> tuple[float, float]`:
  - Columns `'A'..'O'` (`col_idx = 0..14`), rows `1..15` (`row_idx = 0..14`), `step = CHESSBOARD_SIZE / 14.0`;
  - `wx = SORTING_WORKMAT_CENTER_XY[0] - 0.150 + row_idx * step`
  - `wy = SORTING_WORKMAT_CENTER_XY[1] + 0.150 - col_idx * step`
- `parse_sorting_order(spec, kinematics=None, min_target_separation=0.055)`:
  - Normalize case/whitespace, validate `1..3` non-duplicate colors in `CYLINDER_COLORS`, check pairwise target distance `>= min_target_separation`, and if `kinematics` is provided verify `solve_ik([tx, ty, z], R_DOWN).converged` at `z in (BOARD_PLACE_TCP_Z, SORTING_TRANSIT_Z)`.
- `sample_random_sorting_order(rng, kinematics, count=3)`:
  - Precompute all reachable `(A..O, 1..15)` intersections; shuffle `CYLINDER_COLORS`, sample `count` colors, and greedily draw `count` reachable coordinates with pairwise distance `>= 0.075 m`.
- `is_cylinder_at_board_target(cyl_pos_world, target_xy, xy_tol=0.015)`:
  - Check `hypot(pos[0] - target_xy[0], pos[1] - target_xy[1]) <= xy_tol` and upright height `0.0185 < pos[2] < 0.026`.
- `MultiColorSortingRunner.run_episode(order)`:
  1. Open gripper (`GRIPPER_MAX_OPENING`), move to `SORTING_OVERVIEW_TCP_POS` (`settle_sec=0.25`).
  2. Capture wrist RGB + FK camera pose -> `locate_cylinders_in_supply_boxes`. Abort safely at `DETECT` if homography failed or any `item.color` in `order` is missing.
  3. For each `item` in `order`:
     - Pre-open gripper to `GRIPPER_BOX_PREOPEN` (`0.046 m`), move above detected `(dx, dy, SORTING_TRANSIT_Z)`;
     - Vertical descend `[0.075, 0.045, BOX_GRASP_TCP_Z]` (`0.45 * MAX_JOINT_VEL`), grasp `set_gripper(0.008, hold_sec=0.45)`, vertical lift `[0.070, SORTING_TRANSIT_Z]` (`0.60 * MAX_JOINT_VEL`), verify `get_gripper_opening() >= 0.020`;
     - Move horizontally at `SORTING_TRANSIT_Z` above `item.target_xy`, vertical descend `[0.070, 0.042, BOARD_PLACE_TCP_Z]` (`0.45 * MAX_JOINT_VEL`), release to `GRIPPER_BOARD_RELEASE` (`0.044 m`, `hold_sec=0.45`), vertical retreat `[0.065, SORTING_TRANSIT_Z]`.
  4. Return to `SORTING_OVERVIEW_TCP_POS`.

- [ ] **Step 4: Run tests to verify sorting pipeline passes**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_sorting_pipeline -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/sorting_pipeline.py tests/test_sorting_pipeline.py
git commit -m "feat: add chessboard demand parser and 3-color sorting state machine"
```

---

### Task 4: Headless/GUI Sorting CLI Runner & 10-Episode Randomized Acceptance Suite

**Files:**
- Create: `rm65_mujoco_mvp/scripts/run_sorting_demo.py`
- Create: `rm65_mujoco_mvp/tests/test_sorting_cli.py`
- Modify: `rm65_mujoco_mvp/README.md`

**Interfaces:**
- Consumes: `MuJoCoArmBackend`, `ArmKinematics`, `MultiColorSortingRunner`, `parse_sorting_order`, `sample_random_sorting_order`, `is_cylinder_at_board_target`, sorting constants in `rm65_mvp.config`.
- Produces in `scripts.run_sorting_demo`:
  - `build_sorting_summary(episodes: int, successes: int, records: list[dict]) -> dict`
  - `main(argv: list[str] | None = None) -> int` supporting `--headless`, `--gui`, `--episodes N` (default `10`), `--seed S` (default `42`), `--order SPEC` (optional; random 3-color order per episode if omitted), `--output-dir PATH` (default `_ROOT / "outputs" / "sorting"`).

- [ ] **Step 1: Write the failing test in `rm65_mujoco_mvp/tests/test_sorting_cli.py`**

```python
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_sorting_demo import build_sorting_summary, main


class TestSortingCLI(unittest.TestCase):
    def test_sorting_cli_headless_and_empty_summary_strict_json(self):
        empty = build_sorting_summary(
            episodes=1,
            successes=0,
            records=[{"episode": 0, "localization_errors_mm": {}, "placement_errors_mm": {}, "success": False}],
        )
        self.assertIsNone(empty["mean_localization_error_mm"])
        self.assertIsNone(empty["mean_placement_error_mm"])
        self.assertIn("null", json.dumps(empty, allow_nan=False))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "sorting_out"
            rc = main(
                [
                    "--headless",
                    "--episodes",
                    "10",
                    "--seed",
                    "42",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0, "10-episode randomized 3-color sorting acceptance failed")
            summary_path = out_dir / "sorting_summary.json"
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["episodes"], 10)
            self.assertGreaterEqual(summary["successes"], 9)
            self.assertLessEqual(summary["mean_localization_error_mm"], 3.0)
            self.assertLessEqual(summary["mean_placement_error_mm"], 10.0)
            self.assertTrue((out_dir / "sorting_ep_00_detection.png").exists())
            self.assertTrue((out_dir / "sorting_ep_00_after_place.png").exists())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests.test_sorting_cli -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.run_sorting_demo'`

- [ ] **Step 3: Implement `scripts/run_sorting_demo.py` and document CLI commands in `README.md`**

- In `scripts/run_sorting_demo.py`:
  - Parse `--headless`, `--gui`, `--episodes`, `--seed`, `--order`, `--output-dir`.
  - Per episode: randomly permute `("red", "yellow", "blue")` across the 3 `SUPPLY_BOX_CENTERS_XY` with `rng.uniform(-SUPPLY_BOX_SPAWN_JITTER, +SUPPLY_BOX_SPAWN_JITTER)` offset per axis; resolve `order` from `--order` (if provided) or `sample_random_sorting_order(rng, kin, count=3)`.
  - Execute `runner.run_episode(order)`, compute per-color localization error (mm) against true spawn XY and per-item placement error (mm) + `is_cylinder_at_board_target` + undisturbed check (`< 8 mm` drift) for non-requested colors.
  - Render third-person snapshot (`lookat=[0.28, -0.02, 0.05]`, `distance=0.76`, `azimuth=135`, `elevation=-38`) to `sorting_ep_{ep:02d}_after_place.png`, save `sorting_ep_{ep:02d}_detection.png`, and write `sorting_summary.json` (`allow_nan=False`). Return `0` when `successes >= ceil(0.9 * episodes)`.
- Update `rm65_mujoco_mvp/README.md` with headless, custom `--order`, and `--gui` usage commands for `scripts/run_sorting_demo.py`.

- [ ] **Step 4: Run full test suite (`unittest discover`) to verify 100% pass**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -v`
Expected: PASS (all Phase-1 + Phase-2 tests passing, `>= 9/10` 3-color randomized sorting episodes passing)

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add scripts/run_sorting_demo.py tests/test_sorting_cli.py README.md
git commit -m "feat: add 3-color sorting CLI demo and 10-episode acceptance tests"
```
