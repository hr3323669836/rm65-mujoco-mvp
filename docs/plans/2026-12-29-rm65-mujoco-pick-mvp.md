# RM65-6fb MuJoCo Vision Pick-and-Place MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone MuJoCo simulation project (`/home/chen/桌面机械臂/rm65_mujoco_mvp/`) that mounts a 2D wide-angle camera and symmetric parallel gripper on the `RM65-6fb` 6-axis arm, localizes a red cylindrical block on a 15×15 chessboard + 4-corner ArUco table mat purely from rendered camera images (with height parallax compensation), and physically grasps and places the block into a side box at `≥ 90%` success across 10 randomized trials.

**Architecture:** Modular pure-Python package (`rm65_mvp`) separated into five single-responsibility modules: `config.py` (geometry & limits constants), `kinematics.py` (arm-only FK, damped-least-squares 6-DoF IK, and 50%-speed-limited trajectory planner), `hal.py` (`ArmBackend` ABC + `MuJoCoArmBackend` wrapping actuators and offscreen `mujoco.Renderer` without exposing target ground-truth pose), `perception.py` (OpenCV ArUco homography + HSV red cylinder top-circle segmentation + 3D ray height-parallax correction), and `pick_pipeline.py` (guarded pick-and-place state machine driven by `scripts/run_demo.py`).

**Tech Stack:** Python `3.12.16` (`/home/chen/miniforge3/envs/so101-act-sim/bin/python`), `mujoco 3.11.0`, `opencv-python 4.13.0` (`cv2.aruco.ArucoDetector`), `numpy 2.2.6`, `scipy 1.18.1`, `Pillow 12.3.0`, standard library `unittest`.

**Spec:** `/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-29-rm65-mujoco-pick-mvp-design.md`

## Global Constraints

- **Python interpreter:** Always execute scripts and tests with `/home/chen/miniforge3/envs/so101-act-sim/bin/python`; do not rely on `pytest` or network `pip install`.
- **Headless OpenGL:** Set `os.environ.setdefault("MUJOCO_GL", "egl")` before importing `mujoco` whenever running headless tests or `--headless` CLI mode.
- **No ground-truth cheating:** `rm65_mvp/perception.py` and `rm65_mvp/pick_pipeline.py` must never access `target_cylinder` body/joint coordinates from `MjData`; ground-truth cylinder coordinates are restricted to test assertions and evaluation metrics.
- **No fake grasp constraints:** Never use `<weld>` or equality constraints between the gripper and `target_cylinder`; grasping must rely solely on finger actuator force and `condim="4"` contact friction.
- **Joint limits & 50% speed cap:** Enforce `RM65-6fb` joint limits (`[-3.105, 3.105]`, `[-2.269, 2.269]`, `[-2.356, 2.356]`, `[-3.106, 3.106]`, `[-2.234, 2.234]`, `[-6.280, 6.280]` rad) and maximum commanded joint velocity `v_max = 1.57 rad/s` (50% of `3.14 rad/s`).
- **Link6 inertia fix:** Override `rm_65_6fb.urdf`'s defective `Link6` mass (`3.044 kg` at `z = -0.536 m`) with `mass = 0.15 kg`, `pos = (0, 0, -0.015) m`, `diaginertia = (1.2e-4, 1.2e-4, 1.0e-4)`.

## Review Focus

1. **Texture UV flip inverting world `+Y`/`-Y` or `+X`/`-X` in ArUco homography:** A vertical flip when MuJoCo maps PNG rows onto `workmat` would mirror `Y` coordinates while centered `(0.34, 0.00)` tests still pass — pinned in **Task 4** by testing an asymmetric first-quadrant target `(0.40, +0.08)` and fourth-quadrant target `(0.42, -0.10)`.
2. **Uncompensated `40 mm` cylinder height parallax missing edge grasps:** Near the mat boundary `(0.42, -0.10)`, the top face projects ~`15 mm` outward from the cylinder axis — pinned in **Task 4** by testing raw homography error vs parallax-compensated error (`≤ 3.0 mm`).
3. **Missing block, occluded ArUco markers, or out-of-workspace false positive causing blind descent:** If fewer than 4 ArUco markers are found, no red cylinder contour passes circularity/area gates, or estimated `(X, Y)` falls outside `X ∈ [0.21, 0.46], Y ∈ [-0.15, 0.15]`, the arm must abort safely at overview height — pinned in **Task 4** and **Task 5**.
4. **IK solution clipping `joint5` limit (`-2.234 rad`) or trajectory exceeding `1.57 rad/s`:** Pinned in **Task 2** across `OVERVIEW_POSE`, all 4 workspace corners, box poses, an unreachable pose (`converged=False`), and finite-difference velocity bounds.
5. **Cylinder slipping during lift/transport or gripper colliding with `place_box` walls (`Z = 0.044 m`):** Pinned in **Task 5** by asserting post-lift cylinder height `Z > 0.10 m`, release TCP height `Z = 0.085 m`, and `≥ 9/10` settled box placements across randomized positions.

---

## Planned File Structure (`/home/chen/桌面机械臂/rm65_mujoco_mvp/`)

- `rm65_mvp/__init__.py` — Package marker.
- `rm65_mvp/config.py` — Dataclasses & constants for joint limits, `V_MAX = 1.57`, camera/TCP offsets, ArUco world coordinates, `OVERVIEW_POSE`, workspace bounds, and `PLACE_BOX` geometry.
- `scripts/build_assets.py` — Copies 7 `rm_65_arm` STL meshes into `assets/meshes/`, renders `assets/textures/workmat_chess_aruco.png` (`1200×1200` 15×15 board + 4 corner `DICT_4X4_50` markers), and writes `assets/arm_only.xml` + `assets/scene.xml`.
- `rm65_mvp/kinematics.py` — `IKResult`, `ArmKinematics` (loads `assets/arm_only.xml`, computes FK for `tcp_site`/`wrist_cam`, solves 6-DoF DLS IK with multi-seed fallback), and `plan_joint_trajectory`.
- `rm65_mvp/hal.py` — `ArmBackend` ABC and `MuJoCoArmBackend` (servo stepping, symmetric gripper control, `wrist_cam` RGB rendering, FK camera pose lookup, and evaluation-only reset/pose helpers).
- `rm65_mvp/perception.py` — `DetectionResult`, `detect_aruco_homography`, `detect_red_cylinder_pixel`, `compensate_cylinder_parallax`, and `locate_cylinder_from_wrist_frame` (returns world `(X, Y)` + annotated BGR debug image).
- `rm65_mvp/pick_pipeline.py` — `PickEpisodeResult` and `PickAndPlaceRunner` implementing the guarded 9-stage pick-and-place state machine.
- `scripts/run_demo.py` — CLI entry point supporting `--headless --episodes 10 --seed 42 --output-dir outputs` and `--gui`.
- `tests/test_assets_and_scene.py`, `tests/test_kinematics.py`, `tests/test_hal.py`, `tests/test_perception.py`, `tests/test_pick_pipeline.py` — `unittest` test suite.

---

### Task 1: Workspace Initialization, Config Constants & Standalone MJCF/Texture Asset Builder

**Files:**
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/.gitignore`
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/__init__.py`
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/config.py`
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/scripts/build_assets.py`
- Test: `/home/chen/桌面机械臂/rm65_mujoco_mvp/tests/test_assets_and_scene.py`

**Interfaces:**
- Produces in `rm65_mvp.config`:
  - `PROJECT_ROOT: Path`, `ASSETS_DIR: Path`, `ARM_ONLY_XML: Path`, `SCENE_XML: Path`
  - `JOINT_LOWER: np.ndarray` `(-3.105, -2.269, -2.356, -3.106, -2.234, -6.280)`
  - `JOINT_UPPER: np.ndarray` `(3.105, 2.269, 2.356, 3.106, 2.234, 6.280)`
  - `MAX_JOINT_VEL: float = 1.57`
  - `R_DOWN: np.ndarray` `np.diag([1.0, -1.0, -1.0])`
  - `OVERVIEW_TCP_POS: np.ndarray` `(0.280, 0.000, 0.280)`
  - `Z_MAT: float = 0.001`, `CYLINDER_RADIUS: float = 0.015`, `CYLINDER_HEIGHT: float = 0.040`, `GRASP_TCP_Z: float = 0.022`, `PRE_GRASP_Z: float = 0.120`, `LIFT_Z: float = 0.160`
  - `PLACE_BOX_CENTER_XY: tuple[float, float] = (0.300, -0.270)`, `BOX_HIGH_Z: float = 0.160`, `BOX_RELEASE_Z: float = 0.085`
  - `ARUCO_WORLD_XY: dict[int, tuple[float, float]]` `{0: (0.485, 0.145), 1: (0.485, -0.145), 2: (0.195, -0.145), 3: (0.195, 0.145)}`
  - `SAFE_PICK_X: tuple[float, float] = (0.210, 0.460)`, `SAFE_PICK_Y: tuple[float, float] = (-0.150, 0.150)`
  - `SPAWN_X: tuple[float, float] = (0.240, 0.430)`, `SPAWN_Y: tuple[float, float] = (-0.110, 0.110)`
- Produces in `scripts/build_assets.py`:
  - `build_all_assets() -> None` generating `assets/meshes/*.STL`, `assets/textures/workmat_chess_aruco.png`, `assets/arm_only.xml`, and `assets/scene.xml`.

- [ ] **Step 1: Initialize `/home/chen/桌面机械臂/rm65_mujoco_mvp/` git repository and write failing test `tests/test_assets_and_scene.py`**

Create git repo, `.gitignore` (`__pycache__/`, `outputs/`, `*.pyc`), and `tests/test_assets_and_scene.py` asserting:
```python
class TestAssetsAndScene(unittest.TestCase):
    def test_scene_builds_and_loads_with_fixed_link6_inertia_and_camera(self):
        build_all_assets()
        self.assertTrue(SCENE_XML.exists())
        self.assertTrue(ARM_ONLY_XML.exists())
        model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        link6_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link6")
        # Link6 + static gripper_base attached or Link6 body mass must be ~0.15-0.25 kg, NOT the buggy 3.044 kg!
        self.assertLess(model.body_mass[link6_id], 0.35)
        self.assertGreater(model.body_mass[link6_id], 0.10)

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.assertGreaterEqual(cam_id, 0)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self.assertGreaterEqual(tcp_id, 0)

        renderer = mujoco.Renderer(model, height=480, width=640)
        renderer.update_scene(data, camera="wrist_cam")
        rgb = renderer.render()
        renderer.close()
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertGreater(int(rgb.max()), 30)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_assets_and_scene.py -v`
Expected: FAIL with `ModuleNotFoundError` (`rm65_mvp` / `scripts.build_assets` not yet implemented).

- [ ] **Step 3: Implement `rm65_mvp/config.py` and `scripts/build_assets.py`**

Implement constants in `rm65_mvp/config.py`. In `scripts/build_assets.py`:
- Copy `{base_link,link1,link2,link3,link4,link5,link6_6fb}.STL` from `/home/chen/ros2_rm_robot/rm_description/meshes/rm_65_arm/` to `assets/meshes/`.
- Generate `1200×1200` `workmat_chess_aruco.png` mapping world `X ∈ [0.16, 0.52], Y ∈ [-0.18, +0.18]` (`360×360 mm`, `3.333 px/mm`): warm wood background `(218, 188, 142)` RGB, centered `15×15` dark-brown grid (`16 mm` spacing, `2 px` lines + star points), and `cv2.aruco.DICT_4X4_50` markers `0..3` (`44 mm` square + `6 mm` white border) placed at exact `ARUCO_WORLD_XY` coordinates matching MuJoCo box top-face UV orientation.
- Emit `assets/arm_only.xml` (kinematic chain `base_link → Link1..Link6` with exact `rm_65_6fb.urdf` joint origins/axes/ranges, fixed `Link6` inertia `mass="0.15" pos="0 0 -0.015"`, `gripper_base`, symmetric `left_finger`/`right_finger` with `<equality><joint>` and `condim="4"` inner friction pads, `tcp_site` at `Link6 (0, 0, 0.080)`, and `wrist_cam` at `Link6 (0.060, 0.0, 0.035)` `quat="0 1 0 0"` `fovy="78"`).
- Emit `assets/scene.xml` (`timestep="0.002"`, `<option integrator="implicitfast"/>`, high-stiffness `<position>` actuators with `gravcomp="1"` on arm links for sub-millimeter static holding accuracy + `gripper_actuator`, directional lights, `table`, textured `workmat`, 5-geom `place_box` at `(0.30, -0.27, 0.0)`, and free-body red `target_cylinder` `size="0.015 0.020"` `mass="0.040"`).

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_assets_and_scene.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/build_assets.py
git add .gitignore rm65_mvp/__init__.py rm65_mvp/config.py scripts/build_assets.py assets/ tests/test_assets_and_scene.py
git commit -m "feat: add RM65-6fb standalone MJCF scene, gripper, wrist camera and chessboard-ArUco mat"
```

---

### Task 2: 6-DoF Kinematics (`FK`, Damped-Least-Squares `IK`, and 50%-Speed-Limited Trajectory Planner)

**Files:**
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/kinematics.py`
- Test: `/home/chen/桌面机械臂/rm65_mujoco_mvp/tests/test_kinematics.py`

**Interfaces:**
- Consumes: `ARM_ONLY_XML`, `JOINT_LOWER`, `JOINT_UPPER`, `MAX_JOINT_VEL`, `R_DOWN`, `OVERVIEW_TCP_POS`, `SPAWN_X`, `SPAWN_Y`, `GRASP_TCP_Z`, `PLACE_BOX_CENTER_XY`, `BOX_HIGH_Z`, `BOX_RELEASE_Z` from `rm65_mvp.config`.
- Produces in `rm65_mvp.kinematics`:
  - `@dataclass class IKResult: q: np.ndarray; converged: bool; pos_err: float; rot_err: float`
  - `class ArmKinematics:`
    - `__init__(self, xml_path: Path = ARM_ONLY_XML) -> None`
    - `forward_tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (returns `(pos_3, rot_3x3)`)
    - `forward_camera(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (returns `(cam_pos_3, cam_rot_3x3)`)
    - `solve_ik(self, target_pos: np.ndarray, target_rot: np.ndarray = R_DOWN, q_init: np.ndarray | None = None, pos_tol: float = 5e-4, rot_tol: float = 5e-3) -> IKResult`
  - `plan_joint_trajectory(q_start: np.ndarray, q_end: np.ndarray, dt: float = 0.01, max_vel: float = MAX_JOINT_VEL) -> np.ndarray` (returns `(N, 6)` smooth cosine/quintic trajectory respecting `max_vel`).

- [ ] **Step 1: Write failing tests in `tests/test_kinematics.py`**

Test all operational waypoints plus failure & velocity bounds:
```python
class TestKinematics(unittest.TestCase):
    def setUp(self):
        self.kin = ArmKinematics()

    def test_ik_converges_on_overview_workspace_corners_and_box(self):
        waypoints = [
            OVERVIEW_TCP_POS,
            np.array([SPAWN_X[0], SPAWN_Y[0], GRASP_TCP_Z]),
            np.array([SPAWN_X[0], SPAWN_Y[1], GRASP_TCP_Z]),
            np.array([SPAWN_X[1], SPAWN_Y[0], GRASP_TCP_Z]),
            np.array([SPAWN_X[1], SPAWN_Y[1], GRASP_TCP_Z]),
            np.array([PLACE_BOX_CENTER_XY[0], PLACE_BOX_CENTER_XY[1], BOX_HIGH_Z]),
            np.array([PLACE_BOX_CENTER_XY[0], PLACE_BOX_CENTER_XY[1], BOX_RELEASE_Z]),
        ]
        for wp in waypoints:
            res = self.kin.solve_ik(wp, R_DOWN)
            self.assertTrue(res.converged, f"IK failed for {wp}: pos_err={res.pos_err}")
            self.assertLess(res.pos_err, 5e-4)
            self.assertTrue(np.all(res.q >= JOINT_LOWER - 1e-6))
            self.assertTrue(np.all(res.q <= JOINT_UPPER + 1e-6))
            fk_pos, _ = self.kin.forward_tcp(res.q)
            np.testing.assert_allclose(fk_pos, wp, atol=5e-4)

    def test_ik_rejects_unreachable_target(self):
        res = self.kin.solve_ik(np.array([1.20, 0.0, 0.50]), R_DOWN)
        self.assertFalse(res.converged)

    def test_trajectory_respects_half_speed_limit(self):
        q0 = np.zeros(6)
        q1 = self.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        dt = 0.01
        traj = plan_joint_trajectory(q0, q1, dt=dt, max_vel=MAX_JOINT_VEL)
        np.testing.assert_allclose(traj[0], q0, atol=1e-7)
        np.testing.assert_allclose(traj[-1], q1, atol=1e-7)
        peak_vel = np.max(np.abs(np.diff(traj, axis=0)) / dt)
        self.assertLessEqual(peak_vel, MAX_JOINT_VEL + 1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_kinematics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rm65_mvp.kinematics'`.

- [ ] **Step 3: Implement `rm65_mvp/kinematics.py`**

Use `mujoco.MjModel.from_xml_path(str(xml_path))` (`ARM_ONLY_XML` — 6 DoF arm only) and `mujoco.mj_jacSite` on `tcp_site` with damped-least-squares (`λ = 1e-3`), orientation error from axis-angle/skew vector of `R_target @ R_cur.T`, joint limit clipping, and yaw-aligned initial seed `[atan2(-y, x), -0.45, -1.10, 0.0, -1.59, -atan2(-y, x)]` plus fallback seeds if needed. For `plan_joint_trajectory`, use quintic time-scaling `s(τ) = 10τ³ - 15τ⁴ + 6τ⁵` whose peak derivative is `1.875 / T`, setting `T = max(1.875 * max(|q_end - q_start|) / max_vel, dt)` so peak velocity never exceeds `max_vel`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_kinematics.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/kinematics.py tests/test_kinematics.py
git commit -m "feat: add 6-DoF DLS inverse kinematics and 50%-speed-limited quintic trajectory planner"
```

---

### Task 3: Hardware Abstraction Layer (`ArmBackend` & `MuJoCoArmBackend`)

**Files:**
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/hal.py`
- Test: `/home/chen/桌面机械臂/rm65_mujoco_mvp/tests/test_hal.py`

**Interfaces:**
- Consumes: `SCENE_XML`, `MAX_JOINT_VEL`, `Z_MAT`, `CYLINDER_HEIGHT` from `rm65_mvp.config`; `ArmKinematics`, `plan_joint_trajectory` from `rm65_mvp.kinematics`.
- Produces in `rm65_mvp.hal`:
  - `class ArmBackend(ABC):`
    - `get_joint_positions(self) -> np.ndarray`
    - `move_joints(self, q_target: np.ndarray, max_vel: float = MAX_JOINT_VEL, settle_sec: float = 0.15) -> None`
    - `set_gripper(self, opening_m: float, hold_sec: float = 0.35) -> None` (`opening_m` in `[0.0, 0.060]`)
    - `capture_wrist_rgb(self) -> np.ndarray` (`uint8` `(480, 640, 3)`)
    - `get_camera_pose_from_fk(self) -> tuple[np.ndarray, np.ndarray]`
  - `class MuJoCoArmBackend(ArmBackend):`
    - `__init__(self, xml_path: Path = SCENE_XML, enable_viewer: bool = False, step_callback: Callable[[], None] | None = None) -> None`
    - `reset_scene(self, q_init: np.ndarray | None = None, cylinder_xy: tuple[float, float] | None = (0.34, 0.00)) -> None` (`cylinder_xy=None` moves cylinder far off-table for empty-table tests)
    - `get_eval_cylinder_pose(self) -> np.ndarray` (returns `(3,)` cylinder COM `[x, y, z]`; documented strictly for tests/evaluation harness)
    - `close(self) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_hal.py`**

Assert servo tracking accuracy, gripper motion, and valid RGB camera frame at `OVERVIEW_TCP_POS`:
```python
class TestMuJoCoHAL(unittest.TestCase):
    def setUp(self):
        self.kin = ArmKinematics()
        self.backend = MuJoCoArmBackend(enable_viewer=False)

    def tearDown(self):
        self.backend.close()

    def test_move_joints_and_capture_wrist_rgb(self):
        q_ov = self.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        self.backend.reset_scene(cylinder_xy=(0.34, 0.00))
        self.backend.move_joints(q_ov)
        q_meas = self.backend.get_joint_positions()
        np.testing.assert_allclose(q_meas, q_ov, atol=0.015)

        tcp_pos, _ = self.kin.forward_tcp(q_meas)
        self.assertLess(np.linalg.norm(tcp_pos - OVERVIEW_TCP_POS), 0.002)

        self.backend.set_gripper(0.060)
        rgb = self.backend.capture_wrist_rgb()
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertEqual(rgb.dtype, np.uint8)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_hal.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rm65_mvp.hal'`.

- [ ] **Step 3: Implement `rm65_mvp/hal.py`**

Implement `ArmBackend` and `MuJoCoArmBackend`: map `opening_m` (`0.0 ~ 0.060 m`) to `left_finger_joint` position target `clip(opening_m / 2.0, 0.0, 0.030)`, step `mj_step` at `model.opt.timestep` along `plan_joint_trajectory` waypoints plus `settle_sec`, render `wrist_cam` via `mujoco.Renderer(model, 480, 640)`, compute `get_camera_pose_from_fk()` solely from `self.get_joint_positions()` via `ArmKinematics.forward_camera`, and optionally sync `mujoco.viewer.launch_passive` when `enable_viewer=True`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_hal.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/hal.py tests/test_hal.py
git commit -m "feat: add ArmBackend HAL and MuJoCoArmBackend with servo stepping and wrist rendering"
```

---

### Task 4: Wrist-Camera 2D Perception Pipeline (ArUco Homography, Red Cylinder Detection & Height Parallax Compensation)

**Files:**
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/perception.py`
- Test: `/home/chen/桌面机械臂/rm65_mujoco_mvp/tests/test_perception.py`

**Interfaces:**
- Consumes: `ARUCO_WORLD_XY`, `Z_MAT`, `CYLINDER_HEIGHT`, `SAFE_PICK_X`, `SAFE_PICK_Y` from `rm65_mvp.config`.
- Produces in `rm65_mvp.perception`:
  - `@dataclass class DetectionResult: ok: bool; reason: str; xy_world: np.ndarray | None; xy_apparent: np.ndarray | None; pixel_uv: tuple[float, float] | None; detected_marker_ids: list[int]; annotated_bgr: np.ndarray`
  - `detect_aruco_homography(rgb_img: np.ndarray, marker_world_xy: dict[int, tuple[float, float]] = ARUCO_WORLD_XY) -> tuple[np.ndarray | None, dict[int, np.ndarray]]`
  - `compensate_cylinder_parallax(xy_apparent: np.ndarray, cam_pos_world: np.ndarray, z_mat: float = Z_MAT, cyl_height: float = CYLINDER_HEIGHT) -> np.ndarray`
  - `locate_cylinder_from_wrist_frame(rgb_img: np.ndarray, cam_pos_world: np.ndarray) -> DetectionResult`

- [ ] **Step 1: Write failing tests in `tests/test_perception.py`**

Cover UV quadrant sign verification, edge height-parallax correction (`≤ 3.0 mm`), and missing-object / occluded-marker rejection:
```python
class TestPerception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = ArmKinematics()
        cls.q_ov = cls.kin.solve_ik(OVERVIEW_TCP_POS, R_DOWN).q
        cls.backend = MuJoCoArmBackend(enable_viewer=False)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_parallax_math_exact(self):
        cam = np.array([0.34, 0.00, 0.325])
        true_xy = np.array([0.42, -0.10])
        # Ray from cam through cylinder top (0.42, -0.10, 0.041) hits z_mat=0.001 at xy_app:
        scale = (0.325 - 0.001) / (0.325 - 0.041)
        xy_app = cam[:2] + scale * (true_xy - cam[:2])
        recovered = compensate_cylinder_parallax(xy_app, cam, z_mat=0.001, cyl_height=0.040)
        np.testing.assert_allclose(recovered, true_xy, atol=1e-6)

    def test_rendered_localization_center_quadrants_and_edge_parallax(self):
        for target_xy in [(0.34, 0.00), (0.40, 0.08), (0.42, -0.10), (0.25, -0.09)]:
            self.backend.reset_scene(q_init=self.q_ov, cylinder_xy=target_xy)
            self.backend.set_gripper(0.060, hold_sec=0.1)
            rgb = self.backend.capture_wrist_rgb()
            cam_pos, _ = self.backend.get_camera_pose_from_fk()
            det = locate_cylinder_from_wrist_frame(rgb, cam_pos)
            self.assertTrue(det.ok, f"Detection failed at {target_xy}: {det.reason}")
            self.assertEqual(sorted(det.detected_marker_ids), [0, 1, 2, 3])
            err_mm = np.linalg.norm(det.xy_world - np.array(target_xy)) * 1000.0
            self.assertLessEqual(err_mm, 3.0, f"Error {err_mm:.2f} mm > 3 mm at {target_xy}")
            if target_xy == (0.42, -0.10):
                raw_err_mm = np.linalg.norm(det.xy_apparent - np.array(target_xy)) * 1000.0
                self.assertGreater(raw_err_mm, err_mm + 5.0)

    def test_rejects_empty_table_and_blank_frame(self):
        self.backend.reset_scene(q_init=self.q_ov, cylinder_xy=None)
        rgb = self.backend.capture_wrist_rgb()
        cam_pos, _ = self.backend.get_camera_pose_from_fk()
        det_empty = locate_cylinder_from_wrist_frame(rgb, cam_pos)
        self.assertFalse(det_empty.ok)

        det_blank = locate_cylinder_from_wrist_frame(np.zeros((480, 640, 3), dtype=np.uint8), cam_pos)
        self.assertFalse(det_blank.ok)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_perception.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rm65_mvp.perception'`.

- [ ] **Step 3: Implement `rm65_mvp/perception.py`**

Implement:
- `detect_aruco_homography`: use `cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))` to extract centroids of IDs `0, 1, 2, 3`; require all 4 IDs and reprojection RMSE `< 2.0 px` from `cv2.findHomography`.
- Red top-face detection: mask pixels to the convex quadrilateral inside the outer workmat boundary, threshold dual red HSV ranges (`H ∈ [0, 12] ∪ [168, 180]`, `S ≥ 110`, `V ≥ 80`), run morphological open/close, filter contours by area and circularity `4πA/P² ≥ 0.68` (selecting the circular top cap accurately even under slight perspective foreshortening where top cap + side shading merge — if slight side skirt appears at extreme angles, refine top-circle center via distance-transform peak / `cv2.minEnclosingCircle` or brighter top-lit V-channel percentile so edge error stays `≤ 3.0 mm`).
- Apply `compensate_cylinder_parallax`, verify `(X, Y)` falls inside `SAFE_PICK_X × SAFE_PICK_Y`, and draw debug overlays (`annotated_bgr`).

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_perception.py -v`
Expected: PASS (with all quadrant and edge localization errors `≤ 3.0 mm`).

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/perception.py tests/test_perception.py
git commit -m "feat: add wrist-camera ArUco homography, red cylinder detector and height parallax compensation"
```

---

### Task 5: Guarded Pick-and-Place State Machine, CLI Demo (`--headless` / `--gui`) & 10-Episode Acceptance Verification

**Files:**
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/rm65_mvp/pick_pipeline.py`
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/scripts/run_demo.py`
- Create: `/home/chen/桌面机械臂/rm65_mujoco_mvp/README.md`
- Test: `/home/chen/桌面机械臂/rm65_mujoco_mvp/tests/test_pick_pipeline.py`

**Interfaces:**
- Consumes: `ArmBackend`, `MuJoCoArmBackend` from `rm65_mvp.hal`; `ArmKinematics` from `rm65_mvp.kinematics`; `DetectionResult`, `locate_cylinder_from_wrist_frame` from `rm65_mvp.perception`; config constants from `rm65_mvp.config`.
- Produces in `rm65_mvp.pick_pipeline`:
  - `@dataclass class PickEpisodeResult: success: bool; stage_reached: str; reason: str; detected_xy: np.ndarray | None; detection_annotated_bgr: np.ndarray | None`
  - `class PickAndPlaceRunner:`
    - `__init__(self, backend: ArmBackend, kinematics: ArmKinematics | None = None) -> None`
    - `run_episode(self) -> PickEpisodeResult`
  - `is_cylinder_in_place_box(cyl_pos_world: np.ndarray) -> bool` (`|x - 0.30| < 0.055`, `|y - (-0.27)| < 0.055`, `0.015 < z < 0.045`).

- [ ] **Step 1: Write failing tests in `tests/test_pick_pipeline.py`**

Test safe abort on missing block and 10-episode randomized end-to-end physical pick-and-place (`≥ 90%` success):
```python
class TestPickPipeline(unittest.TestCase):
    def setUp(self):
        self.backend = MuJoCoArmBackend(enable_viewer=False)
        self.runner = PickAndPlaceRunner(self.backend)

    def tearDown(self):
        self.backend.close()

    def test_aborts_safely_when_table_empty(self):
        self.backend.reset_scene(cylinder_xy=None)
        res = self.runner.run_episode()
        self.assertFalse(res.success)
        self.assertEqual(res.stage_reached, "DETECT")

    def test_ten_randomized_episodes_meet_ninety_percent_acceptance(self):
        rng = np.random.default_rng(42)
        successes = 0
        for ep in range(10):
            xy = (
                float(rng.uniform(SPAWN_X[0], SPAWN_X[1])),
                float(rng.uniform(SPAWN_Y[0], SPAWN_Y[1])),
            )
            self.backend.reset_scene(cylinder_xy=xy)
            res = self.runner.run_episode()
            final_cyl = self.backend.get_eval_cylinder_pose()
            if res.success and is_cylinder_in_place_box(final_cyl):
                successes += 1
        self.assertGreaterEqual(successes, 9, f"Expected >=9/10 successes, got {successes}/10")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/chen/桌面机械臂/rm65_mujoco_mvp && MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest tests/test_pick_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rm65_mvp.pick_pipeline'`.

- [ ] **Step 3: Implement `rm65_mvp/pick_pipeline.py`, `scripts/run_demo.py`, and `README.md`**

In `PickAndPlaceRunner.run_episode()`:
1. `MOVE_OVERVIEW`: open gripper (`0.060 m`), solve IK for `OVERVIEW_TCP_POS`, move and settle `0.25 s`.
2. `DETECT`: capture `wrist_cam` RGB + FK camera pose, call `locate_cylinder_from_wrist_frame`; abort immediately if `not det.ok`.
3. `PRE_GRASP`: solve IK and move TCP to `(X_det, Y_det, PRE_GRASP_Z)` (`0.120 m`).
4. `DESCEND`: solve IK (seeded from `PRE_GRASP` `q` for smooth vertical descent) and move TCP to `(X_det, Y_det, GRASP_TCP_Z)` (`0.022 m`) at conservative speed `0.5 * MAX_JOINT_VEL`.
5. `GRASP`: command gripper `0.016 m` (`8 mm` per finger against `15 mm` cylinder radius for sustained inward clamping preload) and hold `0.45 s`.
6. `LIFT`: move TCP vertically to `(X_det, Y_det, LIFT_Z)` (`0.160 m`).
7. `MOVE_TO_BOX`: move TCP to `(0.300, -0.270, BOX_HIGH_Z)` (`0.160 m`), then lower to `(0.300, -0.270, BOX_RELEASE_Z)` (`0.085 m`).
8. `RELEASE`: open gripper (`0.060 m`) and wait `0.50 s` for cylinder to settle inside `place_box`.
9. `RETURN_OVERVIEW`: lift back to `(0.300, -0.270, BOX_HIGH_Z)` and return to `OVERVIEW_TCP_POS`.

In `scripts/run_demo.py`: support `--headless --episodes 10 --seed 42 --output-dir outputs` (saves `outputs/episode_XX_detection.png` + `outputs/summary.json` and prints per-episode localization error & box placement pass/fail) and `--gui` (launches interactive MuJoCo 3D viewer + OpenCV detection preview window). Document exact run and test commands in `README.md`.

- [ ] **Step 4: Run full test suite and 10-episode CLI demo to verify everything passes**

Run:
```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -v
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_demo.py --headless --episodes 10 --seed 42 --output-dir outputs
```
Expected: All unit & integration tests PASS; headless demo reports `≥ 9/10` (`≥ 90%`) box placement rate and localization error `≤ 3.0 mm`, saving annotated PNGs and `outputs/summary.json`.

- [ ] **Step 5: Commit**

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp
git add rm65_mvp/pick_pipeline.py scripts/run_demo.py README.md tests/test_pick_pipeline.py
git commit -m "feat: add guarded pick-and-place pipeline, headless/GUI CLI demo and 10-episode acceptance tests"
```
