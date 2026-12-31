# Dual-Tool Manual Mode Switching & Gomoku Stone Pick-and-Place Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `rm65_mujoco_mvp` with manual dual-tool switching (`gripper` ⇄ `electromagnet`), mode-locked dual workflows (`sorting` vs `gomoku`), a fixed edge-mounted auto-refreshing single-stone dispenser, pure-2D black/white stone vision, and physical near-field electromagnet pick-and-place onto the `15×15` chessboard.

**Architecture:** Coexisting Option A scene (`assets/gomoku_scene.xml`) preserves the yellow workmat at `(0.290, 0.050)` and 3 touching `100×100 mm` supply boxes while mounting a `44×44 mm` neutral-gray single-stone dispenser at `(0.290, 0.233)`. The fixed `wrist_cam` requires zero recalibration; switching tools smoothly parks the arm at `TOOL_CHANGE_TCP_POS`, swaps MuJoCo tool geometry visibility/collision bitmasks (`contype=1` vs idle `4`), switches active TCP site (`tcp_site` vs `magnet_tcp_site`), and refreshes visual perception.

**Tech Stack:** Python 3.12 (`/home/chen/miniforge3/envs/so101-act-sim/bin/python`), `mujoco 3.11.0` (`MUJOCO_GL=egl` headless), `opencv-python 4.13.0`, `numpy 2.2.6`, `scipy 1.18.1`, `Pillow`, `tkinter`, `unittest`.

**Spec:** `/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-30-rm65-dual-mode-gomoku-pick-design.md`

## Global Constraints

- Interpreter fixed to `/home/chen/miniforge3/envs/so101-act-sim/bin/python`; headless runs set `MUJOCO_GL=egl`.
- Zero ground-truth leakage in `perception.py`, `sorting_pipeline.py`, and `gomoku_pipeline.py`.
- Zero `weld`/mocap attachment and zero joint teleportation; all arm moves obey `MAX_JOINT_VEL = 1.57 rad/s`.
- Compile toggleable electromagnet collision geoms with `contype="4" conaffinity="4"` (never `0`).
- Do NOT use MuJoCo `<adhesion>` actuator for flat Gomoku stones; use verified 3D near-field magnetic wrench.
- Preserve all 26 existing tests and `scripts/run_sorting_demo.py`'s existing `--record-video` capability.

## Review Focus

1. **Tool-collision broadphase stripped if compiled with `contype="0"`:** Covered by compiling electromagnet geoms with `contype="4" conaffinity="4"` and asserting runtime collision toggling in `test_dual_mode_and_gomoku_hal.py`.
2. **Cross-mode actuator misuse:** Calling `set_gripper` in electromagnet mode, `set_electromagnet` in gripper mode, sorting in electromagnet mode, or Gomoku pick in gripper mode must raise/abort safely without moving the arm.
3. **Radially touching dark stones merging into one blob near `Col A/B`:** Covered by `3×3` `MORPH_OPEN` only + `distanceTransform` peak splitting and tested with adjacent `A8`+`B8` black stones in `test_gomoku_perception.py`.
4. **Premature dispenser auto-refresh before stone clears the slot:** Covered by only feeding the next stone when `Z > 0.035 m` or `hypot(x - 0.290, y - 0.233) > 0.032 m`, tested in `test_dual_mode_and_gomoku_hal.py`.
5. **Placing onto an occupied intersection:** Vision occupancy guard must abort with `OCCUPIED_CELL` without disturbing the existing stone on the board, tested in `test_gomoku_pipeline.py`.

---

### Task 1: Dual-Tool Assets, Quick-Change TCP Kinematics, Electromagnet Physics & Dispenser Auto-Refresh
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_dual_mode_and_gomoku_hal.py`
- [ ] Update `config.py`, `scripts/build_assets.py`, `kinematics.py`, and `hal.py`
- [ ] Rebuild assets and run `test_dual_mode_and_gomoku_hal.py`

### Task 2: Pure-2D Wrist-Camera Gomoku Stone & Dispenser Perception
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_gomoku_perception.py`
- [ ] Implement `GomokuStoneDetection`, `GomokuWorkspaceDetectionResult`, and `locate_gomoku_stones` in `rm65_mvp/perception.py`
- [ ] Run `test_gomoku_perception.py`

### Task 3: Gomoku Pick-and-Place Pipeline, Mode Guard & Interactive Session
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_gomoku_pipeline.py`
- [ ] Create `rm65_mvp/gomoku_pipeline.py` and add mode guard in `rm65_mvp/sorting_pipeline.py`
- [ ] Run `test_gomoku_pipeline.py`

### Task 4: Dual-Mode Interactive GUI Console, CLI Demo Runner & Full Verification
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_gomoku_cli_and_gui.py`
- [ ] Update `interactive_gui.py`, create `scripts/run_gomoku_demo.py`, update `scripts/run_interactive_gui.py`, `scripts/run_sorting_demo.py` (preserving `--record-video`), and `README.md`
- [ ] Run `scripts/build_assets.py`, full `unittest discover -s tests -v`, and headless `scripts/run_gomoku_demo.py --headless --episodes 5 --moves-per-episode 3 --seed 42 --output-dir outputs/gomoku`
