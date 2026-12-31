# RM65-6fb Interactive GUI Simplification & Continuous Jog Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simplify the RM65-6fb interactive console (Gomoku human-vs-AI only, joint selector + 2 joint buttons, no attitude align, no gripper ±4 mm fine buttons, no command input box) and upgrade manual joint/Cartesian buttons to smooth press-and-hold continuous motion with immediate release-to-stop.

**Architecture:** `MuJoCoArmBackend` adds `stream_joint_target` (zero-settle velocity-bounded linear ctrl ramp from previous ctrl to eliminate PD lag ripple) and `stop_motion` (damped PD hold without impulse-zeroing `qvel`). `ManualJogController` exposes `step_joint_continuous`, `step_cartesian_continuous`, and `stop_continuous_jog` with soft-limit, tabletop, and IK-jump guards, and drops `align_tcp_vertical` and `step_gripper`. `InteractiveSortingApp` drives continuous jogging with a non-reentrant `after(1, ...)` tick loop bound to `<ButtonPress-1>` / `<ButtonRelease-1>` plus global release / `<Unmap>` safety hooks, keeping all CJK labels Pillow-rendered.

**Tech Stack:** Python 3.12 (`/home/chen/miniforge3/envs/so101-act-sim/bin/python`), MuJoCo 3.11 (`MUJOCO_GL=egl`), NumPy, SciPy, OpenCV, Pillow, Tkinter (`DISPLAY=:1`), `unittest`.

**Spec:** `/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-31-rm65-gui-simplification-and-continuous-jog-design.md`

## Global Constraints
- Preserve all uncommitted working-tree files in `/home/chen/桌面机械臂/rm65_mujoco_mvp/`; do not run `git reset`, `git checkout --`, or `git clean`.
- Keep all CJK buttons/labels rendered via Pillow `_render_button_image` on `tk.Label` (never native Tk CJK widgets or `ttk.Combobox`).
- Strictly enforce `MAX_JOINT_VEL` (`1.57 rad/s`), `JOINT_LOWER`/`JOINT_UPPER`, `TABLE_GUARD` (`MIN_TIP_WORLD_Z = 0.003 m`), `Z_FLOOR`, `Z_CEILING`, and IK jump guards.
- Never overwrite `qvel = 0` inside `stop_motion` so held objects/stones stay safely seated.
- Keep headless CLI pipelines (`run_gomoku_demo.py`, `run_sorting_demo.py`, `gomoku_pipeline.py`, `sorting_pipeline.py`) intact.

## Review Focus
- Pointer released outside the jog button widget (global `<ButtonRelease-1>` must still stop motion).
- X11 implicit pointer grab firing `<FocusOut>` on `<ButtonPress-1>` (must NOT cancel continuous jog on press).
- Clicking the dispenser in Gomoku vs-AI mode must NOT mutate the AI stone color.
- Hitting a joint soft limit or `TABLE_GUARD`/`Z_FLOOR`/`IK_LIMIT` mid-hold must stop motion cleanly and preserve the limit warning message.
- Closing the window or switching tools while/after jogging must cancel pending `after(...)` callbacks cleanly without `TclError`.

---

### Task 1: Continuous Motion HAL & `ManualJogController` Simplification
**Files:**
- Modify: `rm65_mujoco_mvp/rm65_mvp/hal.py`
- Modify: `rm65_mujoco_mvp/rm65_mvp/manual_control.py`
- Test: `rm65_mujoco_mvp/tests/test_manual_control.py`

**Interfaces:**
- Produces on `ArmBackend` / `MuJoCoArmBackend`: `stream_joint_target(q_target: np.ndarray, duration_sec: float, max_vel: float = MAX_JOINT_VEL) -> None`, `stop_motion(settle_sec: float = 0.05) -> None`
- Produces on `manual_control`: `JOINT_SHORT_NAMES_CN`, `JOG_SPEED_PRESETS`, `ManualJogController.step_joint_continuous(...)`, `ManualJogController.step_cartesian_continuous(...)`, `ManualJogController.stop_continuous_jog(...)`
- Removes from `ManualJogController`: `align_tcp_vertical`, `step_gripper`

- [x] **Step 1 (RED):** Update `test_cartesian_jog_directions_orientation_lock_and_safety_bounds` and add `test_continuous_joint_and_cartesian_jog_and_immediate_stop_on_release` in `tests/test_manual_control.py`.
- [x] **Step 2 (Verify RED):** Run `MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -p "test_manual_control.py" -v` and verify failure due to missing methods / still-present removed methods.
- [x] **Step 3 (GREEN):** Implement `stream_joint_target` and `stop_motion` in `hal.py`; implement `JOINT_SHORT_NAMES_CN`, `JOG_SPEED_PRESETS`, `step_joint_continuous`, `step_cartesian_continuous`, `stop_continuous_jog`, and remove `align_tcp_vertical` & `step_gripper` in `manual_control.py`.
- [x] **Step 4 (Verify GREEN):** Re-run `test_manual_control.py` and confirm all tests pass.

### Task 2: Streamlined Interactive GUI & Press-Hold-Release Controls
**Files:**
- Modify: `rm65_mujoco_mvp/rm65_mvp/interactive_gui.py`
- Modify: `rm65_mujoco_mvp/README.md`
- Test: `rm65_mujoco_mvp/tests/test_gomoku_cli_and_gui.py`

**Interfaces:**
- Consumes: `JOG_SPEED_PRESETS`, `JOINT_SHORT_NAMES_CN`, `step_joint_continuous`, `step_cartesian_continuous`, `stop_continuous_jog` from `rm65_mvp.manual_control`
- Produces on `InteractiveSortingApp`: `selected_joint` property, `_select_joint(idx)`, `_start_joint_jog(sign)`, `_start_cartesian_jog(sx, sy, sz)`, `_stop_continuous_jog()`

- [x] **Step 1 (RED):** Add `test_streamlined_gui_controls_and_press_hold_release_jog` in `tests/test_gomoku_cli_and_gui.py` covering all 5 requirements and press-hold-release motion.
- [x] **Step 2 (Verify RED):** Run `MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -p "test_gomoku_cli_and_gui.py" -v` and verify failure.
- [x] **Step 3 (GREEN):** Update `interactive_gui.py` (all 5 simplifications + non-reentrant `after(1, ...)` continuous jog loop + global release / `Unmap` hooks) and update `README.md` item `# 7`.
- [x] **Step 4 (Verify GREEN):** Re-run `test_gomoku_cli_and_gui.py` and confirm all tests pass.

### Task 3: Full Verification & Independent Code Review
- [x] Run full suite: `MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -v`.
- [x] Generate isolated diff patch `scratch/review_diff.patch` against `scratch/pre_edit_baseline/` and dispatch `research` subagent reviewer.
- [x] Fix any Critical/Important issues with TDD and re-verify full suite.
