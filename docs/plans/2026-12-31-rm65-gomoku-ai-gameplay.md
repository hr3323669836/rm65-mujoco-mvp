# Edge-Lightweight Gomoku AI & Human Direct-Spawn Physical Gameplay Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `< 4 MB`, `≤ 0.40 s` pure-Python/NumPy 3-tier Gomoku AI engine and zero-cheat human direct-spawn visual gameplay loop (Option B: every AI reply physically executes via electromagnet from the auto-refreshing dispenser) to `rm65_mujoco_mvp`.

**Architecture:** `rm65_mvp/gomoku_ai.py` provides exact 9-cell base-3 tactical LUT evaluation, board-diffing, winner detection, and reachability-constrained iterative-deepening Alpha-Beta with bounded Zobrist TT. `MuJoCoArmBackend` scales the stone pool to `60+60 = 120` with an invisible off-table parking shelf and adds `spawn_human_gomoku_stone` without disturbing the active dispenser stone. `InteractiveGomokuSession` drives direct human spawn → wrist vision scan → board diff → AI move → full physical electromagnet reply → post-move visual confirmation.

**Tech Stack:** Python 3.12 (`/home/chen/miniforge3/envs/so101-act-sim/bin/python`), `numpy`, `mujoco 3.11.0` (`MUJOCO_GL=egl`), `opencv-python`, `Pillow`, `tkinter`, `unittest`.

**Spec:** `/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-31-rm65-gomoku-ai-gameplay-design.md`

---

### Task 1: Edge-Lightweight 3-Tier Gomoku AI Engine (`rm65_mvp/gomoku_ai.py`)
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_gomoku_ai.py`
- [ ] Implement `rm65_mujoco_mvp/rm65_mvp/gomoku_ai.py`
- [ ] Run `test_gomoku_ai.py` and confirm `< 4 MB` peak RAM, `< 0.50 s` latency, and tactical accuracy

### Task 2: 120-Stone Pool, Direct Human-Stone Spawn in HAL & Gameplay Session
- [ ] Write failing tests in `rm65_mujoco_mvp/tests/test_gomoku_gameplay_session.py`
- [ ] Update `config.py`, `scripts/build_assets.py`, `hal.py`, and `gomoku_pipeline.py`
- [ ] Rebuild assets and run `test_gomoku_gameplay_session.py`

### Task 3: Interactive GUI Human-vs-AI Controls, CLI Match Benchmark & README
- [ ] Extend `rm65_mujoco_mvp/tests/test_gomoku_cli_and_gui.py`
- [ ] Update `rm65_mvp/interactive_gui.py`, `scripts/run_gomoku_demo.py`, and `README.md`
- [ ] Verify `scripts/build_assets.py`, full `unittest discover -s tests -v`, and `run_gomoku_demo.py --headless --vs-ai --difficulty hard --episodes 2 --moves-per-episode 3 --seed 42 --output-dir outputs/gomoku_vs_ai`
