# RM65-6fb 边缘轻量级五子棋对弈 AI 与物理人机博弈设计规格书

- **日期**：2026-12-31
- **状态**：已获用户确认（选定**方式 B**：全程走机械臂物理电磁铁抓放；人为点击直接在棋盘生成棋子，由腕部视觉差分发现落子；AI 严格适配 RDK X5 4GB 主板体量）
- **目标子工程路径**：`/home/chen/桌面机械臂/rm65_mujoco_mvp/`
- **前置基线**：`/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-30-rm65-dual-mode-gomoku-pick-design.md`

---

## 1. 意图与背景（Intent & Why）

在已完成双末端工具切换（平行夹爪 ⇄ 电磁铁）、固定单颗取子器自动刷新补子与五子棋纯 2D 视觉抓放闭环的基础上，本阶段接入**适配地瓜 RDK X5 (4GB RAM, 8 核 Cortex-A55) 的极轻量级五子棋对弈 AI**，并在仿真交互界面新增**“人为点击直接落子”**功能：玩家点击棋盘空位后直接生成一颗实体棋子模拟人手落子，随后机械臂通过腕部相机视觉扫描差分发现玩家新落子、经 AI 决策应子，再驱动电磁铁从取子器吸子并物理放置到棋盘上。整套“视觉识子 → AI 决策 → 电磁铁抓放”逻辑零外部重型依赖，未来可直接原样移植至 RDK X5 主板。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals & Anti-Goals）

### 2.1 本阶段目标（Goals）
1. **方式 B 全程物理闭环（无“跳过机械臂动作”开关）**：
   - 每一步 AI 应子均必须执行完整物理流程：腕部相机俯拍扫描 → 盘面差分识别玩家落子 → 五子棋 AI 决策 → 电磁铁前往固定单颗取子器吸子（触发自动刷新补子）→ 物理平放至目标交叉点 → 盘面复扫与胜负/平局判定。
2. **仿真人为直出落子与零作弊视觉识子**：
   - 在交互界面单击任意可达空位直接生成一颗实体棋子（`spawn_human_gomoku_stone`），不演示机械臂模拟人手。
   - 机械臂与 AI 绝不接收点击坐标，必须通过前后两帧视觉识别的 `15×15` 棋盘矩阵差分（`diff_human_move`）定位玩家新落子，并对多子/移位等异常安全拒走提示。
3. **严格适配 RDK X5 (4GB) 的轻量级 AI 引擎（`rm65_mvp/gomoku_ai.py`）**：
   - 仅依赖 Python 标准库与 `numpy`（零 PyTorch/ONNX/GPU 依赖）。
   - 峰值内存 **`< 4 MB`**（预计算 `3^9 = 19,683` 状态九格棋型查找表约 `98 KB` + Zobrist 哈希表约 `5.4 KB` + 上限 `16,384` 条目的有界置换表）。
   - 单步决策耗时硬预算 **`≤ 0.40 s`**（默认 `time_budget_sec = 0.35 s`），确保“视觉扫描 + AI 思考 + 电磁铁抓放（约 `7 s`）”远低于技术协议 `≤ 30 s` 应子节拍。
   - 提供 **入门（easy）/ 进阶（medium）/ 大师（hard）** 三档棋力与实时胜率估计。
   - **可达包络约束**：AI 候选落点严格限定在 `empty_cells ∩ reachable_gomoku_coords`（`197/225` 垂直可达格点），杜绝选出臂展死区格点（如 `H1`, `H2`）。
4. **棋子池扩容与稳态停放架**：
   - 黑白棋子池从每色 `20` 颗扩容至 **`60` 颗（共 `120` 颗）**，满足长局拉锯对弈不断子；在桌外增加不可见静态停放架（`stone_park_shelf`）防止未用棋子在长时会话中自由下落。

### 2.2 本阶段非目标（Non-Goals）
- 暂不集成 `YOLO11n` 深度学习检测（视觉继续沿用现有纯 2D 几何定位 `locate_gomoku_stones`）；
- 不提供“跳过机械臂动作/快速直出测棋力”开关（严格遵循方式 B）。

### 2.3 反目标 / 验收红线（Anti-Goals）
- **严禁偷读鼠标点击坐标或仿真真值**：`play_human_stone_and_ai_reply(human_coord)` 仅允许将 `human_coord` 传给 `spawn_human_gomoku_stone` 生成物理棋子，不得写入 `known_board` 或传给 `GomokuAI`；
- **严禁生成人类棋子时误占取子器当前棋子**：`spawn_human_gomoku_stone` 从 `_stone_pool_cursor[color]` 取用，绝不扰动 `_active_dispenser_stone`；
- **严禁破坏既有 38 项测试与 `run_sorting_demo.py --record-video` 功能**。

---

## 3. 核心设计要点（Detailed Design）

1. **棋型查找表与三档搜索（`rm65_mvp/gomoku_ai.py`）**：
   - `board` 为 `(15, 15)` `np.int8` 矩阵，`board[col_idx, row_idx]` 对应 `f"{'ABCDEFGHIJKLMNO'[col_idx]}{row_idx + 1}"`（`H8` 为 `(7, 7)`）。
   - 九格三进制查找表（中心索引 4）：覆盖连五（`1,000,000`）、活四（`120,000`）、冲四含跳四（`18,000`）、活三含跳三（`16,000`）、眠三（`2,000`）、活二（`1,100`）、眠二（`220`），叠加四向双威胁交叉加分（`+95,000` / `+70,000`）。
   - 战术短接：己方一步连五必下 → 对方一步连五必防（`easy` 概率 `0.70`）→ 己方活四/双冲四/冲四活三绝杀必下。
   - 搜索策略：`easy` 1-ply 前 3 名微扰动；`medium` 深度 2 Alpha-Beta（前 10 邻域候选）；`hard` 迭代加深 `depth = 2..6` + 有界 Zobrist 置换表（前 12 邻域候选，己方限制于可达集，模拟对方时放开至全盘空位以预判边缘威胁）。
2. **桌外停放架与 120 颗棋子池（`config.py` / `build_assets.py` / `hal.py`）**：
   - `STONE_POOL_PER_COLOR = 60`，`park_x = -2.0 - 0.045 * idx`；新增不可见 `stone_park_shelf`（`pos="-3.35 -2.38 0.000"`, `size="1.55 0.25 0.005"`, 顶面 `Z = 0.005 m`）。
   - `_apply_electromagnet_wrench()` 仅遍历已分配区间 `pool[: self._stone_pool_cursor[color]]`，降低 120 颗刚体步进开销。
3. **人机对弈会话（`rm65_mvp/gomoku_pipeline.py`）**：
   - `InteractiveGomokuSession` 扩展 `start_new_game`、`play_human_stone_and_ai_reply`、`trigger_ai_reply_from_vision`、`set_difficulty` 及棋局状态属性（`difficulty`, `human_color`, `ai_color`, `game_over`, `winner`, `winning_line`, `last_human_move`, `last_ai_decision`, `move_count`, `known_board`）。
4. **双模式交互界面与 CLI（`interactive_gui.py` / `run_gomoku_demo.py`）**：
   - 五子棋模式默认进入 `vs_ai` 子模式（可切换回 `manual` 手动指定坐标抓放），提供执黑/执白切换、入门/进阶/大师切换与新开局重置；单击空位直接落子并自动触发机械臂物理应子；棋盘高亮玩家/AI 最后落子与五连珠金线；状态栏显示 AI 胜率与战术说明。
   - `scripts/run_gomoku_demo.py` 增加 `--vs-ai`、`--difficulty`、`--human-moves`，输出单回合耗时、识别落子、AI 落子、胜率与物理误差统计。
