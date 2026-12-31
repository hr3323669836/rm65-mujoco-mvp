# RM65-6fb 交互界面简化与连续示教优化设计规格书

- **日期**：2026-12-31
- **状态**：已确认并进入实施
- **目标子工程路径**：`/home/chen/桌面机械臂/rm65_mujoco_mvp/`
- **前置基线**：`/home/chen/桌面机械臂/docs/superpowers/specs/2026-12-31-rm65-gomoku-ai-gameplay-design.md`

---

## 1. 意图与背景（Intent & Why）

当前三栏交互控制台（棋盘视图 + 模式控制/腕部相机 + 手动示教面板）堆叠了过多低频调试控件（五子棋手动坐标测试子模式、12 个单关节正负按钮、命令文本输入框、姿态回正垂直按钮、夹爪 ±4mm 微调按钮），且手动示教依赖“点击一次移动一步”的离散点动模式，体验与真实工业示教器差异较大。本次优化旨在精简冗余交互，并把手动运动升级为**按下连续平滑运动、松开立即停止**的工业示教体验。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals & Anti-Goals）

### 2.1 目标（Goals）
1. **五子棋模式仅保留人机对弈（`vs_ai`）**：移除手动指定坐标放子子模式、子模式切换按钮、黑白供给子选择按钮及对应说明栏。
2. **手动运动升级为按住连动、松开即停 + 单关节精简为“选择关节 + 正/反 2 键”**：
   - 保留 `J1..J6` 选择器（2×3 Pillow 药丸按钮，实时显示当前关节角与软限位警告），单关节运动按钮由 12 个精简为 **2 个**（`- 反向` / `正向 +`）；
   - 单关节 2 键与笛卡尔 `±X/±Y/±Z` 6 键全部采用 `<ButtonPress-1>` 连续运动、`<ButtonRelease-1>` 立即停止（同时监听全局 `ButtonRelease-1` 与窗口 `Unmap` 防按键卡死）。
3. **移除姿态回正垂直**：删除 `姿态回正垂直` 按钮及 `ManualJogController.align_tcp_vertical`。
4. **移除夹爪微张与微合**：删除 `微张 +4mm`、`微合 -4mm` 按钮及 `ManualJogController.step_gripper`。
5. **移除命令输入框**：删除命令提示行、`tk.Entry` 输入框、`执行指令 (Run)` 按钮及 `_command_var` / `_on_run_command`。

### 2.2 非目标（Non-Goals）
- 保留所有无头 CLI 脚本与评测管线（`scripts/run_gomoku_demo.py`、`scripts/run_sorting_demo.py`、`gomoku_pipeline.py`、`sorting_pipeline.py`）不变，确保既有命令行测试与基准评测继续通过；
- 保留离散 `jog_joint` / `jog_cartesian` 与 `STEP_PRESETS` 供脚本化测试助手复用；
- 不改变底层物理场景 XML 与视觉定位算法。

### 2.3 反目标 / 红线（Anti-Goals）
- 严禁突破 `MAX_JOINT_VEL`（1.57 rad/s）或软限位 / 桌面防撞保护（`TABLE_GUARD`、`Z_FLOOR`、`Z_CEILING`）；
- 停止运动时严禁强行清零 `qvel` 瞬移，防止电磁铁吸附或夹爪夹持的物体因冲击力脱落；
- 严禁使用原生 `tk.Button` / `ttk.Combobox` 渲染中文（Linux Conda Tk 缺乏 Xft CJK 字体渲染会变成方框豆腐块 `□□□`），所有中文控件必须继续使用 Pillow `_render_button_image`；
- 五子棋人机对弈模式下点击顶部取子器不得擅自更改 AI 供子颜色。

---

## 3. 方案选型（Approaches）

| 方案 | 实现机制 | 权衡与结论 |
|---|---|---|
| **方案 A（选定）** | 非重入 Tkinter `after(1, ...)` 定时切片调度 + HAL 恒速连续流式切片（`stream_joint_target`，`dt_sec=0.04 s`，切片间零 `settle` 停顿）+ 松开时阻尼 PD 保持停止（`stop_motion(settle_sec=0.05)`） | 零速度顿挫、零嵌套 `root.update()` 重入风险、松开即停延迟低、保持单线程 OpenGL/MuJoCo/Tk 上下文安全 |
| 方案 B（弃用） | 在阻塞 `while` 循环里重复调用 `move_joints(..., settle_sec=0.25)` | 启停顿挫明显、易触发重入、松开延迟高达 250–350 ms |
| 方案 C（弃用） | 后台线程运行物理步进 | 违背 MuJoCo/OpenGL 与 Tkinter 单线程所有权约束，存在崩溃风险 |

---

## 4. 接口与界面规格

### 4.1 `rm65_mvp/hal.py`
- `ArmBackend` 新增默认方法：
  - `stream_joint_target(self, q_target: np.ndarray, duration_sec: float, max_vel: float = MAX_JOINT_VEL) -> None`
  - `stop_motion(self, settle_sec: float = 0.05) -> None`
- `MuJoCoArmBackend` 覆写：
  - `stream_joint_target`：若当前 `ctrl` 与实测关节偏差 `≤ 0.08 rad`，则从当前 `ctrl` 线性插值到限位截断后的 `q_goal`（消除 25 Hz PD 滞后锯齿）；否则从实测关节出发。按 `max(duration_sec, max_delta / vel_cap, dt)` 步进，无切片停顿。
  - `stop_motion`：锁存实测 `q_hold` 写入 `ctrl`（不修改 `qvel`），阻尼步进 `settle_sec`。

### 4.2 `rm65_mvp/manual_control.py`
- 新增常量：`JOINT_SHORT_NAMES_CN`、`JOG_SPEED_PRESETS`（`fine`: 0.20 rad/s, 0.025 m/s；`normal`: 0.55 rad/s, 0.075 m/s；`fast`: 1.10 rad/s, 0.150 m/s）。
- 新增方法：
  - `step_joint_continuous(joint_index, direction, preset="normal", dt_sec=0.04) -> ManualJogResult`
  - `step_cartesian_continuous(dx_dir, dy_dir, dz_dir, preset="normal", dt_sec=0.04) -> ManualJogResult`
  - `stop_continuous_jog(settle_sec=0.05) -> ManualJogResult`
- 删除方法：`align_tcp_vertical`、`step_gripper`。

### 4.3 `rm65_mvp/interactive_gui.py`
- **五子棋区**：仅保留 `human_black`、`human_white`、`diff_easy`、`diff_medium`、`diff_hard`；单击取子器仅选中 `DISPENSER` 供“移至选中点上方”，不改动供子颜色。
- **分拣区**：移除命令输入框及运行按钮；将 `instant_toggle` 移入分拣控制框架内。
- **手动面板**：
  - 速度档位按钮切换至 `JOG_SPEED_PRESETS`；
  - 关节选择器 `j_sel_0..j_sel_5`（2×3 × `125×28`）+ 2 个按住连动按钮 `j_neg` / `j_pos`（`190×32`）；
  - 笛卡尔 6 键 `cart_xm/xp/yp/ym/zm/zp` 全部改为按住连动/松开即停；
  - 快捷行移除 `align_vert`，保留并加宽 `move_above` / `move_overview`（2×`190×30`）；
  - 末端行移除 `grip_inc` / `grip_dec`，保留 `grip_open` / `grip_box` / `grip_close` 以及加宽的 `mag_on` / `mag_off`（2×`190×30`）；
  - 绑定全局 `root.bind_all("<ButtonRelease-1>", ...)` 与 `root.bind("<Unmap>", ...)`，不绑定 `<FocusOut>`（避免 X11 隐式抓指针误停）。
