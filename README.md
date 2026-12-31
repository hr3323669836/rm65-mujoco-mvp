# RM65-6fb MuJoCo 腕部 2D 视觉识别与抓取入盒 MVP

基于 **睿尔曼 `RM65-6fb`** 6 轴机械臂构建的独立 MuJoCo 物理仿真工程（第一阶段 MVP）：
- 修复官方 `rm_65_6fb.urdf` 末端 `Link6` 惯量导出缺陷，挂载对称联动平行二指夹爪（`condim="4"` 防滑摩擦）与侧置腕部广角 2D 相机；
- 桌面铺设 **300×300 mm 15×15 五子棋盘（零留白）+ 四角外侧 `6 mm` 极小圆点靶标** 工作垫、红色圆柱积木（直径 `30 mm` × 高 `40 mm`）及右侧放置盒；
- **纯 2D 视觉定位（零仿真真值作弊）**：四角 `6 mm` 圆点灰度加权亚像素提取（结合 FK 相机朝向自动区分四角 ID）+ 圆柱顶面圆盘分割 + `40 mm` 圆柱高度视线视差修正；
- **6-DoF 阻尼最小二乘逆运动学 + 50% 限速（`≤ 1.57 rad/s`）五次多项式平滑轨迹 + 真实接触力抓取入盒**。

## 运行环境

跨机器部署可直接安装依赖（Ubuntu 交互式 GUI 还需系统包 `python3-tk` 与 `fonts-noto-cjk`）：

```bash
pip install -r requirements.txt
```

本仓库已附带 `assets/meshes/*.STL` 模型网格，无外部 ROS2 目录也可直接运行 `build_assets.py` 与测试。项目设计文档、实施计划与硬件/协议资料已归档在 `docs/`（`docs/specs/`、`docs/plans/`、`docs/hardware/`）。

本机默认使用 `so101-act-sim` Conda 环境（Python 3.12 + MuJoCo 3.11 + OpenCV 4.13）：

```bash
cd /home/chen/桌面机械臂/rm65_mujoco_mvp

# 1. 生成/刷新 STL 网格、15x15 棋盘+ArUco 纹理与 MJCF 场景
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/build_assets.py

# 2. 运行全套单元与物理闭环验收测试
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python -m unittest discover -s tests -v

# 3. 无头批量随机评测（10 次随机位置抓取入盒，输出标注图与 summary.json 至 outputs/）
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_demo.py --headless --episodes 10 --seed 42 --output-dir outputs

# 4. 交互式 3D 窗口演示（需桌面图形界面）
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_demo.py --gui --episodes 3

# 5. 三色圆柱按需抓取至棋盘（3 个 100x100mm 浅盒紧贴工作垫边缘，每轮随机打乱盒内颜色与目标格点）
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_sorting_demo.py --headless --episodes 10 --seed 42 --output-dir outputs/sorting

# 6. 指定自定义颜色顺序与 15x15 棋盘格点（如 红->天元H8、黄->星位D4、蓝->星位L12），支持 --gui 可视化
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_sorting_demo.py --gui --episodes 1 --order "red:H8,yellow:D4,blue:L12"

# 7. 常驻 3D 视窗 + 精简双模式图形交互控制台（手动换装平行夹爪⇄电磁铁；五子棋仅保留人机对弈；右侧手动面板支持关节选择+正/反2键及笛卡尔按住连动/松开即停）
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_sorting_demo.py --interactive
# 或直接启动五子棋模式（加 --no-3d-viewer 可仅打开图形控制面板）
/home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_interactive_gui.py --mode gomoku --seed 42

# 8. 五子棋电磁铁无头批量评测（固定单个取子器自动补子，默认 5 轮 × 每轮 3 子）
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_gomoku_demo.py --headless --episodes 5 --moves-per-episode 3 --seed 42 --output-dir outputs/gomoku

# 9. 指定相邻落子坐标与供给棋子颜色（支持 --gui / --record-video）
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_gomoku_demo.py --gui --episodes 1 --moves "H8,H9,I8" --dispenser-color black

# 10. 方式 B 五子棋人机对弈（边缘轻量级 AI：入门/进阶/大师，单击直出落子 -> 腕部视觉差分 -> 电磁铁物理应子）
MUJOCO_GL=egl /home/chen/miniforge3/envs/so101-act-sim/bin/python scripts/run_gomoku_demo.py --headless --vs-ai --difficulty hard --episodes 2 --moves-per-episode 3 --seed 42 --output-dir outputs/gomoku_vs_ai
```
