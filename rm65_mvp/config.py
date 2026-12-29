"""Central geometry, limits, and scene constants for the RM65-6fb MuJoCo MVP."""

from pathlib import Path
import numpy as np

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
ARM_ONLY_XML: Path = ASSETS_DIR / "arm_only.xml"
SCENE_XML: Path = ASSETS_DIR / "scene.xml"

SOURCE_MESH_DIR: Path = Path(
    "/home/chen/ros2_rm_robot/rm_description/meshes/rm_65_arm"
)

JOINT_LOWER: np.ndarray = np.array(
    [-3.105, -2.269, -2.356, -3.106, -2.234, -6.280], dtype=np.float64
)
JOINT_UPPER: np.ndarray = np.array(
    [3.105, 2.269, 2.356, 3.106, 2.234, 6.280], dtype=np.float64
)

# 50% of design max joint speed (3.14 rad/s) per technical specification
MAX_JOINT_VEL: float = 1.57

# Flange local +Z points straight down [0, 0, -1] in world frame
R_DOWN: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Fixed overview pose: TCP at (0.280, 0.000, 0.280) -> wrist_cam at (0.340, 0.000, 0.325)
OVERVIEW_TCP_POS: np.ndarray = np.array([0.280, 0.000, 0.280], dtype=np.float64)

# Workmat & 300x300 mm chessboard geometry (zero blank margin inside the 4 corner circular fiducials)
WORKMAT_CENTER_XY: tuple[float, float] = (0.335, 0.000)
CHESSBOARD_SIZE: float = 0.300       # 300x300 mm 15x15 Gomoku board (= 100% of usable area)
WORKMAT_HALF_EXTENT: float = 0.161   # 322x322 mm total mat: +/-150 mm board + 9 mm outer corner dot + 1.5 mm rim
Z_MAT: float = 0.001

CYLINDER_RADIUS: float = 0.015  # 30 mm diameter
CYLINDER_HEIGHT: float = 0.040  # 40 mm height
CYLINDER_MASS: float = 0.040    # 40 g

GRASP_TCP_Z: float = 0.022
PRE_GRASP_Z: float = 0.120
LIFT_Z: float = 0.160

# Target placement box on right side of table
PLACE_BOX_CENTER_XY: tuple[float, float] = (0.300, -0.270)
BOX_HIGH_Z: float = 0.160
BOX_RELEASE_Z: float = 0.085

# 4-corner 6 mm circular bullseye fiducials placed strictly outside the 4 corners of the 300x300 mm board:
# Black dot diameter = 6.0 mm (radius 3.0 mm) + 1.5 mm white contrast ring (outer diameter 9.0 mm),
# centered at +/-155.0 mm from mat center (inner ring edge at +/-150.5 mm, 0.5 mm clear of board corner).
FIDUCIAL_DOT_DIAMETER: float = 0.006
FIDUCIAL_HALO_PAD: float = 0.0015
FIDUCIAL_WORLD_XY: dict[int, tuple[float, float]] = {
    0: (0.490, 0.155),
    1: (0.490, -0.155),
    2: (0.180, -0.155),
    3: (0.180, 0.155),
}

# Guarded workspace bounds (= 300x300 mm chessboard) and randomized evaluation spawn range
SAFE_PICK_X: tuple[float, float] = (0.185, 0.485)
SAFE_PICK_Y: tuple[float, float] = (-0.150, 0.150)
SPAWN_X: tuple[float, float] = (0.210, 0.430)
SPAWN_Y: tuple[float, float] = (-0.125, 0.125)

# Camera & gripper constants in Link6 frame
TCP_SITE_LOCAL_POS: tuple[float, float, float] = (0.000, 0.000, 0.080)
WRIST_CAM_LOCAL_POS: tuple[float, float, float] = (0.060, 0.000, 0.035)
WRIST_CAM_FOVY_DEG: float = 78.0
WRIST_CAM_WIDTH: int = 960
WRIST_CAM_HEIGHT: int = 720
GRIPPER_MAX_OPENING: float = 0.060
GRIPPER_CLOSE_TARGET: float = 0.016
