"""Standalone asset builder for RM65-6fb MJCF models and chessboard-ArUco mat texture."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rm65_mvp.config import (
    ARM_ONLY_XML,
    ASSETS_DIR,
    CHESSBOARD_SIZE,
    CYLINDER_COLORS,
    CYLINDER_HEIGHT,
    CYLINDER_MASS,
    CYLINDER_RADIUS,
    CYLINDER_RGBA,
    DISPENSER_CENTER_XY,
    DISPENSER_FLOOR_Z,
    DISPENSER_OUTER_SIZE,
    DISPENSER_RIM_Z,
    DISPENSER_WALL_THICKNESS,
    ELECTROMAGNET_TCP_LOCAL_POS,
    FIDUCIAL_DOT_DIAMETER,
    FIDUCIAL_HALO_PAD,
    FIDUCIAL_WORLD_XY,
    GOMOKU_SCENE_XML,
    JOINT_LOWER,
    JOINT_UPPER,
    PLACE_BOX_CENTER_XY,
    SCENE_XML,
    SORTING_SCENE_XML,
    SORTING_WORKMAT_CENTER_XY,
    SOURCE_MESH_DIR,
    STONE_COLORS,
    STONE_HEIGHT,
    STONE_MASS,
    STONE_POOL_PER_COLOR,
    STONE_RADIUS,
    STONE_RGBA,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
    TCP_SITE_LOCAL_POS,
    WORKMAT_CENTER_XY,
    WORKMAT_HALF_EXTENT,
    WRIST_CAM_FOVY_DEG,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_LOCAL_POS,
    WRIST_CAM_WIDTH,
)

MESH_FILES: tuple[str, ...] = (
    "base_link.STL",
    "link1.STL",
    "link2.STL",
    "link3.STL",
    "link4.STL",
    "link5.STL",
    "link6_6fb.STL",
)


def _urdf_rpy_to_mj_quat(roll: float, pitch: float, yaw: float) -> str:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) to MuJoCo 'w x y z' quaternion."""
    xyzw = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=False).as_quat()
    wxyz = (xyzw[3], xyzw[0], xyzw[1], xyzw[2])
    return f"{wxyz[0]:.8f} {wxyz[1]:.8f} {wxyz[2]:.8f} {wxyz[3]:.8f}"


def copy_meshes(meshes_dir: Path) -> None:
    meshes_dir.mkdir(parents=True, exist_ok=True)
    for fname in MESH_FILES:
        src = SOURCE_MESH_DIR / fname
        dst = meshes_dir / fname
        if not src.exists():
            if dst.exists():
                continue
            raise FileNotFoundError(
                f"Mesh '{fname}' not found at external source '{src}' or bundled path '{dst}'"
            )
        if not dst.exists() or src.stat().st_size != dst.stat().st_size:
            shutil.copy2(src, dst)


def generate_workmat_texture(texture_path: Path) -> None:
    """Render a 1932x1932 (6 px/mm) PNG: 300x300 mm 15x15 Gomoku board + 4 outer-corner 6 mm circular dots."""
    texture_path.parent.mkdir(parents=True, exist_ok=True)
    span_m = 2.0 * WORKMAT_HALF_EXTENT  # 0.322 m
    px_per_m = 6000.0                   # 6 px/mm
    img_px = int(round(span_m * px_per_m))  # 1932 px
    x_min = WORKMAT_CENTER_XY[0] - WORKMAT_HALF_EXTENT
    y_max = WORKMAT_CENTER_XY[1] + WORKMAT_HALF_EXTENT

    def world_to_px(wx: float, wy: float) -> tuple[int, int]:
        col = int(round((wx - x_min) / span_m * img_px - 0.5))
        row = int(round((y_max - wy) / span_m * img_px - 0.5))
        return col, row

    # Warm matte wood-tone background (BGR for cv2.imwrite)
    bgr = np.full((img_px, img_px, 3), (142, 188, 218), dtype=np.float64)

    # 1. Anti-aliased 6 mm black circular fiducial dots with 1.5 mm white contrast ring (half-texel centered)
    r_dot_px = 0.5 * FIDUCIAL_DOT_DIAMETER * px_per_m
    r_halo_px = (0.5 * FIDUCIAL_DOT_DIAMETER + FIDUCIAL_HALO_PAD) * px_per_m
    patch_r = int(np.ceil(r_halo_px)) + 3

    for _, (mx, my) in FIDUCIAL_WORLD_XY.items():
        u_exact = (mx - x_min) / span_m * img_px - 0.5
        v_exact = (y_max - my) / span_m * img_px - 0.5
        u0 = max(0, int(np.floor(u_exact)) - patch_r)
        u1 = min(img_px, int(np.ceil(u_exact)) + patch_r + 1)
        v0 = max(0, int(np.floor(v_exact)) - patch_r)
        v1 = min(img_px, int(np.ceil(v_exact)) + patch_r + 1)

        uu, vv = np.meshgrid(np.arange(u0, u1, dtype=np.float64), np.arange(v0, v1, dtype=np.float64))
        dist = np.hypot(uu - u_exact, vv - v_exact)

        halo_alpha = np.clip(r_halo_px - dist + 0.5, 0.0, 1.0)[:, :, None]
        dot_alpha = np.clip(r_dot_px - dist + 0.5, 0.0, 1.0)[:, :, None]

        patch = bgr[v0:v1, u0:u1]
        patch = (1.0 - halo_alpha) * patch + halo_alpha * np.array([248.0, 248.0, 248.0])
        patch = (1.0 - dot_alpha) * patch + dot_alpha * np.array([12.0, 12.0, 12.0])
        bgr[v0:v1, u0:u1] = patch

    out_bgr = np.clip(np.round(bgr), 0, 255).astype(np.uint8)
    cv2.rectangle(out_bgr, (2, 2), (img_px - 3, img_px - 3), (95, 130, 160), 2)

    # 2. Draw 300x300 mm 15x15 Gomoku grid filling 100% of the inner usable area (zero blank margin)
    half_board_m = 0.5 * CHESSBOARD_SIZE  # 0.150 m
    grid_step_m = CHESSBOARD_SIZE / 14.0  # 21.42857 mm per interval
    cx, cy = WORKMAT_CENTER_XY
    line_color = (55, 75, 95)

    for i in range(15):
        offset = -half_board_m + i * grid_step_m
        p1 = world_to_px(cx - half_board_m, cy + offset)
        p2 = world_to_px(cx + half_board_m, cy + offset)
        cv2.line(out_bgr, p1, p2, line_color, 2, cv2.LINE_AA)

        q1 = world_to_px(cx + offset, cy - half_board_m)
        q2 = world_to_px(cx + offset, cy + half_board_m)
        cv2.line(out_bgr, q1, q2, line_color, 2, cv2.LINE_AA)

    # Standard 15x15 Gomoku star points (3, 7, 11 in 0-indexed intersections)
    for ix in (3, 7, 11):
        for iy in (3, 7, 11):
            sx = cx - half_board_m + ix * grid_step_m
            sy = cy - half_board_m + iy * grid_step_m
            cv2.circle(out_bgr, world_to_px(sx, sy), 6, line_color, -1, cv2.LINE_AA)

    cv2.imwrite(str(texture_path), out_bgr)


def _arm_chain_xml(
    include_gripper_joints: bool,
    include_electromagnet: bool = False,
) -> str:
    q_j2 = _urdf_rpy_to_mj_quat(1.5708, -1.5708, 0.0)
    q_j3 = _urdf_rpy_to_mj_quat(0.0, 0.0, 1.5708)
    q_j4 = _urdf_rpy_to_mj_quat(1.5708, 0.0, 0.0)
    q_j5 = _urdf_rpy_to_mj_quat(-1.5708, 0.0, 0.0)
    q_j6 = _urdf_rpy_to_mj_quat(1.5708, 0.0, 0.0)

    tx, ty, tz = TCP_SITE_LOCAL_POS
    mtx, mty, mtz = ELECTROMAGNET_TCP_LOCAL_POS
    cx, cy, cz = WRIST_CAM_LOCAL_POS

    if include_gripper_joints:
        fingers_xml = """
                  <body name="left_finger" pos="0 0.004 0.030">
                    <inertial pos="0 0.006 0.032" mass="0.025" diaginertia="1e-5 1e-5 5e-6"/>
                    <joint name="left_finger_joint" type="slide" axis="0 1 0" range="0.000 0.030" damping="4.0" armature="0.002"/>
                    <geom name="left_finger_bar" type="box" pos="0 0.007 0.0325" size="0.009 0.003 0.0325" rgba="0.22 0.24 0.27 1" contype="1" conaffinity="1"/>
                    <geom name="left_finger_pad" type="box" pos="0 0.002 0.0475" size="0.010 0.002 0.0175" rgba="0.12 0.12 0.12 1"
                          condim="4" friction="1.8 0.04 0.004" solimp="0.96 0.995 0.001" solref="0.006 1"/>
                  </body>
                  <body name="right_finger" pos="0 -0.004 0.030">
                    <inertial pos="0 -0.006 0.032" mass="0.025" diaginertia="1e-5 1e-5 5e-6"/>
                    <joint name="right_finger_joint" type="slide" axis="0 -1 0" range="0.000 0.030" damping="4.0" armature="0.002"/>
                    <geom name="right_finger_bar" type="box" pos="0 -0.007 0.0325" size="0.009 0.003 0.0325" rgba="0.22 0.24 0.27 1" contype="1" conaffinity="1"/>
                    <geom name="right_finger_pad" type="box" pos="0 -0.002 0.0475" size="0.010 0.002 0.0175" rgba="0.12 0.12 0.12 1"
                          condim="4" friction="1.8 0.04 0.004" solimp="0.96 0.995 0.001" solref="0.006 1"/>
                  </body>
        """
    else:
        fingers_xml = ""

    if include_electromagnet:
        # Compiled with unused collision bit 4 so MuJoCo keeps broadphase active for runtime swap to bit 1
        magnet_xml = """
                  <geom name="magnet_adapter" type="cylinder" pos="0 0 0.015" size="0.018 0.015" rgba="0.20 0.22 0.25 0" contype="4" conaffinity="4"/>
                  <geom name="magnet_coil" type="cylinder" pos="0 0 0.0505" size="0.011 0.0205" rgba="0.24 0.30 0.38 0" contype="4" conaffinity="4"/>
                  <geom name="magnet_led" type="cylinder" pos="0 0 0.055" size="0.0118 0.003" rgba="0.15 0.30 0.22 0" contype="0" conaffinity="0"/>
                  <geom name="magnet_pole" type="cylinder" pos="0 0 0.0735" size="0.0075 0.0025" rgba="0.68 0.72 0.76 0"
                        contype="4" conaffinity="4" condim="4" friction="1.8 0.04 0.004" solimp="0.96 0.995 0.001" solref="0.006 1"/>
        """
    else:
        magnet_xml = ""

    return f"""
    <body name="base_link" pos="0 0 0">
      <inertial pos="-0.0004984 -0.0000519 0.0600203" mass="0.838885" diaginertia="0.001723 0.001705 0.000902"/>
      <geom name="base_visual" type="mesh" mesh="base_link" rgba="0.76 0.77 0.79 1" contype="0" conaffinity="0"/>
      <body name="Link1" pos="0 0 0.2405" gravcomp="1">
        <inertial pos="0.0 0.0211077 -0.0251862" mass="0.593542" diaginertia="0.001266 0.001182 0.000561"/>
        <joint name="joint1" type="hinge" axis="0 0 -1" range="{JOINT_LOWER[0]} {JOINT_UPPER[0]}" damping="6.0" armature="0.03"/>
        <geom name="link1_geom" type="mesh" mesh="link1" rgba="0.85 0.86 0.88 1"/>
        <body name="Link2" pos="0 0 0" quat="{q_j2}" gravcomp="1">
          <inertial pos="0.1522568 0.0 -0.0062026" mass="0.864176" diaginertia="0.000633 0.002053 0.001953"/>
          <joint name="joint2" type="hinge" axis="0 0 1" range="{JOINT_LOWER[1]} {JOINT_UPPER[1]}" damping="8.0" armature="0.04"/>
          <geom name="link2_geom" type="mesh" mesh="link2" rgba="0.85 0.86 0.88 1"/>
          <body name="Link3" pos="0.256 0 0" quat="{q_j3}" gravcomp="1">
            <inertial pos="0.0 -0.0595929 0.0105690" mass="0.289644" diaginertia="0.000637 0.000156 0.000614"/>
            <joint name="joint3" type="hinge" axis="0 0 1" range="{JOINT_LOWER[2]} {JOINT_UPPER[2]}" damping="6.0" armature="0.03"/>
            <geom name="link3_geom" type="mesh" mesh="link3" rgba="0.85 0.86 0.88 1"/>
            <body name="Link4" pos="0 -0.21 0" quat="{q_j4}" gravcomp="1">
              <inertial pos="0.0 -0.0180438 -0.0215382" mass="0.239431" diaginertia="0.000286 0.000263 0.000120"/>
              <joint name="joint4" type="hinge" axis="0 0 -1" range="{JOINT_LOWER[3]} {JOINT_UPPER[3]}" damping="3.0" armature="0.015"/>
              <geom name="link4_geom" type="mesh" mesh="link4" rgba="0.85 0.86 0.88 1"/>
              <body name="Link5" pos="0 0 0" quat="{q_j5}" gravcomp="1">
                <inertial pos="0.0 -0.0593817 0.0073678" mass="0.218795" diaginertia="0.000351 0.000105 0.000334"/>
                <joint name="joint5" type="hinge" axis="0 0 1" range="{JOINT_LOWER[4]} {JOINT_UPPER[4]}" damping="3.0" armature="0.015"/>
                <geom name="link5_geom" type="mesh" mesh="link5" rgba="0.85 0.86 0.88 1"/>
                <body name="Link6" pos="0 -0.1613 0" quat="{q_j6}" gravcomp="1">
                  <!-- Fixed inertia overriding rm_65_6fb.urdf's defective 3.044 kg export -->
                  <inertial pos="0 0 -0.015" mass="0.150" diaginertia="1.2e-4 1.2e-4 1.0e-4"/>
                  <joint name="joint6" type="hinge" axis="0 0 1" range="{JOINT_LOWER[5]} {JOINT_UPPER[5]}" damping="1.5" armature="0.008"/>
                  <geom name="link6_geom" type="mesh" mesh="link6_6fb" rgba="0.30 0.36 0.48 1"/>
                  <geom name="gripper_base" type="box" pos="0 0 0.015" size="0.022 0.032 0.015" rgba="0.20 0.22 0.25 1" contype="1" conaffinity="1"/>
                  <geom name="cam_housing" type="box" pos="{cx} {cy} 0.020" size="0.016 0.016 0.012" rgba="0.15 0.15 0.18 1" contype="0" conaffinity="0"/>
                  <site name="tcp_site" pos="{tx} {ty} {tz}" size="0.004" rgba="0.1 0.9 0.2 0.6"/>
                  <site name="magnet_tcp_site" pos="{mtx} {mty} {mtz}" size="0.003" rgba="0.1 0.8 0.9 0.5"/>
                  <camera name="wrist_cam" pos="{cx} {cy} {cz}" quat="0 1 0 0" fovy="{WRIST_CAM_FOVY_DEG}"/>
                  {fingers_xml}
                  {magnet_xml}
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    """


def _mesh_assets_xml() -> str:
    return "\n".join(
        f'    <mesh name="{Path(fn).stem}" file="{fn}"/>' for fn in MESH_FILES
    )


def write_arm_only_xml(xml_path: Path) -> None:
    content = f"""<mujoco model="rm65_6fb_arm_only">
  <compiler angle="radian" autolimits="true" meshdir="meshes"/>
  <asset>
{_mesh_assets_xml()}
  </asset>
  <worldbody>
{_arm_chain_xml(include_gripper_joints=False)}
  </worldbody>
</mujoco>
"""
    xml_path.write_text(content, encoding="utf-8")


def write_scene_xml(xml_path: Path) -> None:
    bx, by = PLACE_BOX_CENTER_XY
    mx, my = WORKMAT_CENTER_XY
    cyl_half_h = 0.5 * CYLINDER_HEIGHT
    cyl_z0 = 0.001 + cyl_half_h

    content = f"""<mujoco model="rm65_6fb_pick_mvp">
  <compiler angle="radian" autolimits="true" meshdir="meshes" texturedir="textures"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>

  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
    <global offwidth="{WRIST_CAM_WIDTH}" offheight="{WRIST_CAM_HEIGHT}"/>
  </visual>

  <asset>
{_mesh_assets_xml()}
    <texture name="workmat_tex" type="2d" file="workmat_chess_aruco.png"/>
    <material name="workmat_mat" texture="workmat_tex" specular="0.03" shininess="0.05"/>
  </asset>

  <worldbody>
    <light name="top_light1" pos="0.35 0.20 1.20" dir="0 -0.1 -1" diffuse="0.65 0.65 0.65" specular="0.08 0.08 0.08" castshadow="false"/>
    <light name="top_light2" pos="0.35 -0.25 1.20" dir="0 0.1 -1" diffuse="0.50 0.50 0.50" specular="0.05 0.05 0.05" castshadow="false"/>

    <!-- Main desktop surface: top face at Z = 0.000 m -->
    <geom name="table_top" type="box" pos="0.30 0.00 -0.025" size="0.45 0.42 0.025" rgba="0.32 0.34 0.37 1" friction="0.9 0.01 0.001"/>

    <!-- 360x360 mm workmat with 15x15 Gomoku board and 4 corner ArUco markers: top face at Z = 0.001 m -->
    <geom name="workmat" type="box" pos="{mx} {my} 0.0005" size="{WORKMAT_HALF_EXTENT} {WORKMAT_HALF_EXTENT} 0.0005"
          material="workmat_mat" friction="1.0 0.02 0.002"/>

    <!-- Open-top placement box at (0.30, -0.27): inner 120x120 mm, rim height Z = 0.044 m -->
    <body name="place_box" pos="{bx} {by} 0.000">
      <geom name="box_bottom" type="box" pos="0 0 0.002" size="0.065 0.065 0.002" rgba="0.25 0.45 0.65 1" friction="1.0 0.02 0.002"/>
      <geom name="box_wall_px" type="box" pos="0.0625 0 0.024" size="0.0025 0.065 0.020" rgba="0.25 0.45 0.65 1"/>
      <geom name="box_wall_nx" type="box" pos="-0.0625 0 0.024" size="0.0025 0.065 0.020" rgba="0.25 0.45 0.65 1"/>
      <geom name="box_wall_py" type="box" pos="0 0.0625 0.024" size="0.060 0.0025 0.020" rgba="0.25 0.45 0.65 1"/>
      <geom name="box_wall_ny" type="box" pos="0 -0.0625 0.024" size="0.060 0.0025 0.020" rgba="0.25 0.45 0.65 1"/>
    </body>

    <!-- Dynamic target red cylinder: diameter 30 mm, height 40 mm, mass 40 g -->
    <body name="target_cylinder" pos="0.34 0.00 {cyl_z0:.4f}">
      <freejoint name="target_cylinder_joint"/>
      <inertial pos="0 0 0" mass="{CYLINDER_MASS}" diaginertia="7.5e-6 7.5e-6 4.5e-6"/>
      <geom name="target_cylinder_geom" type="cylinder" size="{CYLINDER_RADIUS} {cyl_half_h}"
            rgba="0.90 0.12 0.12 1" condim="4" friction="1.5 0.03 0.003" solimp="0.96 0.995 0.001" solref="0.006 1"/>
    </body>

{_arm_chain_xml(include_gripper_joints=True)}
  </worldbody>

  <contact>
    <exclude body1="base_link" body2="Link1"/>
    <exclude body1="Link1" body2="Link2"/>
    <exclude body1="Link2" body2="Link3"/>
    <exclude body1="Link3" body2="Link4"/>
    <exclude body1="Link4" body2="Link5"/>
    <exclude body1="Link5" body2="Link6"/>
    <exclude body1="Link6" body2="left_finger"/>
    <exclude body1="Link6" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
  </contact>

  <equality>
    <joint name="gripper_symmetry" joint1="left_finger_joint" joint2="right_finger_joint" polycoef="0 1 0 0 0" solimp="0.98 0.995 0.0005" solref="0.004 1"/>
  </equality>

  <actuator>
    <position name="act_joint1" joint="joint1" kp="350" kv="28" ctrlrange="{JOINT_LOWER[0]} {JOINT_UPPER[0]}" forcerange="-60 60"/>
    <position name="act_joint2" joint="joint2" kp="450" kv="35" ctrlrange="{JOINT_LOWER[1]} {JOINT_UPPER[1]}" forcerange="-60 60"/>
    <position name="act_joint3" joint="joint3" kp="350" kv="26" ctrlrange="{JOINT_LOWER[2]} {JOINT_UPPER[2]}" forcerange="-35 35"/>
    <position name="act_joint4" joint="joint4" kp="180" kv="14" ctrlrange="{JOINT_LOWER[3]} {JOINT_UPPER[3]}" forcerange="-15 15"/>
    <position name="act_joint5" joint="joint5" kp="180" kv="14" ctrlrange="{JOINT_LOWER[4]} {JOINT_UPPER[4]}" forcerange="-15 15"/>
    <position name="act_joint6" joint="joint6" kp="120" kv="10" ctrlrange="{JOINT_LOWER[5]} {JOINT_UPPER[5]}" forcerange="-12 12"/>
    <position name="gripper_actuator" joint="left_finger_joint" kp="220" kv="14" ctrlrange="0.000 0.030" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""
    xml_path.write_text(content, encoding="utf-8")


def write_sorting_scene_xml(xml_path: Path = SORTING_SCENE_XML) -> None:
    mx, my = SORTING_WORKMAT_CENTER_XY
    cyl_half_h = 0.5 * CYLINDER_HEIGHT
    cyl_z0 = SUPPLY_BOX_FLOOR_Z + cyl_half_h

    boxes_xml_parts: list[str] = []
    for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
        boxes_xml_parts.append(
            f"""    <!-- 100x100 mm shallow supply box {idx} touching yellow workmat right edge -->
    <body name="supply_box_{idx}" pos="{bx:.4f} {by:.4f} 0.000">
      <geom name="supply_box_bottom_{idx}" type="box" pos="0 0 0.001" size="0.050 0.050 0.001" rgba="0.44 0.46 0.49 1" friction="1.0 0.02 0.002"/>
      <geom name="supply_box_wall_px_{idx}" type="box" pos="0.048 0 0.0095" size="0.002 0.050 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_nx_{idx}" type="box" pos="-0.048 0 0.0095" size="0.002 0.050 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_py_{idx}" type="box" pos="0 0.048 0.0095" size="0.046 0.002 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_ny_{idx}" type="box" pos="0 -0.048 0.0095" size="0.046 0.002 0.0075" rgba="0.44 0.46 0.49 1"/>
    </body>"""
        )
    boxes_xml = "\n\n".join(boxes_xml_parts)

    cylinders_xml_parts: list[str] = []
    for idx, color in enumerate(CYLINDER_COLORS):
        cx0, cy0 = SUPPLY_BOX_CENTERS_XY[idx]
        r, g, b, a = CYLINDER_RGBA[color]
        cylinders_xml_parts.append(
            f"""    <body name="cylinder_{color}" pos="{cx0:.4f} {cy0:.4f} {cyl_z0:.4f}">
      <freejoint name="cylinder_{color}_joint"/>
      <inertial pos="0 0 0" mass="{CYLINDER_MASS}" diaginertia="7.5e-6 7.5e-6 4.5e-6"/>
      <geom name="cylinder_{color}_geom" type="cylinder" size="{CYLINDER_RADIUS} {cyl_half_h}"
            rgba="{r} {g} {b} {a}" condim="4" friction="1.5 0.03 0.003" solimp="0.96 0.995 0.001" solref="0.006 1"/>
    </body>"""
        )
    cylinders_xml = "\n\n".join(cylinders_xml_parts)

    content = f"""<mujoco model="rm65_6fb_multicolor_sorting">
  <compiler angle="radian" autolimits="true" meshdir="meshes" texturedir="textures"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>

  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
    <global offwidth="{WRIST_CAM_WIDTH}" offheight="{WRIST_CAM_HEIGHT}"/>
  </visual>

  <asset>
{_mesh_assets_xml()}
    <texture name="workmat_tex" type="2d" file="workmat_chess_aruco.png"/>
    <material name="workmat_mat" texture="workmat_tex" specular="0.03" shininess="0.05"/>
  </asset>

  <worldbody>
    <light name="top_light1" pos="0.35 0.20 1.20" dir="0 -0.1 -1" diffuse="0.65 0.65 0.65" specular="0.08 0.08 0.08" castshadow="false"/>
    <light name="top_light2" pos="0.35 -0.25 1.20" dir="0 0.1 -1" diffuse="0.50 0.50 0.50" specular="0.05 0.05 0.05" castshadow="false"/>

    <geom name="table_top" type="box" pos="0.30 0.00 -0.025" size="0.45 0.42 0.025" rgba="0.32 0.34 0.37 1" friction="0.9 0.01 0.001"/>

    <geom name="workmat" type="box" pos="{mx} {my} 0.0005" size="{WORKMAT_HALF_EXTENT} {WORKMAT_HALF_EXTENT} 0.0005"
          material="workmat_mat" friction="1.0 0.02 0.002"/>

{boxes_xml}

{cylinders_xml}

{_arm_chain_xml(include_gripper_joints=True)}
  </worldbody>

  <contact>
    <exclude body1="base_link" body2="Link1"/>
    <exclude body1="Link1" body2="Link2"/>
    <exclude body1="Link2" body2="Link3"/>
    <exclude body1="Link3" body2="Link4"/>
    <exclude body1="Link4" body2="Link5"/>
    <exclude body1="Link5" body2="Link6"/>
    <exclude body1="Link6" body2="left_finger"/>
    <exclude body1="Link6" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
  </contact>

  <equality>
    <joint name="gripper_symmetry" joint1="left_finger_joint" joint2="right_finger_joint" polycoef="0 1 0 0 0" solimp="0.98 0.995 0.0005" solref="0.004 1"/>
  </equality>

  <actuator>
    <position name="act_joint1" joint="joint1" kp="350" kv="28" ctrlrange="{JOINT_LOWER[0]} {JOINT_UPPER[0]}" forcerange="-60 60"/>
    <position name="act_joint2" joint="joint2" kp="450" kv="35" ctrlrange="{JOINT_LOWER[1]} {JOINT_UPPER[1]}" forcerange="-60 60"/>
    <position name="act_joint3" joint="joint3" kp="350" kv="26" ctrlrange="{JOINT_LOWER[2]} {JOINT_UPPER[2]}" forcerange="-35 35"/>
    <position name="act_joint4" joint="joint4" kp="180" kv="14" ctrlrange="{JOINT_LOWER[3]} {JOINT_UPPER[3]}" forcerange="-15 15"/>
    <position name="act_joint5" joint="joint5" kp="180" kv="14" ctrlrange="{JOINT_LOWER[4]} {JOINT_UPPER[4]}" forcerange="-15 15"/>
    <position name="act_joint6" joint="joint6" kp="120" kv="10" ctrlrange="{JOINT_LOWER[5]} {JOINT_UPPER[5]}" forcerange="-12 12"/>
    <position name="gripper_actuator" joint="left_finger_joint" kp="220" kv="14" ctrlrange="0.000 0.030" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""
    xml_path.write_text(content, encoding="utf-8")


def _stone_dispenser_xml() -> str:
    dx, dy = DISPENSER_CENTER_XY
    half_o = 0.5 * DISPENSER_OUTER_SIZE       # 0.022
    wall_t = DISPENSER_WALL_THICKNESS         # 0.004
    half_wall_t = 0.5 * wall_t                # 0.002
    floor_h = 0.5 * DISPENSER_FLOOR_Z         # 0.001
    wall_h = DISPENSER_RIM_Z - DISPENSER_FLOOR_Z  # 0.003
    wall_half_h = 0.5 * wall_h                # 0.0015
    wall_cz = DISPENSER_FLOOR_Z + wall_half_h # 0.0035
    wall_off = half_o - half_wall_t           # 0.020
    inner_half = half_o - wall_t              # 0.018
    return f"""    <!-- Fixed 44x44 mm single-stone dispenser flush against yellow workmat +Y edge -->
    <body name="stone_dispenser" pos="{dx:.4f} {dy:.4f} 0.000">
      <geom name="disp_floor" type="box" pos="0 0 {floor_h:.4f}" size="{half_o:.4f} {half_o:.4f} {floor_h:.4f}"
            material="disp_floor_mat" friction="0.8 0.02 0.002"/>
      <geom name="disp_wall_px" type="box" pos="{wall_off:.4f} 0 {wall_cz:.4f}" size="{half_wall_t:.4f} {half_o:.4f} {wall_half_h:.4f}"
            material="disp_wall_mat"/>
      <geom name="disp_wall_nx" type="box" pos="{-wall_off:.4f} 0 {wall_cz:.4f}" size="{half_wall_t:.4f} {half_o:.4f} {wall_half_h:.4f}"
            material="disp_wall_mat"/>
      <geom name="disp_wall_py" type="box" pos="0 {wall_off:.4f} {wall_cz:.4f}" size="{inner_half:.4f} {half_wall_t:.4f} {wall_half_h:.4f}"
            material="disp_wall_mat"/>
      <geom name="disp_wall_ny" type="box" pos="0 {-wall_off:.4f} {wall_cz:.4f}" size="{inner_half:.4f} {half_wall_t:.4f} {wall_half_h:.4f}"
            material="disp_wall_mat"/>
    </body>"""


def write_gomoku_scene_xml(xml_path: Path = GOMOKU_SCENE_XML) -> None:
    mx, my = SORTING_WORKMAT_CENTER_XY
    cyl_half_h = 0.5 * CYLINDER_HEIGHT
    cyl_z0 = SUPPLY_BOX_FLOOR_Z + cyl_half_h

    boxes_xml_parts: list[str] = []
    for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
        boxes_xml_parts.append(
            f"""    <!-- 100x100 mm shallow supply box {idx} touching yellow workmat -Y edge -->
    <body name="supply_box_{idx}" pos="{bx:.4f} {by:.4f} 0.000">
      <geom name="supply_box_bottom_{idx}" type="box" pos="0 0 0.001" size="0.050 0.050 0.001" rgba="0.44 0.46 0.49 1" friction="1.0 0.02 0.002"/>
      <geom name="supply_box_wall_px_{idx}" type="box" pos="0.048 0 0.0095" size="0.002 0.050 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_nx_{idx}" type="box" pos="-0.048 0 0.0095" size="0.002 0.050 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_py_{idx}" type="box" pos="0 0.048 0.0095" size="0.046 0.002 0.0075" rgba="0.44 0.46 0.49 1"/>
      <geom name="supply_box_wall_ny_{idx}" type="box" pos="0 -0.048 0.0095" size="0.046 0.002 0.0075" rgba="0.44 0.46 0.49 1"/>
    </body>"""
        )
    boxes_xml = "\n\n".join(boxes_xml_parts)

    cylinders_xml_parts: list[str] = []
    for idx, color in enumerate(CYLINDER_COLORS):
        cx0, cy0 = SUPPLY_BOX_CENTERS_XY[idx]
        r, g, b, a = CYLINDER_RGBA[color]
        cylinders_xml_parts.append(
            f"""    <body name="cylinder_{color}" pos="{cx0:.4f} {cy0:.4f} {cyl_z0:.4f}">
      <freejoint name="cylinder_{color}_joint"/>
      <inertial pos="0 0 0" mass="{CYLINDER_MASS}" diaginertia="7.5e-6 7.5e-6 4.5e-6"/>
      <geom name="cylinder_{color}_geom" type="cylinder" size="{CYLINDER_RADIUS} {cyl_half_h}"
            rgba="{r} {g} {b} {a}" condim="4" friction="1.5 0.03 0.003" solimp="0.96 0.995 0.001" solref="0.006 1"/>
    </body>"""
        )
    cylinders_xml = "\n\n".join(cylinders_xml_parts)

    stone_half_h = 0.5 * STONE_HEIGHT
    stones_xml_parts: list[str] = []
    for color in STONE_COLORS:
        r, g, b, a = STONE_RGBA[color]
        park_y = -2.30 if color == "black" else -2.45
        for idx in range(STONE_POOL_PER_COLOR):
            park_x = -2.0 - 0.045 * idx
            name = f"stone_{color}_{idx:02d}"
            stones_xml_parts.append(
                f"""    <body name="{name}" pos="{park_x:.3f} {park_y:.3f} 0.010">
      <freejoint name="{name}_joint"/>
      <inertial pos="0 0 0" mass="{STONE_MASS}" diaginertia="3.0e-6 3.0e-6 4.5e-6"/>
      <geom name="{name}_geom" type="cylinder" size="{STONE_RADIUS} {stone_half_h}"
            rgba="{r} {g} {b} {a}" condim="4" friction="1.6 0.04 0.004" solimp="0.96 0.995 0.001" solref="0.006 1"/>
    </body>"""
            )
    stones_xml = "\n".join(stones_xml_parts)

    content = f"""<mujoco model="rm65_6fb_dual_mode_gomoku">
  <compiler angle="radian" autolimits="true" meshdir="meshes" texturedir="textures"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>

  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
    <global offwidth="{WRIST_CAM_WIDTH}" offheight="{WRIST_CAM_HEIGHT}"/>
  </visual>

  <asset>
{_mesh_assets_xml()}
    <texture name="workmat_tex" type="2d" file="workmat_chess_aruco.png"/>
    <material name="workmat_mat" texture="workmat_tex" specular="0.03" shininess="0.05"/>
    <material name="disp_floor_mat" rgba="0.34 0.44 0.52 1" specular="0.0" shininess="0.0"/>
    <material name="disp_wall_mat" rgba="0.28 0.36 0.44 1" specular="0.0" shininess="0.0"/>
  </asset>

  <worldbody>
    <light name="top_light1" pos="0.35 0.20 1.20" dir="0 -0.1 -1" diffuse="0.65 0.65 0.65" specular="0.08 0.08 0.08" castshadow="false"/>
    <light name="top_light2" pos="0.35 -0.25 1.20" dir="0 0.1 -1" diffuse="0.50 0.50 0.50" specular="0.05 0.05 0.05" castshadow="false"/>

    <geom name="table_top" type="box" pos="0.30 0.00 -0.025" size="0.45 0.42 0.025" rgba="0.32 0.34 0.37 1" friction="0.9 0.01 0.001"/>

    <!-- Invisible off-table static shelf keeping up to 120 parked Gomoku stones at rest -->
    <geom name="stone_park_shelf" type="box" pos="-3.35 -2.38 0.000" size="1.55 0.25 0.005" rgba="0.2 0.2 0.2 0" contype="1" conaffinity="1"/>

    <geom name="workmat" type="box" pos="{mx} {my} 0.0005" size="{WORKMAT_HALF_EXTENT} {WORKMAT_HALF_EXTENT} 0.0005"
          material="workmat_mat" friction="1.0 0.02 0.002"/>

{boxes_xml}

{_stone_dispenser_xml()}

{cylinders_xml}

{stones_xml}

{_arm_chain_xml(include_gripper_joints=True, include_electromagnet=True)}
  </worldbody>

  <contact>
    <exclude body1="base_link" body2="Link1"/>
    <exclude body1="Link1" body2="Link2"/>
    <exclude body1="Link2" body2="Link3"/>
    <exclude body1="Link3" body2="Link4"/>
    <exclude body1="Link4" body2="Link5"/>
    <exclude body1="Link5" body2="Link6"/>
    <exclude body1="Link6" body2="left_finger"/>
    <exclude body1="Link6" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
  </contact>

  <equality>
    <joint name="gripper_symmetry" joint1="left_finger_joint" joint2="right_finger_joint" polycoef="0 1 0 0 0" solimp="0.98 0.995 0.0005" solref="0.004 1"/>
  </equality>

  <actuator>
    <position name="act_joint1" joint="joint1" kp="350" kv="28" ctrlrange="{JOINT_LOWER[0]} {JOINT_UPPER[0]}" forcerange="-60 60"/>
    <position name="act_joint2" joint="joint2" kp="450" kv="35" ctrlrange="{JOINT_LOWER[1]} {JOINT_UPPER[1]}" forcerange="-60 60"/>
    <position name="act_joint3" joint="joint3" kp="350" kv="26" ctrlrange="{JOINT_LOWER[2]} {JOINT_UPPER[2]}" forcerange="-35 35"/>
    <position name="act_joint4" joint="joint4" kp="180" kv="14" ctrlrange="{JOINT_LOWER[3]} {JOINT_UPPER[3]}" forcerange="-15 15"/>
    <position name="act_joint5" joint="joint5" kp="180" kv="14" ctrlrange="{JOINT_LOWER[4]} {JOINT_UPPER[4]}" forcerange="-15 15"/>
    <position name="act_joint6" joint="joint6" kp="120" kv="10" ctrlrange="{JOINT_LOWER[5]} {JOINT_UPPER[5]}" forcerange="-12 12"/>
    <position name="gripper_actuator" joint="left_finger_joint" kp="220" kv="14" ctrlrange="0.000 0.030" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""
    xml_path.write_text(content, encoding="utf-8")


def build_all_assets() -> None:
    copy_meshes(ASSETS_DIR / "meshes")
    generate_workmat_texture(ASSETS_DIR / "textures" / "workmat_chess_aruco.png")
    write_arm_only_xml(ARM_ONLY_XML)
    write_scene_xml(SCENE_XML)
    write_sorting_scene_xml(SORTING_SCENE_XML)
    write_gomoku_scene_xml(GOMOKU_SCENE_XML)


if __name__ == "__main__":
    build_all_assets()
    print(f"Assets generated under {ASSETS_DIR}")
