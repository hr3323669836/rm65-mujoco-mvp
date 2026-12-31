"""2D wrist-camera perception: 4-corner 6 mm circular dot homography, red cylinder top-cap detection, and parallax correction."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from rm65_mvp.config import (
    CHESSBOARD_SIZE,
    CYLINDER_COLORS,
    CYLINDER_HEIGHT,
    DISPENSER_CENTER_XY,
    DISPENSER_FLOOR_Z,
    DISPENSER_OUTER_SIZE,
    FIDUCIAL_WORLD_XY,
    SAFE_PICK_X,
    SAFE_PICK_Y,
    SORTING_FIDUCIAL_WORLD_XY,
    SORTING_WORKMAT_CENTER_XY,
    STONE_HEIGHT,
    SUPPLY_BOX_CENTERS_XY,
    SUPPLY_BOX_FLOOR_Z,
    SUPPLY_BOX_OUTER_SIZE,
    SUPPLY_BOX_WALL_THICKNESS,
    WORKMAT_CENTER_XY,
    WORKMAT_HALF_EXTENT,
    Z_MAT,
)


@dataclass
class DetectionResult:
    ok: bool
    reason: str
    xy_world: np.ndarray | None
    xy_apparent: np.ndarray | None
    pixel_uv: tuple[float, float] | None
    detected_marker_ids: list[int]
    annotated_bgr: np.ndarray


@dataclass
class ColorCylinderDetection:
    color: str
    xy_world: np.ndarray
    xy_apparent: np.ndarray
    pixel_uv: tuple[float, float]
    box_index: int


@dataclass
class MultiColorDetectionResult:
    ok: bool
    reason: str
    detections: dict[str, ColorCylinderDetection]
    detected_marker_ids: list[int]
    annotated_bgr: np.ndarray


@dataclass
class WorkspaceCylinderDetection:
    color: str
    xy_world: np.ndarray
    xy_apparent: np.ndarray
    pixel_uv: tuple[float, float]
    zone: str  # "box" or "board"
    box_index: int | None


@dataclass
class WorkspaceDetectionResult:
    ok: bool
    reason: str
    detections: dict[str, WorkspaceCylinderDetection]
    detected_marker_ids: list[int]
    annotated_bgr: np.ndarray


def detect_fiducial_homography(
    rgb_img: np.ndarray,
    cam_rot_world: np.ndarray | None = None,
    marker_world_xy: dict[int, tuple[float, float]] = FIDUCIAL_WORLD_XY,
) -> tuple[np.ndarray | None, dict[int, np.ndarray], float]:
    """Detect 4 corner 6 mm bullseye circular dots, resolve IDs via FK camera orientation, and fit homography H."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    gray_f = gray.astype(np.float64)
    sat_f = hsv[:, :, 1].astype(np.float64)
    h_img, w_img = gray.shape

    dark_mask = np.where(gray < 95, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    candidates: list[tuple[float, float, float]] = []  # (contrast, u_sub, v_sub)
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (14.0 <= area <= 350.0):
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-3:
            continue
        circularity = float(4.0 * np.pi * area / (perim * perim))
        if circularity < 0.68:
            continue

        m = cv2.moments(cnt)
        if m["m00"] <= 1e-5:
            continue
        u0 = float(m["m10"] / m["m00"])
        v0 = float(m["m01"] / m["m00"])
        r_eq = max(2.2, float(np.sqrt(area / np.pi)))

        win_r = int(np.ceil(2.1 * r_eq)) + 2
        x0, x1 = max(0, int(np.floor(u0)) - win_r), min(w_img, int(np.ceil(u0)) + win_r + 1)
        y0, y1 = max(0, int(np.floor(v0)) - win_r), min(h_img, int(np.ceil(v0)) + win_r + 1)
        if (x1 - x0) < 7 or (y1 - y0) < 7:
            continue

        uu, vv = np.meshgrid(
            np.arange(x0, x1, dtype=np.float64),
            np.arange(y0, y1, dtype=np.float64),
        )
        dist = np.hypot(uu - u0, vv - v0)
        g_patch = gray_f[y0:y1, x0:x1]
        s_patch = sat_f[y0:y1, x0:x1]

        core_sel = dist <= 0.75 * r_eq
        ring_sel = (dist >= 1.25 * r_eq) & (dist <= 1.90 * r_eq)
        if np.count_nonzero(core_sel) < 3 or np.count_nonzero(ring_sel) < 10:
            continue

        core_med = float(np.median(g_patch[core_sel]))
        ring_med = float(np.median(g_patch[ring_sel]))
        ring_sat = float(np.median(s_patch[ring_sel]))
        contrast = ring_med - core_med

        # Bullseye white-ring gate rejects star points, grid intersections, and robot shadows
        if core_med > 75.0 or ring_med < 200.0 or contrast < 130.0 or ring_sat > 45.0:
            continue

        # Squared contrast-weighted sub-pixel centroid inside the circular dot
        sub_sel = dist <= 1.30 * r_eq
        baseline = ring_med - 25.0
        weights = np.where(sub_sel, np.clip(baseline - g_patch, 0.0, None) ** 2, 0.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-6:
            continue
        u_sub = float(np.sum(weights * uu) / w_sum)
        v_sub = float(np.sum(weights * vv) / w_sum)
        candidates.append((contrast, u_sub, v_sub))

    centers_px: dict[int, np.ndarray] = {}
    if len(candidates) < 4:
        return None, centers_px, float("inf")

    candidates.sort(key=lambda item: item[0], reverse=True)
    pts_px = np.array([[c[1], c[2]] for c in candidates[:4]], dtype=np.float64)

    # Resolve unencoded 4-corner IDs via camera world orientation (defaults to standard overview I_3)
    R_cam = (
        np.eye(3, dtype=np.float64)
        if cam_rot_world is None
        else np.asarray(cam_rot_world, dtype=np.float64).reshape(3, 3)
    )
    uv_mean = pts_px.mean(axis=0)
    marker_pts_world = np.array(list(marker_world_xy.values()), dtype=np.float64)
    cx_w = float(marker_pts_world[:, 0].mean())
    cy_w = float(marker_pts_world[:, 1].mean())
    expected_dirs: dict[int, np.ndarray] = {}
    for mid, (mx, my) in marker_world_xy.items():
        vec = np.array([mx - cx_w, my - cy_w], dtype=np.float64)
        expected_dirs[mid] = vec / np.linalg.norm(vec)

    for u_pt, v_pt in pts_px:
        du = float(u_pt - uv_mean[0])
        dv = float(v_pt - uv_mean[1])
        v_cam = np.array([du, -dv, 0.0], dtype=np.float64)
        v_world_xy = (R_cam @ v_cam)[:2]
        nrm = float(np.linalg.norm(v_world_xy))
        if nrm <= 1e-6:
            return None, {}, float("inf")
        v_dir = v_world_xy / nrm

        best_id = max(expected_dirs.keys(), key=lambda mid: float(np.dot(v_dir, expected_dirs[mid])))
        best_cos = float(np.dot(v_dir, expected_dirs[best_id]))
        if best_cos < 0.80 or best_id in centers_px:
            return None, centers_px, float("inf")
        centers_px[best_id] = np.array([u_pt, v_pt], dtype=np.float64)

    required_ids = sorted(marker_world_xy.keys())
    if sorted(centers_px.keys()) != required_ids:
        return None, centers_px, float("inf")

    # Verify clockwise/counter-clockwise convex quadrilateral order [ID3, ID0, ID1, ID2]
    quad_px = np.array([centers_px[3], centers_px[0], centers_px[1], centers_px[2]], dtype=np.float32)
    if not cv2.isContourConvex(np.round(quad_px).astype(np.int32)):
        return None, centers_px, float("inf")

    src = np.array([centers_px[mid] for mid in required_ids], dtype=np.float64)
    dst = np.array([marker_world_xy[mid] for mid in required_ids], dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        return None, centers_px, float("inf")

    H_inv = np.linalg.inv(H)
    proj_px = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    rmse_px = float(np.sqrt(np.mean(np.sum((proj_px - src) ** 2, axis=1))))
    return H, centers_px, rmse_px


# Backward-compatible alias
detect_aruco_homography = detect_fiducial_homography


def compensate_cylinder_parallax(
    xy_apparent: np.ndarray,
    cam_pos_world: np.ndarray,
    z_mat: float = Z_MAT,
    cyl_height: float = CYLINDER_HEIGHT,
) -> np.ndarray:
    """Correct apparent workmat-plane intersection of cylinder top cap back to cylinder XY center."""
    xy_app = np.asarray(xy_apparent, dtype=np.float64).reshape(2)
    cam = np.asarray(cam_pos_world, dtype=np.float64).reshape(3)
    dz_cam = float(cam[2] - z_mat)
    if dz_cam <= cyl_height + 1e-3:
        raise ValueError(f"Invalid camera height {cam[2]:.4f} above z_mat={z_mat:.4f}")
    ratio = float(cyl_height / dz_cam)
    return xy_app + ratio * (cam[:2] - xy_app)


def detect_colored_cylinder_pixel(
    rgb_img: np.ndarray,
    roi_mask: np.ndarray,
    color: str,
) -> tuple[tuple[float, float] | None, np.ndarray | None, str]:
    """Segment the bright top circular cap of a colored ('red'|'yellow'|'blue') cylinder inside roi_mask."""
    color_key = color.strip().lower()
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    if color_key == "red":
        mask1 = cv2.inRange(hsv, np.array([0, 110, 60]), np.array([12, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([168, 110, 60]), np.array([180, 255, 255]))
        color_mask = cv2.bitwise_or(mask1, mask2)
    elif color_key == "yellow":
        # High saturation S >= 145 cleanly separates vivid yellow cylinder from warm wood mat (S ~ 89)
        color_mask = cv2.inRange(hsv, np.array([20, 145, 90]), np.array([38, 255, 255]))
    elif color_key == "blue":
        # Wide enough for overhead specular top-cap hue shift on chessboard (H down to ~96)
        # while staying well above background max S (~36)
        color_mask = cv2.inRange(hsv, np.array([90, 110, 60]), np.array([132, 255, 255]))
    else:
        raise ValueError(f"Unsupported cylinder color: {color!r}")

    color_mask = cv2.bitwise_and(color_mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, f"no {color_key} pixels inside ROI"

    best_cnt = max(contours, key=cv2.contourArea)
    blob_area = float(cv2.contourArea(best_cnt))
    if blob_area < 120.0:
        return None, None, f"{color_key} blob too small ({blob_area:.1f} px^2)"

    blob_only = np.zeros_like(color_mask)
    cv2.drawContours(blob_only, [best_cnt], -1, 255, thickness=cv2.FILLED)
    v_chan = hsv[:, :, 2]
    v_vals = v_chan[blob_only > 0]
    v_p90 = float(np.percentile(v_vals, 90))
    top_thresh = max(80.0, 0.88 * v_p90)

    top_mask = np.where((blob_only > 0) & (v_chan >= top_thresh), 255, 0).astype(np.uint8)
    top_mask = cv2.morphologyEx(
        top_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    top_mask = cv2.morphologyEx(
        top_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    top_contours, _ = cv2.findContours(
        top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    chosen_cnt = (
        max(top_contours, key=cv2.contourArea)
        if top_contours and cv2.contourArea(max(top_contours, key=cv2.contourArea)) >= 80.0
        else best_cnt
    )

    area = float(cv2.contourArea(chosen_cnt))
    perim = float(cv2.arcLength(chosen_cnt, True))
    if perim <= 1e-3:
        return None, None, "degenerate contour perimeter"
    circularity = float(4.0 * np.pi * area / (perim * perim))
    _, r_enc = cv2.minEnclosingCircle(chosen_cnt)
    fill_ratio = float(area / max(1e-5, np.pi * r_enc * r_enc))
    if circularity < 0.68 or fill_ratio < 0.75:
        return (
            None,
            None,
            f"contour shape rejected (circ={circularity:.2f}, fill={fill_ratio:.2f})",
        )

    moments = cv2.moments(chosen_cnt)
    if moments["m00"] <= 1e-5:
        return None, None, "zero contour moment"
    u_top = float(moments["m10"] / moments["m00"])
    v_top = float(moments["m01"] / moments["m00"])
    return (u_top, v_top), chosen_cnt, "ok"


def detect_red_cylinder_pixel(
    rgb_img: np.ndarray,
    workmat_roi_mask: np.ndarray,
) -> tuple[tuple[float, float] | None, np.ndarray | None, str]:
    """Segment the bright top circular cap of the red cylinder inside workmat_roi_mask."""
    return detect_colored_cylinder_pixel(rgb_img, workmat_roi_mask, "red")


def locate_cylinder_from_wrist_frame(
    rgb_img: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_rot_world: np.ndarray | None = None,
) -> DetectionResult:
    """Full 2D-to-3D tabletop cylinder localization using 4 corner 6 mm circular dots."""
    annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    H, centers_px, rmse_px = detect_fiducial_homography(rgb_img, cam_rot_world=cam_rot_world)
    detected_ids = sorted(centers_px.keys())

    for mid, uv in centers_px.items():
        pt = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(annotated, pt, 7, (255, 210, 0), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"P{mid}",
            (pt[0] + 8, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if H is None:
        return DetectionResult(
            ok=False,
            reason=f"Corner dot homography failed (ids={detected_ids}, rmse={rmse_px:.2f}px)",
            xy_world=None,
            xy_apparent=None,
            pixel_uv=None,
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    cx, cy = WORKMAT_CENTER_XY
    # Include +40 mm perspective margin around workmat so 40 mm tall cylinders near the edge
    # are segmented whole (never half-clipped by the mat border) before SAFE_PICK bounds gating.
    he = WORKMAT_HALF_EXTENT + 0.040
    mat_corners_world = np.array(
        [
            [cx - he, cy + he],
            [cx + he, cy + he],
            [cx + he, cy - he],
            [cx - he, cy - he],
        ],
        dtype=np.float64,
    )
    H_inv = np.linalg.inv(H)
    mat_poly_px = cv2.perspectiveTransform(
        mat_corners_world.reshape(-1, 1, 2), H_inv
    ).reshape(-1, 2)
    roi_mask = np.zeros(rgb_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, np.round(mat_poly_px).astype(np.int32), 255)
    cv2.polylines(
        annotated,
        [np.round(mat_poly_px).astype(np.int32)],
        True,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    uv_top, top_cnt, seg_reason = detect_red_cylinder_pixel(rgb_img, roi_mask)
    if uv_top is None or top_cnt is None:
        return DetectionResult(
            ok=False,
            reason=seg_reason,
            xy_world=None,
            xy_apparent=None,
            pixel_uv=None,
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    uv_arr = np.array([[[uv_top[0], uv_top[1]]]], dtype=np.float64)
    xy_app = cv2.perspectiveTransform(uv_arr, H).reshape(2)
    xy_corr = compensate_cylinder_parallax(xy_app, cam_pos_world)

    cv2.drawContours(annotated, [top_cnt], -1, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(
        annotated,
        (int(round(uv_top[0])), int(round(uv_top[1]))),
        4,
        (0, 255, 255),
        -1,
        cv2.LINE_AA,
    )

    in_bounds = (
        SAFE_PICK_X[0] <= float(xy_corr[0]) <= SAFE_PICK_X[1]
        and SAFE_PICK_Y[0] <= float(xy_corr[1]) <= SAFE_PICK_Y[1]
    )
    status_color = (0, 240, 0) if in_bounds else (0, 80, 255)
    cv2.putText(
        annotated,
        f"XY=({xy_corr[0]:.3f}, {xy_corr[1]:.3f})m",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if not in_bounds:
        return DetectionResult(
            ok=False,
            reason=f"target ({xy_corr[0]:.3f}, {xy_corr[1]:.3f}) outside SAFE_PICK bounds",
            xy_world=xy_corr,
            xy_apparent=xy_app,
            pixel_uv=uv_top,
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    return DetectionResult(
        ok=True,
        reason="ok",
        xy_world=xy_corr,
        xy_apparent=xy_app,
        pixel_uv=uv_top,
        detected_marker_ids=detected_ids,
        annotated_bgr=annotated,
    )


_BGR_DRAW_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (40, 40, 245),
    "yellow": (0, 230, 245),
    "blue": (245, 130, 30),
}


def locate_cylinders_in_supply_boxes(
    rgb_img: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_rot_world: np.ndarray | None = None,
    marker_world_xy: dict[int, tuple[float, float]] = SORTING_FIDUCIAL_WORLD_XY,
) -> MultiColorDetectionResult:
    """Locate red, yellow, and blue cylinders inside the 3 touching 100x100 mm supply boxes."""
    annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    H, centers_px, rmse_px = detect_fiducial_homography(
        rgb_img, cam_rot_world=cam_rot_world, marker_world_xy=marker_world_xy
    )
    detected_ids = sorted(centers_px.keys())

    for mid, uv in centers_px.items():
        pt = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(annotated, pt, 7, (255, 210, 0), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"P{mid}",
            (pt[0] + 8, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if H is None:
        return MultiColorDetectionResult(
            ok=False,
            reason=f"Corner dot homography failed (ids={detected_ids}, rmse={rmse_px:.2f}px)",
            detections={},
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    H_inv = np.linalg.inv(H)
    half_outer = 0.5 * SUPPLY_BOX_OUTER_SIZE

    # Draw each 100x100 mm box floor outline for visual audit
    for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
        box_world = np.array(
            [
                [bx - half_outer, by + half_outer],
                [bx + half_outer, by + half_outer],
                [bx + half_outer, by - half_outer],
                [bx - half_outer, by - half_outer],
            ],
            dtype=np.float64,
        )
        box_px = cv2.perspectiveTransform(box_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        cv2.polylines(
            annotated,
            [np.round(box_px).astype(np.int32)],
            True,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
        label_pt = np.round(box_px[2]).astype(int)
        cv2.putText(
            annotated,
            f"B{idx}",
            (int(label_pt[0]) - 24, int(label_pt[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

    # 3-box ROI mask including perspective parallax margin away from camera center
    xs = [bx for bx, _ in SUPPLY_BOX_CENTERS_XY]
    ys = [by for _, by in SUPPLY_BOX_CENTERS_XY]
    strip_world = np.array(
        [
            [min(xs) - half_outer - 0.045, max(ys) + half_outer + 0.008],
            [max(xs) + half_outer + 0.045, max(ys) + half_outer + 0.008],
            [max(xs) + half_outer + 0.045, min(ys) - half_outer - 0.055],
            [min(xs) - half_outer - 0.045, min(ys) - half_outer - 0.055],
        ],
        dtype=np.float64,
    )
    strip_px = cv2.perspectiveTransform(strip_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    boxes_roi_mask = np.zeros(rgb_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(boxes_roi_mask, np.round(strip_px).astype(np.int32), 255)

    top_above_mat = SUPPLY_BOX_FLOOR_Z + CYLINDER_HEIGHT - Z_MAT
    inner_half = half_outer - SUPPLY_BOX_WALL_THICKNESS
    detections: dict[str, ColorCylinderDetection] = {}

    for row_idx, color in enumerate(CYLINDER_COLORS):
        uv_top, top_cnt, _ = detect_colored_cylinder_pixel(rgb_img, boxes_roi_mask, color)
        if uv_top is None or top_cnt is None:
            continue
        uv_arr = np.array([[[uv_top[0], uv_top[1]]]], dtype=np.float64)
        xy_app = cv2.perspectiveTransform(uv_arr, H).reshape(2)
        xy_corr = compensate_cylinder_parallax(
            xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=top_above_mat
        )

        matched_box = -1
        for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
            if (
                abs(float(xy_corr[0]) - bx) <= inner_half
                and abs(float(xy_corr[1]) - by) <= inner_half
            ):
                matched_box = idx
                break
        if matched_box < 0:
            continue

        detections[color] = ColorCylinderDetection(
            color=color,
            xy_world=xy_corr,
            xy_apparent=xy_app,
            pixel_uv=uv_top,
            box_index=matched_box,
        )

        draw_bgr = _BGR_DRAW_COLORS.get(color, (0, 255, 0))
        cv2.drawContours(annotated, [top_cnt], -1, draw_bgr, 2, cv2.LINE_AA)
        cv2.circle(
            annotated,
            (int(round(uv_top[0])), int(round(uv_top[1]))),
            4,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"{color.upper()}->B{matched_box}: ({xy_corr[0]:.3f}, {xy_corr[1]:.3f})m",
            (14, 26 + 24 * row_idx),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            draw_bgr,
            2,
            cv2.LINE_AA,
        )

    return MultiColorDetectionResult(
        ok=True,
        reason="ok",
        detections=detections,
        detected_marker_ids=detected_ids,
        annotated_bgr=annotated,
    )


def locate_workspace_cylinders(
    rgb_img: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_rot_world: np.ndarray | None = None,
    marker_world_xy: dict[int, tuple[float, float]] = SORTING_FIDUCIAL_WORLD_XY,
) -> WorkspaceDetectionResult:
    """Locate red, yellow, and blue cylinders across both the 15x15 chessboard and 3 supply boxes."""
    annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    H, centers_px, rmse_px = detect_fiducial_homography(
        rgb_img, cam_rot_world=cam_rot_world, marker_world_xy=marker_world_xy
    )
    detected_ids = sorted(centers_px.keys())

    for mid, uv in centers_px.items():
        pt = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(annotated, pt, 7, (255, 210, 0), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"P{mid}",
            (pt[0] + 8, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if H is None:
        return WorkspaceDetectionResult(
            ok=False,
            reason=f"Corner dot homography failed (ids={detected_ids}, rmse={rmse_px:.2f}px)",
            detections={},
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    H_inv = np.linalg.inv(H)
    half_outer = 0.5 * SUPPLY_BOX_OUTER_SIZE

    # Draw workmat outline
    mcx, mcy = SORTING_WORKMAT_CENTER_XY
    mat_world = np.array(
        [
            [mcx - WORKMAT_HALF_EXTENT, mcy + WORKMAT_HALF_EXTENT],
            [mcx + WORKMAT_HALF_EXTENT, mcy + WORKMAT_HALF_EXTENT],
            [mcx + WORKMAT_HALF_EXTENT, mcy - WORKMAT_HALF_EXTENT],
            [mcx - WORKMAT_HALF_EXTENT, mcy - WORKMAT_HALF_EXTENT],
        ],
        dtype=np.float64,
    )
    mat_px = cv2.perspectiveTransform(mat_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    cv2.polylines(
        annotated,
        [np.round(mat_px).astype(np.int32)],
        True,
        (170, 200, 170),
        1,
        cv2.LINE_AA,
    )

    # Draw each 100x100 mm box floor outline
    for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
        box_world = np.array(
            [
                [bx - half_outer, by + half_outer],
                [bx + half_outer, by + half_outer],
                [bx + half_outer, by - half_outer],
                [bx - half_outer, by - half_outer],
            ],
            dtype=np.float64,
        )
        box_px = cv2.perspectiveTransform(box_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        cv2.polylines(
            annotated,
            [np.round(box_px).astype(np.int32)],
            True,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
        label_pt = np.round(box_px[2]).astype(int)
        cv2.putText(
            annotated,
            f"B{idx}",
            (int(label_pt[0]) - 24, int(label_pt[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

    # Combined workspace ROI excluding Link6 flange at far left (X < 0.095 m)
    ws_world = np.array(
        [
            [0.095, 0.245],
            [0.485, 0.245],
            [0.485, -0.261],
            [0.095, -0.261],
        ],
        dtype=np.float64,
    )
    ws_px = cv2.perspectiveTransform(ws_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    workspace_roi_mask = np.zeros(rgb_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(workspace_roi_mask, np.round(ws_px).astype(np.int32), 255)

    top_above_mat_box = SUPPLY_BOX_FLOOR_Z + CYLINDER_HEIGHT - Z_MAT
    inner_half = half_outer - SUPPLY_BOX_WALL_THICKNESS
    detections: dict[str, WorkspaceCylinderDetection] = {}

    for row_idx, color in enumerate(CYLINDER_COLORS):
        uv_top, top_cnt, _ = detect_colored_cylinder_pixel(rgb_img, workspace_roi_mask, color)
        if uv_top is None or top_cnt is None:
            continue
        uv_arr = np.array([[[uv_top[0], uv_top[1]]]], dtype=np.float64)
        xy_app = cv2.perspectiveTransform(uv_arr, H).reshape(2)

        xy_box = compensate_cylinder_parallax(
            xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=top_above_mat_box
        )
        matched_box: int | None = None
        for idx, (bx, by) in enumerate(SUPPLY_BOX_CENTERS_XY):
            if (
                abs(float(xy_box[0]) - bx) <= inner_half
                and abs(float(xy_box[1]) - by) <= inner_half
            ):
                matched_box = idx
                break

        if matched_box is not None:
            det = WorkspaceCylinderDetection(
                color=color,
                xy_world=xy_box,
                xy_apparent=xy_app,
                pixel_uv=uv_top,
                zone="box",
                box_index=matched_box,
            )
            tag = f"{color.upper()}->B{matched_box}"
        else:
            xy_board = compensate_cylinder_parallax(
                xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=CYLINDER_HEIGHT
            )
            if not (
                abs(float(xy_board[0]) - mcx) <= WORKMAT_HALF_EXTENT
                and abs(float(xy_board[1]) - mcy) <= WORKMAT_HALF_EXTENT
            ):
                continue
            det = WorkspaceCylinderDetection(
                color=color,
                xy_world=xy_board,
                xy_apparent=xy_app,
                pixel_uv=uv_top,
                zone="board",
                box_index=None,
            )
            tag = f"{color.upper()}->BOARD"

        detections[color] = det

        draw_bgr = _BGR_DRAW_COLORS.get(color, (0, 255, 0))
        cv2.drawContours(annotated, [top_cnt], -1, draw_bgr, 2, cv2.LINE_AA)
        cv2.circle(
            annotated,
            (int(round(uv_top[0])), int(round(uv_top[1]))),
            4,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"{tag}: ({det.xy_world[0]:.3f}, {det.xy_world[1]:.3f})m",
            (14, 26 + 24 * row_idx),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            draw_bgr,
            2,
            cv2.LINE_AA,
        )

    return WorkspaceDetectionResult(
        ok=True,
        reason="ok",
        detections=detections,
        detected_marker_ids=detected_ids,
        annotated_bgr=annotated,
    )


_GOMOKU_COLS: str = "ABCDEFGHIJKLMNO"


@dataclass
class GomokuStoneDetection:
    color: str  # "black" or "white"
    xy_world: np.ndarray
    xy_apparent: np.ndarray
    pixel_uv: tuple[float, float]
    zone: str  # "dispenser" or "board"
    board_coord: str | None


@dataclass
class GomokuWorkspaceDetectionResult:
    ok: bool
    reason: str
    dispenser_stone: GomokuStoneDetection | None
    board_stones: list[GomokuStoneDetection]
    detected_marker_ids: list[int]
    annotated_bgr: np.ndarray


def _snap_to_board_coord(xy: np.ndarray, max_snap_m: float = 0.011) -> str | None:
    half_board = 0.5 * CHESSBOARD_SIZE
    step = CHESSBOARD_SIZE / 14.0
    cx, cy = SORTING_WORKMAT_CENTER_XY
    row_idx = int(round((float(xy[0]) - (cx - half_board)) / step))
    col_idx = int(round(((cy + half_board) - float(xy[1])) / step))
    if not (0 <= row_idx < 15 and 0 <= col_idx < 15):
        return None
    snap_x = cx - half_board + row_idx * step
    snap_y = cy + half_board - col_idx * step
    if float(np.hypot(float(xy[0]) - snap_x, float(xy[1]) - snap_y)) > max_snap_m:
        return None
    return f"{_GOMOKU_COLS[col_idx]}{row_idx + 1}"


def _extract_stone_centers(mask: np.ndarray) -> list[tuple[float, float]]:
    """Extract individual stone centroids, splitting radially touching silhouettes via distance transform."""
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers: list[tuple[float, float]] = []
    peak_kernel = np.ones((15, 15), dtype=np.uint8)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 180.0:
            continue
        if area <= 680.0:
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1e-3:
                continue
            circularity = float(4.0 * np.pi * area / (perim * perim))
            if circularity < 0.65:
                continue
            mm = cv2.moments(cnt)
            if mm["m00"] > 1e-5:
                centers.append((float(mm["m10"] / mm["m00"]), float(mm["m01"] / mm["m00"])))
        else:
            x, y, w, h = cv2.boundingRect(cnt)
            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
            blob = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            shifted = cnt - np.array([[[x0, y0]]], dtype=cnt.dtype)
            cv2.drawContours(blob, [shifted], -1, 255, thickness=cv2.FILLED)
            dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
            dil = cv2.dilate(dist, peak_kernel)
            peaks = np.where((dist >= 7.0) & (dist >= dil - 1e-5), 255, 0).astype(np.uint8)
            num_labels, _, _, centroids = cv2.connectedComponentsWithStats(peaks)
            for lbl in range(1, num_labels):
                cu, cv_y = float(centroids[lbl][0] + x0), float(centroids[lbl][1] + y0)
                centers.append((cu, cv_y))

    return centers


def locate_gomoku_stones(
    rgb_img: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_rot_world: np.ndarray | None = None,
    marker_world_xy: dict[int, tuple[float, float]] = SORTING_FIDUCIAL_WORLD_XY,
) -> GomokuWorkspaceDetectionResult:
    """Locate black/white Gomoku stones in the fixed edge dispenser and across the 15x15 chessboard."""
    annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    H, centers_px, rmse_px = detect_fiducial_homography(
        rgb_img, cam_rot_world=cam_rot_world, marker_world_xy=marker_world_xy
    )
    detected_ids = sorted(centers_px.keys())

    for mid, uv in centers_px.items():
        pt = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(annotated, pt, 7, (255, 210, 0), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"P{mid}",
            (pt[0] + 8, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if H is None:
        return GomokuWorkspaceDetectionResult(
            ok=False,
            reason=f"Corner dot homography failed (ids={detected_ids}, rmse={rmse_px:.2f}px)",
            dispenser_stone=None,
            board_stones=[],
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    H_inv = np.linalg.inv(H)
    dx, dy = DISPENSER_CENTER_XY
    half_disp = 0.5 * DISPENSER_OUTER_SIZE

    # Draw dispenser and chessboard outlines for visual audit
    disp_world = np.array(
        [
            [dx - half_disp, dy + half_disp],
            [dx + half_disp, dy + half_disp],
            [dx + half_disp, dy - half_disp],
            [dx - half_disp, dy - half_disp],
        ],
        dtype=np.float64,
    )
    disp_px = cv2.perspectiveTransform(disp_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    cv2.polylines(
        annotated,
        [np.round(disp_px).astype(np.int32)],
        True,
        (255, 200, 80),
        2,
        cv2.LINE_AA,
    )

    roi_world = np.array(
        [
            [0.125, 0.262],
            [0.455, 0.262],
            [0.455, -0.115],
            [0.125, -0.115],
        ],
        dtype=np.float64,
    )
    roi_px = cv2.perspectiveTransform(roi_world.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    roi_mask = np.zeros(rgb_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, np.round(roi_px).astype(np.int32), 255)

    # Mask out 4 corner fiducials (14 px radius) so bullseye dots/halos never confuse stone masks
    for uv in centers_px.values():
        cv2.circle(roi_mask, (int(round(uv[0])), int(round(uv[1]))), 14, 0, -1)

    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    color_masks = {
        "black": cv2.bitwise_and(cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 95, 85])), roi_mask),
        "white": cv2.bitwise_and(cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 45, 255])), roi_mask),
    }

    dispenser_stone: GomokuStoneDetection | None = None
    board_stones: list[GomokuStoneDetection] = []
    seen_coords: dict[str, GomokuStoneDetection] = {}

    for color, mask in color_masks.items():
        # Black segments full dark silhouette -> mid-height parallax eliminates side-wall bias;
        # White segments bright top cap -> full height parallax.
        h_factor = 0.5 * STONE_HEIGHT if color == "black" else STONE_HEIGHT
        eff_h_disp = (DISPENSER_FLOOR_Z - Z_MAT) + h_factor
        eff_h_board = h_factor

        for u_pt, v_pt in _extract_stone_centers(mask):
            uv_arr = np.array([[[u_pt, v_pt]]], dtype=np.float64)
            xy_app = cv2.perspectiveTransform(uv_arr, H).reshape(2)
            xy_disp = compensate_cylinder_parallax(
                xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=eff_h_disp
            )
            if abs(float(xy_disp[0]) - dx) <= 0.020 and abs(float(xy_disp[1]) - dy) <= 0.020:
                det = GomokuStoneDetection(
                    color=color,
                    xy_world=xy_disp,
                    xy_apparent=xy_app,
                    pixel_uv=(u_pt, v_pt),
                    zone="dispenser",
                    board_coord=None,
                )
                if dispenser_stone is None:
                    dispenser_stone = det
                else:
                    old_d = float(np.hypot(dispenser_stone.xy_world[0] - dx, dispenser_stone.xy_world[1] - dy))
                    new_d = float(np.hypot(xy_disp[0] - dx, xy_disp[1] - dy))
                    if new_d < old_d:
                        dispenser_stone = det
                continue

            xy_board = compensate_cylinder_parallax(
                xy_app, cam_pos_world, z_mat=Z_MAT, cyl_height=eff_h_board
            )
            coord = _snap_to_board_coord(xy_board, max_snap_m=0.011)
            if coord is None:
                continue
            det = GomokuStoneDetection(
                color=color,
                xy_world=xy_board,
                xy_apparent=xy_app,
                pixel_uv=(u_pt, v_pt),
                zone="board",
                board_coord=coord,
            )
            if coord not in seen_coords:
                seen_coords[coord] = det
                board_stones.append(det)

    # Annotate detected dispenser stone & board stones
    if dispenser_stone is not None:
        pt = (int(round(dispenser_stone.pixel_uv[0])), int(round(dispenser_stone.pixel_uv[1])))
        col_bgr = (0, 220, 255) if dispenser_stone.color == "black" else (255, 255, 0)
        cv2.circle(annotated, pt, 12, col_bgr, 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"DISP:{dispenser_stone.color.upper()} ({dispenser_stone.xy_world[0]:.3f},{dispenser_stone.xy_world[1]:.3f})",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col_bgr,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            annotated,
            "DISP:EMPTY",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 120, 255),
            2,
            cv2.LINE_AA,
        )

    for det in board_stones:
        pt = (int(round(det.pixel_uv[0])), int(round(det.pixel_uv[1])))
        ring = (60, 235, 60) if det.color == "black" else (255, 160, 40)
        cv2.circle(annotated, pt, 10, ring, 2, cv2.LINE_AA)
        if det.board_coord is not None:
            cv2.putText(
                annotated,
                det.board_coord,
                (pt[0] + 9, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                ring,
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        annotated,
        f"BOARD STONES: {len(board_stones)}",
        (14, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 235, 220),
        1,
        cv2.LINE_AA,
    )

    return GomokuWorkspaceDetectionResult(
        ok=True,
        reason="ok",
        dispenser_stone=dispenser_stone,
        board_stones=board_stones,
        detected_marker_ids=detected_ids,
        annotated_bgr=annotated,
    )
