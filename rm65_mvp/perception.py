"""2D wrist-camera perception: 4-corner ArUco homography, red cylinder top-cap detection, and parallax correction."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from rm65_mvp.config import (
    ARUCO_WORLD_XY,
    CYLINDER_HEIGHT,
    SAFE_PICK_X,
    SAFE_PICK_Y,
    WORKMAT_CENTER_XY,
    WORKMAT_HALF_EXTENT,
    Z_MAT,
)

_ARUCO_HALF_SIZE_M: float = 0.022  # 44 mm marker side length -> +/- 22 mm corners


@dataclass
class DetectionResult:
    ok: bool
    reason: str
    xy_world: np.ndarray | None
    xy_apparent: np.ndarray | None
    pixel_uv: tuple[float, float] | None
    detected_marker_ids: list[int]
    annotated_bgr: np.ndarray


def detect_aruco_homography(
    rgb_img: np.ndarray,
    marker_world_xy: dict[int, tuple[float, float]] = ARUCO_WORLD_XY,
) -> tuple[np.ndarray | None, dict[int, np.ndarray], float]:
    """Detect 4 corner ArUco markers and compute pixel->workmat-plane homography H."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners_list, ids, _ = detector.detectMarkers(gray)

    centers_px: dict[int, np.ndarray] = {}
    if ids is None:
        return None, centers_px, float("inf")

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []

    # Corner offsets matching generate_workmat_texture (TL, TR, BR, BL in texture space)
    corner_offsets = (
        (-_ARUCO_HALF_SIZE_M, +_ARUCO_HALF_SIZE_M),
        (+_ARUCO_HALF_SIZE_M, +_ARUCO_HALF_SIZE_M),
        (+_ARUCO_HALF_SIZE_M, -_ARUCO_HALF_SIZE_M),
        (-_ARUCO_HALF_SIZE_M, -_ARUCO_HALF_SIZE_M),
    )

    for c_arr, raw_id in zip(corners_list, ids.flatten()):
        mid = int(raw_id)
        if mid not in marker_world_xy:
            continue
        pts4 = c_arr.reshape(4, 2).astype(np.float64)
        centers_px[mid] = pts4.mean(axis=0)
        mx, my = marker_world_xy[mid]
        for k in range(4):
            dx, dy = corner_offsets[k]
            src_pts.append([float(pts4[k, 0]), float(pts4[k, 1])])
            dst_pts.append([mx + dx, my + dy])

    required_ids = sorted(marker_world_xy.keys())
    if sorted(centers_px.keys()) != required_ids:
        return None, centers_px, float("inf")

    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        return None, centers_px, float("inf")

    H_inv = np.linalg.inv(H)
    proj_px = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    rmse_px = float(np.sqrt(np.mean(np.sum((proj_px - src) ** 2, axis=1))))
    if rmse_px > 2.5:
        return None, centers_px, rmse_px

    return H, centers_px, rmse_px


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


def detect_red_cylinder_pixel(
    rgb_img: np.ndarray,
    workmat_roi_mask: np.ndarray,
) -> tuple[tuple[float, float] | None, np.ndarray | None, str]:
    """Segment the bright top circular cap of the red cylinder inside workmat_roi_mask."""
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 110, 60]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([168, 110, 60]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask1, mask2)
    red_mask = cv2.bitwise_and(red_mask, workmat_roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, "no red pixels inside workmat"

    best_cnt = max(contours, key=cv2.contourArea)
    blob_area = float(cv2.contourArea(best_cnt))
    if blob_area < 120.0:
        return None, None, f"red blob too small ({blob_area:.1f} px^2)"

    # Isolate the upward-facing top disk from darker oblique side-wall shading via V-channel
    blob_only = np.zeros_like(red_mask)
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
    if circularity < 0.65:
        return None, None, f"contour circularity too low ({circularity:.2f})"

    moments = cv2.moments(chosen_cnt)
    if moments["m00"] <= 1e-5:
        return None, None, "zero contour moment"
    u_top = float(moments["m10"] / moments["m00"])
    v_top = float(moments["m01"] / moments["m00"])
    return (u_top, v_top), chosen_cnt, "ok"


def locate_cylinder_from_wrist_frame(
    rgb_img: np.ndarray,
    cam_pos_world: np.ndarray,
) -> DetectionResult:
    """Full 2D-to-3D tabletop cylinder localization from a single wrist RGB image."""
    annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    H, centers_px, rmse_px = detect_aruco_homography(rgb_img)
    detected_ids = sorted(centers_px.keys())

    for mid, uv in centers_px.items():
        pt = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(annotated, pt, 5, (255, 200, 0), -1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"ID{mid}",
            (pt[0] + 6, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if H is None:
        return DetectionResult(
            ok=False,
            reason=f"ArUco homography failed (ids={detected_ids}, rmse={rmse_px:.2f}px)",
            xy_world=None,
            xy_apparent=None,
            pixel_uv=None,
            detected_marker_ids=detected_ids,
            annotated_bgr=annotated,
        )

    # Project outer workmat polygon into image to build clean ROI mask
    cx, cy = WORKMAT_CENTER_XY
    he = WORKMAT_HALF_EXTENT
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
