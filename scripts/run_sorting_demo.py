"""CLI runner for RM65-6fb 3-color cylinder sorting from 3 touching 100x100 mm boxes onto 15x15 chessboard."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RM65-6fb MuJoCo 3-color cylinder sorting onto 15x15 chessboard"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless",
        action="store_true",
        help="Run offscreen randomized evaluation episodes (default if --gui not set)",
    )
    mode.add_argument(
        "--gui",
        action="store_true",
        help="Launch interactive 3D MuJoCo viewer and OpenCV wrist-camera preview",
    )
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="Launch persistent MuJoCo 3D viewer + Tkinter graphical sorting console",
    )
    parser.add_argument(
        "--no-3d-viewer",
        action="store_true",
        help="When using --interactive, hide the MuJoCo 3D viewer window",
    )
    parser.add_argument(
        "--mode",
        choices=("sorting", "gomoku"),
        default="sorting",
        help="Tool/work mode: 'sorting' (parallel gripper) or 'gomoku' (electromagnet)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffled box color assignment and target sampling",
    )
    parser.add_argument(
        "--order",
        type=str,
        default=None,
        help="Optional demand spec, e.g. 'red:H8,yellow:D4,blue:L12' (random 3-color order per episode if omitted)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "sorting",
        help="Directory to write annotated detection images, after-place snapshots, and sorting_summary.json",
    )
    parser.add_argument(
        "--record-video",
        type=Path,
        default=None,
        help="Optional output .mp4 path to record a multi-view video of the simulation run",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=30,
        help="Frame rate for --record-video (default: 30)",
    )
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.video_fps < 1:
        parser.error("--video-fps must be >= 1")
    return args


def build_sorting_summary(episodes: int, successes: int, records: list[dict]) -> dict:
    loc_errs: list[float] = []
    place_errs: list[float] = []
    for rec in records:
        for val in (rec.get("localization_errors_mm") or {}).values():
            if val is not None:
                loc_errs.append(float(val))
        for val in (rec.get("placement_errors_mm") or {}).values():
            if val is not None:
                place_errs.append(float(val))

    mean_loc = round(sum(loc_errs) / len(loc_errs), 3) if loc_errs else None
    mean_place = round(sum(place_errs) / len(place_errs), 3) if place_errs else None
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / max(1, episodes), 4),
        "mean_localization_error_mm": mean_loc,
        "mean_placement_error_mm": mean_place,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == "gomoku":
        from scripts.run_gomoku_demo import main as gomoku_main

        fwd: list[str] = ["--seed", str(args.seed)]
        if args.interactive:
            fwd.append("--interactive")
            if args.no_3d_viewer:
                fwd.append("--no-3d-viewer")
        elif args.gui:
            fwd.append("--gui")
        else:
            fwd.append("--headless")
        if args.record_video is not None:
            fwd.extend(["--record-video", str(args.record_video), "--video-fps", str(args.video_fps)])
        return gomoku_main(fwd)
    if args.interactive:
        from rm65_mvp.interactive_gui import InteractiveSortingApp

        app = InteractiveSortingApp(
            seed=args.seed,
            enable_3d_viewer=not args.no_3d_viewer,
            realtime_viewer=not args.no_3d_viewer,
            initial_mode="sorting",
        )
        app.run_forever()
        return 0
    if not args.gui:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import cv2
    import mujoco
    import numpy as np

    from rm65_mvp.config import (
        CYLINDER_COLORS,
        SORTING_SCENE_XML,
        SUPPLY_BOX_CENTERS_XY,
        SUPPLY_BOX_SPAWN_JITTER,
    )
    from rm65_mvp.hal import MuJoCoArmBackend
    from rm65_mvp.kinematics import ArmKinematics
    from rm65_mvp.sorting_pipeline import (
        MultiColorSortingRunner,
        is_cylinder_at_board_target,
        parse_sorting_order,
        sample_random_sorting_order,
    )
    from scripts.build_assets import build_all_assets

    if not SORTING_SCENE_XML.exists():
        build_all_assets()

    kin = ArmKinematics()
    fixed_order = (
        parse_sorting_order(args.order, kin) if args.order is not None else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    backend = MuJoCoArmBackend(
        xml_path=SORTING_SCENE_XML,
        enable_viewer=args.gui,
        realtime_viewer=args.gui,
    )
    runner = MultiColorSortingRunner(backend, kin)

    ext_renderer = mujoco.Renderer(backend._model, height=540, width=720)
    ext_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(backend._model, ext_cam)
    ext_cam.lookat[:] = np.array([0.28, -0.02, 0.05])
    ext_cam.distance = 0.76
    ext_cam.azimuth = 135.0
    ext_cam.elevation = -38.0

    video_writer = None
    vid_ext_renderer = None
    vid_sub_renderer = None
    recording_active = [False]
    active_order_label = [""]
    active_ep_idx = [0]
    ep_step_count = [0]
    prev_step_callback = backend._step_callback

    def _capture_video_frame() -> None:
        if video_writer is None or vid_ext_renderer is None or vid_sub_renderer is None:
            return
        canvas = np.full((720, 1280, 3), (24, 28, 36), dtype=np.uint8)

        vid_ext_renderer.update_scene(backend._data, camera=vid_ext_cam)
        canvas[:, :960, :] = vid_ext_renderer.render()

        # Right panel: live wrist camera (320x240) + overhead view (320x240) + ASCII HUD
        vid_sub_renderer.update_scene(backend._data, camera="wrist_cam")
        wrist_rgb = vid_sub_renderer.render()
        vid_sub_renderer.update_scene(backend._data, camera=vid_top_cam)
        top_rgb = vid_sub_renderer.render()

        cv2.putText(
            canvas, "Wrist Camera (Eye-in-Hand)", (972, 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 228, 240), 1, cv2.LINE_AA,
        )
        canvas[34:274, 960:1280, :] = wrist_rgb

        cv2.putText(
            canvas, "Overhead Board View", (972, 297),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 228, 240), 1, cv2.LINE_AA,
        )
        canvas[308:548, 960:1280, :] = top_rgb

        # Subtle vertical divider between main 3D view and sidebar
        cv2.line(canvas, (960, 0), (960, 720), (58, 66, 80), 2)

        sim_t = float(backend._data.time)
        grip_mm = backend.get_gripper_opening() * 1000.0
        cv2.putText(
            canvas, "RM65-6fb Sorting", (976, 586),
            cv2.FONT_HERSHEY_SIMPLEX, 0.66, (120, 210, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Order: {active_order_label[0]}", (976, 622),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 225, 110), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Episode: {active_ep_idx[0] + 1}/{args.episodes}", (976, 650),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 218, 230), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Sim Time: {sim_t:5.2f} s", (976, 678),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 218, 230), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Gripper: {grip_mm:5.1f} mm", (976, 706),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (165, 235, 185), 1, cv2.LINE_AA,
        )

        video_writer.append_data(canvas)

    if args.record_video is not None:
        import imageio

        args.record_video.parent.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(
            str(args.record_video),
            fps=args.video_fps,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        vid_ext_renderer = mujoco.Renderer(backend._model, height=720, width=960)
        vid_sub_renderer = mujoco.Renderer(backend._model, height=240, width=320)

        vid_ext_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(backend._model, vid_ext_cam)
        vid_ext_cam.lookat[:] = np.array([0.22, -0.02, 0.18])
        vid_ext_cam.distance = 1.14
        vid_ext_cam.azimuth = 135.0
        vid_ext_cam.elevation = -26.0

        vid_top_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(backend._model, vid_top_cam)
        vid_top_cam.lookat[:] = np.array([0.29, -0.02, 0.02])
        vid_top_cam.distance = 0.58
        vid_top_cam.azimuth = 90.0
        vid_top_cam.elevation = -89.0

        frame_stride = max(1, int(round(1.0 / (backend._dt * args.video_fps))))

        def _record_step_cb() -> None:
            if prev_step_callback is not None:
                prev_step_callback()
            if not recording_active[0]:
                return
            if ep_step_count[0] % frame_stride == 0:
                _capture_video_frame()
            ep_step_count[0] += 1

        backend._step_callback = _record_step_cb

    records: list[dict] = []
    successes = 0

    try:
        for ep in range(args.episodes):
            # Shuffle which color sits in which of the 3 100x100 mm boxes + random intra-box jitter
            box_colors = list(CYLINDER_COLORS)
            rng.shuffle(box_colors)
            spawn_map: dict[str, tuple[float, float]] = {}
            box_assignment: dict[str, int] = {}
            for box_idx, color in enumerate(box_colors):
                bx, by = SUPPLY_BOX_CENTERS_XY[box_idx]
                dx = float(rng.uniform(-SUPPLY_BOX_SPAWN_JITTER, SUPPLY_BOX_SPAWN_JITTER))
                dy = float(rng.uniform(-SUPPLY_BOX_SPAWN_JITTER, SUPPLY_BOX_SPAWN_JITTER))
                spawn_map[color] = (bx + dx, by + dy)
                box_assignment[color] = box_idx

            order = (
                fixed_order
                if fixed_order is not None
                else sample_random_sorting_order(rng, kin, count=3)
            )
            order_desc = ",".join(f"{it.color}:{it.board_coord}" for it in order)
            active_order_label[0] = order_desc
            active_ep_idx[0] = ep
            ep_step_count[0] = 0

            backend.reset_sorting_scene(spawn_map)
            if video_writer is not None:
                _capture_video_frame()
                recording_active[0] = True
            res = runner.run_episode(order)
            if video_writer is not None:
                recording_active[0] = False
                for _ in range(15):
                    _capture_video_frame()
            final_poses = backend.get_eval_multicolor_poses()

            loc_errs_mm: dict[str, float] = {}
            for color, det_xy in res.all_detected.items():
                err = float(
                    np.linalg.norm(det_xy - np.array(spawn_map[color])) * 1000.0
                )
                loc_errs_mm[color] = round(err, 2)

            place_errs_mm: dict[str, float] = {}
            placed_flags: dict[str, bool] = {}
            demanded_colors = {it.color for it in order}
            for it in order:
                fpose = final_poses[it.color]
                perr = float(
                    np.hypot(fpose[0] - it.target_xy[0], fpose[1] - it.target_xy[1])
                    * 1000.0
                )
                place_errs_mm[it.color] = round(perr, 2)
                placed_flags[it.color] = is_cylinder_at_board_target(fpose, it.target_xy)

            undisturbed_ok = True
            for color in CYLINDER_COLORS:
                if color not in demanded_colors:
                    fpose = final_poses[color]
                    sx, sy = spawn_map[color]
                    drift = float(np.hypot(fpose[0] - sx, fpose[1] - sy))
                    if drift >= 0.008 or not (0.018 < float(fpose[2]) < 0.028):
                        undisturbed_ok = False

            ep_ok = bool(
                res.success
                and all(placed_flags.values())
                and len(placed_flags) == len(order)
                and undisturbed_ok
            )
            if ep_ok:
                successes += 1

            det_path = args.output_dir / f"sorting_ep_{ep:02d}_detection.png"
            if res.detection_annotated_bgr is not None:
                cv2.imwrite(str(det_path), res.detection_annotated_bgr)
                if args.gui:
                    cv2.imshow("Wrist Camera 3-Color Detection", res.detection_annotated_bgr)
                    cv2.waitKey(300)

            ext_renderer.update_scene(backend._data, camera=ext_cam)
            ext_bgr = cv2.cvtColor(ext_renderer.render(), cv2.COLOR_RGB2BGR)
            after_path = args.output_dir / f"sorting_ep_{ep:02d}_after_place.png"
            cv2.imwrite(str(after_path), ext_bgr)

            rec = {
                "episode": ep,
                "box_assignment": box_assignment,
                "spawn_xy_m": {
                    c: [round(xy[0], 4), round(xy[1], 4)] for c, xy in spawn_map.items()
                },
                "order": [
                    {
                        "color": it.color,
                        "board_coord": it.board_coord,
                        "target_xy_m": [round(it.target_xy[0], 4), round(it.target_xy[1], 4)],
                    }
                    for it in order
                ],
                "localization_errors_mm": loc_errs_mm,
                "placement_errors_mm": place_errs_mm,
                "placed_on_target": placed_flags,
                "undisturbed_non_demanded": undisturbed_ok,
                "stage_reached": res.stage_reached,
                "success": ep_ok,
                "reason": res.reason,
            }
            records.append(rec)

            mean_ep_loc = (
                f"{sum(loc_errs_mm.values()) / len(loc_errs_mm):.2f}mm"
                if loc_errs_mm
                else "N/A"
            )
            mean_ep_place = (
                f"{sum(place_errs_mm.values()) / len(place_errs_mm):.2f}mm"
                if place_errs_mm
                else "N/A"
            )
            print(
                f"[Episode {ep + 1:02d}/{args.episodes:02d}] "
                f"boxes={box_colors} order=[{order_desc}] "
                f"loc_err={mean_ep_loc} place_err={mean_ep_place} "
                f"status={'PASS' if ep_ok else 'FAIL'} ({res.reason})"
            )

        summary = build_sorting_summary(args.episodes, successes, records)
        summary_path = args.output_dir / "sorting_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        loc_str = (
            f"{summary['mean_localization_error_mm']:.2f} mm"
            if summary["mean_localization_error_mm"] is not None
            else "N/A"
        )
        place_str = (
            f"{summary['mean_placement_error_mm']:.2f} mm"
            if summary["mean_placement_error_mm"] is not None
            else "N/A"
        )
        print(
            f"\nSorting Summary: {successes}/{args.episodes} ({summary['success_rate'] * 100:.1f}%) "
            f"| mean_loc_err={loc_str} | mean_place_err={place_str} "
            f"| outputs saved to {args.output_dir}"
        )
        if args.record_video is not None:
            print(f"Video saved to {args.record_video}")
        return 0 if successes >= int(np.ceil(0.9 * args.episodes)) else 1
    finally:
        recording_active[0] = False
        backend._step_callback = prev_step_callback
        if video_writer is not None:
            video_writer.close()
        if vid_sub_renderer is not None:
            vid_sub_renderer.close()
        if vid_ext_renderer is not None:
            vid_ext_renderer.close()
        ext_renderer.close()
        backend.close()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
