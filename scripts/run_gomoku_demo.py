"""CLI runner for RM65-6fb electromagnet Gomoku stone pick-and-place from the auto-refreshing dispenser."""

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
        description="RM65-6fb MuJoCo electromagnet Gomoku stone pick-and-place"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless",
        action="store_true",
        help="Run offscreen randomized Gomoku pick-and-place evaluation (default)",
    )
    mode.add_argument(
        "--gui",
        action="store_true",
        help="Launch interactive 3D MuJoCo viewer and OpenCV wrist-camera preview",
    )
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="Launch persistent dual-mode MuJoCo 3D viewer + Tkinter console starting in Gomoku mode",
    )
    parser.add_argument(
        "--no-3d-viewer",
        action="store_true",
        help="When using --interactive, hide the MuJoCo 3D viewer window",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run (default: 5)",
    )
    parser.add_argument(
        "--moves-per-episode",
        type=int,
        default=3,
        help="Number of random stones placed per episode when --moves is omitted (default: 3)",
    )
    parser.add_argument(
        "--moves",
        type=str,
        default=None,
        help="Optional comma-separated chessboard intersections, e.g. 'H8,H9,I8'",
    )
    parser.add_argument(
        "--dispenser-color",
        choices=("black", "white"),
        default="black",
        help="Stone color supplied by the fixed single-stone dispenser (default: black)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for intersection sampling (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "gomoku",
        help="Directory to write annotated detection images, after-place snapshots, and gomoku_summary.json",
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
    if args.moves_per_episode < 1:
        parser.error("--moves-per-episode must be >= 1")
    if args.video_fps < 1:
        parser.error("--video-fps must be >= 1")
    return args


def build_gomoku_summary(episodes: int, successes: int, records: list[dict]) -> dict:
    loc_errs: list[float] = []
    place_errs: list[float] = []
    for rec in records:
        for val in rec.get("localization_errors_mm") or []:
            if val is not None:
                loc_errs.append(float(val))
        for val in rec.get("placement_errors_mm") or []:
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
    if args.interactive:
        from rm65_mvp.interactive_gui import InteractiveSortingApp

        app = InteractiveSortingApp(
            seed=args.seed,
            enable_3d_viewer=not args.no_3d_viewer,
            realtime_viewer=not args.no_3d_viewer,
            initial_mode="gomoku",
        )
        app.run_forever()
        return 0

    if not args.gui:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import cv2
    import mujoco
    import numpy as np

    from rm65_mvp.config import DISPENSER_CENTER_XY, GOMOKU_SCENE_XML
    from rm65_mvp.gomoku_pipeline import (
        GomokuPickPlaceRunner,
        is_stone_at_board_target,
        parse_gomoku_moves,
        sample_random_gomoku_moves,
    )
    from rm65_mvp.hal import MuJoCoArmBackend
    from rm65_mvp.kinematics import ArmKinematics
    from scripts.build_assets import build_all_assets

    if not GOMOKU_SCENE_XML.exists():
        build_all_assets()

    kin = ArmKinematics(tool_mode="electromagnet")
    fixed_moves = parse_gomoku_moves(args.moves, kin) if args.moves is not None else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    backend = MuJoCoArmBackend(
        xml_path=GOMOKU_SCENE_XML,
        enable_viewer=args.gui,
        realtime_viewer=args.gui,
        initial_tool_mode="electromagnet",
        dispenser_color=args.dispenser_color,
    )
    runner = GomokuPickPlaceRunner(backend, kin)

    ext_renderer = mujoco.Renderer(backend._model, height=540, width=720)
    ext_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(backend._model, ext_cam)
    ext_cam.lookat[:] = np.array([0.28, 0.04, 0.04])
    ext_cam.distance = 0.78
    ext_cam.azimuth = 135.0
    ext_cam.elevation = -38.0

    video_writer = None
    vid_ext_renderer = None
    vid_sub_renderer = None
    recording_active = [False]
    active_moves_label = [""]
    active_ep_idx = [0]
    ep_step_count = [0]
    prev_step_callback = backend._step_callback

    def _capture_video_frame() -> None:
        if video_writer is None or vid_ext_renderer is None or vid_sub_renderer is None:
            return
        canvas = np.full((720, 1280, 3), (24, 28, 36), dtype=np.uint8)
        vid_ext_renderer.update_scene(backend._data, camera=vid_ext_cam)
        canvas[:, :960, :] = vid_ext_renderer.render()

        vid_sub_renderer.update_scene(backend._data, camera="wrist_cam")
        wrist_rgb = vid_sub_renderer.render()
        vid_sub_renderer.update_scene(backend._data, camera=vid_top_cam)
        top_rgb = vid_sub_renderer.render()

        cv2.putText(
            canvas, "Wrist Camera (Electromagnet)", (970, 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 228, 240), 1, cv2.LINE_AA,
        )
        canvas[34:274, 960:1280, :] = wrist_rgb

        cv2.putText(
            canvas, "Overhead Board & Dispenser", (970, 297),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 228, 240), 1, cv2.LINE_AA,
        )
        canvas[308:548, 960:1280, :] = top_rgb
        cv2.line(canvas, (960, 0), (960, 720), (58, 66, 80), 2)

        sim_t = float(backend._data.time)
        mag_txt = "ON" if backend.is_electromagnet_energized() else "OFF"
        cv2.putText(
            canvas, "RM65-6fb Gomoku", (976, 586),
            cv2.FONT_HERSHEY_SIMPLEX, 0.66, (120, 224, 245), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Moves: {active_moves_label[0]}", (976, 622),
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
            canvas, f"Magnet: {mag_txt} ({args.dispenser_color})", (976, 706),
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
        vid_ext_cam.lookat[:] = np.array([0.24, 0.04, 0.16])
        vid_ext_cam.distance = 1.12
        vid_ext_cam.azimuth = 135.0
        vid_ext_cam.elevation = -26.0

        vid_top_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(backend._model, vid_top_cam)
        vid_top_cam.lookat[:] = np.array([0.29, 0.05, 0.02])
        vid_top_cam.distance = 0.62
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
            move_items = (
                fixed_moves
                if fixed_moves is not None
                else sample_random_gomoku_moves(rng, kin, count=args.moves_per_episode)
            )
            coords = [c for c, _ in move_items]
            moves_desc = ",".join(coords)
            active_moves_label[0] = moves_desc
            active_ep_idx[0] = ep
            ep_step_count[0] = 0

            backend.reset_gomoku_scene(
                board_stones=None,
                dispenser_color=args.dispenser_color,
                keep_boxes=True,
            )
            if video_writer is not None:
                _capture_video_frame()
                recording_active[0] = True
            res = runner.run_moves(coords)
            if video_writer is not None:
                recording_active[0] = False
                for _ in range(15):
                    _capture_video_frame()

            eval_stones = backend.get_eval_gomoku_stones()[args.dispenser_color]

            loc_errs_mm: list[float] = []
            for mrec in res.moves:
                if mrec.detected_dispenser_xy is not None:
                    err = float(
                        np.linalg.norm(mrec.detected_dispenser_xy - np.array(DISPENSER_CENTER_XY))
                        * 1000.0
                    )
                    loc_errs_mm.append(round(err, 2))

            place_errs_mm: list[float] = []
            placed_flags: dict[str, bool] = {}
            for coord, (tx, ty) in move_items:
                nearest = min(
                    eval_stones,
                    key=lambda pair: float(np.hypot(pair[0][0] - tx, pair[0][1] - ty)),
                )
                pos, z_up = nearest
                perr = float(np.hypot(pos[0] - tx, pos[1] - ty) * 1000.0)
                place_errs_mm.append(round(perr, 2))
                placed_flags[coord] = is_stone_at_board_target(pos, z_up, (tx, ty), xy_tol=0.005)

            disp_auto_refreshed = any(
                float(np.hypot(pos[0] - DISPENSER_CENTER_XY[0], pos[1] - DISPENSER_CENTER_XY[1])) <= 0.025
                and float(pos[2]) < 0.030
                for pos, _ in eval_stones
            )

            ep_ok = bool(
                res.success
                and len(placed_flags) == len(move_items)
                and all(placed_flags.values())
                and disp_auto_refreshed
            )
            if ep_ok:
                successes += 1

            det_path = args.output_dir / f"gomoku_ep_{ep:02d}_detection.png"
            if res.detection_annotated_bgr is not None:
                cv2.imwrite(str(det_path), res.detection_annotated_bgr)
                if args.gui:
                    cv2.imshow("Wrist Camera Gomoku Detection", res.detection_annotated_bgr)
                    cv2.waitKey(300)

            ext_renderer.update_scene(backend._data, camera=ext_cam)
            ext_bgr = cv2.cvtColor(ext_renderer.render(), cv2.COLOR_RGB2BGR)
            after_path = args.output_dir / f"gomoku_ep_{ep:02d}_after_place.png"
            cv2.imwrite(str(after_path), ext_bgr)

            rec = {
                "episode": ep,
                "dispenser_color": args.dispenser_color,
                "moves": coords,
                "localization_errors_mm": loc_errs_mm,
                "placement_errors_mm": place_errs_mm,
                "placed_on_target": placed_flags,
                "dispenser_auto_refreshed": disp_auto_refreshed,
                "stage_reached": res.stage_reached,
                "success": ep_ok,
                "reason": res.reason,
            }
            records.append(rec)

            mean_ep_loc = (
                f"{sum(loc_errs_mm) / len(loc_errs_mm):.2f}mm" if loc_errs_mm else "N/A"
            )
            mean_ep_place = (
                f"{sum(place_errs_mm) / len(place_errs_mm):.2f}mm" if place_errs_mm else "N/A"
            )
            print(
                f"[Episode {ep + 1:02d}/{args.episodes:02d}] "
                f"color={args.dispenser_color} moves=[{moves_desc}] "
                f"loc_err={mean_ep_loc} place_err={mean_ep_place} "
                f"refreshed={disp_auto_refreshed} "
                f"status={'PASS' if ep_ok else 'FAIL'} ({res.reason})"
            )

        summary = build_gomoku_summary(args.episodes, successes, records)
        summary_path = args.output_dir / "gomoku_summary.json"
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
            f"\nGomoku Summary: {successes}/{args.episodes} ({summary['success_rate'] * 100:.1f}%) "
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
