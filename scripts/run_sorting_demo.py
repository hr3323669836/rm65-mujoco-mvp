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
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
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
    if args.interactive:
        from rm65_mvp.interactive_gui import InteractiveSortingApp

        app = InteractiveSortingApp(
            seed=args.seed,
            enable_3d_viewer=not args.no_3d_viewer,
            realtime_viewer=not args.no_3d_viewer,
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

            backend.reset_sorting_scene(spawn_map)
            res = runner.run_episode(order)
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

            order_desc = ",".join(f"{it.color}:{it.board_coord}" for it in order)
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
        return 0 if successes >= int(np.ceil(0.9 * args.episodes)) else 1
    finally:
        ext_renderer.close()
        backend.close()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
