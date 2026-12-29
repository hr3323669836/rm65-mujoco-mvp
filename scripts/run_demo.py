"""CLI runner for RM65-6fb MuJoCo vision pick-and-place MVP (--headless and --gui)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Ensure project root is importable when invoked as `python scripts/run_demo.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RM65-6fb MuJoCo wrist-camera object detection and pick-and-place MVP"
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
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for cylinder spawn")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs",
        help="Directory to write annotated detection images and summary.json",
    )
    return parser.parse_args()


def build_summary(episodes: int, successes: int, records: list[dict]) -> dict:
    valid_errs = [
        float(r["localization_error_mm"])
        for r in records
        if r.get("localization_error_mm") is not None
    ]
    mean_err = (
        round(sum(valid_errs) / len(valid_errs), 3) if valid_errs else None
    )
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / max(1, episodes), 4),
        "mean_localization_error_mm": mean_err,
        "records": records,
    }


def main() -> int:
    args = _parse_args()
    if not args.gui:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import cv2
    import mujoco
    import numpy as np

    from rm65_mvp.config import SCENE_XML, SPAWN_X, SPAWN_Y
    from rm65_mvp.hal import MuJoCoArmBackend
    from rm65_mvp.pick_pipeline import PickAndPlaceRunner, is_cylinder_in_place_box
    from scripts.build_assets import build_all_assets

    if not SCENE_XML.exists():
        build_all_assets()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    backend = MuJoCoArmBackend(enable_viewer=args.gui, realtime_viewer=args.gui)
    runner = PickAndPlaceRunner(backend)

    # Third-person external camera renderer for visual audit snapshots
    ext_renderer = mujoco.Renderer(backend._model, height=480, width=640)
    ext_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(backend._model, ext_cam)
    ext_cam.lookat[:] = np.array([0.30, -0.06, 0.08])
    ext_cam.distance = 0.82
    ext_cam.azimuth = 138.0
    ext_cam.elevation = -34.0

    records: list[dict] = []
    successes = 0

    try:
        for ep in range(args.episodes):
            spawn_xy = (
                float(rng.uniform(SPAWN_X[0], SPAWN_X[1])),
                float(rng.uniform(SPAWN_Y[0], SPAWN_Y[1])),
            )
            backend.reset_scene(cylinder_xy=spawn_xy)
            res = runner.run_episode()
            final_cyl = backend.get_eval_cylinder_pose()
            in_box = is_cylinder_in_place_box(final_cyl)
            ep_ok = bool(res.success and in_box)
            if ep_ok:
                successes += 1

            loc_err_mm = (
                float(np.linalg.norm(res.detected_xy - np.array(spawn_xy)) * 1000.0)
                if res.detected_xy is not None
                else None
            )

            det_path = args.output_dir / f"episode_{ep:02d}_detection.png"
            if res.detection_annotated_bgr is not None:
                cv2.imwrite(str(det_path), res.detection_annotated_bgr)
                if args.gui:
                    cv2.imshow("Wrist Camera Detection", res.detection_annotated_bgr)
                    cv2.waitKey(300)

            ext_renderer.update_scene(backend._data, camera=ext_cam)
            ext_bgr = cv2.cvtColor(ext_renderer.render(), cv2.COLOR_RGB2BGR)
            after_path = args.output_dir / f"episode_{ep:02d}_after_place.png"
            cv2.imwrite(str(after_path), ext_bgr)

            rec = {
                "episode": ep,
                "spawn_xy_m": [round(spawn_xy[0], 4), round(spawn_xy[1], 4)],
                "detected_xy_m": (
                    [round(float(res.detected_xy[0]), 4), round(float(res.detected_xy[1]), 4)]
                    if res.detected_xy is not None
                    else None
                ),
                "localization_error_mm": round(loc_err_mm, 2) if loc_err_mm is not None else None,
                "final_cylinder_xyz_m": [round(float(v), 4) for v in final_cyl],
                "in_place_box": in_box,
                "stage_reached": res.stage_reached,
                "success": ep_ok,
                "reason": res.reason,
            }
            records.append(rec)
            err_str = f"{loc_err_mm:.2f} mm" if loc_err_mm is not None else "N/A"
            print(
                f"[Episode {ep + 1:02d}/{args.episodes:02d}] "
                f"spawn=({spawn_xy[0]:.3f}, {spawn_xy[1]:.3f}) "
                f"loc_err={err_str} in_box={in_box} status={'PASS' if ep_ok else 'FAIL'} ({res.reason})"
            )

        summary = build_summary(args.episodes, successes, records)
        summary_path = args.output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        mean_err_str = (
            f"{summary['mean_localization_error_mm']:.2f} mm"
            if summary["mean_localization_error_mm"] is not None
            else "N/A"
        )
        print(
            f"\nSummary: {successes}/{args.episodes} ({summary['success_rate'] * 100:.1f}%) "
            f"| mean_loc_err={mean_err_str} "
            f"| outputs saved to {args.output_dir}"
        )
        return 0 if successes >= int(np.ceil(0.8 * args.episodes)) else 1
    finally:
        ext_renderer.close()
        backend.close()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
