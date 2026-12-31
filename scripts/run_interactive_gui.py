"""Standalone launcher for the RM65-6fb persistent 3D viewer + interactive control panel."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch persistent MuJoCo 3D viewer + Tkinter interactive sorting console"
    )
    parser.add_argument(
        "--mode",
        choices=("sorting", "gomoku"),
        default="sorting",
        help="Initial tool/work mode: 'sorting' (gripper) or 'gomoku' (electromagnet)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for box shuffling (default: 42)")
    parser.add_argument(
        "--no-3d-viewer",
        action="store_true",
        help="Run only the Tkinter control panel with offscreen wrist-camera rendering",
    )
    args = parser.parse_args(argv)

    from rm65_mvp.interactive_gui import InteractiveSortingApp

    app = InteractiveSortingApp(
        seed=args.seed,
        enable_3d_viewer=not args.no_3d_viewer,
        realtime_viewer=not args.no_3d_viewer,
        initial_mode=args.mode,
    )
    app.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
