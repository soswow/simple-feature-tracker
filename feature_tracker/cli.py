"""CLI wrapper — keeps argument parsing separate from app logic."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-tracker",
        description="Track features across a folder of image frames.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Optional path to an existing project JSON file to open on launch.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Optional frames folder to open on launch (creates a new project).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Import Qt app only after CLI parse so --help stays fast.
    from feature_tracker.app import run_app

    return run_app(project_path=args.project, frames_dir=args.frames_dir)
