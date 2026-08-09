"""Discover and sort image frames in a folder."""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_frame_names(frames_dir: Path | str) -> list[str]:
    """Return sorted basenames of image files in the directory."""
    directory = Path(frames_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    names = [
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    names.sort()
    return names


def frame_path(frames_dir: Path | str, frame_name: str) -> Path:
    return Path(frames_dir) / frame_name
