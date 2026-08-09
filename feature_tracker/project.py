"""Project persistence and CSV export (no Qt)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from feature_tracker.frames import list_frame_names
from feature_tracker.models import Project


def load_project(path: Path | str) -> Project:
    project_path = Path(path)
    if project_path.stat().st_size == 0:
        raise ValueError(
            f"Project file is empty (likely truncated by a failed save): {project_path}\n"
            f"If you have a {project_path.name}.bak beside it, restore that copy."
        )
    with project_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    project = Project.from_dict(data, path=str(project_path.resolve()))
    # Refresh frame list from disk if the folder still exists
    frames_dir = Path(project.frames_dir)
    if frames_dir.is_dir():
        project.frame_names = list_frame_names(frames_dir)
    return project


def save_project(project: Project, path: Path | str | None = None) -> Path:
    """
    Atomically save the project JSON.

    Writes to a temp file first, keeps a .bak of any previous non-empty file,
    then replaces the target — so a crash mid-save cannot wipe the project.
    """
    target = Path(path) if path is not None else (
        Path(project.path) if project.path else None
    )
    if target is None:
        raise ValueError("No path provided to save the project.")

    target.parent.mkdir(parents=True, exist_ok=True)

    # Serialize before touching the destination file
    payload = json.dumps(project.to_dict(), indent=2)
    payload += "\n"

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    bak_path = target.with_suffix(target.suffix + ".bak")

    tmp_path.write_text(payload, encoding="utf-8")

    # Keep last good copy before replacing
    if target.exists() and target.stat().st_size > 0:
        shutil.copy2(target, bak_path)

    tmp_path.replace(target)
    project.path = str(target.resolve())
    project.dirty = False
    return target


def open_frames_folder(frames_dir: Path | str) -> Project:
    """Create a new project pointing at a frames directory."""
    directory = Path(frames_dir).resolve()
    frame_names = list_frame_names(directory)
    if not frame_names:
        raise FileNotFoundError(f"No image frames found in {directory}")
    return Project(
        frames_dir=str(directory),
        frame_names=frame_names,
        dirty=True,
    )


def export_csv(project: Project, path: Path | str) -> Path:
    """
    Write one row per frame.

    For each feature, six columns:
      "<name> X" / "<name> Y"                 — absolute pixel center
      "<name> X from first" / "… Y from first" — delta from that feature's
                                                 first tracked position
      "<name> X per frame" / "… Y per frame"   — delta from previous tracked
                                                 frame, divided by the frame
                                                 gap (so a jump of N frames is
                                                 normalized per step)

    Missing detections leave those cells blank. The first tracked frame has
    zeros for "from first"; "per frame" is blank until a previous point exists.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    feature_labels = _unique_feature_labels(
        [feature.name for feature in project.features]
    )

    # Precompute first + previous tracked points per feature for relative cols
    feature_first: list[tuple[int, float, float] | None] = []
    feature_prev_by_frame: list[dict[int, tuple[int, float, float]]] = []
    for feature in project.features:
        ordered = sorted(feature.points.items())
        if not ordered:
            feature_first.append(None)
            feature_prev_by_frame.append({})
            continue
        first_index, first_point = ordered[0]
        feature_first.append((first_index, first_point.x, first_point.y))
        # For each tracked frame, remember the prior tracked frame's index/xy
        prev_map: dict[int, tuple[int, float, float]] = {}
        previous: tuple[int, float, float] | None = None
        for frame_index, point in ordered:
            if previous is not None:
                prev_map[frame_index] = previous
            previous = (frame_index, point.x, point.y)
        feature_prev_by_frame.append(prev_map)

    column_groups: list[dict[str, str]] = []
    fieldnames = ["frame_index", "frame_name"]
    for label in feature_labels:
        group = {
            "abs_x": f"{label} X",
            "abs_y": f"{label} Y",
            "from_first_x": f"{label} X from first",
            "from_first_y": f"{label} Y from first",
            "per_frame_x": f"{label} X per frame",
            "per_frame_y": f"{label} Y per frame",
        }
        column_groups.append(group)
        fieldnames.extend(group.values())

    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for frame_index, frame_name in enumerate(project.frame_names):
            row: dict[str, str] = {
                "frame_index": str(frame_index),
                "frame_name": frame_name,
            }
            for feature_i, feature in enumerate(project.features):
                cols = column_groups[feature_i]
                point = feature.points.get(frame_index)
                if point is None:
                    for key in cols.values():
                        row[key] = ""
                    continue

                row[cols["abs_x"]] = f"{point.x:.4f}"
                row[cols["abs_y"]] = f"{point.y:.4f}"

                first = feature_first[feature_i]
                if first is None:
                    row[cols["from_first_x"]] = ""
                    row[cols["from_first_y"]] = ""
                else:
                    _first_index, first_x, first_y = first
                    row[cols["from_first_x"]] = f"{point.x - first_x:.4f}"
                    row[cols["from_first_y"]] = f"{point.y - first_y:.4f}"

                previous = feature_prev_by_frame[feature_i].get(frame_index)
                if previous is None:
                    # First tracked sample for this feature — no prior step
                    row[cols["per_frame_x"]] = ""
                    row[cols["per_frame_y"]] = ""
                else:
                    prev_index, prev_x, prev_y = previous
                    gap = frame_index - prev_index
                    if gap <= 0:
                        row[cols["per_frame_x"]] = ""
                        row[cols["per_frame_y"]] = ""
                    else:
                        row[cols["per_frame_x"]] = f"{(point.x - prev_x) / gap:.4f}"
                        row[cols["per_frame_y"]] = f"{(point.y - prev_y) / gap:.4f}"

            writer.writerow(row)
    return output


def _unique_feature_labels(names: list[str]) -> list[str]:
    """Disambiguate duplicate feature names for CSV column headers."""
    seen: dict[str, int] = {}
    labels: list[str] = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        labels.append(name if count == 1 else f"{name} ({count})")
    return labels
