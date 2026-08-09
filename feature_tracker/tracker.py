"""Template-matching tracker (OpenCV only — no Qt)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from feature_tracker.frames import frame_path
from feature_tracker.models import (
    Feature,
    MatchMethod,
    PointSource,
    Project,
    TemplateUpdateMode,
    TrackPoint,
    TrackerDefaults,
)

MATCH_METHOD_MAP = {
    MatchMethod.CCOEFF_NORMED: cv2.TM_CCOEFF_NORMED,
    MatchMethod.CCORR_NORMED: cv2.TM_CCORR_NORMED,
    MatchMethod.SQDIFF_NORMED: cv2.TM_SQDIFF_NORMED,
}


@dataclass
class StepResult:
    """Outcome of tracking one feature into one frame."""

    frame_index: int
    success: bool
    point: TrackPoint | None = None
    message: str = ""


def _odd_kernel(size: int) -> int:
    size = max(3, int(size))
    return size if size % 2 == 1 else size + 1


def preprocess(image_bgr: np.ndarray, defaults: TrackerDefaults) -> np.ndarray:
    """Prepare an image for template matching."""
    if defaults.use_grayscale:
        processed = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        processed = image_bgr.copy()

    if defaults.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if processed.ndim == 2:
            processed = clahe.apply(processed)
        else:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if defaults.use_blur:
        kernel = _odd_kernel(defaults.blur_kernel)
        processed = cv2.GaussianBlur(processed, (kernel, kernel), 0)

    return processed


def load_frame(frames_dir: str, frame_name: str) -> np.ndarray:
    path = frame_path(frames_dir, frame_name)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def crop_template(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    feature_size: int,
) -> np.ndarray | None:
    """Crop a square template centered on (center_x, center_y)."""
    half = feature_size / 2.0
    x0 = int(round(center_x - half))
    y0 = int(round(center_y - half))
    x1 = x0 + feature_size
    y1 = y0 + feature_size

    height, width = image.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        # Clamp by shifting the window inside the image when possible
        x0 = max(0, min(x0, width - feature_size))
        y0 = max(0, min(y0, height - feature_size))
        x1 = x0 + feature_size
        y1 = y0 + feature_size
        if x1 > width or y1 > height or feature_size < 4:
            return None

    return image[y0:y1, x0:x1].copy()


def _subpixel_peak(response: np.ndarray, peak_x: int, peak_y: int) -> tuple[float, float]:
    """Parabolic refinement around the integer peak (when neighbors exist)."""
    height, width = response.shape
    dx = 0.0
    dy = 0.0

    if 0 < peak_x < width - 1:
        left = float(response[peak_y, peak_x - 1])
        center = float(response[peak_y, peak_x])
        right = float(response[peak_y, peak_x + 1])
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-12:
            dx = 0.5 * (left - right) / denom

    if 0 < peak_y < height - 1:
        up = float(response[peak_y - 1, peak_x])
        center = float(response[peak_y, peak_x])
        down = float(response[peak_y + 1, peak_x])
        denom = up - 2.0 * center + down
        if abs(denom) > 1e-12:
            dy = 0.5 * (up - down) / denom

    return peak_x + dx, peak_y + dy


def match_in_search_window(
    frame: np.ndarray,
    template: np.ndarray,
    center_x: float,
    center_y: float,
    search_size: int,
    defaults: TrackerDefaults,
) -> tuple[float, float, float] | None:
    """
    Run matchTemplate inside a search window around the predicted center.
    Returns (x, y, confidence) of the feature center, or None on failure.

    The returned center is constrained to the search window (the same rect
    drawn around the feature). Flat / ambiguous correlation peaks (e.g. on
    black occlusions) are rejected instead of accepting a random max.
    """
    template_h, template_w = template.shape[:2]
    if template_h < 2 or template_w < 2:
        return None

    frame_h, frame_w = frame.shape[:2]
    half_search = search_size / 2.0

    # Intended search window in image space (before edge clamping)
    intended_x0 = center_x - half_search
    intended_y0 = center_y - half_search
    intended_x1 = center_x + half_search
    intended_y1 = center_y + half_search

    search_x0 = int(round(intended_x0))
    search_y0 = int(round(intended_y0))
    search_x1 = int(round(intended_x1))
    search_y1 = int(round(intended_y1))

    search_x0 = max(0, search_x0)
    search_y0 = max(0, search_y0)
    search_x1 = min(frame_w, search_x1)
    search_y1 = min(frame_h, search_y1)

    roi_w = search_x1 - search_x0
    roi_h = search_y1 - search_y0
    if roi_w < template_w or roi_h < template_h:
        return None

    roi = frame[search_y0:search_y1, search_x0:search_x1]

    # Uniform / black search region cannot produce a trustworthy match
    roi_std = float(np.std(roi.astype(np.float32)))
    template_std = float(np.std(template.astype(np.float32)))
    if roi_std < 2.0:
        return None
    if template_std > 5.0 and roi_std < 5.0:
        # Textured template against nearly blank occlusion
        return None

    method = MATCH_METHOD_MAP[defaults.match_method]
    response = cv2.matchTemplate(roi, template, method)
    if response.size == 0:
        return None

    response_f = response.astype(np.float64)
    response_mean = float(np.mean(response_f))
    response_std = float(np.std(response_f))

    if defaults.match_method == MatchMethod.SQDIFF_NORMED:
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(response)
        peak_x, peak_y = min_loc
        confidence = 1.0 - float(min_val)
        # For SQDIFF, a good peak is distinctly below the mean
        peak_value = float(min_val)
        if response_std < 1e-6:
            return None
        sharpness = (response_mean - peak_value) / (response_std + 1e-6)
    else:
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(response)
        peak_x, peak_y = max_loc
        confidence = float(max_val)
        peak_value = float(max_val)
        if response_std < 1e-6:
            return None
        sharpness = (peak_value - response_mean) / (response_std + 1e-6)

    # Reject bland correlation maps (typical of occlusion / wrong content)
    if sharpness < 1.25:
        return None

    if defaults.subpixel:
        peak_x_f, peak_y_f = _subpixel_peak(response, peak_x, peak_y)
    else:
        peak_x_f, peak_y_f = float(peak_x), float(peak_y)

    # Template top-left in full-frame coords → feature center
    top_left_x = search_x0 + peak_x_f
    top_left_y = search_y0 + peak_y_f
    found_x = top_left_x + template_w / 2.0
    found_y = top_left_y + template_h / 2.0

    # Never accept a hit outside the intended search window
    if not (
        intended_x0 <= found_x <= intended_x1
        and intended_y0 <= found_y <= intended_y1
    ):
        return None

    return found_x, found_y, confidence


def _latest_seed_frame(feature: Feature, up_to: int) -> int | None:
    """Latest frame index ≤ up_to that has a known point."""
    candidates = [index for index in feature.points if index <= up_to]
    if not candidates:
        return None
    return max(candidates)


def _cache_get(
    cache: dict[int, np.ndarray],
    index: int,
    project: Project,
    defaults: TrackerDefaults,
    keep: set[int] | None = None,
) -> np.ndarray:
    """Load/preprocess a frame, keeping only a small working set in memory."""
    if index not in cache:
        raw = load_frame(project.frames_dir, project.frame_names[index])
        cache[index] = preprocess(raw, defaults)
        # Drop frames we no longer need so long tracks don't balloon RAM
        if keep is not None:
            for key in list(cache.keys()):
                if key not in keep and key != index:
                    del cache[key]
    return cache[index]


def track_feature_step(
    project: Project,
    feature: Feature,
    from_frame: int,
    to_frame: int,
    image_cache: dict[int, np.ndarray] | None = None,
    search_size: int | None = None,
    mark_failure: bool = True,
) -> StepResult:
    """
    Track one feature from a known frame into to_frame.
    Uses the point at from_frame as the search center seed.
    """
    defaults = project.defaults
    if to_frame < 0 or to_frame >= len(project.frame_names):
        return StepResult(to_frame, False, message="Target frame out of range")
    if from_frame not in feature.points:
        return StepResult(to_frame, False, message="No seed point on source frame")

    cache = image_cache if image_cache is not None else {}
    keep = {from_frame, to_frame}
    size = search_size if search_size is not None else feature.search_size

    def get_processed(index: int) -> np.ndarray:
        return _cache_get(cache, index, project, defaults, keep=keep)

    seed = feature.points[from_frame]
    source_image = get_processed(from_frame)
    template = crop_template(
        source_image, seed.x, seed.y, feature.feature_size
    )
    if template is None:
        return StepResult(to_frame, False, message="Template crop out of bounds")

    # For rolling mode with a chain, template should come from the seed frame
    # (caller chooses from_frame as last good / manual).
    target_image = get_processed(to_frame)
    match = match_in_search_window(
        target_image,
        template,
        seed.x,
        seed.y,
        size,
        defaults,
    )
    if match is None:
        if mark_failure:
            feature.failed_frames.add(to_frame)
            feature.points.pop(to_frame, None)
        return StepResult(
            to_frame, False, message="No reliable match in search window"
        )

    found_x, found_y, confidence = match
    if confidence < defaults.min_confidence:
        if mark_failure:
            feature.failed_frames.add(to_frame)
            feature.points.pop(to_frame, None)
        return StepResult(
            to_frame,
            False,
            message=f"Confidence {confidence:.3f} below threshold",
        )

    point = TrackPoint(
        x=found_x,
        y=found_y,
        source=PointSource.AUTO,
        confidence=confidence,
    )
    feature.points[to_frame] = point
    feature.failed_frames.discard(to_frame)
    return StepResult(to_frame, True, point=point)


def track_feature_forward(
    project: Project,
    feature: Feature,
    start_frame: int | None = None,
    end_frame: int | None = None,
    one_step: bool = False,
) -> list[StepResult]:
    """
    Track a feature forward relative to start_frame (playhead).

    - If start_frame already has a point: match into start_frame+1 …
    - If start_frame is empty: match into start_frame using the latest
      prior detection as the search-center seed (does not fill gaps before
      the playhead).
    """
    if not feature.points:
        return [StepResult(-1, False, message="Feature has no seed point")]

    frame_count = len(project.frame_names)
    last_index = frame_count - 1
    end = last_index if end_frame is None else min(end_frame, last_index)

    playhead = min(feature.points.keys()) if start_frame is None else start_frame
    seed_frame, target_frame = resolve_track_seed_and_target(feature, playhead)

    results: list[StepResult] = []
    cache: dict[int, np.ndarray] = {}
    current = seed_frame
    target = target_frame

    while target <= end:
        if target in feature.points:
            results.append(
                StepResult(
                    target,
                    True,
                    point=feature.points[target],
                    message=feature.points[target].source.value,
                )
            )
            current = target
            target = target + 1
            if one_step:
                break
            continue

        if current not in feature.points:
            break

        result = advance_feature_one_frame(
            project, feature, current, target, image_cache=cache
        )
        results.append(result)
        if not result.success:
            break

        current = result.frame_index
        target = current + 1
        if one_step:
            break

    return results


def resolve_track_seed_and_target(
    feature: Feature, playhead: int
) -> tuple[int, int]:
    """
    Choose search-center seed and first target frame from the playhead.

    Returns (seed_frame, target_frame).
    """
    if playhead in feature.points:
        return playhead, playhead + 1

    prior = [index for index in feature.points if index < playhead]
    if prior:
        return max(prior), playhead

    # Only detections after the playhead exist — use earliest as seed, aim at playhead
    return min(feature.points.keys()), playhead


def advance_feature_one_frame(
    project: Project,
    feature: Feature,
    from_frame: int,
    to_frame: int,
    image_cache: dict[int, np.ndarray] | None = None,
) -> StepResult:
    """
    Match into to_frame (search centered on from_frame's known point).

    On miss, tries to_frame+1 … to_frame+lookahead-1 using the same search
    window size (does not expand outside the dashed search rect). Gap frames
    are marked failed when a later frame succeeds or when all attempts fail.
    """
    cache = image_cache if image_cache is not None else {}
    last_index = len(project.frame_names) - 1
    lookahead = max(1, int(project.defaults.lookahead_frames))

    if to_frame > last_index:
        return StepResult(to_frame, False, message="Target frame out of range")

    last_error = "No match"
    for offset in range(0, lookahead):
        target = to_frame + offset
        if target > last_index:
            break
        if target in feature.points:
            return StepResult(
                target,
                True,
                point=feature.points[target],
                message=feature.points[target].source.value,
            )

        # Keep the user-specified search size on every lookahead attempt
        result = _match_into_frame(
            project,
            feature,
            from_frame=from_frame,
            to_frame=target,
            image_cache=cache,
            search_size=feature.search_size,
            mark_failure=False,
        )
        if result.success:
            for mid in range(to_frame, target):
                feature.failed_frames.add(mid)
                feature.points.pop(mid, None)
            if offset > 0:
                result.message = f"lookahead +{offset}"
            return result
        last_error = result.message

    for offset in range(0, lookahead):
        target = to_frame + offset
        if target > last_index:
            break
        if target not in feature.points:
            feature.failed_frames.add(target)
    return StepResult(to_frame, False, message=last_error)


def _match_into_frame(
    project: Project,
    feature: Feature,
    from_frame: int,
    to_frame: int,
    image_cache: dict[int, np.ndarray],
    search_size: int | None = None,
    mark_failure: bool = True,
) -> StepResult:
    """Single-frame match using the project's template-update policy."""
    if project.defaults.template_update == TemplateUpdateMode.ROLLING:
        return track_feature_step(
            project,
            feature,
            from_frame=from_frame,
            to_frame=to_frame,
            image_cache=image_cache,
            search_size=search_size,
            mark_failure=mark_failure,
        )

    manuals = [
        index
        for index, point in feature.points.items()
        if point.source == PointSource.MANUAL and index <= from_frame
    ]
    template_frame = max(manuals) if manuals else min(feature.points.keys())
    return _track_with_fixed_template(
        project,
        feature,
        template_frame=template_frame,
        from_frame=from_frame,
        to_frame=to_frame,
        image_cache=image_cache,
        search_size=search_size,
        mark_failure=mark_failure,
    )


def _track_with_fixed_template(
    project: Project,
    feature: Feature,
    template_frame: int,
    from_frame: int,
    to_frame: int,
    image_cache: dict[int, np.ndarray],
    search_size: int | None = None,
    mark_failure: bool = True,
) -> StepResult:
    """Match using template from template_frame, search centered on from_frame."""
    defaults = project.defaults
    if template_frame not in feature.points or from_frame not in feature.points:
        return StepResult(to_frame, False, message="Missing seed for fixed template")

    keep = {template_frame, from_frame, to_frame}
    size = search_size if search_size is not None else feature.search_size

    def get_processed(index: int) -> np.ndarray:
        return _cache_get(image_cache, index, project, defaults, keep=keep)

    anchor = feature.points[template_frame]
    seed = feature.points[from_frame]
    template = crop_template(
        get_processed(template_frame), anchor.x, anchor.y, feature.feature_size
    )
    if template is None:
        return StepResult(to_frame, False, message="Template crop out of bounds")

    match = match_in_search_window(
        get_processed(to_frame),
        template,
        seed.x,
        seed.y,
        size,
        defaults,
    )
    if match is None:
        if mark_failure:
            feature.failed_frames.add(to_frame)
            feature.points.pop(to_frame, None)
        return StepResult(
            to_frame, False, message="No reliable match in search window"
        )

    found_x, found_y, confidence = match
    if confidence < defaults.min_confidence:
        if mark_failure:
            feature.failed_frames.add(to_frame)
            feature.points.pop(to_frame, None)
        return StepResult(
            to_frame,
            False,
            message=f"Confidence {confidence:.3f} below threshold",
        )

    point = TrackPoint(
        x=found_x,
        y=found_y,
        source=PointSource.AUTO,
        confidence=confidence,
    )
    feature.points[to_frame] = point
    feature.failed_frames.discard(to_frame)
    return StepResult(to_frame, True, point=point)


def track_all_features(
    project: Project,
    start_frame: int | None = None,
    one_step: bool = False,
) -> dict[str, list[StepResult]]:
    """Track every feature forward; returns results keyed by feature id."""
    return {
        feature.id: track_feature_forward(
            project,
            feature,
            start_frame=start_frame,
            one_step=one_step,
        )
        for feature in project.features
    }


def clear_feature_from_frame(feature: Feature, from_frame: int) -> int:
    """
    Remove detections and failure marks from from_frame onward (inclusive).
    Returns how many point entries were removed.
    """
    to_remove = [index for index in feature.points if index >= from_frame]
    for index in to_remove:
        del feature.points[index]
    feature.failed_frames = {
        index for index in feature.failed_frames if index < from_frame
    }
    return len(to_remove)


def clear_feature_at_frame(feature: Feature, frame_index: int) -> bool:
    """Remove the detection (or failure mark) on a single frame."""
    removed = frame_index in feature.points
    feature.points.pop(frame_index, None)
    feature.failed_frames.discard(frame_index)
    return removed


def reset_feature_track(feature: Feature, keep_manual: bool = False) -> None:
    """Clear track results for a feature."""
    if keep_manual:
        feature.points = {
            index: point
            for index, point in feature.points.items()
            if point.source == PointSource.MANUAL
        }
    else:
        # Keep only the earliest point as the original placement seed
        if feature.points:
            first_index = min(feature.points.keys())
            first_point = feature.points[first_index]
            # Preserve original placement as manual seed
            feature.points = {
                first_index: TrackPoint(
                    x=first_point.x,
                    y=first_point.y,
                    source=PointSource.MANUAL,
                    confidence=None,
                )
            }
        else:
            feature.points = {}
    feature.failed_frames.clear()


def reset_all_tracks(project: Project, keep_manual: bool = False) -> None:
    for feature in project.features:
        reset_feature_track(feature, keep_manual=keep_manual)


def set_manual_point(
    feature: Feature,
    frame_index: int,
    x: float,
    y: float,
) -> TrackPoint:
    """Place or correct a feature manually; used as a future tracking seed."""
    point = TrackPoint(x=x, y=y, source=PointSource.MANUAL, confidence=None)
    feature.points[frame_index] = point
    feature.failed_frames.discard(frame_index)
    return point
