"""Data models for project, features, and tracking settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4


class PointSource(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"


class MatchMethod(str, Enum):
    CCOEFF_NORMED = "TM_CCOEFF_NORMED"
    CCORR_NORMED = "TM_CCORR_NORMED"
    SQDIFF_NORMED = "TM_SQDIFF_NORMED"


class TemplateUpdateMode(str, Enum):
    FIXED = "fixed"
    ROLLING = "rolling"


# Feature colors cycle when creating new tracks.
FEATURE_COLORS = [
    "#E63946",
    "#2A9D8F",
    "#E9C46A",
    "#457B9D",
    "#F4A261",
    "#9B5DE5",
    "#00BBF9",
    "#FEE440",
]


@dataclass
class TrackPoint:
    """Detected or manually placed feature center in a single frame."""

    x: float
    y: float
    source: PointSource = PointSource.AUTO
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        source = self.source.value if hasattr(self.source, "value") else str(self.source)
        return {
            "x": self.x,
            "y": self.y,
            "source": source,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackPoint:
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            source=PointSource(data.get("source", "auto")),
            confidence=(
                float(data["confidence"])
                if data.get("confidence") is not None
                else None
            ),
        )


def _enum_value(value: Any, enum_cls: type[Enum]) -> str:
    """Normalize enum-or-str fields so saves never crash on UI string leakage."""
    if isinstance(value, enum_cls):
        return value.value
    if isinstance(value, str):
        return enum_cls(value).value
    return enum_cls(str(value)).value


def _coerce_enum(value: Any, enum_cls: type[Enum], default: Enum) -> Enum:
    if isinstance(value, enum_cls):
        return value
    if value is None:
        return default
    try:
        return enum_cls(value)
    except ValueError:
        return default


@dataclass
class TrackerDefaults:
    """Global defaults applied to newly created features and the tracker."""

    feature_size: int = 32
    search_size: int = 96
    min_confidence: float = 0.7
    match_method: MatchMethod = MatchMethod.CCOEFF_NORMED
    template_update: TemplateUpdateMode = TemplateUpdateMode.FIXED
    use_grayscale: bool = True
    use_blur: bool = False
    blur_kernel: int = 3
    use_clahe: bool = False
    subpixel: bool = True
    stop_on_fail: bool = True
    # How many frames ahead to try when the immediate next frame fails
    lookahead_frames: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "featureSize": self.feature_size,
            "searchSize": self.search_size,
            "minConfidence": self.min_confidence,
            "matchMethod": _enum_value(self.match_method, MatchMethod),
            "templateUpdate": _enum_value(self.template_update, TemplateUpdateMode),
            "useGrayscale": self.use_grayscale,
            "useBlur": self.use_blur,
            "blurKernel": self.blur_kernel,
            "useClahe": self.use_clahe,
            "subpixel": self.subpixel,
            "stopOnFail": self.stop_on_fail,
            "lookaheadFrames": self.lookahead_frames,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TrackerDefaults:
        if not data:
            return cls()
        return cls(
            feature_size=int(data.get("featureSize", 32)),
            search_size=int(data.get("searchSize", 96)),
            min_confidence=float(data.get("minConfidence", 0.7)),
            match_method=_coerce_enum(
                data.get("matchMethod", "TM_CCOEFF_NORMED"),
                MatchMethod,
                MatchMethod.CCOEFF_NORMED,
            ),
            template_update=_coerce_enum(
                data.get("templateUpdate", "fixed"),
                TemplateUpdateMode,
                TemplateUpdateMode.FIXED,
            ),
            use_grayscale=bool(data.get("useGrayscale", True)),
            use_blur=bool(data.get("useBlur", False)),
            blur_kernel=int(data.get("blurKernel", 3)),
            use_clahe=bool(data.get("useClahe", False)),
            subpixel=bool(data.get("subpixel", True)),
            stop_on_fail=bool(data.get("stopOnFail", True)),
            lookahead_frames=int(data.get("lookaheadFrames", 5)),
        )


@dataclass
class Feature:
    """A named feature tracked across frames."""

    id: str
    name: str
    color: str
    feature_size: int
    search_size: int
    # frame_index -> TrackPoint; missing key means not yet tracked / failed
    points: dict[int, TrackPoint] = field(default_factory=dict)
    # Frames where auto-track failed (no point stored)
    failed_frames: set[int] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "color": self.color,
            "featureSize": self.feature_size,
            "searchSize": self.search_size,
            "points": {
                str(index): point.to_dict() for index, point in self.points.items()
            },
            "failedFrames": sorted(self.failed_frames),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Feature:
        points: dict[int, TrackPoint] = {}
        for key, value in data.get("points", {}).items():
            points[int(key)] = TrackPoint.from_dict(value)
        return cls(
            id=data["id"],
            name=data["name"],
            color=data.get("color", FEATURE_COLORS[0]),
            feature_size=int(data.get("featureSize", 32)),
            search_size=int(data.get("searchSize", 96)),
            points=points,
            failed_frames=set(int(i) for i in data.get("failedFrames", [])),
        )


def new_feature_id() -> str:
    return str(uuid4())


@dataclass
class Project:
    """In-memory project state."""

    frames_dir: str = ""
    frame_names: list[str] = field(default_factory=list)
    defaults: TrackerDefaults = field(default_factory=TrackerDefaults)
    features: list[Feature] = field(default_factory=list)
    # Path of the saved project file, if any
    path: str | None = None
    dirty: bool = False

    def next_feature_color(self) -> str:
        return FEATURE_COLORS[len(self.features) % len(FEATURE_COLORS)]

    def next_feature_name(self) -> str:
        return f"Feature {len(self.features) + 1}"

    def get_feature(self, feature_id: str) -> Feature | None:
        for feature in self.features:
            if feature.id == feature_id:
                return feature
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "framesDir": self.frames_dir,
            "frameNames": list(self.frame_names),
            "defaults": self.defaults.to_dict(),
            "features": [feature.to_dict() for feature in self.features],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> Project:
        return cls(
            frames_dir=data.get("framesDir", ""),
            frame_names=list(data.get("frameNames", [])),
            defaults=TrackerDefaults.from_dict(data.get("defaults")),
            features=[Feature.from_dict(item) for item in data.get("features", [])],
            path=path,
            dirty=False,
        )
