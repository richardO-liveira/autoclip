"""Core data models and database entities for AutoClip."""

from datetime import datetime, timezone
from enum import Enum
import json
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field as PydanticField, field_validator, model_validator
from sqlmodel import Field, Relationship, SQLModel

_ASS_COLOR_RE = re.compile(r"^&H[0-9A-Fa-f]{6,8}&?$")


def _require_finite(val: float, name: str) -> float:
    if not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number (got {val})")
    return float(val)


def _validate_ass_color(val: str, field_name: str) -> str:
    cleaned = str(val).strip()
    if not _ASS_COLOR_RE.fullmatch(cleaned):
        raise ValueError(
            f"{field_name} must be an ASS hex color (&HBBGGRR or &HAABBGGRR, got {val!r})"
        )
    return cleaned


def utc_now() -> datetime:
    """Return current UTC datetime with timezone info."""
    return datetime.now(timezone.utc)


# ============================================================================
# Enums
# ============================================================================

class PlatformType(str, Enum):
    """Supported stream / video platform origins."""
    YOUTUBE = "youtube"
    TWITCH = "twitch"
    KICK = "kick"
    LOCAL = "local"


class ContentType(str, Enum):
    """Editorial content profile controlling LLM scoring and window selection."""
    LIVE = "live"
    VIDEO = "video"


class JobStatus(str, Enum):
    """Pipeline job lifecycle statuses."""
    QUEUED = "QUEUED"
    DOWNLOADING_AUDIO = "DOWNLOADING_AUDIO"
    ANALYZING_SIGNALS = "ANALYZING_SIGNALS"
    TRANSCRIBING = "TRANSCRIBING"
    LLM_SCORING = "LLM_SCORING"
    DOWNLOADING_SEGMENTS = "DOWNLOADING_SEGMENTS"
    RENDERING = "RENDERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

    def is_terminal(self) -> bool:
        """Return whether status is terminal (COMPLETED or FAILED)."""
        return self in (JobStatus.COMPLETED, JobStatus.FAILED)


class ClipStatus(str, Enum):
    """Clip processing and review lifecycle statuses."""
    IDENTIFIED = "IDENTIFIED"
    DOWNLOADED = "DOWNLOADED"
    RENDERED = "RENDERED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class LayoutMode(str, Enum):
    """Video compositing layout modes."""
    FACE_TRACKING_9_16 = "face_tracking_9_16"
    SPLIT_SCREEN_PRESET = "split_screen_preset"
    PIP_OVERLAY = "pip_overlay"
    DUAL_CAM_SPLIT = "dual_cam_split"
    AUTO_ADAPTIVE = "auto_adaptive"
    IRL_ADAPTIVE = "irl_adaptive"
    IRL_LETTERBOX_BLUR = "irl_letterbox_blur"


class TrackingMode(str, Enum):
    """Face-tracking target selection strategy."""
    LOCK_PRIMARY = "lock_primary"
    FOLLOW_SPEAKER = "follow_speaker"
    STATIC = "static"


class IrlFocusMode(str, Enum):
    """Focus strategy for camera-only / IRL streams."""
    AUTO = "auto"
    FACE_FIRST = "face_first"
    ENVIRONMENT_WIDE = "environment_wide"
    OBJECT_MOTION = "object_motion"


class NoFaceBehavior(str, Enum):
    """Fallback framing behavior when no face is visible in camera-only streams."""
    HOLD_LAST = "hold_last"
    CENTER_WIDE = "center_wide"
    MOTION_SALIENCY = "motion_saliency"
    LETTERBOX_BLUR = "letterbox_blur"


class MultiCamBehavior(str, Enum):
    """Adaptive framing strategy when 2+ persistent faces/cameras are visible."""
    AUTO_SPLIT = "auto_split"
    HARD_CUT_SPEAKER = "hard_cut_speaker"
    WIDE_LETTERBOX = "wide_letterbox"
    LOCK_PRIMARY = "lock_primary"


class CameraStability(str, Enum):
    """Motion damping and deadzone profile for active face tracking."""
    TRIPOD = "tripod"
    SMOOTH = "smooth"
    DYNAMIC = "dynamic"


# ============================================================================
# Pure Pydantic Models for Signals, Transcripts, Presets, and LLM Responses
# ============================================================================

from dataclasses import dataclass
from pathlib import Path

@dataclass
class AudioMetadata:
    """Metadata contract emitted by Ingestion module."""
    file_path: Path
    duration_seconds: float
    format: str
    sample_rate: int
    channels: int
    bit_rate: Optional[int] = None


class NormalizedSignalPoint(BaseModel):
    """Normalized multi-modal signal sample at a specific timestamp."""
    timestamp: float
    audio_rms_db: float
    vad_probability: float
    heatmap_intensity: float
    composite_hype_score: float


class SignalsData(BaseModel):
    """Collection of normalized signal points for a stream."""
    video_id: str
    duration_seconds: float
    sampling_rate_hz: float = 1.0
    signals: List[NormalizedSignalPoint] = PydanticField(default_factory=list)

    def get_point_at(self, timestamp: float) -> Optional[NormalizedSignalPoint]:
        """Find the closest signal point to a given timestamp."""
        if not self.signals:
            return None
        return min(self.signals, key=lambda p: abs(p.timestamp - timestamp))

    def average_hype(self) -> float:
        """Compute average composite hype score across the stream."""
        if not self.signals:
            return 0.0
        return sum(s.composite_hype_score for s in self.signals) / len(self.signals)


class TranscriptionWord(BaseModel):
    """A single transcribed word with millisecond-precision timestamps."""
    word: str
    start: float
    end: float
    probability: float = 1.0

    @model_validator(mode="after")
    def validate_timestamps(self) -> "TranscriptionWord":
        """Verify that timestamps/probability are finite, non-negative, and ordered."""
        _require_finite(self.start, "start")
        _require_finite(self.end, "end")
        _require_finite(self.probability, "probability")
        if self.start < 0.0:
            raise ValueError(f"start timestamp ({self.start}) must be >= 0.0")
        if self.end < self.start:
            raise ValueError(
                f"end timestamp ({self.end}) must be greater than or equal to start timestamp ({self.start})"
            )
        return self

    @property
    def duration(self) -> float:
        """Duration of word in seconds."""
        return self.end - self.start


class TranscriptionData(BaseModel):
    """Full transcription dataset for a stream or segment."""
    language: str = "en"
    duration_seconds: float
    words: List[TranscriptionWord] = PydanticField(default_factory=list)

    def full_text(self) -> str:
        """Join all words into a single whitespace-delimited transcript string."""
        return " ".join(w.word for w in self.words)

    def get_words_in_range(self, start: float, end: float) -> List[TranscriptionWord]:
        """Return words that overlap or fall within the specified time window."""
        return [w for w in self.words if w.end >= start and w.start <= end]


class ClipCandidate(BaseModel):
    """A clip candidate identified by signal fusion or LLM scoring."""
    clip_id: str
    start_time: float
    end_time: float
    cold_open_start: Optional[float] = None
    cold_open_end: Optional[float] = None
    virality_score: float = 0.0
    hook_strength: float = 0.0
    suggested_title_overlay: str = ""
    caption_text: str = ""
    hashtags: List[str] = PydanticField(default_factory=list)
    reasoning: str = ""

    @model_validator(mode="after")
    def validate_intervals(self) -> "ClipCandidate":
        """Ensure clip and cold-open intervals are finite, non-negative, and non-empty."""
        _require_finite(self.start_time, "start_time")
        _require_finite(self.end_time, "end_time")
        _require_finite(self.virality_score, "virality_score")
        _require_finite(self.hook_strength, "hook_strength")
        if self.start_time < 0.0:
            raise ValueError(f"start_time ({self.start_time}) must be >= 0.0")
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be greater than start_time ({self.start_time})"
            )
        if self.cold_open_start is not None or self.cold_open_end is not None:
            if self.cold_open_start is None or self.cold_open_end is None:
                raise ValueError("cold_open_start and cold_open_end must both be set")
            _require_finite(self.cold_open_start, "cold_open_start")
            _require_finite(self.cold_open_end, "cold_open_end")
            if self.cold_open_start < 0.0:
                raise ValueError(f"cold_open_start ({self.cold_open_start}) must be >= 0.0")
            if self.cold_open_end <= self.cold_open_start:
                raise ValueError(
                    f"cold_open_end ({self.cold_open_end}) must be greater than cold_open_start ({self.cold_open_start})"
                )
        return self

    @property
    def duration(self) -> float:
        """Total duration of the main clip body."""
        return self.end_time - self.start_time

    @property
    def has_cold_open(self) -> bool:
        """Check whether candidate contains a valid cold-open hook segment."""
        return (
            self.cold_open_start is not None
            and self.cold_open_end is not None
            and self.cold_open_end > self.cold_open_start
        )


class ViralClipsResponse(BaseModel):
    """Structured LLM response for viral candidate identification."""
    window_index: int = 0
    analyzed_duration_seconds: float
    candidates: List[ClipCandidate] = PydanticField(default_factory=list)


def clamp_even_crop(
    crop: Tuple[int, int, int, int],
    source_width: int,
    source_height: int,
) -> Tuple[int, int, int, int]:
    """Ensure crop rectangle coordinates are even integers within source dimensions."""
    x, y, w, h = crop
    w = max(2, min(source_width - (source_width % 2), w - (w % 2)))
    h = max(2, min(source_height - (source_height % 2), h - (h % 2)))
    x = max(0, x - (x % 2))
    y = max(0, y - (y % 2))
    if x + w > source_width:
        x = max(0, (source_width - w) - ((source_width - w) % 2))
    if y + h > source_height:
        y = max(0, (source_height - h) - ((source_height - h) % 2))
    return (x, y, w, h)


class CropBox(BaseModel):
    """Bounding box for video crop regions."""
    x: int
    y: int
    width: int
    height: int

    @model_validator(mode="after")
    def enforce_even_dimensions(self) -> "CropBox":
        """Ensure dimensions and coordinates are valid and even for YUV420p subsampling compliance."""
        if self.x < 0 or self.y < 0:
            raise ValueError(f"CropBox coordinates must be >= 0 (got x={self.x}, y={self.y})")
        if self.width < 2 or self.height < 2:
            raise ValueError(
                f"CropBox dimensions must be >= 2 (got width={self.width}, height={self.height})"
            )
        if self.width % 2 != 0:
            self.width = max(2, self.width - 1)
        if self.height % 2 != 0:
            self.height = max(2, self.height - 1)
        if self.x % 2 != 0:
            self.x = max(0, self.x - 1)
        if self.y % 2 != 0:
            self.y = max(0, self.y - 1)
        return self

    def to_ffmpeg_crop(self) -> str:
        """Generate FFmpeg crop filter string (crop=w:h:x:y)."""
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"


class SubtitlePreset(BaseModel):
    """TikTok/Reels dynamic ASS subtitle styling configuration."""
    font_name: str = "Montserrat ExtraBold"
    font_size: int = PydanticField(default=54, ge=12, le=200)
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    outline_color: str = "&H00000000"
    outline_width: float = PydanticField(default=4.0, ge=0.0, le=12.0, allow_inf_nan=False)
    shadow_depth: float = PydanticField(default=2.0, ge=0.0, le=12.0, allow_inf_nan=False)
    alignment: int = PydanticField(default=2, ge=1, le=9)
    margin_v: int = PydanticField(default=280, ge=0, le=1600)
    words_per_line: int = PydanticField(default=3, ge=1, le=20)
    uppercase: bool = True
    reveal_mode: Literal["progressive", "progressive_center", "chunk", "karaoke_fill"] = "progressive"
    pause_split_sec: float = PydanticField(default=0.40, ge=0.0, le=2.0, allow_inf_nan=False)
    split_on_punctuation: bool = True
    max_chars_per_line: int = PydanticField(default=22, ge=0, le=60)
    linger_sec: float = PydanticField(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)
    active_word_pop: bool = False
    border_style: Literal[1, 3] = 1
    back_color: str = "&H80000000"
    margin_l: int = PydanticField(default=40, ge=10, le=300)
    margin_r: int = PydanticField(default=40, ge=10, le=300)
    nle_template_id: Optional[str] = None

    @field_validator("primary_color", "highlight_color", "outline_color", "back_color")
    @classmethod
    def validate_ass_colors(cls, val: str, info: Any) -> str:
        """Ensure ASS colors follow &HBBGGRR or &HAABBGGRR format."""
        return _validate_ass_color(val, info.field_name or "color")


class CameraZone(BaseModel):
    """Named OBS scene / camera layout preset zone for a streamer."""
    zone_id: str
    name: str
    layout_mode: LayoutMode = LayoutMode.SPLIT_SCREEN_PRESET
    camera_crop: Optional[CropBox] = None
    camera_2_crop: Optional[CropBox] = None
    gameplay_crop: Optional[CropBox] = None


class FaceReference(BaseModel):
    """Enrolled face identity embedding used to lock tracking onto a streamer."""
    label: str = "Main Streamer"
    embedding: List[float]
    thumbnail_b64: Optional[str] = None
    source_hint: Optional[str] = None

    @field_validator("embedding")
    @classmethod
    def validate_finite_embedding(cls, val: List[float]) -> List[float]:
        """Reject NaN/Inf values in reference face embeddings."""
        for idx, item in enumerate(val):
            _require_finite(item, f"embedding[{idx}]")
        return val


class ClipRenderOverride(BaseModel):
    """Per-clip layout, crop, tracking, and subtitle overrides for fast re-rendering."""
    layout_mode: Optional[LayoutMode] = None
    tracking_mode: Optional[TrackingMode] = None
    camera_crop: Optional[CropBox] = None
    camera_2_crop: Optional[CropBox] = None
    gameplay_crop: Optional[CropBox] = None
    pip_position: Optional[str] = None
    auto_relocate_webcam: Optional[bool] = None
    scene_adaptive_layout: Optional[bool] = None
    enable_cold_open: Optional[bool] = None
    subtitle_margin_v: Optional[int] = PydanticField(default=None, ge=0, le=1600)
    reference_embeddings: Optional[List[List[float]]] = None
    irl_focus_mode: Optional[IrlFocusMode] = None
    no_face_behavior: Optional[NoFaceBehavior] = None
    multi_cam_behavior: Optional[MultiCamBehavior] = None
    camera_stability: Optional[CameraStability] = None
    subtitle_border_style: Optional[Literal[1, 3]] = None
    subtitle_back_color: Optional[str] = None

    @field_validator("subtitle_back_color")
    @classmethod
    def validate_subtitle_back_color(cls, val: Optional[str]) -> Optional[str]:
        """Ensure optional override ASS back_color is valid."""
        if val is None:
            return None
        return _validate_ass_color(val, "subtitle_back_color")

    @field_validator("reference_embeddings")
    @classmethod
    def validate_finite_reference_embeddings(
        cls, val: Optional[List[List[float]]]
    ) -> Optional[List[List[float]]]:
        """Reject NaN/Inf values in override reference embeddings."""
        if val is None:
            return None
        for ref_idx, emb in enumerate(val):
            for idx, item in enumerate(emb):
                _require_finite(item, f"reference_embeddings[{ref_idx}][{idx}]")
        return val

    @field_validator("layout_mode", mode="before")
    @classmethod
    def normalize_override_layout(cls, val: object) -> object:
        """Map legacy layout names safely onto supported modes."""
        if val == "split_screen_broll":
            return LayoutMode.SPLIT_SCREEN_PRESET
        if val == "vertical_9_16":
            return LayoutMode.FACE_TRACKING_9_16
        return val


class CreatorPreset(BaseModel):
    """Streamer-specific layout, crop, scoring, and style profile."""
    creator_id: str
    name: str
    description: str = ""
    content_type: ContentType = ContentType.LIVE
    platform: PlatformType = PlatformType.YOUTUBE
    layout_mode: LayoutMode = LayoutMode.SPLIT_SCREEN_PRESET
    camera_crop: Optional[CropBox] = None
    camera_2_crop: Optional[CropBox] = None
    gameplay_crop: Optional[CropBox] = None
    subtitle_preset: SubtitlePreset = PydanticField(default_factory=SubtitlePreset)
    niche: str = "gaming"
    focus_prompt: str = ""
    min_virality_score: float = 75.0
    duration_target: Tuple[float, float] = (30.0, 65.0)
    enable_cold_open: bool = True
    cold_open_duration_seconds: float = 2.5
    auto_face_tracking: Optional[bool] = None
    scene_snap_boundaries: bool = True
    tracking_mode: TrackingMode = TrackingMode.LOCK_PRIMARY
    auto_relocate_webcam: bool = True
    scene_adaptive_layout: bool = True
    pip_position: str = "top_right"
    face_references: List[FaceReference] = PydanticField(default_factory=list)
    camera_zones: List[CameraZone] = PydanticField(default_factory=list)
    irl_focus_mode: IrlFocusMode = IrlFocusMode.AUTO
    no_face_behavior: NoFaceBehavior = NoFaceBehavior.HOLD_LAST
    multi_cam_behavior: MultiCamBehavior = MultiCamBehavior.HARD_CUT_SPEAKER
    camera_stability: CameraStability = CameraStability.SMOOTH
    nle_framing_template_id: Optional[str] = None
    profile_version: int = 2

    def should_use_face_tracking(self) -> bool:
        """Return whether dynamic face/speaker tracking should drive cropping."""
        if self.layout_mode == LayoutMode.IRL_LETTERBOX_BLUR:
            return False
        if self.tracking_mode == TrackingMode.STATIC:
            return False
        if self.layout_mode in (LayoutMode.AUTO_ADAPTIVE, LayoutMode.IRL_ADAPTIVE):
            return True
        if self.auto_face_tracking is not None:
            return bool(self.auto_face_tracking)
        if self.layout_mode in (LayoutMode.FACE_TRACKING_9_16, LayoutMode.PIP_OVERLAY) and self.camera_crop is None:
            return True
        return False

    def effective_tracking_mode(self) -> TrackingMode:
        """Resolve effective tracking strategy keeping legacy auto_face_tracking compatible."""
        if not self.should_use_face_tracking():
            return TrackingMode.STATIC
        return self.tracking_mode

    def get_reference_embeddings(self) -> List[List[float]]:
        """Return non-empty enrolled reference face embeddings."""
        return [ref.embedding for ref in self.face_references if ref.embedding]

    @model_validator(mode="after")
    def validate_scoring_and_duration_bounds(self) -> "CreatorPreset":
        """Validate virality score, cold-open, and duration target bounds."""
        _require_finite(self.min_virality_score, "min_virality_score")
        if not (0.0 <= float(self.min_virality_score) <= 100.0):
            raise ValueError(
                f"min_virality_score ({self.min_virality_score}) must be between 0.0 and 100.0"
            )
        min_dur, max_dur = self.duration_target
        _require_finite(min_dur, "duration_target[0]")
        _require_finite(max_dur, "duration_target[1]")
        if not (0.0 < float(min_dur) <= float(max_dur)):
            raise ValueError(
                f"duration_target ({self.duration_target}) must satisfy 0.0 < min <= max"
            )
        _require_finite(self.cold_open_duration_seconds, "cold_open_duration_seconds")
        if float(self.cold_open_duration_seconds) < 0.0:
            raise ValueError(
                f"cold_open_duration_seconds ({self.cold_open_duration_seconds}) must be >= 0.0"
            )
        return self

    @field_validator("pip_position", mode="before")
    @classmethod
    def normalize_pip_position(cls, val: object) -> str:
        """Ensure PiP corner position stays within supported constants."""
        if val in ("top_right", "top_left", "top_center"):
            return str(val)
        return "top_right"

    @field_validator("content_type", mode="before")
    @classmethod
    def normalize_content_type(cls, val: object) -> object:
        """Normalize content_type strings case-insensitively and default empty values to LIVE."""
        if val is None:
            return ContentType.LIVE
        if isinstance(val, ContentType):
            return val
        if isinstance(val, str):
            cleaned = val.strip().lower()
            if not cleaned:
                return ContentType.LIVE
            return cleaned
        return val

    @field_validator("layout_mode", mode="before")
    @classmethod
    def normalize_layout_mode(cls, val: object) -> object:
        """Map legacy layout names safely onto supported modes."""
        if val == "split_screen_broll":
            return LayoutMode.SPLIT_SCREEN_PRESET
        if val == "vertical_9_16":
            return LayoutMode.FACE_TRACKING_9_16
        return val


# ============================================================================
# SQLModel Database Tables
# ============================================================================

class Job(SQLModel, table=True):
    """Master pipeline processing job record."""
    __tablename__: str = "jobs"

    id: str = Field(primary_key=True)
    source_url: str
    platform: PlatformType = Field(default=PlatformType.YOUTUBE)
    creator_preset_id: Optional[str] = Field(default=None)
    status: JobStatus = Field(default=JobStatus.QUEUED)
    retry_count: int = Field(default=0)
    max_retries: int = Field(default=3)
    error_message: Optional[str] = Field(default=None)
    duration_seconds: Optional[float] = Field(default=None)
    audio_path: Optional[str] = Field(default=None)
    signals_path: Optional[str] = Field(default=None)
    transcription_path: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    # Relationships with cascading delete
    clips: List["Clip"] = Relationship(
        back_populates="job",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
    storage_items: List["StorageItem"] = Relationship(
        back_populates="job",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )


class Clip(SQLModel, table=True):
    """Extracted and rendered viral clip record."""
    __tablename__: str = "clips"

    id: str = Field(primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", ondelete="CASCADE", index=True)
    start_time: float
    end_time: float
    virality_score: float
    hook_strength: float = Field(default=0.0)
    title_overlay: Optional[str] = Field(default=None)
    caption_text: Optional[str] = Field(default=None)
    hashtags: str = Field(default="[]")
    raw_segment_path: Optional[str] = Field(default=None)
    rendered_path: Optional[str] = Field(default=None)
    status: ClipStatus = Field(default=ClipStatus.IDENTIFIED)
    file_size_bytes: Optional[int] = Field(default=None)
    cold_open_start: Optional[float] = Field(default=None)
    cold_open_end: Optional[float] = Field(default=None)
    raw_offset: float = Field(default=0.0)
    render_override_json: Optional[str] = Field(default=None)
    render_meta_json: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)

    job: Optional[Job] = Relationship(back_populates="clips")

    def get_hashtags(self) -> List[str]:
        """Parse hashtags JSON string or comma-delimited string into a list."""
        if not self.hashtags:
            return []
        try:
            val = json.loads(self.hashtags)
            if isinstance(val, list):
                return val
        except Exception:
            pass
        return [tag.strip() for tag in self.hashtags.split(",") if tag.strip()]

    def set_hashtags(self, tags: List[str]) -> None:
        """Serialize list of hashtags into JSON string."""
        self.hashtags = json.dumps(tags)

    def get_render_override(self) -> Optional[ClipRenderOverride]:
        """Deserialize per-clip render overrides if configured."""
        if not self.render_override_json:
            return None
        try:
            data = json.loads(self.render_override_json)
            if isinstance(data, dict):
                return ClipRenderOverride.model_validate(data)
        except Exception:
            return None
        return None

    def set_render_override(self, override: Optional[ClipRenderOverride]) -> None:
        """Serialize or clear per-clip render overrides."""
        if override is None:
            self.render_override_json = None
            return
        self.render_override_json = override.model_dump_json(exclude_unset=True)

    def get_render_meta(self) -> Dict[str, Any]:
        """Deserialize render telemetry metadata JSON into a dict."""
        if not self.render_meta_json:
            return {}
        try:
            data = json.loads(self.render_meta_json)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}


class StorageItem(SQLModel, table=True):
    """Tracking entry for all on-disk artifacts associated with a job."""
    __tablename__: str = "storage_items"

    id: str = Field(primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", ondelete="CASCADE", index=True)
    file_path: str = Field(unique=True, index=True)
    item_type: str  # e.g., "temp_audio", "raw_segment", "final_render", "signals_json", etc.
    size_bytes: int = Field(default=0)
    can_delete: bool = Field(default=False)
    created_at: datetime = Field(default_factory=utc_now)

    job: Optional[Job] = Relationship(back_populates="storage_items")
