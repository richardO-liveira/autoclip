"""Core data models and database entities for AutoClip."""

from datetime import datetime, timezone
from enum import Enum
import json
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field as PydanticField, model_validator
from sqlmodel import Field, Relationship, SQLModel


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
    SPLIT_SCREEN_BROLL = "split_screen_broll"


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
    chat_density: float = 0.0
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
        """Verify that end timestamp is greater than or equal to start timestamp."""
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
    """A viral clip candidate identified by signal fusion or LLM scoring."""
    clip_id: str
    start_time: float
    end_time: float
    cold_open_start: Optional[float] = None
    cold_open_end: Optional[float] = None
    virality_score: float
    hook_strength: float = 0.0
    suggested_title_overlay: str
    caption_text: str
    hashtags: List[str] = PydanticField(default_factory=list)
    reasoning: str = ""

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


class CropBox(BaseModel):
    """Bounding box for video crop regions."""
    x: int
    y: int
    width: int
    height: int

    @model_validator(mode="after")
    def enforce_even_dimensions(self) -> "CropBox":
        """Ensure dimensions and coordinates are even for YUV420p subsampling compliance."""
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
    font_size: int = 54
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    outline_color: str = "&H00000000"
    outline_width: int = 4
    shadow_depth: int = 2
    alignment: int = 2
    margin_v: int = 280
    words_per_line: int = 3
    uppercase: bool = True


class CreatorPreset(BaseModel):
    """Streamer-specific layout, crop, scoring, and style profile."""
    creator_id: str
    name: str
    platform: PlatformType = PlatformType.YOUTUBE
    layout_mode: LayoutMode = LayoutMode.SPLIT_SCREEN_PRESET
    camera_crop: Optional[CropBox] = None
    gameplay_crop: Optional[CropBox] = None
    subtitle_preset: SubtitlePreset = PydanticField(default_factory=SubtitlePreset)
    niche: str = "gaming"
    focus_prompt: str = ""
    min_virality_score: float = 75.0
    duration_target: Tuple[float, float] = (30.0, 65.0)
    enable_cold_open: bool = True
    cold_open_duration_seconds: float = 2.5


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
