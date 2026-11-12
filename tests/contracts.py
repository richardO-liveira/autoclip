"""Contract re-exports pointing strictly to production source modules in src/.

This module eliminates false coverage (ALTO-06) by ensuring that any
imports referencing tests.contracts obtain the genuine production
implementations directly from src/, with zero duplication or facade logic.
"""

from src.core.models import (
    PlatformType,
    JobStatus,
    ClipStatus,
    LayoutMode,
    NormalizedSignalPoint,
    SignalsData,
    TranscriptionWord,
    TranscriptionData,
    ClipCandidate,
    ViralClipsResponse,
    CropBox,
    SubtitlePreset,
    CreatorPreset,
    Job,
    Clip,
    StorageItem,
    AudioMetadata,
)

from src.video_engine.renderer import (
    RenderResult,
    apply_deadzone_hysteresis,
    build_corrected_split_filtergraph,
)

from src.llm_engine.chunker import (
    calculate_temporal_iou,
    merge_overlapping_clips,
)

from src.analyzers.audio_analyzer import (
    compute_audio_rms_db,
)

from src.analyzers.signal_fusion import (
    compute_composite_hype_score,
)

# Backward compatibility alias
JobState = JobStatus

__all__ = [
    "PlatformType",
    "JobStatus",
    "ClipStatus",
    "LayoutMode",
    "NormalizedSignalPoint",
    "SignalsData",
    "TranscriptionWord",
    "TranscriptionData",
    "ClipCandidate",
    "ViralClipsResponse",
    "CropBox",
    "SubtitlePreset",
    "CreatorPreset",
    "Job",
    "Clip",
    "StorageItem",
    "AudioMetadata",
    "RenderResult",
    "apply_deadzone_hysteresis",
    "build_corrected_split_filtergraph",
    "calculate_temporal_iou",
    "merge_overlapping_clips",
    "compute_audio_rms_db",
    "compute_composite_hype_score",
    "JobState",
]
