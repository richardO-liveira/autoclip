"""AutoClip Ingestion Module."""

from src.core.models import AudioMetadata
from src.ingestors.heatmap_extractor import extract_youtube_heatmap
from src.ingestors.ytdlp_ingestor import (
    AudioExtractionError,
    CorruptedAudioError,
    IngestionError,
    RateLimitOrForbiddenError,
    VideoNotFoundError,
    download_audio,
    download_audio_only,
    query_video_metadata,
    verify_extracted_audio,
)

__all__ = [
    "AudioMetadata",
    "extract_youtube_heatmap",
    "query_video_metadata",
    "download_audio_only",
    "download_audio",
    "verify_extracted_audio",
    "IngestionError",
    "VideoNotFoundError",
    "RateLimitOrForbiddenError",
    "AudioExtractionError",
    "CorruptedAudioError",
]
