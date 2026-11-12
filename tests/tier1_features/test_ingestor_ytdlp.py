"""Tier 1: Feature Coverage - Ingestor yt-dlp Tests.

Verifies:
1. Metadata-only query: extracts title, duration, audio formats, and heatmap without writing video frames.
2. Surgical audio extraction: downloads audio-only stream (m4a/opus ~64-128kbps), asserts output exists,
   format is audio-only (0 video streams), file size < 5MB per 5 minutes.
3. Anti-bot client rotation across ['android', 'ios', 'web_creator'] on consecutive HTTP 429/403 errors.
4. Tenacity retries up to 3 times before raising unmasked RateLimitOrForbiddenError.
5. Domain exception propagation (VideoNotFoundError, CorruptedAudioError, AudioExtractionError).
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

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
from tests.validators.shorts_validator import ShortsValidator


def test_ytdlp_metadata_query_without_video_download(tmp_path: Path):
    """Verifies yt-dlp metadata query extracts title, duration, and formats without writing video frames."""
    test_url = "https://www.youtube.com/watch?v=mock_speed_01"

    mock_payload = {
        "id": "mock_speed_vod_01",
        "title": "IShowSpeed Epic Stream Highlight",
        "duration": 600.0,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "formats": [
            {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "tbr": 128},
            {"format_id": "251", "ext": "webm", "vcodec": "none", "acodec": "opus", "tbr": 160},
            {"format_id": "137", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "none", "width": 1920, "height": 1080},
        ],
        "heatmap": [
            {"start_time": 0.0, "end_time": 10.0, "value": 0.12},
            {"start_time": 175.0, "end_time": 185.0, "value": 0.98},
            {"start_time": 500.0, "end_time": 510.0, "value": 0.35},
        ],
    }

    with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
        mock_ydl = MagicMock()
        mock_ydl.extract_info.return_value = mock_payload
        mock_ydl_cls.return_value.__enter__.return_value = mock_ydl

        metadata = query_video_metadata(test_url)

        # Invariants verification
        assert metadata["id"] == "mock_speed_vod_01"
        assert metadata["duration"] == 600.0
        assert "formats" in metadata
        assert len(metadata["formats"]) > 0

        # Ensure audio formats are present
        audio_formats = [f for f in metadata["formats"] if f.get("vcodec") == "none" and f.get("acodec") != "none"]
        assert len(audio_formats) >= 2, "Must contain audio-only formats (m4a, opus)"

        # Verify heatmap presence
        assert "heatmap" in metadata
        assert len(metadata["heatmap"]) > 0
        max_point = max(metadata["heatmap"], key=lambda p: p["value"])
        assert max_point["value"] == 0.98

        # Verify skip_download was passed to yt-dlp
        opts_passed = mock_ydl_cls.call_args[0][0]
        assert opts_passed.get("skip_download") is True

    # Assert no video file was written in tmp_path
    video_files = list(tmp_path.glob("*.mp4")) + list(tmp_path.glob("*.mkv"))
    assert len(video_files) == 0, "Metadata query must not download video frames to disk"


def test_ytdlp_surgical_audio_download(synthetic_stream_path: Path, tmp_path: Path):
    """Verifies audio extraction downloads low-bitrate m4a, asserts format is audio-only and size < 5MB."""
    target_m4a = tmp_path / "extracted_audio.m4a"

    audio_meta = download_audio(str(synthetic_stream_path), target_m4a)

    # Invariants verification
    assert target_m4a.is_file(), "Extracted audio file must exist"
    assert audio_meta.format == "m4a"
    assert audio_meta.sample_rate in (44100, 48000)
    assert audio_meta.channels in (1, 2)
    assert audio_meta.duration_seconds > 0.0

    # Check ffprobe: exactly 0 video streams and 1 audio stream
    validator = ShortsValidator()
    probe = validator.probe_metadata(target_m4a)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]

    assert len(video_streams) == 0, f"Must have 0 video streams, found {len(video_streams)}"
    assert len(audio_streams) == 1, f"Must have 1 audio stream, found {len(audio_streams)}"
    assert audio_streams[0]["codec_name"] == "aac"

    # Size invariant: < 5MB per 5 minutes (~1MB per minute)
    file_size_bytes = target_m4a.stat().st_size
    max_allowed_bytes = int(5 * 1024 * 1024 * (audio_meta.duration_seconds / 300.0 + 0.1))
    assert file_size_bytes < max_allowed_bytes, (
        f"Audio file size {file_size_bytes} exceeded ceiling {max_allowed_bytes}"
    )


def test_ytdlp_client_rotation_on_consecutive_429_errors():
    """Verifies client rotation across ['android', 'ios', 'web_creator'] on consecutive HTTP 429/403 errors."""
    from yt_dlp.utils import DownloadError

    clients_seen = []

    def mock_ydl_init(opts):
        client = opts.get("extractor_args", {}).get("youtube", {}).get("player_client", ["unknown"])[0]
        clients_seen.append(client)
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        if len(clients_seen) < 3:
            mock_instance.extract_info.side_effect = DownloadError("HTTP Error 429: Too Many Requests")
        else:
            mock_instance.extract_info.return_value = {
                "id": "rotated_vod",
                "title": "Rotated Stream Highlight",
                "duration": 120.0,
                "formats": [
                    {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "aac", "tbr": 128},
                    {"format_id": "251", "ext": "webm", "vcodec": "none", "acodec": "opus", "tbr": 160},
                ],
            }
        return mock_instance

    with patch("yt_dlp.YoutubeDL", side_effect=mock_ydl_init):
        meta = query_video_metadata("https://youtube.com/watch?v=rotate_test")
        assert meta["id"] == "rotated_vod"
        assert clients_seen[:3] == ["android", "ios", "web_creator"]


def test_ytdlp_retries_exhausted_raises_rate_limit_error():
    """Verifies Tenacity retries up to 3 times before raising unmasked RateLimitOrForbiddenError."""
    from yt_dlp.utils import DownloadError

    attempt_count = 0

    def mock_ydl_init(opts):
        nonlocal attempt_count
        attempt_count += 1
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.extract_info.side_effect = DownloadError("HTTP Error 429: Too Many Requests")
        return mock_instance

    with patch("yt_dlp.YoutubeDL", side_effect=mock_ydl_init):
        with pytest.raises(RateLimitOrForbiddenError) as exc_info:
            query_video_metadata("https://youtube.com/watch?v=rate_limit_fail")

        assert "HTTP 429" in str(exc_info.value)
        assert attempt_count == 3
        assert isinstance(exc_info.value, IngestionError)


def test_ytdlp_download_audio_client_rotation_on_429(tmp_path: Path):
    """Verifies download_audio_only rotates clients across ['android', 'ios', 'web_creator'] on HTTP 429."""
    from yt_dlp.utils import DownloadError
    out_m4a = tmp_path / "audio_rotate.m4a"

    clients_seen = []

    def mock_ydl_init(opts):
        client = opts.get("extractor_args", {}).get("youtube", {}).get("player_client", ["unknown"])[0]
        clients_seen.append(client)
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance

        if len(clients_seen) < 3:
            mock_instance.download.side_effect = DownloadError("HTTP Error 429: Too Many Requests")
        else:
            def fake_download(urls):
                from tests.fixtures.generate_audio_spikes import generate_audio_spikes
                generate_audio_spikes(out_m4a, profile="pure_silence", format="m4a")
            mock_instance.download.side_effect = fake_download

        return mock_instance

    with patch("yt_dlp.YoutubeDL", side_effect=mock_ydl_init):
        res = download_audio_only("https://youtube.com/watch?v=rotate_audio", out_m4a)
        assert res.is_file()
        assert clients_seen[:3] == ["android", "ios", "web_creator"]


def test_ytdlp_video_not_found_error():
    """Verifies VideoNotFoundError is raised on missing or private videos without masking."""
    from yt_dlp.utils import DownloadError

    with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
        mock_instance = MagicMock()
        mock_instance.extract_info.side_effect = DownloadError(
            "ERROR: Video unavailable. This video has been removed."
        )
        mock_ydl_cls.return_value.__enter__.return_value = mock_instance

        with pytest.raises(VideoNotFoundError) as exc_info:
            query_video_metadata("https://youtube.com/watch?v=missing_video")

        assert "Video not found or unavailable" in str(exc_info.value)
        assert isinstance(exc_info.value, IngestionError)


def test_ytdlp_ingestor_local_file_query(synthetic_stream_path: Path):
    """Verifies query_video_metadata using ffprobe on local media file."""
    meta = query_video_metadata(str(synthetic_stream_path))
    assert meta["duration"] > 0
    assert meta["fps"] == 30.0
    assert meta["resolution"] == "1920x1080"
    assert any(f["ext"] == "m4a" for f in meta["formats"])


def test_verify_extracted_audio_error_conditions(tmp_path: Path, synthetic_stream_path: Path):
    """Verifies verify_extracted_audio raises appropriate exceptions on invalid inputs."""
    # 1. Non-existent file
    with pytest.raises(CorruptedAudioError):
        verify_extracted_audio(tmp_path / "missing.m4a")

    # 2. 0-byte file
    empty_file = tmp_path / "empty.m4a"
    empty_file.touch()
    with pytest.raises(CorruptedAudioError):
        verify_extracted_audio(empty_file)

    # 3. File containing video stream
    with pytest.raises(AudioExtractionError, match="video streams"):
        verify_extracted_audio(synthetic_stream_path)


def test_verify_extracted_audio_size_ceiling_violation(tmp_path: Path, synthetic_stream_path: Path, monkeypatch):
    """Verifies size ceiling violation in verify_extracted_audio raises AudioExtractionError."""
    target_m4a = tmp_path / "oversized.m4a"
    download_audio_only(str(synthetic_stream_path), target_m4a)

    # Monkeypatch stat to simulate an oversized file (> 5MB per 5 minutes)
    orig_stat = target_m4a.stat

    class FakeStat:
        def __init__(self, real_stat):
            self._real = real_stat
            self.st_size = 20 * 1024 * 1024  # 20MB for a 30s stream

        def __getattr__(self, name):
            return getattr(self._real, name)

    monkeypatch.setattr(Path, "stat", lambda self: FakeStat(orig_stat()) if self == target_m4a else orig_stat(self))

    with pytest.raises(AudioExtractionError, match="exceeded ceiling"):
        verify_extracted_audio(target_m4a)


def test_heatmap_extractor_normalization():
    """Verifies extract_youtube_heatmap normalizes disparate markers formats."""
    # Local file / non-http URL returns []
    assert extract_youtube_heatmap("/path/to/local/stream.mp4") == []

    # Various marker payload structures
    mock_meta = {
        "heatmap": [
            {"start_time": 0.0, "end_time": 5.0, "value": 0.15},
            {"startMillis": 10000, "durationMillis": 5000, "intensityScoreNormalized": 0.95},
            {"timestamp": 20.0, "intensity": 1.25},  # should be clamped to 1.0
        ]
    }
    points = extract_youtube_heatmap("https://youtube.com/watch?v=mock", metadata=mock_meta)
    assert len(points) == 3

    # Check key contracts
    for pt in points:
        for k in ("timestamp", "timestamp_sec", "start_time", "end_time", "intensity", "value", "intensity_0_to_1"):
            assert k in pt
        assert 0.0 <= pt["intensity"] <= 1.0

    # Test clamping
    assert points[2]["intensity"] == 1.0
