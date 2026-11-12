"""Test fixtures and synthetic generators for AutoClip."""
from tests.fixtures.generate_synthetic_stream import generate_synthetic_stream
from tests.fixtures.generate_audio_spikes import generate_audio_spikes, generate_calibrated_wav
from tests.fixtures.generate_facecam_mock import generate_facecam_mock_video, get_facecam_mock_trajectory
from tests.fixtures.mock_data import export_all_static_fixtures

__all__ = [
    "generate_synthetic_stream",
    "generate_audio_spikes",
    "generate_calibrated_wav",
    "generate_facecam_mock_video",
    "get_facecam_mock_trajectory",
    "export_all_static_fixtures",
]
