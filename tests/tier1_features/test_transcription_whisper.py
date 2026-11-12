"""Tier 1: Feature Coverage - Whisper Transcription Tests.

Verifies:
1. faster-whisper INT8 CPU configuration: enforces device='cpu', compute_type='int8', cpu_threads=2.
2. Word timestamp emission: output words contain valid monotonic timestamps (start <= end)
   and confidence probabilities in [0.0, 1.0].
"""

import pytest
from src.core.models import TranscriptionData, TranscriptionWord


class WhisperConfig:
    """Contract configuration parameters for faster-whisper on 2 vCPUs."""
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 2,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads

    def validate_constraints(self) -> None:
        """Enforces execution constraints for cloud VM (Debian 12, 2 vCPU Intel Sapphire Rapids, no GPU)."""
        if self.device != "cpu":
            raise ValueError(f"device must be 'cpu' on CPU-only VM, got '{self.device}'")
        if self.compute_type != "int8":
            raise ValueError(f"compute_type must be 'int8' for AVX-512 VNNI acceleration, got '{self.compute_type}'")
        if self.cpu_threads > 2:
            raise ValueError(f"cpu_threads must not exceed 2 to prevent CPU starvation, got {self.cpu_threads}")


def test_faster_whisper_int8_cpu_config():
    """Asserts initialization enforces device='cpu', compute_type='int8', cpu_threads=2."""
    cfg = WhisperConfig(
        model_size="base.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
    )
    cfg.validate_constraints()

    assert cfg.device == "cpu"
    assert cfg.compute_type == "int8"
    assert cfg.cpu_threads == 2

    # Verify invalid configurations raise errors
    with pytest.raises(ValueError, match="device must be 'cpu'"):
        WhisperConfig(device="cuda").validate_constraints()

    with pytest.raises(ValueError, match="compute_type must be 'int8'"):
        WhisperConfig(compute_type="float16").validate_constraints()

    with pytest.raises(ValueError, match="cpu_threads must not exceed 2"):
        WhisperConfig(cpu_threads=8).validate_constraints()


def test_whisper_word_timestamp_emission(mock_transcription: TranscriptionData):
    """Asserts output words contain valid monotonic timestamps (word.start <= word.end) and probabilities in [0.0, 1.0]."""
    assert mock_transcription.duration_seconds > 0.0
    assert len(mock_transcription.words) > 0

    previous_end = 0.0
    for word in mock_transcription.words:
        # Validate data types
        assert isinstance(word.word, str)
        assert len(word.word.strip()) > 0

        # Monotonic timestamp assertions
        assert word.start >= 0.0, f"Negative start timestamp {word.start} for word '{word.word}'"
        assert word.end >= word.start, f"End {word.end} before start {word.start} for word '{word.word}'"
        assert word.duration >= 0.0, f"Negative duration for word '{word.word}'"

        # Probability assertions
        assert 0.0 <= word.probability <= 1.0, f"Confidence probability out of bounds: {word.probability}"

        # Temporal sequence ordering (words should be forward moving)
        assert word.start >= previous_end - 0.20, (
            f"Severe backward timestamp jump: word '{word.word}' start {word.start} vs prev end {previous_end}"
        )
        previous_end = word.end

    # Test full text concatenation helper
    full_text = mock_transcription.full_text()
    assert "SIUUU" in full_text
    assert "RONALDO" in full_text
    assert "CHAT" in full_text
