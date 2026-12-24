
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from src.transcription import (
    analyze_audio,
    transcribe_audio,
    load_model
)


@pytest.fixture
def sample_audio(tmp_path):

    sr = 16000
    t = np.arange(sr * 2) / sr

    audio = 0.1 * np.sin(2 * np.pi * 440 * t)

    path = tmp_path / "test_audio.wav"

    sf.write(path, audio, sr)

    return path


@pytest.fixture
def mock_model():

    words = [
        SimpleNamespace(
            word=" Merhaba",
            start=0.1,
            end=0.5,
            probability=0.98
        ),
        SimpleNamespace(
            word=" bilgisayar",
            start=0.6,
            end=1.2,
            probability=0.95
        )
    ]

    segment = SimpleNamespace(
        text="Merhaba bilgisayar",
        words=words
    )

    info = SimpleNamespace(language="tr")

    with patch("src.transcription.load_model") as model:

        model.return_value.transcribe.return_value = (
            [segment],
            info
        )

        yield model.return_value


def test_vad_is_on_by_default(sample_audio, mock_model):

    analyze_audio(sample_audio)

    assert mock_model.transcribe.call_args.kwargs["vad_filter"] is True


def test_vad_can_be_turned_off(sample_audio, mock_model):

    analyze_audio(sample_audio, vad_filter=False)

    assert mock_model.transcribe.call_args.kwargs["vad_filter"] is False


def test_analysis_structure(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    assert "words" in result
    assert "text" in result
    assert "metadata" in result
    assert "performance" in result


def test_word_count(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    assert len(result["words"]) == 2
    assert result["metadata"]["word_count"] == 2


def test_transcription_text(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    assert result["text"].strip() == "Merhaba bilgisayar"


def test_word_timestamps(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    word = result["words"][1]

    assert word["start"] == pytest.approx(0.6)
    assert word["end"] == pytest.approx(1.2)


def test_confidence_range(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    for word in result["words"]:

        assert 0 <= word["confidence"] <= 1


def test_timestamp_order(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    duration = result["metadata"]["audio_duration"]

    for word in result["words"]:

        assert 0 <= word["start"] <= word["end"] <= duration


def test_audio_metadata(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    metadata = result["metadata"]

    assert metadata["sample_rate"] == 16000
    assert metadata["audio_duration"] == pytest.approx(2)
    assert metadata["language"] == "tr"


def test_performance_metrics(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    performance = result["performance"]

    assert performance["inference_time"] >= 0
    assert performance["total_time"] >= 0
    assert performance["rtf"] >= 0


def test_transcribe_audio_wrapper(sample_audio, mock_model):

    words = transcribe_audio(sample_audio)

    assert isinstance(words, list)
    assert len(words) == 2


def test_missing_audio(tmp_path):

    with pytest.raises(FileNotFoundError):

        analyze_audio(tmp_path / "missing.wav")


def test_invalid_model():

    with pytest.raises(ValueError):

        load_model("invalid_model")


def test_silent_audio(tmp_path, mock_model):

    path = tmp_path / "silence.wav"

    sf.write(
        path,
        np.zeros(16000, dtype=np.float32),
        16000
    )

    result = analyze_audio(path)

    assert result["words"] == []
    assert result["metadata"]["word_count"] == 0

    mock_model.transcribe.assert_not_called()


def test_noise_decision_is_reported(sample_audio, mock_model):

    result = analyze_audio(sample_audio)

    noise = result["noise"]

    assert noise["mode"] is False
    assert noise["noise_reduction_applied"] is False
    assert "estimated_snr_db" in noise
    assert "noise_level" in noise


def test_noise_reduction_mode_is_passed(sample_audio, mock_model):

    with patch(
        "src.adaptive_processing.reduce_noise",
        side_effect=lambda audio, sr, strength: audio
    ) as mocked:

        result = analyze_audio(
            sample_audio,
            noise_reduction=True,
            noise_strength=0.6
        )

    mocked.assert_called_once()
    assert result["noise"]["noise_reduction_applied"] is True
    assert result["noise"]["noise_strength"] == 0.6
