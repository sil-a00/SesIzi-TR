from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from src.adaptive_processing import (
    SNR_THRESHOLD_DB,
    adaptive_preprocess,
    estimate_noise,
    estimate_noise_from_audio
)


SAMPLE_RATE = 16000


def speech_like_signal(seconds=3, seed=0):
    """Konusmaya benzer sinyal: sesli bolumler ve sessiz araliklar."""

    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE

    tone = 0.3 * np.sin(2 * np.pi * 220 * t)

    # 0.5 sn ses, 0.5 sn sessizlik
    envelope = (np.floor(t * 2) % 2 == 0).astype(np.float64)

    return (tone * envelope).astype(np.float32)


def add_noise(signal, snr_db, seed=0):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal.astype(np.float64) ** 2)

    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = rng.normal(0, np.sqrt(noise_power), len(signal))

    return (signal + noise).astype(np.float32)


def write_wav(tmp_path, name, audio):

    path = tmp_path / name

    sf.write(path, audio, SAMPLE_RATE)

    return path


@pytest.fixture
def clean_audio_path(tmp_path):

    audio = add_noise(speech_like_signal(), snr_db=40)

    return write_wav(tmp_path, "clean.wav", audio)


@pytest.fixture
def noisy_audio_path(tmp_path):

    audio = add_noise(speech_like_signal(), snr_db=0)

    return write_wav(tmp_path, "noisy.wav", audio)


# GURULTU TAHMINI

def test_clean_audio_does_not_need_noise_reduction(clean_audio_path):

    info = estimate_noise(clean_audio_path)

    assert info["estimated_snr_db"] >= SNR_THRESHOLD_DB
    assert info["noise_level"] in ("low", "moderate")
    assert info["recommend_noise_reduction"] is False


def test_noisy_audio_needs_noise_reduction(noisy_audio_path):

    info = estimate_noise(noisy_audio_path)

    assert info["estimated_snr_db"] < SNR_THRESHOLD_DB
    assert info["noise_level"] == "high"
    assert info["recommend_noise_reduction"] is True


def test_estimated_snr_decreases_with_more_noise():

    signal = speech_like_signal()

    snr_values = [
        estimate_noise_from_audio(
            add_noise(signal, snr_db), SAMPLE_RATE
        )["estimated_snr_db"]
        for snr_db in (30, 20, 10, 0)
    ]

    assert snr_values == sorted(snr_values, reverse=True)


def test_silence_is_detected():

    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    info = estimate_noise_from_audio(audio, SAMPLE_RATE)

    assert info["noise_level"] == "silence"
    assert info["recommend_noise_reduction"] is False


def test_very_short_audio_is_unknown():

    audio = np.ones(100, dtype=np.float32)

    info = estimate_noise_from_audio(audio, SAMPLE_RATE)

    assert info["noise_level"] == "unknown"
    assert info["estimated_snr_db"] is None


def test_estimate_noise_returns_python_types(clean_audio_path):

    info = estimate_noise(clean_audio_path)

    assert isinstance(info["estimated_snr_db"], float)
    assert isinstance(info["recommend_noise_reduction"], bool)


# ADAPTIF ON ISLEME

def test_auto_mode_skips_clean_audio(clean_audio_path):

    with patch("src.adaptive_processing.reduce_noise") as mocked:

        audio, sr, decision = adaptive_preprocess(
            clean_audio_path, noise_reduction="auto"
        )

    mocked.assert_not_called()
    assert decision["noise_reduction_applied"] is False
    assert decision["noise_strength"] is None
    assert sr == SAMPLE_RATE


def test_auto_mode_reduces_noisy_audio(noisy_audio_path):

    audio, sr, decision = adaptive_preprocess(
        noisy_audio_path, noise_reduction="auto"
    )

    assert decision["mode"] == "auto"
    assert decision["noise_reduction_applied"] is True
    assert decision["noise_strength"] == 0.75
    assert audio.dtype == np.float32
    assert np.all(np.isfinite(audio))


def test_noise_reduction_lowers_noise_in_silent_parts(noisy_audio_path):

    original, _, _ = adaptive_preprocess(
        noisy_audio_path, noise_reduction=False
    )

    cleaned, _, _ = adaptive_preprocess(
        noisy_audio_path, noise_reduction=True
    )

    # 0.5 - 1.0 sn arasi yalnizca gurultu iceren bolum
    silent = slice(int(0.6 * SAMPLE_RATE), int(0.9 * SAMPLE_RATE))

    original_rms = np.sqrt(np.mean(original[silent] ** 2))
    cleaned_rms = np.sqrt(np.mean(cleaned[silent] ** 2))

    assert cleaned_rms < original_rms


def test_forced_on_reduces_even_clean_audio(clean_audio_path):

    with patch(
        "src.adaptive_processing.reduce_noise",
        side_effect=lambda audio, sr, strength: audio
    ) as mocked:

        _, _, decision = adaptive_preprocess(
            clean_audio_path,
            noise_reduction=True,
            noise_strength=0.5
        )

    mocked.assert_called_once()
    assert mocked.call_args.kwargs["strength"] == 0.5
    assert decision["noise_reduction_applied"] is True


def test_forced_off_keeps_noisy_audio(noisy_audio_path):

    with patch("src.adaptive_processing.reduce_noise") as mocked:

        _, _, decision = adaptive_preprocess(
            noisy_audio_path, noise_reduction=False
        )

    mocked.assert_not_called()
    assert decision["noise_reduction_applied"] is False

    # Gurultu tahmini yine de raporlanir
    assert decision["recommend_noise_reduction"] is True


def test_normalize_option(clean_audio_path):

    audio, _, _ = adaptive_preprocess(
        clean_audio_path,
        noise_reduction=False,
        normalize=True
    )

    assert np.max(np.abs(audio)) == pytest.approx(0.95, abs=1e-3)


def test_invalid_mode_raises(clean_audio_path):

    with pytest.raises(ValueError):
        adaptive_preprocess(
            clean_audio_path, noise_reduction="always"
        )


def test_missing_file_raises(tmp_path):

    with pytest.raises(FileNotFoundError):
        adaptive_preprocess(tmp_path / "yok.wav")
