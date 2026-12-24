
import numpy as np
import soundfile as sf
import pytest

from src.audio_processing import (
    get_audio_info,
    load_audio,
    normalize_audio,
    preprocess_audio,
    save_audio
)


@pytest.fixture
def sample_audio(tmp_path):
    sample_rate = 44100
    duration = 2

    t = np.arange(
        sample_rate * duration
    ) / sample_rate

    audio = 0.2 * np.sin(
        2 * np.pi * 440 * t
    )

    stereo_audio = np.column_stack(
        (audio, audio)
    )

    path = tmp_path / "test_stereo.wav"

    sf.write(
        path,
        stereo_audio,
        sample_rate
    )

    return path


def test_audio_metadata(sample_audio):
    info = get_audio_info(sample_audio)

    assert info["sample_rate"] == 44100
    assert info["channels"] == 2
    assert info["duration"] == pytest.approx(2.0)


def test_resampling(sample_audio):
    audio, sample_rate = load_audio(sample_audio)

    assert sample_rate == 16000


def test_mono_conversion(sample_audio):
    audio, sample_rate = load_audio(sample_audio)

    assert audio.ndim == 1


def test_duration_preservation(sample_audio):
    audio, sample_rate = load_audio(sample_audio)

    duration = len(audio) / sample_rate

    assert duration == pytest.approx(
        2.0, abs=0.01
    )


def test_normalization():
    audio = np.array(
        [-0.2, 0.1, 0.2],
        dtype=np.float32
    )

    result = normalize_audio(audio)

    assert np.max(
        np.abs(result)
    ) == pytest.approx(0.95)


def test_silent_audio_normalization():
    audio = np.zeros(
        16000,
        dtype=np.float32
    )

    result = normalize_audio(audio)

    assert np.all(result == 0)
    assert np.all(np.isfinite(result))


def test_preprocessing(sample_audio):
    audio, sample_rate = preprocess_audio(
        sample_audio,
        normalize=True
    )

    assert sample_rate == 16000
    assert audio.ndim == 1
    assert np.max(
        np.abs(audio)
    ) == pytest.approx(0.95)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_audio("nonexistent.wav")


def test_save_audio(tmp_path):
    audio = np.zeros(
        16000,
        dtype=np.float32
    )

    output = tmp_path / "output.wav"

    save_audio(audio, 16000, output)

    assert output.is_file()

    info = sf.info(output)

    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.frames == 16000


def test_invalid_audio(tmp_path):
    invalid_file = tmp_path / "invalid.wav"

    invalid_file.write_text("Not an audio file")

    with pytest.raises(Exception):
        load_audio(invalid_file)




import numpy as np
import pytest

from src.audio_processing import reduce_noise


def test_noise_reduction_length():
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.05, 16000).astype(np.float32)

    cleaned = reduce_noise(audio, 16000)

    assert len(cleaned) == len(audio)


def test_noise_reduction_finite():
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.05, 16000).astype(np.float32)

    cleaned = reduce_noise(audio, 16000)

    assert np.all(np.isfinite(cleaned))


def test_noise_reduction_silence():
    audio = np.zeros(16000, dtype=np.float32)

    cleaned = reduce_noise(audio, 16000)

    assert np.all(cleaned == 0)


def test_noise_reduction_dtype():
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.05, 16000).astype(np.float32)

    cleaned = reduce_noise(audio, 16000)

    assert cleaned.dtype == np.float32


def test_noise_reduction_invalid_strength():
    audio = np.zeros(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        reduce_noise(audio, 16000, strength=1.5)
