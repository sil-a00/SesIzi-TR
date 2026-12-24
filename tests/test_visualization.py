
import numpy as np
import soundfile as sf
import pytest
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.visualization import (
    create_waveform,
    save_waveform,
    create_spectrogram,
    save_spectrogram
)


@pytest.fixture
def sample_audio(tmp_path):

    sample_rate = 16000

    t = np.arange(sample_rate * 2) / sample_rate

    audio = 0.1 * np.sin(2 * np.pi * 440 * t)

    path = tmp_path / "test_audio.wav"

    sf.write(path, audio, sample_rate)

    return path


MATCHES = [
    {
        "keyword": "bilgisayar",
        "start": 0.5,
        "end": 1.0
    }
]


def test_create_waveform(sample_audio):

    fig = create_waveform(sample_audio)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_waveform_duration(sample_audio):

    fig = create_waveform(sample_audio)

    assert fig.axes[0].get_xlim() == pytest.approx(
        (0, 2)
    )

    plt.close(fig)


def test_waveform_keywords(sample_audio):

    fig = create_waveform(sample_audio, MATCHES)

    ax = fig.axes[0]

    assert len(ax.patches) == 1

    assert any(
        text.get_text() == "bilgisayar"
        for text in ax.texts
    )

    plt.close(fig)


def test_save_waveform(sample_audio, tmp_path):

    output = tmp_path / "waveform.png"

    save_waveform(sample_audio, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_create_spectrogram(sample_audio):

    fig = create_spectrogram(sample_audio)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_spectrogram_duration(sample_audio):

    fig = create_spectrogram(sample_audio)

    assert fig.axes[0].get_xlim() == pytest.approx(
        (0, 2)
    )

    plt.close(fig)


def test_spectrogram_frequency(sample_audio):

    fig = create_spectrogram(sample_audio)

    assert fig.axes[0].get_ylim()[1] == pytest.approx(
        8000, abs=20
    )

    plt.close(fig)


def test_spectrogram_keywords(sample_audio):

    fig = create_spectrogram(
        sample_audio,
        MATCHES
    )

    ax = fig.axes[0]

    assert len(ax.patches) == 1

    assert any(
        text.get_text() == "bilgisayar"
        for text in ax.texts
    )

    plt.close(fig)


def test_save_spectrogram(sample_audio, tmp_path):

    output = tmp_path / "spectrogram.png"

    save_spectrogram(sample_audio, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_missing_audio(tmp_path):

    with pytest.raises(FileNotFoundError):

        create_waveform(
            tmp_path / "missing.wav"
        )
