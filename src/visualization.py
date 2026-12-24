
from io import BytesIO
from pathlib import Path

import numpy as np
import matplotlib

# Sunucu ve test ortamlarinda pencere acmadan cizim yapilir
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import librosa
import librosa.display

from src.audio_processing import load_audio


# Tam eslesmeler ve yaklasik eslesmeler farkli renkte gosterilir
MATCH_COLORS = {
    "waveform": {"exact": "green", "fuzzy": "orange"},
    "spectrogram": {"exact": "cyan", "fuzzy": "yellow"}
}


def _draw_matches(ax, matches, colors, alpha, text_color=None):

    for match in matches or []:

        match_type = (
            "fuzzy"
            if match.get("match_type") == "fuzzy"
            else "exact"
        )

        ax.axvspan(
            match["start"],
            match["end"],
            color=colors[match_type],
            alpha=alpha
        )

        ax.text(
            (match["start"] + match["end"]) / 2,
            0.95,
            match["keyword"],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color=text_color,
            fontsize=9
        )


def create_waveform_from_audio(
    audio,
    sample_rate,
    matches=None,
    title="Ses Dalga Formu (Waveform)"
):

    time_axis = np.arange(len(audio)) / sample_rate

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        time_axis,
        audio,
        color="royalblue",
        linewidth=0.6
    )

    _draw_matches(
        ax,
        matches,
        MATCH_COLORS["waveform"],
        alpha=0.25
    )

    ax.set_title(title)
    ax.set_xlabel("Zaman (saniye)")
    ax.set_ylabel("Genlik")
    ax.set_xlim(0, len(audio) / sample_rate)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


def create_waveform(audio_path, matches=None):

    audio, sample_rate = load_audio(audio_path)

    return create_waveform_from_audio(
        audio, sample_rate, matches
    )


def save_waveform(audio_path, output_path, matches=None):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig = create_waveform(audio_path, matches)

    try:
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)

    return output_path


def create_spectrogram_from_audio(
    audio,
    sample_rate,
    matches=None,
    title="Ses Spektrogramı (STFT)"
):

    stft = librosa.stft(
        audio,
        n_fft=512,
        hop_length=128
    )

    magnitude = np.abs(stft)

    spectrogram_db = librosa.amplitude_to_db(
        magnitude,
        ref=np.max
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    image = librosa.display.specshow(
        spectrogram_db,
        sr=sample_rate,
        hop_length=128,
        x_axis="time",
        y_axis="linear",
        cmap="magma",
        ax=ax
    )

    fig.colorbar(
        image,
        ax=ax,
        format="%+2.0f dB",
        label="Göreli genlik (dB)"
    )

    _draw_matches(
        ax,
        matches,
        MATCH_COLORS["spectrogram"],
        alpha=0.20,
        text_color="white"
    )

    ax.set_title(title)
    ax.set_xlabel("Zaman (saniye)")
    ax.set_ylabel("Frekans (Hz)")
    ax.set_xlim(0, len(audio) / sample_rate)

    fig.tight_layout()

    return fig


def create_spectrogram(audio_path, matches=None):

    audio, sample_rate = load_audio(audio_path)

    return create_spectrogram_from_audio(
        audio, sample_rate, matches
    )


def save_spectrogram(
    audio_path,
    output_path,
    matches=None
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig = create_spectrogram(
        audio_path,
        matches
    )

    try:
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)

    return output_path


def figure_to_png(fig, dpi=110):
    """Grafigi PNG baytlarina cevirir ve kapatir (arayuz icin)."""

    buffer = BytesIO()

    try:
        fig.savefig(buffer, format="png", dpi=dpi)
    finally:
        plt.close(fig)

    return buffer.getvalue()
