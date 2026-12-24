"""Uctan uca akis testleri.

Yalnizca Whisper modeli sahte; ses yukleme, gurultu tahmini,
gurultu azaltma, transkripsiyon akisi, kelime arama, karsilastirma
ve Streamlit arayuzu gercek kodla calisir.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

from src.comparison import compare_analyses
from src.keyword_search import search_keywords, search_fuzzy
from src.transcription import analyze_audio


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_RATE = 16000


def make_audio(snr_db):
    """Sesli/sessiz bolumleri olan, istenen SNR'da gurultulu sinyal."""

    rng = np.random.default_rng(0)

    t = np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE

    signal = 0.3 * np.sin(2 * np.pi * 220 * t)
    signal *= (np.floor(t * 2) % 2 == 0)

    power = np.mean(signal ** 2)

    noise = rng.normal(
        0, np.sqrt(power / 10 ** (snr_db / 10)), len(t)
    )

    return (signal + noise).astype(np.float32)


@pytest.fixture
def clean_wav(tmp_path):

    path = tmp_path / "clean.wav"
    sf.write(path, make_audio(40), SAMPLE_RATE)

    return path


@pytest.fixture
def noisy_wav(tmp_path):

    path = tmp_path / "noisy.wav"
    sf.write(path, make_audio(0), SAMPLE_RATE)

    return path


def segment(text, words):

    return SimpleNamespace(
        text=text,
        words=[
            SimpleNamespace(
                word=" " + word,
                start=start,
                end=start + 0.4,
                probability=0.9
            )
            for word, start in words
        ]
    )


NOISY_SEGMENT = segment(
    "Bugün çuklu ortam dersinde",
    [("Bugün", 0.0), ("çuklu", 0.5), ("ortam", 1.0), ("dersinde", 1.5)]
)

CLEAN_SEGMENT = segment(
    "Bugün çoklu ortam dersinde bilgisayar",
    [
        ("Bugün", 0.0), ("çoklu", 0.5), ("ortam", 1.0),
        ("dersinde", 1.5), ("bilgisayar", 2.0)
    ]
)


class FakeWhisper:
    """Whisper yerine gecer; aldigi sesi kaydeder.

    Gurultu azaltilmis ses gelirse 'temiz', aksi halde 'gurultulu'
    transkripsiyon dondurur. Boylece akisin dogru sesi modele
    ilettigi dogrulanir.
    """

    def __init__(self, raw_audio):

        self.raw_audio = raw_audio
        self.received = []

    def transcribe(self, audio, **kwargs):

        self.received.append(audio)

        n = min(len(audio), len(self.raw_audio))

        is_raw = np.allclose(audio[:n], self.raw_audio[:n], atol=1e-4)

        chosen = NOISY_SEGMENT if is_raw else CLEAN_SEGMENT

        return [chosen], SimpleNamespace(language="tr")


@pytest.fixture
def fake_whisper(noisy_wav):

    from src.audio_processing import load_audio

    raw_audio, _ = load_audio(noisy_wav)

    model = FakeWhisper(raw_audio)

    with patch("src.transcription.load_model", return_value=model):
        yield model


# MODUL AKISI

def test_auto_mode_reduces_noise_before_whisper(noisy_wav, fake_whisper):

    result = analyze_audio(noisy_wav, noise_reduction="auto")

    assert result["noise"]["recommend_noise_reduction"] is True
    assert result["noise"]["noise_reduction_applied"] is True

    # Whisper'a giden ses ham sesten farkli olmali
    received = fake_whisper.received[0]
    assert not np.allclose(
        received, fake_whisper.raw_audio, atol=1e-4
    )

    output = search_keywords(result["words"], "bilgisayar, çoklu ortam")

    assert output["missing_keywords"] == []


def test_off_mode_sends_raw_audio(noisy_wav, fake_whisper):

    result = analyze_audio(noisy_wav, noise_reduction=False)

    assert result["noise"]["noise_reduction_applied"] is False
    assert np.allclose(
        fake_whisper.received[0], fake_whisper.raw_audio, atol=1e-4
    )

    output = search_keywords(result["words"], "bilgisayar, çoklu ortam")

    assert set(output["missing_keywords"]) == {
        "bilgisayar", "çoklu ortam"
    }

    fuzzy = search_fuzzy(result["words"], "çoklu ortam")

    assert fuzzy and fuzzy[0]["matched_word"] == "çuklu ortam"


def test_auto_mode_keeps_clean_audio(clean_wav):

    from src.audio_processing import load_audio

    raw_audio, _ = load_audio(clean_wav)

    model = FakeWhisper(raw_audio)

    with patch("src.transcription.load_model", return_value=model):

        result = analyze_audio(clean_wav, noise_reduction="auto")

    assert result["noise"]["noise_reduction_applied"] is False
    assert np.allclose(model.received[0], raw_audio, atol=1e-4)


def test_full_comparison_pipeline(noisy_wav, fake_whisper):

    result = compare_analyses(
        noisy_wav,
        "bilgisayar, çoklu ortam, yapay zeka",
        language="tr"
    )

    assert len(fake_whisper.received) == 2
    assert result["better"] == "processed"

    rows = {row["keyword"]: row for row in result["keywords"]}

    assert rows["bilgisayar"]["change"] == "improved"
    assert rows["çoklu ortam"]["change"] == "improved"
    assert rows["yapay zeka"]["change"] == "same"


# ARAYUZ AKISI

def click(app, label):

    [
        button for button in app.button
        if button.label == label
    ][0].click()
    app.run()


def test_app_end_to_end_with_real_audio_processing(
    noisy_wav, fake_whisper
):

    app = AppTest.from_file(
        str(PROJECT_ROOT / "app.py"), default_timeout=60
    )
    app.run()

    app.file_uploader[0].set_value(
        ("noisy.wav", noisy_wav.read_bytes(), "audio/wav")
    )
    app.run()

    click(app, "Sesi Analiz Et")

    assert not app.exception
    assert [error.value for error in app.error] == []

    metrics = {metric.label: metric.value for metric in app.metric}

    # Her iki ses modele gitmeli; esit guvenle orijinal korunur.
    assert metrics["Gürültü azaltma"] == "Uygulanmadı"
    assert metrics["Gürültü seviyesi"] == "Yüksek"
    assert len(fake_whisper.received) == 2
    assert np.allclose(fake_whisper.received[0], fake_whisper.raw_audio, atol=1e-4)
    assert not np.allclose(fake_whisper.received[1], fake_whisper.raw_audio, atol=1e-4)

    original, processed = app.session_state["auto_pair"]
    decision = app.session_state["auto_decision"]
    assert decision["selected"] == "original"
    assert decision["original_confidence"] == pytest.approx(0.9)
    assert decision["processed_confidence"] == pytest.approx(0.9)
    assert decision["agreement"] == pytest.approx(0.6)
    assert original["noise"]["noise_reduction_applied"] is False
    assert processed["noise"]["noise_reduction_applied"] is True
    assert app.session_state["analysis"]["words"] == original["words"]

    app.text_input[0].input("bilgisayar, çoklu ortam")
    click(app, "Kelimeleri Ara")

    assert not app.exception
    assert [error.value for error in app.error] == []
    assert app.session_state["search_output"]["missing_keywords"] == ["bilgisayar"]
    assert app.session_state["search_output"]["results"][0]["keyword"] == "çoklu ortam"
    assert app.session_state["search_output"]["results"][0]["source"] == "processed"
    assert not app.session_state["fuzzy_results"]

    # Karsilastirma otomatik; tekrar model calistirilmamali.
    assert app.session_state["comparison"] is not None
    assert len(fake_whisper.received) == 2
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Orijinal: bulunan kelime"] == "1/2"
    assert metrics["İşlenmiş: bulunan kelime"] == "2/2"
    assert metrics["Arama özeti tercihi"] == "İşlenmiş ses"

    app.text_input[0].input("dersinde")
    click(app, "Kelimeleri Ara")
    assert not app.exception
    assert len(fake_whisper.received) == 2
    assert app.session_state["search_output"]["missing_keywords"] == []
