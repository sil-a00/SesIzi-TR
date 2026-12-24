import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

APP_PATH = str(PROJECT_ROOT / "app.py")

MOCK_WORDS = json.loads(
    (PROJECT_ROOT / "data" / "mock_data.json").read_text(
        encoding="utf-8"
    )
)


def fake_analysis(words=None, noise_reduction="auto", applied=False):

    words = MOCK_WORDS if words is None else words

    return {
        "noise": {
            "mode": noise_reduction,
            "noise_reduction_applied": applied,
            "noise_strength": 0.75 if applied else None,
            "estimated_snr_db": 32.5,
            "noise_level": "low",
            "recommend_noise_reduction": False
        },
        "words": words,
        "text": " ".join(item["word"] for item in words),
        "metadata": {
            "model": "small",
            "language": "tr",
            "audio_duration": 12.0,
            "sample_rate": 16000,
            "word_count": len(words),
            "vad_filter": True,
            "normalize": False
        },
        "performance": {
            "model_loading_time": 0.1,
            "inference_time": 1.5,
            "total_time": 1.6,
            "rtf": 0.125,
            "ram_before_mb": 100.0,
            "ram_after_mb": 120.0,
            "ram_difference_mb": 20.0
        }
    }


@pytest.fixture
def mock_analyze():

    with patch(
        "src.transcription.analyze_audio",
        return_value=fake_analysis()
    ) as mocked:
        yield mocked


def new_app():

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()

    return app


def wav_bytes(seconds=12.0, frequency=440):

    sample_rate = 16000

    t = np.arange(int(sample_rate * seconds)) / sample_rate

    buffer = io.BytesIO()

    sf.write(
        buffer,
        0.1 * np.sin(2 * np.pi * frequency * t),
        sample_rate,
        format="WAV"
    )

    return buffer.getvalue()


def upload(app, name="test.wav", content=None):

    if content is None:
        content = wav_bytes()

    app.file_uploader[0].set_value(
        (name, content, "audio/wav")
    )
    app.run()


def analyze(app):

    [
        button for button in app.button
        if button.label == "Sesi Analiz Et"
    ][0].click()
    app.run()


def search(app, query):

    app.text_input[0].input(query)
    [
        button for button in app.button
        if button.label == "Kelimeleri Ara"
    ][0].click()
    app.run()


def metric_value(app, label):

    return [
        metric.value for metric in app.metric
        if metric.label == label
    ][0]


def test_initial_state_without_file():

    app = new_app()

    assert not app.exception
    assert "Henüz ses dosyası yüklenmedi." in [
        info.value for info in app.info
    ]


def test_upload_shows_file_info_and_asks_for_analysis(mock_analyze):

    app = new_app()
    upload(app)

    assert not app.exception
    assert metric_value(app, "Dosya adı") == "test.wav"
    assert "Kelime aramak için önce sesi analiz edin." in [
        info.value for info in app.info
    ]
    mock_analyze.assert_not_called()


def test_analysis_shows_metrics(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)

    assert not app.exception
    mock_analyze.assert_called_once()
    assert app.success[0].value == "Ses analizi tamamlandı."
    assert metric_value(app, "Algılanan kelime") == str(
        len(MOCK_WORDS)
    )
    assert metric_value(app, "Ses süresi") == "12.00 sn"


def test_exact_search_shows_results_table(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)
    search(app, "bilgisayar")

    assert not app.exception
    assert metric_value(app, "Tam eşleşme") != "0"

    table = app.dataframe[0].value
    assert "Kelime" in table.columns
    assert "Başlangıç (sn)" in table.columns
    assert "bilgisayar" in set(table["Kelime"])


def test_missing_keyword_is_reported(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)
    search(app, "olmayankelimexyz")

    assert not app.exception
    assert any(
        "olmayankelimexyz" in warning.value
        for warning in app.warning
    )


def test_empty_query_shows_warning(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)
    search(app, "   ")

    assert "Lütfen en az bir kelime girin." in [
        warning.value for warning in app.warning
    ]


def test_new_file_clears_previous_results(mock_analyze):

    app = new_app()
    upload(app, name="first.wav", content=wav_bytes(frequency=440))
    analyze(app)
    search(app, "bilgisayar")

    assert app.session_state["search_output"] is not None

    upload(app, name="second.wav", content=wav_bytes(frequency=880))

    assert not app.exception
    assert app.session_state["analysis"] is None
    assert app.session_state["search_output"] is None
    assert "Kelime aramak için önce sesi analiz edin." in [
        info.value for info in app.info
    ]


def test_analysis_error_is_shown():

    with patch(
        "src.transcription.analyze_audio",
        side_effect=RuntimeError("bozuk dosya")
    ):
        app = new_app()
        upload(app)
        analyze(app)

    assert not app.exception
    assert any(
        "bozuk dosya" in error.value
        for error in app.error
    )
    assert app.session_state["analysis"] is None


def test_no_words_detected_shows_warning():

    with patch(
        "src.transcription.analyze_audio",
        return_value=fake_analysis(words=[])
    ):
        app = new_app()
        upload(app)
        analyze(app)

    assert not app.exception
    assert "Ses dosyasında kelime algılanamadı." in [
        warning.value for warning in app.warning
    ]


# GURULTU AZALTMA VE KARSILASTIRMA

def test_noise_info_is_shown(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)

    assert not app.exception
    assert metric_value(app, "Tahmini SNR") == "32.5 dB"
    assert metric_value(app, "Gürültü seviyesi") == "Düşük"
    assert metric_value(app, "Gürültü azaltma") == "Uygulanmadı"


def test_default_noise_mode_is_auto(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)

    kwargs = mock_analyze.call_args.kwargs

    assert kwargs["noise_reduction"] is False
    assert kwargs["noise_strength"] == 0.75


def test_selected_noise_mode_is_passed(mock_analyze):

    app = new_app()
    app.sidebar.radio[0].set_value("Açık")
    upload(app)
    analyze(app)

    assert mock_analyze.call_args.kwargs["noise_reduction"] is True


def test_changing_noise_setting_requires_new_analysis(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)

    assert app.session_state["analysis"] is not None

    app.sidebar.radio[0].set_value("Kapalı")
    app.run()

    assert not app.exception
    assert app.session_state["analysis"] is None
    assert any(
        "ayarları değişti" in warning.value
        for warning in app.warning
    )


def click(app, label):

    [
        button for button in app.button
        if button.label == label
    ][0].click()
    app.run()


def test_comparison_runs_other_mode():

    original = fake_analysis(applied=False)

    processed_words = MOCK_WORDS + [
        {"word": "ek", "start": 50.0, "end": 50.5, "confidence": 0.9}
    ]
    processed = fake_analysis(words=processed_words, applied=True)

    with patch(
        "src.transcription.analyze_audio",
        side_effect=[original, processed]
    ) as mocked:

        app = new_app()
        upload(app)
        analyze(app)
        search(app, "bilgisayar, olmayankelimexyz")
        click(app, "Karşılaştır")

    assert not app.exception
    assert mocked.call_count == 2

    # Ilk analizde gurultu azaltilmadigi icin karsilastirma
    # gurultu azaltmali analiz yapmali
    assert mocked.call_args_list[1].kwargs["noise_reduction"] is True

    comparison = app.session_state["comparison"]

    assert comparison is not None
    assert comparison["original"]["summary"]["word_count"] == len(MOCK_WORDS)
    assert comparison["processed"]["summary"]["word_count"] == len(processed_words)

    assert metric_value(app, "Orijinal: bulunan kelime") == "1/2"
    assert metric_value(app, "Arama özeti tercihi") in (
        "İşlenmiş ses", "Orijinal ses", "Eşit"
    )


def test_comparison_when_noise_already_reduced():

    processed = fake_analysis(applied=True)
    original = fake_analysis(applied=False)

    with patch(
        "src.transcription.analyze_audio",
        side_effect=[processed, original]
    ) as mocked:

        app = new_app()
        upload(app)
        analyze(app)
        search(app, "bilgisayar")
        click(app, "Karşılaştır")

    assert not app.exception
    assert mocked.call_args_list[1].kwargs["noise_reduction"] is False
    assert app.session_state["comparison"]["better"] == "equal"


def test_comparison_error_is_shown():

    with patch(
        "src.transcription.analyze_audio",
        side_effect=[fake_analysis(), RuntimeError("model hatası")]
    ):

        app = new_app()
        upload(app)
        analyze(app)
        search(app, "bilgisayar")
        click(app, "Karşılaştır")

    assert not app.exception
    assert any(
        "model hatası" in error.value for error in app.error
    )
    assert app.session_state["comparison"] is None


def test_new_search_clears_comparison():

    with patch(
        "src.transcription.analyze_audio",
        side_effect=[fake_analysis(), fake_analysis(applied=True)]
    ):

        app = new_app()
        upload(app)
        analyze(app)
        search(app, "bilgisayar")
        click(app, "Karşılaştır")

        assert app.session_state["comparison"] is not None

        search(app, "yapay")

    assert app.session_state["comparison"] is None


# GORSELLESTIRME VE DINLEME

def test_plots_shown_without_errors(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)

    assert not app.exception
    assert [error.value for error in app.error] == []
    assert len(app.image) == 2  # dalga formu + spektrogram


def test_before_after_plots_when_noise_reduced():

    with patch(
        "src.transcription.analyze_audio",
        return_value=fake_analysis(applied=True)
    ):
        app = new_app()
        upload(app)
        analyze(app)

    assert not app.exception
    assert [error.value for error in app.error] == []

    # Her sekmede orijinal + islenmis
    assert len(app.image) == 4


def test_fuzzy_table_uses_turkish_columns(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)
    search(app, "bilgisayr")

    assert not app.exception

    fuzzy_tables = [
        frame.value for frame in app.dataframe
        if "Algılanan ifade" in frame.value.columns
    ]

    assert fuzzy_tables
    assert "match_type" not in fuzzy_tables[0].columns


def test_playback_selector_lists_matches(mock_analyze):
    import streamlit as st

    app = new_app()
    content = wav_bytes()
    upload(app, content=content)
    analyze(app)

    # Gercek oynaticiyi koru; gonderilen ses orneklerini de kaydet.
    with patch("streamlit.audio", wraps=st.audio) as audio_spy:
        search(app, "bilgisayar, yapay zeka")

    assert not app.exception
    assert not app.error

    selector = app.selectbox[0]
    assert selector.label == "Dinlemek istediğiniz sonucu seçin"
    assert len(selector.options) >= 2

    first = selector.value
    assert first["word_start"] == pytest.approx(1.20)
    assert first["word_end"] == pytest.approx(2.10)

    # Orijinal WAV'in 1.10-2.20 saniyelik bolumu oynatilmali.
    source, sample_rate = sf.read(io.BytesIO(content), dtype="float32")
    start_sample = int((first["word_start"] - 0.1) * sample_rate)
    end_sample = int((first["word_end"] + 0.1) * sample_rate)
    expected = source[start_sample:end_sample]

    clip_calls = [
        call for call in audio_spy.call_args_list
        if call.args and isinstance(call.args[0], np.ndarray)
    ]
    assert len(clip_calls) == 1
    clip = clip_calls[0]
    assert clip.kwargs["sample_rate"] == sample_rate
    assert "start_time" not in clip.kwargs
    assert "end_time" not in clip.kwargs
    np.testing.assert_allclose(clip.args[0], expected, rtol=0, atol=1/32768)
    assert len(clip.args[0]) / sample_rate == pytest.approx(1.10, abs=1/sample_rate)

    assert any(
        "Çalınan aralık: 1.10 - 2.20 sn" == caption.value
        for caption in app.caption
    )


def test_no_playback_without_matches(mock_analyze):

    app = new_app()
    upload(app)
    analyze(app)
    search(app, "olmayankelimexyz")

    assert not app.exception
    assert len(app.selectbox) == 0

def test_auto_noisy_runs_both_and_reuses_results():
    original = fake_analysis(words=[dict(w, confidence=0.65) for w in MOCK_WORDS])
    original["noise"]["recommend_noise_reduction"] = True
    original["noise"]["estimated_snr_db"] = 8.0
    processed = fake_analysis(words=[dict(w, confidence=0.95) for w in MOCK_WORDS], applied=True)
    with patch("src.transcription.analyze_audio", side_effect=[original, processed]) as mocked:
        app = new_app()
        upload(app)
        analyze(app)
        assert app.session_state["auto_decision"]["selected"] == "processed"
        search(app, "bilgisayar")
        search(app, "yapay zeka")
        assert not app.exception
        assert not app.error
        assert mocked.call_count == 2
        assert [c.kwargs["noise_reduction"] for c in mocked.call_args_list] == [False, True]
        assert app.session_state["comparison"] is not None
        assert app.session_state["analysis"]["noise"]["noise_reduction_applied"] is True


def test_auto_second_failure_keeps_original():
    original = fake_analysis()
    original["noise"]["recommend_noise_reduction"] = True
    with patch("src.transcription.analyze_audio", side_effect=[original, RuntimeError("ikinci hata")]) as mocked:
        app = new_app()
        upload(app)
        analyze(app)
        search(app, "bilgisayar")
        assert not app.exception
        assert mocked.call_count == 2
        assert app.session_state["analysis"] == original
        assert any("ikinci hata" in w.value for w in app.warning)


def test_auto_new_upload_clears_pair():
    original = fake_analysis()
    original["noise"]["recommend_noise_reduction"] = True
    with patch("src.transcription.analyze_audio", side_effect=[original, fake_analysis(applied=True)]):
        app = new_app()
        upload(app)
        analyze(app)
        assert app.session_state["auto_pair"] is not None
        upload(app, name="new.wav", content=wav_bytes(frequency=880))
        assert app.session_state["auto_pair"] is None
        assert app.session_state["auto_decision"] is None


def test_simplified_layout_preserves_advanced_defaults(mock_analyze):
    app = new_app()
    assert not app.exception
    assert any(e.label == "Gelişmiş ayarlar" for e in app.expander)
    assert app.sidebar.checkbox[0].value is True
    assert app.sidebar.slider[0].value == 85
    assert app.sidebar.radio[0].value == "Otomatik"
    assert app.sidebar.slider[1].value == 0.75
    upload(app)
    analyze(app)
    assert any(e.label == "Teknik analiz bilgileri" for e in app.expander)
    search(app, "bilgisayar")
    assert any(e.label == "Orijinal ve işlenmiş ses karşılaştırması"
               for e in app.expander)
    assert not app.exception
    assert not app.error
    assert mock_analyze.call_count == 1


def test_sesizi_signal_panel_and_new_controls(mock_analyze):
    app = new_app()
    assert any('Sesİzi' in item.value for item in app.markdown)
    assert any(r.label == 'Ses kaynağı' and 'Mikrofon' in r.options for r in app.radio)
    upload(app)
    analyze(app)
    assert not app.exception
    assert metric_value(app, 'RMS seviye').endswith('dBFS')
    assert metric_value(app, 'Tepe seviye').endswith('dBFS')
    search(app, 'bilgisayar')
    assert not app.exception
    assert any('si-mark-exact' in item.value and '<mark' in item.value for item in app.markdown)
    assert any(e.label == 'Kelime sıklığı ve vurgulu metin' for e in app.expander)


def test_sesizi_optional_audio_preview_does_not_rerun_model(mock_analyze):
    app = new_app()
    upload(app)
    analyze(app)
    with patch('src.audio_processing.reduce_noise', side_effect=lambda audio, sr, strength: audio * 0.5):
        app.checkbox(key='preview_versions').check().run()
    assert not app.exception
    assert not app.error
    assert not any('Ses karşılaştırması hazırlanamadı' in w.value for w in app.warning)
    assert mock_analyze.call_count == 1


def test_sesizi_interactive_waveform(mock_analyze):
    app = new_app()
    upload(app)
    analyze(app)
    search(app, 'bilgisayar')
    app.checkbox(key='interactive_waveform').check().run()
    assert not app.exception
    assert not any('İnteraktif grafik hazırlanamadı' in w.value for w in app.warning)
    assert mock_analyze.call_count == 1
