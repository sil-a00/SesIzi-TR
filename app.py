import hashlib
import tempfile
import time
from pathlib import Path

import streamlit as st

from src.transcription import analyze_audio
from src.session_insights import (signal_profile, wav_bytes, match_frequency,
                                  highlighted_transcript, waveform_envelope)

from src.adaptive_processing import SNR_THRESHOLD_DB

from src.comparison import compare_analysis_results, select_analysis, merge_keyword_results

from src.keyword_search import (
    search_keywords,
    search_fuzzy,
    parse_keywords
)

from src.results import (
    create_results_table,
    calculate_statistics,
    create_combined_csv_bytes,
    create_fuzzy_table,
    create_playback_options
)

from src.audio_processing import load_audio, reduce_noise

from src.visualization import (
    create_waveform_from_audio,
    create_spectrogram_from_audio,
    figure_to_png
)


st.set_page_config(
    page_title="Sesİzi | Ses Analiz Laboratuvarı",
    page_icon="〽️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# GORSEL STIL — Streamlit surumune bagli seciciler.
st.markdown("""
<style>
[data-testid="stAppDeployButton"], #MainMenu {display:none;}
/* Hide the framework running indicator and Stop button. */
[data-testid="stStatusWidget"] {display:none !important;}
[data-testid="stAppViewContainer"] {
 background: radial-gradient(ellipse at 85% 0%, #163d34 0%, transparent 45%),
 radial-gradient(ellipse at 5% 40%, #3a2c1c 0%, transparent 45%), #101918;
}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#162522;}
/* Kompakt, ana panelden bagimsiz ayar alani. */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:.35rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.6rem;}
[data-testid="stSidebar"] [data-testid="stExpander"] details {background:#1a2d27;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {min-height:2.6rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {margin-bottom:.25rem;}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {gap:.3rem;}
.si-side-brand {display:flex;gap:10px;align-items:center;padding:12px 10px;background:linear-gradient(125deg,#204336,#1c3029);border:1px solid #4b6556;border-radius:13px;}
.si-side-brand svg {width:36px;height:36px;flex-shrink:0;}
.si-side-brand strong {display:block;font-size:1.25rem;color:#f2e2bb;line-height:1.15;}
.si-side-brand small {display:block;font-size:.73rem;color:#b7d3c4;margin-top:4px;}
.si-side-status {background:#14251f;border:1px solid #3a5148;border-radius:10px;padding:9px 11px;font-size:.78rem;color:#c5d8cc;}
.si-side-status b {color:#f1c477;font-weight:600;}
.si-side-status div+div {margin-top:5px;}
.si-side-model {display:grid;gap:6px;font-size:.8rem;color:#b7cfc2;}
.si-side-model div {display:flex;justify-content:space-between;gap:6px;align-items:baseline;}
.si-side-model b {color:#e3f1e8;text-align:right;font-weight:600;}

.block-container {max-width:1200px; padding-top:3rem; padding-bottom:3rem;}
[data-testid="stMetric"] {background:rgba(32,51,46,.85); border:1px solid #3a5148;
 border-radius:14px; padding:14px 16px;}
[data-testid="stFileUploaderDropzone"] {background: #1b2d28; border:1px dashed #e8b76b; border-radius:16px; padding:1.4rem;}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {border-radius:10px;}
button[kind="primary"], [data-testid="stFormSubmitButton"] button {background:#176f58; color:white; border:1px solid #e5b56a;}
[data-testid="stDownloadButton"] button {border:1px solid #e5b56a; color:#f4d7a2;}
[data-testid="stExpander"] details {border-color:#3a5148; border-radius:12px;}
.si-hero {position:relative; overflow:hidden; padding:26px 28px; border:1px solid #45665a; border-radius:20px;
 background:linear-gradient(115deg,#15382e,#223b33 72%,#59412a); margin-bottom:18px;}
.si-brand {display:flex;align-items:center;gap:14px;position:relative;z-index:1;}
.si-logo {width:62px;height:62px;flex-shrink:0;}
.si-mark-exact {background:#207652;color:#f0fff5;padding:2px 4px;border-radius:4px;}
.si-mark-fuzzy {background:#77501d;color:#fff3d7;padding:2px 4px;border-radius:4px;}
.si-transcript {line-height:2.1; overflow-wrap:anywhere; border:1px solid #45665a; border-radius:12px; padding:14px;}
.si-hero h1 {position:relative; z-index:1; color:#f2f7ff; font-size:clamp(1.8rem,4vw,2.7rem); margin:0; padding:0;}
.si-eyebrow {color:#f1c477; font-size:.75rem; letter-spacing:.16em; font-weight:700;}
.si-hero p {position:relative; z-index:1; max-width:650px; color:#c6ddd2; margin:10px 0 0;}
.si-wave {position:absolute; right:0; bottom:0; width:55%; height:100%; opacity:.22; pointer-events:none;}
.si-wave path {stroke-dasharray:18 8; animation:si-flow 12s linear infinite;}
@keyframes si-flow {to {stroke-dashoffset:-260;}}
.si-steps {display:flex; flex-wrap:wrap; gap:8px; margin:0 0 22px;}
.si-step {flex:1 1 160px; padding:10px 14px; border:1px solid #3a5148; border-radius:12px; color:#d3e4da; background:#1a2c26; font-size:.88rem;}
.si-step b {color:#f1c477; margin-right:8px;}
.si-loading {display:flex; align-items:center; gap:18px; border:1px solid #547b67; border-radius:14px; padding:16px; background:#203c30; color:#e4f5ff;}
.si-bars {display:flex; align-items:center; gap:4px; height:40px; flex-shrink:0;}
.si-bars i {display:block; width:5px; height:34px; border-radius:5px; background:#72e2b3; animation:si-pulse .9s ease-in-out infinite alternate; transform:scaleY(.3);}
.si-bars i:nth-child(2n) {background:#f4c67b; animation-delay:-.45s;}
.si-bars i:nth-child(3n) {animation-delay:-.7s;}
@keyframes si-pulse {to {transform:scaleY(1);}}
.si-loading small {display:block; color:#a8c5dc; margin-top:3px;}
.si-result-key {display:flex; gap:12px; flex-wrap:wrap; margin:8px 0; color:#bdcde2; font-size:.85rem;}
.si-result-key span {padding:5px 10px; border-radius:7px; border:1px solid currentColor;}
.si-exact {color:#69e6ac;} .si-fuzzy {color:#ffcb80;} .si-missing {color:#ff9aab;}
@media(prefers-reduced-motion:reduce) {.si-wave path,.si-bars i {animation:none;}}
</style>
""", unsafe_allow_html=True)


def show_analysis_stage(slot, title, detail):
    # Yalnizca sabit, uygulama tarafindan belirlenen metinler kullanilir.
    slot.markdown(
        '<div class="si-loading" role="status"><div class="si-bars" aria-hidden="true">'
        + '<i></i>' * 9 + '</div><div><strong>' + title + '</strong><small>'
        + detail + '</small></div></div>', unsafe_allow_html=True
    )

# SESSION STATE

defaults = {
    "analysis": None,
    "analysis_settings": None,
    "file_id": None,
    "search_output": None,
    "fuzzy_results": [],
    "last_query": "",
    "comparison": None,
    "auto_pair": None,
    "auto_decision": None,
    "auto_error": None,
    "elapsed_analysis": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


NOISE_OPTIONS = {
    "Otomatik": "auto",
    "Açık": True,
    "Kapalı": False
}

NOISE_LEVEL_LABELS = {
    "low": "Düşük",
    "moderate": "Orta",
    "high": "Yüksek",
    "silence": "Sessiz",
    "unknown": "Bilinmiyor"
}

CHANGE_LABELS = {
    "improved": "İyileşti",
    "worse": "Kötüleşti",
    "same": "Aynı"
}

BETTER_LABELS = {
    "processed": "İşlenmiş ses",
    "original": "Orijinal ses",
    "equal": "Eşit"
}


def clear_search_results():
    st.session_state.search_output = None
    st.session_state.fuzzy_results = []
    st.session_state.last_query = ""
    st.session_state.comparison = None


def clear_analysis():
    st.session_state.analysis = None
    st.session_state.analysis_settings = None
    st.session_state.auto_pair = None
    st.session_state.auto_decision = None
    st.session_state.auto_error = None
    st.session_state.elapsed_analysis = None
    clear_search_results()


@st.cache_data(show_spinner=False, max_entries=4)
def load_audio_version(
    audio_bytes,
    filename,
    noise_reduction_applied,
    noise_strength
):
    """Yuklenen sesi Whisper'in gordugu bicimde (16 kHz mono)
    cozer; analizde gurultu azaltildiysa ayni islemi uygular."""

    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_path = Path(temp_dir) / ("input" + suffix)

        audio_path.write_bytes(audio_bytes)

        audio, sample_rate = load_audio(audio_path)

    if noise_reduction_applied:
        audio = reduce_noise(
            audio, sample_rate, strength=noise_strength
        )

    return audio, sample_rate


@st.cache_data(show_spinner=False, max_entries=16)
def render_plots(
    audio_bytes,
    filename,
    noise_reduction_applied,
    noise_strength,
    matches,
    title_suffix
):
    """Dalga formu ve spektrogrami PNG olarak uretir (onbellekli)."""

    audio, sample_rate = load_audio_version(
        audio_bytes,
        filename,
        noise_reduction_applied,
        noise_strength
    )

    match_dicts = [
        {
            "keyword": keyword,
            "start": start,
            "end": end,
            "match_type": match_type
        }
        for keyword, start, end, match_type in matches
    ]

    waveform = figure_to_png(
        create_waveform_from_audio(
            audio,
            sample_rate,
            match_dicts,
            title=f"Dalga Formu - {title_suffix}"
        )
    )

    spectrogram = figure_to_png(
        create_spectrogram_from_audio(
            audio,
            sample_rate,
            match_dicts,
            title=f"Spektrogram - {title_suffix}"
        )
    )

    return waveform, spectrogram


def run_analysis(
    audio_bytes,
    filename,
    noise_reduction,
    noise_strength
):

    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_path = Path(temp_dir) / ("input" + suffix)

        audio_path.write_bytes(audio_bytes)

        return analyze_audio(
            str(audio_path),
            model_size="small",
            language="tr",
            vad_filter=True,
            normalize=False,
            noise_reduction=noise_reduction,
            noise_strength=noise_strength
        )


# BASLIK

st.markdown("""
<div class="si-hero">
  <svg class="si-wave" viewBox="0 0 600 160" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 80 Q25 80 40 45 T80 110 T120 20 T160 140 T200 50 T240 100 T280 10 T320 150 T360 35 T400 115 T440 50 T480 130 T520 20 T560 105 T600 80" fill="none" stroke="#72e2b3" stroke-width="3"/>
    <path d="M0 95 Q40 20 80 95 T160 95 T240 95 T320 95 T400 95 T480 95 T560 95 T640 95" fill="none" stroke="#f4c67b" stroke-width="2"/>
  </svg>
  <div class="si-brand">
    <svg class="si-logo" viewBox="0 0 64 64" aria-hidden="true">
      <rect x="2" y="2" width="60" height="60" rx="17" fill="#17392f" stroke="#e8b76b" stroke-width="2"/>
      <path d="M10 32h8l4-13 7 27 6-36 6 32 5-16 4 6h4" stroke="#92ecc1" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" fill="none"/>
      <circle cx="50" cy="32" r="3.3" fill="#f1c477"/>
    </svg>
    <div><div class="si-eyebrow">AKUSTİK İZ • TÜRKÇE</div><h1>Sesİzi</h1></div>
  </div>
  <p>Konuşmanın içindeki izi bulun. Ses kaydedin, gürültüyü inceleyin, anahtar ifadeleri zaman damgalarıyla keşfedin.</p>
</div>
<div class="si-steps">
  <div class="si-step"><b>01</b> Kaydı al</div>
  <div class="si-step"><b>02</b> Sinyali çözümle</div>
  <div class="si-step"><b>03</b> İzi bul</div>
</div>
""", unsafe_allow_html=True)


# SIDEBAR

with st.sidebar:

    st.markdown("""
    <div class="si-side-brand">
      <svg viewBox="0 0 64 64" aria-hidden="true">
        <rect x="2" y="2" width="60" height="60" rx="17" fill="#17392f" stroke="#e8b76b" stroke-width="2"/>
        <path d="M10 32h8l4-13 7 27 6-36 6 32 5-16 4 6h4" stroke="#92ecc1" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" fill="none"/>
        <circle cx="50" cy="32" r="3.3" fill="#f1c477"/>
      </svg>
      <div><strong>Sesİzi</strong><small>Analiz kontrol paneli</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Varsayılan ayarlar çoğu kayıt için yeterlidir.")

    with st.expander("Gelişmiş ayarlar", expanded=False):
        search_tab, audio_tab = st.tabs(["Arama", "Ses işleme"])

        with search_tab:
            fuzzy_enabled = st.checkbox(
                "Yaklaşık eşleştirme",
                value=True
            )
            threshold = st.slider(
                "Benzerlik eşiği",
                min_value=60,
                max_value=100,
                value=85,
                disabled=not fuzzy_enabled
            )
            st.caption("Eşik yükseldikçe yaklaşık eşleşme daha seçici olur.")

        with audio_tab:
            noise_label = st.radio(
                "Gürültü azaltma",
                list(NOISE_OPTIONS),
                index=0,
                help=(
                    "Otomatik: tahmini SNR "
                    f"{SNR_THRESHOLD_DB} dB'nin altındaysa "
                    "iki analiz yapılır ve ihtiyatlı seçim uygulanır."
                )
            )
            noise_mode = NOISE_OPTIONS[noise_label]
            noise_strength = st.slider(
                "Gürültü azaltma gücü",
                min_value=0.1,
                max_value=1.0,
                value=0.75,
                step=0.05,
                disabled=noise_mode is False
            )
            st.caption("Otomatik mod, gürültülü kayıtlarda ikinci analiz yapabilir.")

    analysis_settings = (noise_mode, noise_strength)
    match_status = f"Yaklaşık · %{threshold}" if fuzzy_enabled else "Yalnızca tam"
    st.markdown(
        '<div class="si-side-status"><div>Gürültü azaltma: <b>' + noise_label
        + '</b></div><div>Eşleştirme: <b>' + match_status + '</b></div></div>',
        unsafe_allow_html=True
    )

    with st.expander("Model bilgileri", expanded=False):
        st.markdown("""
        <div class="si-side-model">
          <div><span>Model</span><b>Faster-Whisper Small</b></div>
          <div><span>Cihaz</span><b>CPU</b></div>
          <div><span>Hesaplama</span><b>INT8</b></div>
          <div><span>Dil</span><b>Türkçe</b></div>
          <div><span>VAD</span><b>Açık</b></div>
        </div>
        """, unsafe_allow_html=True)
        st.caption("VAD: Konuşma içeren bölümleri belirler.")

    if st.button("Sonuçları temizle", width="stretch"):
        clear_search_results()


# SES DOSYASI YUKLEME

st.header("1. Ses Kaynağı")
st.caption("WAV, MP3, FLAC, M4A veya doğrudan mikrofon kaydı.")
source = st.radio("Ses kaynağı", ["Dosya yükle", "Mikrofon"], horizontal=True)
if source == "Mikrofon":
    uploaded_file = st.audio_input("Türkçe konuşmanızı kaydedin", sample_rate=16000)
    st.caption("Tarayıcınız mikrofon izni isteyebilir. Kayıt bitince analiz düğmesine basın.")
else:
    uploaded_file = st.file_uploader(
        "Ses dosyanızı yükleyin", type=["wav", "mp3", "flac", "m4a"]
    )

if uploaded_file is None:

    clear_analysis()
    st.session_state.file_id = None

    st.info("Henüz ses dosyası yüklenmedi.")
    st.stop()


audio_bytes = uploaded_file.getvalue()

file_id = (
    source,
    uploaded_file.name,
    hashlib.sha256(audio_bytes).hexdigest()
)


# YENI DOSYA KONTROLU

if st.session_state.file_id != file_id:

    clear_analysis()

    st.session_state.file_id = file_id


col1, col2 = st.columns(2)

col1.metric(
    "Dosya adı",
    uploaded_file.name
)

col2.metric(
    "Dosya boyutu",
    f"{uploaded_file.size / (1024 ** 2):.2f} MB"
)


if not audio_bytes:

    st.error("Yüklenen dosya boş.")
    st.stop()


st.audio(
    audio_bytes,
    format=uploaded_file.type
)


# AYAR DEGISIKLIGI KONTROLU

if (
    st.session_state.analysis is not None
    and st.session_state.analysis_settings != analysis_settings
):

    clear_analysis()

    st.warning(
        "Ses işleme ayarları değişti. "
        "Sesi yeniden analiz edin."
    )


# GERCEK SES ANALIZI

if st.button(
    "Sesi Analiz Et",
    type="primary"
):

    clear_analysis()

    stage = st.empty()
    started = time.perf_counter()
    try:

        show_analysis_stage(stage, "Ses analiz ediliyor", "Ses hazırlanıyor, gürültü tahmini ve konuşma çözümleme yapılıyor.")

        # Otomatik modda once orijinal analiz; gurultu varsa ikinci analiz.
        original = run_analysis(
            audio_bytes,
            uploaded_file.name,
            False if noise_mode == "auto" else noise_mode,
            noise_strength
        )
        st.session_state.analysis = original

        if noise_mode == "auto" and original["noise"].get("recommend_noise_reduction"):
            try:
                show_analysis_stage(stage, "İkinci analiz", "Gürültü azaltılıyor ve konuşma yeniden çözümleniyor.")
                processed = run_analysis(
                    audio_bytes, uploaded_file.name, True, noise_strength
                )
                show_analysis_stage(stage, "Sonuçlar değerlendiriliyor", "İki analiz metin, zaman ve güven açısından karşılaştırılıyor.")
                decision = select_analysis(original, processed)
                st.session_state.auto_pair = (original, processed)
                st.session_state.auto_decision = decision
                if decision["selected"] == "processed":
                    st.session_state.analysis = processed
            except Exception as error:
                st.session_state.auto_error = str(error)

        st.session_state.analysis_settings = (
            analysis_settings
        )

    except Exception as error:

        clear_analysis()

        st.error(
            f"Ses analizi başarısız oldu: {error}"
        )

    finally:
        if st.session_state.analysis is not None:
            st.session_state.elapsed_analysis = time.perf_counter() - started
        stage.empty()


if st.session_state.analysis is None:

    st.info(
        "Kelime aramak için önce sesi analiz edin."
    )

    st.stop()


analysis = st.session_state.analysis

words = analysis["words"]

metadata = analysis["metadata"]

performance = analysis["performance"]


st.success("Ses analizi tamamlandı.")
if st.session_state.auto_pair:
    st.caption("Gürültülü kayıt: iki ses sürümü analiz edildi. Aramada iki sonuç birlikte değerlendirilir.")
elif st.session_state.auto_error:
    st.warning("İkinci analiz tamamlanamadı; arama mevcut analizle devam ediyor.")


# ANALIZ BILGILERI

col1, col2, col3 = st.columns(3)

col1.metric(
    "Ses süresi",
    f"{metadata['audio_duration']:.2f} sn"
)

col2.metric(
    "Algılanan kelime",
    len(words)
)

col3.metric(
    "Analiz süresi",
    f"{st.session_state.elapsed_analysis:.2f} sn"
    if st.session_state.elapsed_analysis is not None else f"{performance['inference_time']:.2f} sn"
)


st.caption("Analiz süresi: ön işleme, model yükleme/çözümleme ve varsa ikinci analizin toplam duvar saati (grafikler hariç).")

# SES KALITESI — model güveninden bağımsız, ölçülebilir sinyal göstergeleri.
with st.expander("Kayıt kalitesi • akustik göstergeler", expanded=True):
    try:
        original_audio, original_sr = load_audio_version(audio_bytes, uploaded_file.name, False, 0.0)
        profile = signal_profile(original_audio, original_sr)
        q1, q2, q3 = st.columns(3)
        q1.metric("RMS seviye", f"{profile['rms_dbfs']:.1f} dBFS")
        q2.metric("Tepe seviye", f"{profile['peak_dbfs']:.1f} dBFS")
        q3.metric("Tam ölçeğe yakın", f"%{profile['near_full_percent']:.2f}")
        for notice in profile['warnings']:
            st.warning(notice)
        st.caption("16 kHz mono orijinal çözüm üzerinden ölçülür. Bunlar ses seviyesi/kırpılma göstergeleridir; konuşma kalitesi ya da model doğruluğu puanı değildir.")
    except Exception as error:
        st.warning(f"Kayıt göstergeleri hesaplanamadı: {error}")

# GURULTU BILGILERI

with st.expander("Teknik analiz bilgileri", expanded=False):
    noise = analysis.get("noise")

    if noise:

        snr = noise.get("estimated_snr_db")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Tahmini SNR",
            f"{snr:.1f} dB" if snr is not None else "-"
        )

        col2.metric(
            "Gürültü seviyesi",
            NOISE_LEVEL_LABELS.get(
                noise.get("noise_level"), "-"
            )
        )

        col3.metric(
            "Gürültü azaltma",
            "Uygulandı"
            if noise.get("noise_reduction_applied")
            else "Uygulanmadı"
        )

        if noise_mode == "auto":
            decision = st.session_state.auto_decision
            if decision:
                label = BETTER_LABELS[decision["selected"]]
                st.info(f"Otomatik çift analiz: {label} seçildi. {decision['reason']}")
                st.caption(
                    f"Metin-zaman uyumu: %{decision['agreement'] * 100:.1f} | "
                    f"Orijinal güven: {decision['original_confidence']:.3f} | "
                    f"İşlenmiş güven: {decision['processed_confidence']:.3f}. "
                    "Bu değerler ölçülmüş doğruluk değildir."
                )
            elif st.session_state.auto_error:
                st.warning("İkinci analiz başarısız; orijinal sonuç korundu: "
                           + st.session_state.auto_error)
            else:
                st.caption("Otomatik mod: gürültü azaltma önerilmedi; tek analiz yapıldı.")


with st.expander("Algılanan konuşma metni"):

    st.write(
        analysis["text"]
        or "Konuşma algılanamadı."
    )


if not words and not (st.session_state.auto_pair and st.session_state.auto_pair[1]["words"]):

    st.warning(
        "Ses dosyasında kelime algılanamadı."
    )

    st.stop()


# KELIME ARAMA

st.header("2. Kelime Arama")
st.caption("Birden fazla kelime veya ifadeyi virgülle ayırarak arayabilirsiniz.")

with st.form("search_form"):

    query = st.text_input(
        "Aranacak kelimeler",
        value="",
        placeholder="bilgisayar, çoklu ortam, yapay zeka"
    )

    submitted = st.form_submit_button(
        "Kelimeleri Ara"
    )


if submitted:

    clear_search_results()

    keywords = parse_keywords(query)

    if not keywords:

        st.warning(
            "Lütfen en az bir kelime girin."
        )

    else:

        if st.session_state.auto_pair:
            output, fuzzy_results = merge_keyword_results(
                *st.session_state.auto_pair, query, threshold, fuzzy_enabled,
                primary=st.session_state.auto_decision["selected"]
            )
            st.session_state.search_output = output
            st.session_state.fuzzy_results = fuzzy_results
            st.session_state.last_query = query
        else:
            st.session_state.search_output = (
                search_keywords(words, query)
            )

            st.session_state.last_query = query

            if fuzzy_enabled:

                fuzzy_results = []

                for keyword in keywords:

                    fuzzy_results.extend(
                        search_fuzzy(
                            words,
                            keyword,
                            threshold
                        )
                    )

                st.session_state.fuzzy_results = sorted(
                    fuzzy_results,
                    key=lambda item: item["start"]
                )


# ARAMA SONUCLARI

if st.session_state.search_output is not None:

    output = st.session_state.search_output

    results = output["results"]

    fuzzy_results = st.session_state.fuzzy_results

    stats = calculate_statistics(results)

    st.header("3. Arama Sonuçları")

    st.caption(
        "Son yapılan arama: "
        + st.session_state.last_query
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Tam eşleşme",
        stats["total_matches"]
    )

    col2.metric(
        "Yaklaşık eşleşme",
        len(fuzzy_results)
    )

    col3.metric(
        "Bulunan farklı tam ifadeler",
        stats["unique_keywords"]
    )

    col4.metric(
        "Tam eşleşme süresi",
        f"{stats['total_duration']:.2f} sn"
    )


    if st.session_state.auto_pair:
        st.caption("Arama sonuçları iki analizden birleştirilebilir; "
                   "yukarıdaki konuşma metni temel analize aittir. "
                   "Ek eşleşmeler doğruluk garantisi değildir.")
        added = [m for m in results if m.get("source") != st.session_state.auto_decision["selected"]]
        if added:
            st.info("Alternatif analizden eklenen tam eşleşmeler: " +
                    ", ".join(f"{m['keyword']} ({m['start']:.2f} sn)" for m in added))

    # TAM ESLESMELER

    st.subheader("Tam Eşleşmeler")

    if results:

        dataframe = create_results_table(results)

        st.dataframe(

            dataframe.rename(columns={
                "keyword": "Kelime",
                "start": "Başlangıç (sn)",
                "end": "Bitiş (sn)",
                "duration": "Süre (sn)",
                "confidence": "Güven skoru"
            }),

            hide_index=True,
            column_config={
                "Başlangıç (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Bitiş (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Süre (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Güven skoru": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f", help="Model güven skoru; ölçülmüş doğruluk değildir.")
            }
        )


    else:

        st.info("Tam eşleşme bulunamadı.")


    # YAKLASIK ESLESMELER

    if fuzzy_results:

        st.subheader("Yaklaşık Eşleşmeler")

        st.dataframe(
            create_fuzzy_table(fuzzy_results),
            hide_index=True,
            column_config={
                "Başlangıç (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Bitiş (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Süre (sn)": st.column_config.NumberColumn(format="%.2f"),
                "Güven skoru": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f"),
                "Benzerlik (%)": st.column_config.ProgressColumn(min_value=0.0, max_value=100.0, format="%.2f")
            }
        )

        st.caption(
            "Bu sonuçlar kesin eşleşme değildir. "
            "Benzerlik oranına göre belirlenmiştir."
        )


    if results or fuzzy_results:
        st.download_button(
            label="Tüm eşleşmeleri CSV indir",
            data=create_combined_csv_bytes(results, fuzzy_results),
            file_name="sesizi_eslesmeler.csv",
            mime="text/csv"
        )


    # BULUNAMAYAN KELIMELER

    fuzzy_found = {
        item["keyword"]
        for item in fuzzy_results
    }

    missing = [
        keyword
        for keyword in output["missing_keywords"]
        if keyword not in fuzzy_found
    ]

    if missing:

        st.warning(
            "Hiçbir eşleşmesi bulunamayanlar: "
            + ", ".join(missing)
        )


    if results or fuzzy_results:
        with st.expander("Kelime sıklığı ve vurgulu metin", expanded=True):
            import pandas as pd
            import altair as alt
            frequency = pd.DataFrame(match_frequency(results, fuzzy_results))
            counts_chart = alt.Chart(frequency).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Adet:Q", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("Kelime:N", title=None),
                color=alt.Color("Tür:N", scale=alt.Scale(domain=["Tam", "Yaklaşık"], range=["#45b88b", "#e8ae5a"])),
                tooltip=["Kelime", "Tür", "Adet"]
            ).properties(height=max(100, 34 * frequency["Kelime"].nunique()))
            st.altair_chart(counts_chart, width="stretch")
            primary = st.session_state.auto_decision["selected"] if st.session_state.auto_decision else None
            marked = highlighted_transcript(words, results, fuzzy_results, primary)
            st.markdown('<div class="si-transcript">' + marked + '</div>', unsafe_allow_html=True)
            st.caption("Yeşil: tam, kehribar: yaklaşık. Vurgular temel analizdeki zaman aralıklarına göre yapılır; alternatif analizden gelen sonuçlar tabloda kalır.")

    # SONUCLARI DINLEME

    playback_options = create_playback_options(
        results,
        fuzzy_results,
        metadata["audio_duration"]
    )

    if playback_options:

        st.subheader("Sonuçları Dinle")

        selected = st.selectbox(
            "Dinlemek istediğiniz sonucu seçin",
            playback_options,
            format_func=lambda option: option["label"]
        )

        try:
            playback_audio, playback_sr = load_audio_version(
                audio_bytes,
                uploaded_file.name,
                False,
                0.0
            )

            padding = 0.1

            start_time = max(
                0.0,
                selected["word_start"] - padding
            )

            end_time = min(
                len(playback_audio) / playback_sr,
                selected["word_end"] + padding
            )

            start_sample = int(
                start_time * playback_sr
            )

            end_sample = int(
                end_time * playback_sr
            )

            audio_segment = playback_audio[
                start_sample:end_sample
            ]

            if len(audio_segment) > 0:

                st.audio(
                    audio_segment,
                    sample_rate=playback_sr
                )

                st.download_button(
                    "Bu ses izini WAV indir", wav_bytes(audio_segment, playback_sr),
                    file_name=f"sesizi_{start_sample}_{end_sample}.wav", mime="audio/wav"
                )

                st.caption(
                    f"Çalınan aralık: "
                    f"{start_sample / playback_sr:.2f} - "
                    f"{end_sample / playback_sr:.2f} sn"
                )

            else:
                st.warning(
                    "Geçerli bir ses bölümü bulunamadı."
                )

        except Exception as error:
            st.error(
                f"Ses bölümü oynatılamadı: {error}"
            )


    if results or fuzzy_results:
        with st.expander("Eşleşme zaman çizelgesi", expanded=True):
            import pandas as pd
            import altair as alt

            timeline = pd.DataFrame([
                {"Kelime": m["keyword"], "Başlangıç": float(m["start"]),
                 "Bitiş": float(m["end"]), "Tür": kind}
                for kind, matches in (("Tam", results), ("Yaklaşık", fuzzy_results))
                for m in matches
            ])
            chart = alt.Chart(timeline).mark_bar(cornerRadius=4, size=18).encode(
                x=alt.X("Başlangıç:Q", title="Zaman (sn)", scale=alt.Scale(domain=[0, max(float(metadata["audio_duration"]), 0.001)])),
                x2="Bitiş:Q",
                y=alt.Y("Kelime:N", title=None),
                color=alt.Color("Tür:N", scale=alt.Scale(domain=["Tam", "Yaklaşık"], range=["#38cfa3", "#f0a64d"])),
                tooltip=["Kelime:N", "Tür:N", alt.Tooltip("Başlangıç:Q", format=".2f"), alt.Tooltip("Bitiş:Q", format=".2f")]
            ).properties(height=max(100, 35 * timeline["Kelime"].nunique())).interactive(bind_y=False)
            st.altair_chart(chart, width="stretch")
            st.caption("Çubuklar modelin tahmin ettiği aralıkları gösterir; üzerine gelerek saniyeleri inceleyebilirsiniz.")


    # ORIJINAL / ISLENMIS KARSILASTIRMA

    with st.expander("Orijinal ve işlenmiş ses karşılaştırması", expanded=False):

        st.caption(
            "İki analiz hazırsa yeniden model çalıştırılmaz. "
            "Arama özeti, otomatik seçimden ayrı bir göstergedir; "
            "gerçek doğruluk ölçümü değildir."
        )

        if not st.session_state.auto_pair and st.button("Karşılaştır"):

            st.session_state.comparison = None

            try:

                with st.spinner(
                    "Karşılaştırma için ses yeniden analiz ediliyor..."
                ):

                    applied = bool(
                        (analysis.get("noise") or {}).get(
                            "noise_reduction_applied"
                        )
                    )

                    other = run_analysis(
                        audio_bytes,
                        uploaded_file.name,
                        not applied,
                        noise_strength
                    )

                    original, processed = (
                        (other, analysis) if applied
                        else (analysis, other)
                    )

                    st.session_state.comparison = (
                        compare_analysis_results(
                            original,
                            processed,
                            st.session_state.last_query,
                            threshold,
                            fuzzy_enabled
                        )
                    )

            except Exception as error:

                st.error(
                    f"Karşılaştırma başarısız oldu: {error}"
                )

        if st.session_state.auto_pair and st.session_state.comparison is None:
            st.session_state.comparison = compare_analysis_results(
                *st.session_state.auto_pair, st.session_state.last_query,
                threshold, fuzzy_enabled
            )

        comparison = st.session_state.comparison

        if comparison is not None:

            original_summary = comparison["original"]["summary"]
            processed_summary = comparison["processed"]["summary"]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Orijinal: bulunan kelime",
                f"{original_summary['found_keywords']}"
                f"/{original_summary['total_keywords']}"
            )

            col2.metric(
                "İşlenmiş: bulunan kelime",
                f"{processed_summary['found_keywords']}"
                f"/{processed_summary['total_keywords']}"
            )

            col3.metric(
                "Arama özeti tercihi",
                BETTER_LABELS[comparison["better"]]
            )

            st.dataframe(
                [
                    {
                        "Kelime": row["keyword"],
                        "Orijinal tam eşleşme": row["original_exact"],
                        "İşlenmiş tam eşleşme": row["processed_exact"],
                        "Orijinal benzerlik (%)": row["original_similarity"],
                        "İşlenmiş benzerlik (%)": row["processed_similarity"],
                        "Değişim": CHANGE_LABELS[row["change"]]
                    }
                    for row in comparison["keywords"]
                ],
                hide_index=True
            )


# ORIJINAL / ISLENMIS SESI DINLEME — model yeniden çalıştırılmaz.
with st.expander("Ses laboratuvarı • önce ve sonra dinle", expanded=False):
    st.caption("Aynı kaydın 16 kHz mono sürümlerini dinleyin. Gürültü azaltma konuşmayı da etkileyebilir; bu karşılaştırma doğruluk ölçümü değildir.")
    if st.checkbox("İşlenmiş sesi hazırla ve karşılaştır", key="preview_versions"):
        try:
            raw, sr = load_audio_version(audio_bytes, uploaded_file.name, False, 0.0)
            clean, clean_sr = load_audio_version(audio_bytes, uploaded_file.name, True, noise_strength)
            before, after = st.columns(2)
            for column, label, signal, rate in ((before, "Orijinal", raw, sr), (after, "Gürültü azaltılmış", clean, clean_sr)):
                with column:
                    st.markdown(f"**{label}**")
                    st.audio(wav_bytes(signal, rate), format="audio/wav")
                    st.caption(f"RMS: {signal_profile(signal, rate)['rms_dbfs']:.1f} dBFS")
            st.download_button("İşlenmiş kaydı WAV indir", wav_bytes(clean, clean_sr), file_name="sesizi_temiz.wav", mime="audio/wav")
        except Exception as error:
            st.warning(f"Ses karşılaştırması hazırlanamadı: {error}")

# SES GORSELLESTIRME

st.header("Ses Görselleştirme")

plot_matches = ()

if st.session_state.search_output is not None:

    plot_matches = tuple(
        (
            item["keyword"],
            float(item["start"]),
            float(item["end"]),
            match_type
        )
        for match_type, items in (
            ("exact", st.session_state.search_output["results"]),
            ("fuzzy", st.session_state.fuzzy_results)
        )
        for item in items
    )

    st.caption(
        "Bulunan kelimeler grafik üzerinde işaretlidir: "
        "tam eşleşmeler yeşil/camgöbeği, yaklaşık eşleşmeler "
        "turuncu/sarı."
    )

with st.expander("İnteraktif dalga zarfı • yakınlaştır", expanded=False):
    if st.checkbox("İnteraktif grafiği göster", key="interactive_waveform"):
        try:
            import pandas as pd
            import altair as alt
            raw, sr = load_audio_version(audio_bytes, uploaded_file.name, False, 0.0)
            envelope = pd.DataFrame(waveform_envelope(raw, sr))
            base = alt.Chart(envelope).mark_area(opacity=.7, color="#45b88b").encode(
                x=alt.X("Zaman:Q", title="Zaman (sn)", scale=alt.Scale(domain=[0, len(raw)/sr])),
                y=alt.Y("Alt:Q", title="Genlik"), y2="Üst:Q",
                tooltip=[alt.Tooltip("Zaman:Q", format=".2f"), "Alt:Q", "Üst:Q"])
            if plot_matches:
                spans = pd.DataFrame([{"Kelime": k, "Başlangıç": a, "Bitiş": b, "Tür": "Tam" if t == "exact" else "Yaklaşık"} for k,a,b,t in plot_matches])
                overlay = alt.Chart(spans).mark_rect(opacity=.22).encode(
                    x=alt.X("Başlangıç:Q", title="Zaman (sn)"), x2="Bitiş:Q",
                    color=alt.Color("Tür:N", scale=alt.Scale(domain=["Tam", "Yaklaşık"], range=["#45b88b", "#e8ae5a"])),
                    tooltip=["Kelime", "Başlangıç", "Bitiş", "Tür"])
                base = overlay + base
            st.altair_chart(base.properties(height=240).interactive(bind_y=False), width="stretch")
            st.caption("En fazla 1000 min/maks örnek penceresi; yakınlaştırma ve kaydırma yapılabilir.")
        except Exception as error:
            st.warning(f"İnteraktif grafik hazırlanamadı: {error}")

noise_applied = bool(
    (analysis.get("noise") or {}).get("noise_reduction_applied")
)

applied_strength = (
    (analysis.get("noise") or {}).get("noise_strength")
    or noise_strength
)

try:

    with st.spinner("Grafikler hazırlanıyor..."):

        versions = [("Orijinal ses", False)]

        if noise_applied or st.session_state.auto_pair:
            versions.append(("Gürültü azaltılmış ses", True))

        plots = [
            (
                title,
                render_plots(
                    audio_bytes,
                    uploaded_file.name,
                    applied,
                    applied_strength,
                    plot_matches,
                    title
                )
            )
            for title, applied in versions
        ]

    waveform_tab, spectrogram_tab = st.tabs(
        ["Dalga formu", "Spektrogram"]
    )

    for tab, index in (
        (waveform_tab, 0),
        (spectrogram_tab, 1)
    ):

        with tab:

            columns = st.columns(len(plots))

            for column, (title, images) in zip(columns, plots):

                column.image(images[index], caption=title)

    if noise_applied or st.session_state.auto_pair:

        st.caption(
            "Solda orijinal ses, sağda analiz edilen gürültüsü azaltılmış sürüm gösterilmektedir."
        )

except Exception as error:

    st.error(f"Grafikler oluşturulamadı: {error}")


# TRANSKRIPSIYON DETAYLARI

with st.expander("Kelime bazlı transkripsiyon verileri"):

    st.dataframe(
        words,
        hide_index=True
    )
