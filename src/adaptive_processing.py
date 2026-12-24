import numpy as np

from src.audio_processing import (
    load_audio,
    normalize_audio,
    reduce_noise
)


# Bu degerin altindaki tahmini SNR'da gurultu azaltma uygulanir
SNR_THRESHOLD_DB = 15

NOISE_REDUCTION_MODES = ("auto", True, False)


def estimate_noise_from_audio(audio, sample_rate):

    # 20 ms uzunlugunda ses cerceveleri
    frame_length = int(0.020 * sample_rate)

    frame_count = len(audio) // frame_length

    # Cok kisa ses dosyalarinin kontrolu
    if frame_count < 10:
        return {
            "estimated_snr_db": None,
            "noise_level": "unknown",
            "recommend_noise_reduction": False
        }

    # Sesin cercevelere ayrilmasi
    frames = audio[
        :frame_count * frame_length
    ].reshape(frame_count, frame_length)

    # Her cercevenin enerji hesaplamasi
    frame_power = np.mean(
        frames.astype(np.float64) ** 2,
        axis=1
    )

    total_power = float(np.mean(frame_power))

    # Sessiz ses dosyalarinin kontrolu
    if total_power <= 1e-12:
        return {
            "estimated_snr_db": None,
            "noise_level": "silence",
            "recommend_noise_reduction": False
        }

    # Gurultu gucunun tahmin edilmesi
    noise_power = float(
        np.percentile(frame_power, 10)
    )

    # Aktif ses gucunun tahmin edilmesi
    active_power = float(
        np.percentile(frame_power, 90)
    )

    # Tahmini konusma gucu
    speech_power = max(
        active_power - noise_power,
        1e-12
    )

    # Tahmini SNR hesaplamasi
    estimated_snr = 10 * np.log10(
        speech_power / max(noise_power, 1e-12)
    )

    # Gurultu seviyesinin siniflandirilmasi
    if estimated_snr >= 25:
        noise_level = "low"

    elif estimated_snr >= SNR_THRESHOLD_DB:
        noise_level = "moderate"

    else:
        noise_level = "high"

    # Sonuclarin standart Python tipleriyle donulmesi
    return {
        "estimated_snr_db": round(
            float(estimated_snr), 3
        ),
        "noise_level": noise_level,
        "signal_rms": round(
            float(np.sqrt(total_power)), 8
        ),
        "estimated_noise_rms": round(
            float(np.sqrt(noise_power)), 8
        ),
        "recommend_noise_reduction": bool(
            estimated_snr < SNR_THRESHOLD_DB
        )
    }


def estimate_noise(audio_path):

    audio, sample_rate = load_audio(audio_path)

    return estimate_noise_from_audio(audio, sample_rate)


def adaptive_preprocess(
    audio_path,
    noise_reduction="auto",
    noise_strength=0.75,
    normalize=False
):
    """Sesi yukler, gurultuyu tahmin eder ve gerekirse azaltir.

    noise_reduction:
        "auto" -> tahmini SNR esigin altindaysa gurultu azaltilir
        True   -> her zaman gurultu azaltilir
        False  -> gurultu azaltilmaz (yalnizca tahmin yapilir)

    Donus: (audio, sample_rate, decision)
    """

    if noise_reduction not in NOISE_REDUCTION_MODES:
        raise ValueError(
            "Gecersiz gurultu azaltma modu. "
            "'auto', True veya False olmali."
        )

    audio, sample_rate = load_audio(audio_path)

    noise_info = estimate_noise_from_audio(audio, sample_rate)

    if noise_reduction == "auto":
        applied = noise_info["recommend_noise_reduction"]
    else:
        applied = bool(noise_reduction)

    if applied:
        audio = reduce_noise(
            audio,
            sample_rate,
            strength=noise_strength
        )

    if normalize:
        audio = normalize_audio(audio)

    decision = {
        "mode": noise_reduction,
        "noise_reduction_applied": applied,
        "noise_strength": noise_strength if applied else None,
        **noise_info
    }

    return audio, sample_rate, decision
