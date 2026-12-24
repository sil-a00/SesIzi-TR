"""Sesİzi: ölçülebilir kayıt göstergeleri ve sonuç sunumu.

Bu modül model doğruluğu tahmin etmez; ses örneklerinden ve mevcut
kelime zamanlarından türetilen, tekrarlanabilir göstergeler üretir.
"""
from collections import Counter
from html import escape
from io import BytesIO
import math
import wave

import numpy as np


def signal_profile(audio, sample_rate):
    """16 kHz mono çözülmüş sinyalin RMS, tepe ve kırpılma göstergeleri."""
    signal = np.asarray(audio, dtype=np.float64)
    if signal.ndim != 1 or not len(signal) or sample_rate <= 0 or not np.isfinite(signal).all():
        raise ValueError("Geçerli, boş olmayan mono ses gerekli.")
    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))
    db = lambda value: 20 * math.log10(max(value, 1e-12))
    near_full = float(np.mean(np.abs(signal) >= 0.99) * 100)
    warnings = []
    if peak <= 1e-6:
        warnings.append("Sinyal sessiz veya sıfıra çok yakın.")
    elif db(rms) < -40:
        warnings.append("Sinyal seviyesi düşük; konuşma zor duyulabilir.")
    if near_full >= 0.1:
        warnings.append("Tam ölçeğe yakın örnekler var; kırpılma riski olabilir.")
    return {"duration": len(signal) / sample_rate, "rms_dbfs": db(rms),
            "peak_dbfs": db(peak), "near_full_percent": near_full,
            "warnings": warnings}


def wav_bytes(audio, sample_rate):
    """Mono kayan noktalı örnekleri kırpmadan taşma yapmayacak PCM16 WAV'a çevir."""
    signal = np.asarray(audio, dtype=np.float64)
    if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all() or sample_rate <= 0:
        raise ValueError("Geçerli mono ses gerekli.")
    pcm = np.rint(np.clip(signal, -1, 32767 / 32768) * 32768).astype('<i2')
    out = BytesIO()
    with wave.open(out, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return out.getvalue()


def match_frequency(exact, fuzzy):
    """Sorgu bazında tahmini tam/yaklaşık eşleşme adetleri."""
    rows = []
    for kind, matches in (("Tam", exact), ("Yaklaşık", fuzzy)):
        for keyword, count in sorted(Counter(m['keyword'] for m in matches).items()):
            rows.append({"Kelime": keyword, "Tür": kind, "Adet": count})
    return rows


def highlighted_transcript(words, exact, fuzzy, primary=None):
    """Temel transkriptte aynı kaynaktan gelen eşleşme zamanlarını vurgula.

    Alternatif analizdeki kelimeler temel metin içinde varmış gibi gösterilmez.
    Kullanıcı/model metni HTML olarak çalıştırılmaz.
    """
    intervals = []
    for style, matches in (("exact", exact), ("fuzzy", fuzzy)):
        for m in matches:
            if primary is not None and m.get('source', primary) != primary:
                continue
            intervals.append((float(m['start']), float(m['end']), style))
    parts = []
    for item in words:
        text = escape(str(item.get('word', '')))
        try:
            start, end = float(item['start']), float(item['end'])
            midpoint = (start + end) / 2
            style = next((kind for a, b, kind in intervals
                          if end > start and a <= midpoint < b), None)
        except (KeyError, TypeError, ValueError):
            style = None
        parts.append(f'<mark class="si-mark-{style}">{text}</mark>' if style else text)
    return ' '.join(parts)


def waveform_envelope(audio, sample_rate, max_bins=1000):
    """Büyük kayıtlarda tepe değerlerini koruyan, sınırlı boyutlu dalga zarfı."""
    signal = np.asarray(audio)
    if signal.ndim != 1 or not len(signal) or sample_rate <= 0 or max_bins < 1:
        raise ValueError("Geçersiz dalga formu parametreleri.")
    step = max(1, math.ceil(len(signal) / max_bins))
    rows = []
    for start in range(0, len(signal), step):
        chunk = signal[start:start + step]
        rows.append({"Zaman": start / sample_rate, "Alt": float(np.min(chunk)),
                     "Üst": float(np.max(chunk))})
    return rows
