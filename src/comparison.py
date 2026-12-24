"""Orijinal ve gurultusu azaltilmis sesin analiz sonuclarini karsilastirir."""

from src.keyword_search import (
    parse_keywords,
    normalize_word,
    is_valid_word,
    search_keywords,
    search_fuzzy
)
from src.transcription import analyze_audio


def _mean(values):

    values = [value for value in values if value is not None]

    if not values:
        return None

    return round(sum(values) / len(values), 4)


def summarize_search(words, query, threshold=85, fuzzy=True):
    """Bir transkripsiyon icin kelime bazli arama ozetini cikarir."""

    keywords = parse_keywords(query)

    exact_output = search_keywords(words, query)

    per_keyword = {}

    for keyword in keywords:

        exact = [
            item for item in exact_output["results"]
            if item["keyword"] == keyword
        ]

        approximate = (
            search_fuzzy(words, keyword, threshold)
            if fuzzy else []
        )

        per_keyword[keyword] = {
            "exact_count": len(exact),
            "fuzzy_count": len(approximate),
            "found": bool(exact or approximate),
            "best_similarity": (
                100.0 if exact
                else max(
                    (item["similarity"] for item in approximate),
                    default=None
                )
            ),
            "mean_confidence": _mean(
                [item["confidence"] for item in exact + approximate]
            )
        }

    return {
        "keywords": per_keyword,
        "found_keywords": sum(
            item["found"] for item in per_keyword.values()
        ),
        "total_keywords": len(keywords),
        "exact_matches": sum(
            item["exact_count"] for item in per_keyword.values()
        ),
        "fuzzy_matches": sum(
            item["fuzzy_count"] for item in per_keyword.values()
        ),
        "word_count": len(words),
        "mean_word_confidence": _mean(
            [item.get("confidence") for item in words]
        )
    }


def _score(summary):
    """Karsilastirma onceligi: bulunan kelime > tam eslesme > guven."""

    return (
        summary["found_keywords"],
        summary["exact_matches"],
        summary["mean_word_confidence"] or 0
    )


def _keyword_change(original, processed):

    original_score = (
        original["found"],
        original["exact_count"],
        original["best_similarity"] or 0
    )

    processed_score = (
        processed["found"],
        processed["exact_count"],
        processed["best_similarity"] or 0
    )

    if processed_score > original_score:
        return "improved"

    if processed_score < original_score:
        return "worse"

    return "same"


def compare_summaries(original, processed):
    """Iki arama ozetini kelime kelime ve toplamda karsilastirir."""

    rows = []

    for keyword, original_item in original["keywords"].items():

        processed_item = processed["keywords"][keyword]

        rows.append({
            "keyword": keyword,
            "original_exact": original_item["exact_count"],
            "processed_exact": processed_item["exact_count"],
            "original_similarity": original_item["best_similarity"],
            "processed_similarity": processed_item["best_similarity"],
            "original_confidence": original_item["mean_confidence"],
            "processed_confidence": processed_item["mean_confidence"],
            "change": _keyword_change(original_item, processed_item)
        })

    original_score = _score(original)
    processed_score = _score(processed)

    if processed_score > original_score:
        better = "processed"
    elif processed_score < original_score:
        better = "original"
    else:
        better = "equal"

    return {
        "keywords": rows,
        "better": better
    }


def compare_analyses(
    audio_path,
    query,
    threshold=85,
    fuzzy=True,
    noise_strength=0.75,
    **analysis_kwargs
):
    """Sesi gurultu azaltmasiz ve gurultu azaltmali olarak iki kez
    analiz eder, ayni kelimeleri iki sonucta arar ve karsilastirir.

    analysis_kwargs: analyze_audio'ya aktarilir
    (model_size, language, vad_filter, normalize).
    """

    if not parse_keywords(query):
        raise ValueError("En az bir anahtar kelime girilmeli.")

    original_analysis = analyze_audio(
        audio_path,
        noise_reduction=False,
        **analysis_kwargs
    )

    processed_analysis = analyze_audio(
        audio_path,
        noise_reduction=True,
        noise_strength=noise_strength,
        **analysis_kwargs
    )

    return compare_analysis_results(
        original_analysis,
        processed_analysis,
        query,
        threshold,
        fuzzy
    )


def compare_analysis_results(
    original_analysis,
    processed_analysis,
    query,
    threshold=85,
    fuzzy=True
):
    """Onceden yapilmis iki analizi karsilastirir (Whisper calistirmaz)."""

    original_summary = summarize_search(
        original_analysis["words"], query, threshold, fuzzy
    )

    processed_summary = summarize_search(
        processed_analysis["words"], query, threshold, fuzzy
    )

    comparison = compare_summaries(
        original_summary, processed_summary
    )

    return {
        "query": query,
        "noise": original_analysis["noise"],
        "original": {
            "analysis": original_analysis,
            "summary": original_summary
        },
        "processed": {
            "analysis": processed_analysis,
            "summary": processed_summary
        },
        "keywords": comparison["keywords"],
        "better": comparison["better"]
    }


def _valid_analysis_words(analysis):
    """Ses sinirlari ve guven degeri gecerli olan kelimeler."""
    import math

    duration = float(analysis["metadata"]["audio_duration"])
    valid = []
    for item in analysis["words"]:
        if not is_valid_word(item):
            continue
        try:
            start, end = float(item["start"]), float(item["end"])
            confidence = float(item["confidence"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= duration + 0.001 and math.isfinite(confidence) and 0 <= confidence <= 1:
            valid.append((normalize_word(item["word"]), start, end, confidence))
    return sorted(valid, key=lambda item: item[1])


def select_analysis(original, processed):
    """Sorgudan bagimsiz, ihtiyatli otomatik secim; dogruluk garantisi degil.

    Islenmis sesi ancak iki metnin zaman uyumu yeterliyse ve guven
    artisi belirginse secer. Esikler deneysel olarak dogrulanmalidir.
    """
    from bisect import bisect_left
    from collections import defaultdict

    a = _valid_analysis_words(original)
    b = _valid_analysis_words(processed)
    invalid_a = 1 - len(a) / max(1, len(original["words"]))
    invalid_b = 1 - len(b) / max(1, len(processed["words"]))
    mean_a = sum(w[3] for w in a) / max(1, len(a))
    mean_b = sum(w[3] for w in b) / max(1, len(b))
    by_token = defaultdict(list)
    for index, (token, start, end, confidence) in enumerate(b):
        by_token[token].append((start, end, index))
    starts = {token: [x[0] for x in rows] for token, rows in by_token.items()}
    used = set()
    for token, start, end, confidence in a:
        rows = by_token.get(token, [])
        if not rows:
            continue
        # Aday baslangici en fazla 1 saniye uzak olabilir.
        i = bisect_left(starts[token], start - 1.0)
        best = None
        best_iou = 0.0
        while i < len(rows) and rows[i][0] <= start + 1.0:
            bs, be, index = rows[i]
            overlap = max(0.0, min(end, be) - max(start, bs))
            iou = overlap / (max(end, be) - min(start, bs))
            if index not in used and iou >= 0.3 and iou > best_iou:
                best, best_iou = index, iou
            i += 1
        if best is not None:
            used.add(best)

    agreement = len(used) / max(1, len(a), len(b))
    use_processed = bool(
        a and b and agreement >= 0.60
        and mean_b - mean_a >= 0.05 - 1e-9
        and invalid_b <= invalid_a + 1e-9
    )
    return {
        "selected": "processed" if use_processed else "original",
        "agreement": round(agreement, 4),
        "original_confidence": round(mean_a, 4),
        "processed_confidence": round(mean_b, 4),
        "reason": (
            "Zaman ve metin uyumu yeterli, güven skoru arttı."
            if use_processed else
            "İşlenmiş ses için yeterli güven ve uyum kanıtı yok; orijinal korundu."
        )
    }

def merge_keyword_results(original, processed, query, threshold=85, fuzzy=True,
                          primary="original"):
    """Iki analizden sorgu bazli, deneysel ve ihtiyatli eslesme birlestirme."""
    import math

    def valid_words(analysis):
        duration = float(analysis["metadata"]["audio_duration"])
        return [
            dict(w, start=float(w["start"]), end=float(w["end"]),
                 confidence=float(w["confidence"]))
            for w in analysis["words"]
            if is_valid_word(w) and float(w["end"]) <= duration + 0.001
            and isinstance(w.get("confidence"), (int, float))
            and math.isfinite(w["confidence"]) and 0 <= w["confidence"] <= 1
        ]

    def iou(a, b):
        overlap = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
        return overlap / (max(a["end"], b["end"]) - min(a["start"], b["start"]))

    analyses = {"original": original, "processed": processed}
    secondary = "processed" if primary == "original" else "original"
    base, other = valid_words(analyses[primary]), valid_words(analyses[secondary])
    keywords = parse_keywords(query)
    exact = [dict(m, source=primary) for m in search_keywords(base, query)["results"]]
    approximate = [
        dict(m, source=primary) for k in keywords
        for m in search_fuzzy(base, k, threshold)
    ]
    agreement = select_analysis(original, processed)["agreement"]

    if agreement >= 0.60:
        for candidate in search_keywords(other, query)["results"]:
            same = lambda m: m["keyword"] == candidate["keyword"] and iou(m, candidate) >= 0.3
            if any(same(m) for m in exact):
                continue
            support = [m for m in approximate if same(m)]
            confidence = candidate["confidence"]
            # Alternatif tam eslesme: yakin yaklasik eslesme veya
            # ayni zaman diliminde yeterli konusma kaniti gerekir.
            duration = candidate["end"] - candidate["start"]
            spans = sorted((max(candidate["start"], w["start"]),
                            min(candidate["end"], w["end"])) for w in base
                           if w["end"] > candidate["start"] and w["start"] < candidate["end"])
            covered = 0.0
            last = candidate["start"]
            for start, end in spans:
                covered += max(0.0, end - max(start, last))
                last = max(last, end)
            corroborated = any(confidence >= 0.45 and
                               confidence >= m["confidence"] - 0.25 for m in support)
            if corroborated or (confidence >= 0.70 and covered / duration >= 0.50):
                exact.append(dict(candidate, source=secondary))
                approximate = [m for m in approximate if not same(m)]

    exact.sort(key=lambda m: m["start"])
    approximate = sorted(approximate, key=lambda m: m["start"]) if fuzzy else []
    counts = {k: sum(m["keyword"] == k for m in exact) for k in keywords}
    return {"results": exact, "counts": counts,
            "missing_keywords": [k for k in keywords if not counts[k]],
            "total_matches": len(exact)}, approximate
