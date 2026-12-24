import math
import unicodedata
from rapidfuzz import fuzz

def normalize_word(word):

    word = unicodedata.normalize("NFC", word)

    word = word.replace("I", "\u0131")
    word = word.replace("\u0130", "i")

    word = word.lower()

    word = word.translate(str.maketrans({
        "\u00e2": "a",
        "\u00ee": "i",
        "\u00fb": "u"
    }))

    word = "".join(
        char for char in word
        if not unicodedata.category(char).startswith("P")
    )

    return " ".join(word.split())

def is_valid_word(item):

    try:
        start = float(item["start"])
        end = float(item["end"])

        return (
            bool(normalize_word(item["word"]))
            and math.isfinite(start)
            and math.isfinite(end)
            and start >= 0
            and end > start
        )

    except (KeyError, TypeError, ValueError):
        return False

def parse_keywords(query):
    keywords = []

    for part in query.split(","):
        keyword = " ".join(
            normalize_word(part).split()
        )

        if keyword and keyword not in keywords:
            keywords.append(keyword)

    return keywords


def search_keyword(words, keyword, max_gap=1.0):
    target = normalize_word(keyword).split()

    if not target:
        return []

    valid_words = [
    item for item in words
    if is_valid_word(item)
    ]

    valid_words = sorted(
        valid_words,
        key=lambda item: item["start"]
    )

    normalized_words = [
        normalize_word(item["word"])
        for item in valid_words
    ]

    results = []
    target_length = len(target)

    for i in range(
        len(valid_words) - target_length + 1
    ):

        window = normalized_words[
            i:i + target_length
        ]

        if window != target:
            continue

        matched = valid_words[
            i:i + target_length
        ]

        gaps_valid = all(
            matched[j + 1]["start"]
            - matched[j]["end"] <= max_gap
            for j in range(len(matched) - 1)
        )

        if not gaps_valid:
            continue

        start = matched[0]["start"]
        end = matched[-1]["end"]

        confidences = [
            item["confidence"]
            for item in matched
            if item.get("confidence") is not None
        ]

        confidence = (
            round(
                sum(confidences) / len(confidences), 4
            )
            if confidences else None
        )

        results.append({
            "keyword": " ".join(target),
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "confidence": confidence
        })

    return results


def search_keywords(words, query):
    keywords = parse_keywords(query)

    all_results = []
    missing_keywords = []
    counts = {}

    for keyword in keywords:

        matches = search_keyword(words, keyword)

        counts[keyword] = len(matches)

        if not matches:
            missing_keywords.append(keyword)

        all_results.extend(matches)

    all_results.sort(
        key=lambda item: item["start"]
    )

    return {
        "results": all_results,
        "counts": counts,
        "missing_keywords": missing_keywords,
        "total_matches": len(all_results)
    }

def search_fuzzy(
    words,
    keyword,
    threshold=85,
    max_gap=1.0
):

    if not 0 <= threshold <= 100:
        raise ValueError("Gecersiz benzerlik esigi.")

    target = normalize_word(keyword)

    if not target:
        return []

    target_tokens = target.split()
    target_length = len(target_tokens)

    valid_words = sorted(
        [
            item for item in words
            if is_valid_word(item)
        ],
        key=lambda item: item["start"]
    )

    results = []

    for i in range(
        len(valid_words) - target_length + 1
    ):

        matched = valid_words[
            i:i + target_length
        ]

        normalized_tokens = [
            normalize_word(item["word"])
            for item in matched
        ]

        candidate = " ".join(
            normalized_tokens
        )

        # Kesin eslesmeleri tekrar ekleme
        if candidate == target:
            continue

        # Kelimeler arasindaki zaman boslugu
        gaps_valid = all(
            matched[j + 1]["start"]
            - matched[j]["end"] <= max_gap
            for j in range(len(matched) - 1)
        )

        if not gaps_valid:
            continue

        # Tum ifadenin benzerligi
        similarity = fuzz.ratio(
            target,
            candidate
        )

        if similarity < threshold:
            continue

        # Cok kelimeli ifadelerde her kelimeyi
        # ayrica kontrol et
        if target_length > 1:

            token_scores = [
                fuzz.ratio(a, b)
                for a, b in zip(
                    target_tokens,
                    normalized_tokens
                )
            ]

            if min(token_scores) < 60:
                continue

        start = float(matched[0]["start"])
        end = float(matched[-1]["end"])

        confidences = [
            float(item["confidence"])
            for item in matched
            if item.get("confidence") is not None
        ]

        confidence = (
            round(
                sum(confidences)
                / len(confidences), 4
            )
            if confidences else None
        )

        original_phrase = " ".join(
            item["word"].strip()
            for item in matched
        )

        results.append({
            "keyword": target,
            "matched_word": original_phrase,
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "confidence": confidence,
            "similarity": round(similarity, 2),
            "match_type": "fuzzy"
        })

    return sorted(
        results,
        key=lambda item: item["start"]
    )