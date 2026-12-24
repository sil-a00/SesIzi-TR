from unittest.mock import patch

import pytest

from src.comparison import (
    compare_analyses,
    compare_summaries,
    summarize_search
)


def word(text, start, end, confidence=0.9):

    return {
        "word": text,
        "start": start,
        "end": end,
        "confidence": confidence
    }


# Gurultulu seste Whisper'in hatali cozumledigi ornek
NOISY_WORDS = [
    word("Bugün", 0.0, 0.4, 0.8),
    word("çuklu", 0.5, 0.9, 0.6),
    word("ortam", 1.0, 1.4, 0.7),
    word("dersinde", 1.5, 2.0, 0.8),
    word("bilgisayar", 2.1, 2.8, 0.9)
]

# Gurultu azaltma sonrasi dogru cozumlenen ornek
CLEAN_WORDS = [
    word("Bugün", 0.0, 0.4, 0.95),
    word("çoklu", 0.5, 0.9, 0.9),
    word("ortam", 1.0, 1.4, 0.92),
    word("dersinde", 1.5, 2.0, 0.93),
    word("bilgisayar", 2.1, 2.8, 0.97)
]

QUERY = "çoklu ortam, bilgisayar, yapay zeka"


def fake_analysis(words, noise_reduction):

    return {
        "words": words,
        "text": " ".join(item["word"] for item in words),
        "metadata": {"audio_duration": 3.0},
        "performance": {"inference_time": 1.0},
        "noise": {
            "mode": noise_reduction,
            "noise_reduction_applied": bool(noise_reduction),
            "estimated_snr_db": 8.0,
            "noise_level": "high",
            "recommend_noise_reduction": True
        }
    }


def fake_analyze(original_words, processed_words):

    def _analyze(audio_path, noise_reduction=False, **kwargs):

        words = processed_words if noise_reduction else original_words

        return fake_analysis(words, noise_reduction)

    return _analyze


# ARAMA OZETI

def test_summary_counts_exact_and_fuzzy():

    summary = summarize_search(NOISY_WORDS, QUERY)

    assert summary["total_keywords"] == 3
    assert summary["exact_matches"] == 1
    assert summary["fuzzy_matches"] == 1
    assert summary["found_keywords"] == 2
    assert summary["word_count"] == 5


def test_summary_per_keyword_details():

    summary = summarize_search(NOISY_WORDS, QUERY)

    keywords = summary["keywords"]

    assert keywords["bilgisayar"]["exact_count"] == 1
    assert keywords["bilgisayar"]["best_similarity"] == 100.0

    assert keywords["çoklu ortam"]["exact_count"] == 0
    assert keywords["çoklu ortam"]["fuzzy_count"] == 1
    assert 85 <= keywords["çoklu ortam"]["best_similarity"] < 100

    assert keywords["yapay zeka"]["found"] is False
    assert keywords["yapay zeka"]["best_similarity"] is None
    assert keywords["yapay zeka"]["mean_confidence"] is None


def test_summary_without_fuzzy():

    summary = summarize_search(NOISY_WORDS, QUERY, fuzzy=False)

    assert summary["fuzzy_matches"] == 0
    assert summary["keywords"]["çoklu ortam"]["found"] is False


def test_summary_mean_word_confidence():

    summary = summarize_search(NOISY_WORDS, QUERY)

    assert summary["mean_word_confidence"] == pytest.approx(0.76)


# KARSILASTIRMA

def test_processed_better_when_more_exact_matches():

    original = summarize_search(NOISY_WORDS, QUERY)
    processed = summarize_search(CLEAN_WORDS, QUERY)

    result = compare_summaries(original, processed)

    assert result["better"] == "processed"

    rows = {row["keyword"]: row for row in result["keywords"]}

    assert rows["çoklu ortam"]["change"] == "improved"
    assert rows["çoklu ortam"]["original_exact"] == 0
    assert rows["çoklu ortam"]["processed_exact"] == 1
    assert rows["bilgisayar"]["change"] == "same"
    assert rows["yapay zeka"]["change"] == "same"


def test_original_better_when_processing_loses_words():

    original = summarize_search(CLEAN_WORDS, QUERY)
    processed = summarize_search(NOISY_WORDS[:3], QUERY)

    result = compare_summaries(original, processed)

    assert result["better"] == "original"

    rows = {row["keyword"]: row for row in result["keywords"]}

    assert rows["bilgisayar"]["change"] == "worse"


def test_equal_results():

    summary = summarize_search(CLEAN_WORDS, QUERY)

    result = compare_summaries(summary, summary)

    assert result["better"] == "equal"
    assert all(row["change"] == "same" for row in result["keywords"])


def test_confidence_breaks_ties():

    lower = [dict(item, confidence=0.5) for item in CLEAN_WORDS]

    result = compare_summaries(
        summarize_search(lower, QUERY),
        summarize_search(CLEAN_WORDS, QUERY)
    )

    assert result["better"] == "processed"


# IKI ANALIZ

def test_compare_analyses_runs_both_versions():

    with patch(
        "src.comparison.analyze_audio",
        side_effect=fake_analyze(NOISY_WORDS, CLEAN_WORDS)
    ) as mocked:

        result = compare_analyses(
            "ses.wav", QUERY, language="tr"
        )

    assert mocked.call_count == 2

    calls = [call.kwargs for call in mocked.call_args_list]

    assert calls[0]["noise_reduction"] is False
    assert calls[1]["noise_reduction"] is True
    assert calls[1]["noise_strength"] == 0.75
    assert all(call["language"] == "tr" for call in calls)

    assert result["better"] == "processed"
    assert result["noise"]["estimated_snr_db"] == 8.0
    assert result["original"]["summary"]["exact_matches"] == 1
    assert result["processed"]["summary"]["exact_matches"] == 2
    assert result["original"]["analysis"]["words"] == NOISY_WORDS


def test_compare_analyses_passes_noise_strength():

    with patch(
        "src.comparison.analyze_audio",
        side_effect=fake_analyze(CLEAN_WORDS, CLEAN_WORDS)
    ) as mocked:

        compare_analyses("ses.wav", QUERY, noise_strength=0.5)

    assert mocked.call_args_list[1].kwargs["noise_strength"] == 0.5


def test_compare_analyses_requires_keyword():

    with patch("src.comparison.analyze_audio") as mocked:

        with pytest.raises(ValueError):
            compare_analyses("ses.wav", " , ")

    mocked.assert_not_called()


from src.comparison import select_analysis


def test_auto_selection_accepts_consistent_confidence_gain():
    original = fake_analysis(NOISY_WORDS, False)
    processed = fake_analysis(CLEAN_WORDS, True)
    result = select_analysis(original, processed)
    assert result["selected"] == "processed"
    assert result["agreement"] == pytest.approx(0.8)


def test_auto_selection_rejects_extra_unconfirmed_words():
    original = fake_analysis(CLEAN_WORDS, False)
    extras = [word("uydurma", 0.1, 0.2, 0.99) for _ in range(10)]
    processed = fake_analysis(CLEAN_WORDS + extras, True)
    assert select_analysis(original, processed)["selected"] == "original"


def test_auto_selection_rejects_invalid_timestamps():
    original = fake_analysis(NOISY_WORDS, False)
    processed = fake_analysis(CLEAN_WORDS + [word("hata", 4, 5)], True)
    assert select_analysis(original, processed)["selected"] == "original"


def test_auto_selection_keeps_original_on_tie():
    assert select_analysis(
        fake_analysis(CLEAN_WORDS, False), fake_analysis(CLEAN_WORDS, True)
    )["selected"] == "original"


def test_auto_selection_rejects_shifted_timestamps():
    original = fake_analysis([word("ses", 0.1, 0.4, 0.5)], False)
    processed = fake_analysis([word("ses", 1.5, 1.8, 0.99)], True)
    assert select_analysis(original, processed)["selected"] == "original"


from src.comparison import merge_keyword_results


def test_merge_upgrades_fuzzy_and_does_not_duplicate():
    output, fuzzy = merge_keyword_results(
        fake_analysis(NOISY_WORDS, False), fake_analysis(CLEAN_WORDS, True), QUERY)
    assert output["counts"] == {"çoklu ortam": 1, "bilgisayar": 1, "yapay zeka": 0}
    assert not fuzzy
    assert output["results"][0]["source"] == "processed"


def test_merge_rejects_unconfirmed_outside_speech():
    other = CLEAN_WORDS + [word("telefon", 2.85, 2.99, 0.99)]
    output, _ = merge_keyword_results(
        fake_analysis(CLEAN_WORDS, False), fake_analysis(other, True), "telefon")
    assert not output["results"]


def test_merge_rejects_invalid_time():
    other = CLEAN_WORDS + [word("telefon", 4, 5, 0.99)]
    output, _ = merge_keyword_results(
        fake_analysis(CLEAN_WORDS, False), fake_analysis(other, True), "telefon")
    assert not output["results"]


def test_merge_rejects_low_agreement():
    other = [word("telefon", 0.0, 0.4, 0.99)]
    output, _ = merge_keyword_results(
        fake_analysis(CLEAN_WORDS, False), fake_analysis(other, True), "telefon")
    assert not output["results"]


def test_merge_keeps_repeated_occurrences():
    words = CLEAN_WORDS + [word("bilgisayar", 2.85, 2.99)]
    output, _ = merge_keyword_results(
        fake_analysis(words, False), fake_analysis(words, True), "bilgisayar")
    assert output["counts"]["bilgisayar"] == 2


def test_merge_respects_fuzzy_off():
    output, fuzzy = merge_keyword_results(
        fake_analysis(NOISY_WORDS, False), fake_analysis(NOISY_WORDS, True),
        "çoklu ortam", fuzzy=False)
    assert not output["results"] and not fuzzy
