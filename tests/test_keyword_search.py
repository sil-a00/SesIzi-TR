from src.keyword_search import search_fuzzy
import json
from pathlib import Path

from src.keyword_search import (
    normalize_word,
    parse_keywords,
    search_keyword,
    search_keywords
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

with (PROJECT_ROOT / "data" / "mock_data.json").open(
    "r", encoding="utf-8"
) as file:
    WORDS = json.load(file)


def test_turkish_normalization():
    assert normalize_word("BİLGİSAYAR.") == "bilgisayar"
    assert normalize_word("IŞIK") == "ışık"


def test_single_keyword():
    assert len(search_keyword(WORDS, "bilgisayar")) == 2


def test_missing_keyword():
    assert search_keyword(WORDS, "telefon") == []


def test_exact_matching():
    assert search_keyword(WORDS, "bilgisayarlar") == []


def test_phrase_search():
    results = search_keyword(WORDS, "yapay zekâ")

    assert len(results) == 1
    assert results[0]["start"] == 3.80
    assert results[0]["end"] == 5.00
    assert results[0]["duration"] == 1.20


def test_multiple_keywords():
    output = search_keywords(
        WORDS,
        "bilgisayar, yapay zekâ, telefon"
    )

    assert output["total_matches"] == 3
    assert output["missing_keywords"] == ["telefon"]


def test_duplicate_keywords():
    assert parse_keywords(
        "bilgisayar, BİLGİSAYAR"
    ) == ["bilgisayar"]


def test_empty_query():
    output = search_keywords(WORDS, "")

    assert output["total_matches"] == 0


def test_wrong_word_order():
    assert search_keyword(WORDS, "zekâ yapay") == []


def test_phrase_gap():
    words = [
        {"word": "yapay", "start": 1.0, "end": 1.5},
        {"word": "zekâ", "start": 5.0, "end": 5.5}
    ]

    assert search_keyword(words, "yapay zekâ") == []
    from src.keyword_search import search_fuzzy


def test_fuzzy_typo():
    results = search_fuzzy(
        WORDS, "bilgisayr", threshold=85
    )
    assert len(results) == 2


def test_fuzzy_unrelated():
    results = search_fuzzy(
        WORDS, "telefon", threshold=85
    )
    assert results == []


def test_fuzzy_excludes_exact():
    results = search_fuzzy(
        WORDS, "bilgisayar", threshold=100
    )
    assert results == []


def test_fuzzy_empty():
    assert search_fuzzy(WORDS, "") == []


def test_fuzzy_threshold():
    results = search_fuzzy(
        WORDS, "bilgisayr", threshold=99
    )
    assert results == []

# Cok kelimeli yaklasik eslestirme testleri

def make_test_word(word, start, end):
    return {
        "word": word,
        "start": start,
        "end": end,
        "confidence": 0.90
    }


def test_fuzzy_multiword_typo():
    words = [
        make_test_word("\u00e7uklu", 1.0, 1.5),
        make_test_word("ortam", 1.5, 2.0)
    ]

    results = search_fuzzy(
        words, "\u00e7oklu ortam"
    )

    assert len(results) == 1
    assert results[0]["start"] == 1.0
    assert results[0]["end"] == 2.0
    assert results[0]["similarity"] >= 85


def test_fuzzy_multiword_extra_letter():
    words = [
        make_test_word("yapay\u0131", 2.0, 2.5),
        make_test_word("zeka", 2.5, 3.0)
    ]

    results = search_fuzzy(words, "yapay zeka")

    assert len(results) == 1


def test_fuzzy_multiword_unrelated():
    words = [
        make_test_word("guzel", 1.0, 1.5),
        make_test_word("hava", 1.5, 2.0)
    ]

    assert search_fuzzy(words, "yapay zeka") == []


def test_fuzzy_multiword_excludes_exact():
    words = [
        make_test_word("yapay", 1.0, 1.5),
        make_test_word("zeka", 1.5, 2.0)
    ]

    assert search_fuzzy(words, "yapay zeka") == []


def test_fuzzy_multiword_large_gap():
    words = [
        make_test_word("yapay\u0131", 1.0, 1.5),
        make_test_word("zeka", 5.0, 5.5)
    ]

    assert search_fuzzy(words, "yapay zeka") == []


def test_normalize_circumflex():
    assert normalize_word("zek\u00e2") == "zeka"


def test_normalize_turkish_uppercase():
    assert normalize_word("B\u0130LG\u0130SAYAR") == "bilgisayar"


def test_exact_zero_duration():
    words = [
        make_test_word("bilgisayar", 5.0, 5.0)
    ]

    assert search_keyword(words, "bilgisayar") == []


def test_fuzzy_zero_duration():
    words = [
        make_test_word("bilgisayr", 5.0, 5.0)
    ]

    assert search_fuzzy(words, "bilgisayar") == []


def test_exact_negative_duration():
    words = [
        make_test_word("bilgisayar", 5.0, 4.0)
    ]

    assert search_keyword(words, "bilgisayar") == []    