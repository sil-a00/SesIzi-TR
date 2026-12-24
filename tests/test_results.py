import json
import io
from pathlib import Path

import pytest
import pandas as pd

from src.keyword_search import search_keywords

from src.results import (
    create_results_table,
    calculate_statistics,
    create_csv_bytes,
    create_combined_csv_bytes,
    export_csv
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def results():

    with (
        PROJECT_ROOT
        / "data"
        / "mock_data.json"
    ).open("r", encoding="utf-8") as file:

        words = json.load(file)

    output = search_keywords(
        words,
        "bilgisayar, yapay zekâ"
    )

    return output["results"]


def test_table_creation(results):

    dataframe = create_results_table(results)

    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) == 3


def test_table_columns(results):

    dataframe = create_results_table(results)

    assert list(dataframe.columns) == [
        "keyword",
        "start",
        "end",
        "duration",
        "confidence"
    ]


def test_sorting(results):

    dataframe = create_results_table(
        list(reversed(results))
    )

    assert dataframe["start"].is_monotonic_increasing


def test_total_matches(results):

    stats = calculate_statistics(results)

    assert stats["total_matches"] == 3


def test_unique_keywords(results):

    stats = calculate_statistics(results)

    assert stats["unique_keywords"] == 2


def test_total_duration(results):

    stats = calculate_statistics(results)

    assert stats["total_duration"] == pytest.approx(3.0)


def test_average_confidence(results):

    stats = calculate_statistics(results)

    assert stats["average_confidence"] == pytest.approx(
        0.9467, abs=0.0001
    )


def test_empty_results():

    stats = calculate_statistics([])

    assert stats["total_matches"] == 0
    assert stats["total_duration"] == 0
    assert stats["average_confidence"] is None



def test_csv_encoding(results):
    csv_data = create_csv_bytes(results)

    decoded = csv_data.decode("utf-8-sig")

    assert "yapay zeka" in decoded

    turkish_csv = create_csv_bytes([
        {**results[0], "keyword": "\u00e7oklu ortam"}
    ])

    assert "\u00e7oklu ortam" in turkish_csv.decode("utf-8-sig")


def test_csv_export(results, tmp_path):

    output = tmp_path / "results.csv"

    export_csv(results, output)

    assert output.is_file()

    dataframe = pd.read_csv(output)

    assert len(dataframe) == 3

# YAKLASIK ESLESME TABLOSU VE DINLEME

from src.results import create_fuzzy_table, create_playback_options


FUZZY = [
    {
        "keyword": "yapay zeka",
        "matched_word": "Yapayı zeka",
        "start": 13.91,
        "end": 14.85,
        "duration": 0.94,
        "confidence": 0.77,
        "similarity": 95.24,
        "match_type": "fuzzy"
    },
    {
        "keyword": "çoklu ortam",
        "matched_word": "çuklu ortam",
        "start": 4.25,
        "end": 6.15,
        "duration": 1.9,
        "confidence": 0.84,
        "similarity": 90.91,
        "match_type": "fuzzy"
    }
]

EXACT = [
    {
        "keyword": "bilgisayar",
        "start": 0.1,
        "end": 0.8,
        "duration": 0.7,
        "confidence": 0.98
    },
    {
        "keyword": "bilgisayar",
        "start": 20.17,
        "end": 20.99,
        "duration": 0.82,
        "confidence": 0.99
    }
]


def test_fuzzy_table_has_turkish_columns():

    table = create_fuzzy_table(FUZZY)

    assert list(table.columns) == [
        "Aranan kelime",
        "Algılanan ifade",
        "Başlangıç (sn)",
        "Bitiş (sn)",
        "Süre (sn)",
        "Güven skoru",
        "Benzerlik (%)"
    ]
    assert "match_type" not in table.columns


def test_fuzzy_table_sorted_by_start():

    table = create_fuzzy_table(FUZZY)

    assert list(table["Başlangıç (sn)"]) == [4.25, 13.91]


def test_fuzzy_table_empty():

    table = create_fuzzy_table([])

    assert table.empty
    assert "Aranan kelime" in table.columns


def test_playback_options_sorted_and_labeled():

    options = create_playback_options(EXACT, FUZZY, audio_duration=31.0)

    assert [option["keyword"] for option in options] == [
        "bilgisayar", "çoklu ortam", "yapay zeka", "bilgisayar"
    ]
    assert options[0]["match_type"] == "exact"
    assert "tam eşleşme" in options[0]["label"]
    assert options[1]["match_type"] == "fuzzy"
    assert "çuklu ortam" in options[1]["label"]
    assert "%91" in options[1]["label"]


def test_playback_padding():

    options = create_playback_options([], FUZZY[:1], audio_duration=31.0)

    # 13.91 - 0.3 = 13.61 -> 13, 14.85 + 0.3 = 15.15 -> 16
    assert options[0]["start"] == 13
    assert options[0]["end"] == 16
    assert options[0]["word_start"] == 13.91
    assert options[0]["word_end"] == 14.85


def test_playback_range_is_whole_seconds_and_contains_word():

    # Streamlit oynaticisi kesirli saniyeyi int() ile keser;
    # aralik tam saniye olmali ve kelimeyi payiyla kapsamali.
    options = create_playback_options(EXACT, FUZZY, audio_duration=31.0)

    for option in options:
        assert isinstance(option["start"], int)
        assert isinstance(option["end"], int)
        assert option["start"] <= option["word_start"] - 0.3 + 1e-9 \
            or option["start"] == 0
        assert option["end"] >= option["word_end"] + 0.3 - 1e-9


def test_playback_clipped_to_audio_bounds():

    options = create_playback_options(
        EXACT, [], audio_duration=21.0
    )

    assert options[0]["start"] == 0
    assert options[1]["end"] == 21


def test_playback_empty():

    assert create_playback_options([], [], audio_duration=10) == []


# BIRLESIK CSV TESTLERI

def read_combined_csv(exact, fuzzy):
    return pd.read_csv(io.BytesIO(create_combined_csv_bytes(exact, fuzzy)))


def test_combined_csv_columns_and_order():
    table = read_combined_csv(EXACT, FUZZY)
    assert list(table.columns) == [
        "keyword", "matched_word", "start", "end", "duration",
        "confidence", "similarity", "match_type"
    ]
    assert len(table) == 4
    assert list(table["start"]) == [0.1, 4.25, 13.91, 20.17]
    assert list(table["match_type"]) == ["exact", "fuzzy", "fuzzy", "exact"]


def test_combined_csv_preserves_exact_values():
    table = read_combined_csv(EXACT, [])
    assert list(table["keyword"]) == ["bilgisayar", "bilgisayar"]
    assert list(table["matched_word"]) == list(table["keyword"])
    assert list(table["similarity"]) == [100.0, 100.0]
    assert list(table["confidence"]) == pytest.approx([0.98, 0.99])
    assert list(table["end"]) == pytest.approx([0.8, 20.99])
    assert list(table["duration"]) == pytest.approx([0.7, 0.82])


def test_combined_csv_fuzzy_only():
    table = read_combined_csv([], FUZZY)
    assert list(table["matched_word"]) == ["çuklu ortam", "Yapayı zeka"]
    assert list(table["similarity"]) == pytest.approx([90.91, 95.24])
    assert list(table["match_type"]) == ["fuzzy", "fuzzy"]
    assert list(table["end"]) == pytest.approx([6.15, 14.85])
    assert list(table["duration"]) == pytest.approx([1.9, 0.94])
    assert list(table["confidence"]) == pytest.approx([0.84, 0.77])


def test_combined_csv_empty():
    table = read_combined_csv([], [])
    assert table.empty
    assert len(table.columns) == 8


def test_combined_csv_utf8_bom():
    payload = create_combined_csv_bytes(EXACT, FUZZY)
    assert payload.startswith(b"\xef\xbb\xbf")
    assert "çoklu ortam" in payload.decode("utf-8-sig")
    assert "çuklu ortam" in payload.decode("utf-8-sig")


def test_combined_csv_does_not_mutate_inputs():
    import copy
    exact, fuzzy = copy.deepcopy(EXACT), copy.deepcopy(FUZZY)
    create_combined_csv_bytes(exact, fuzzy)
    assert exact == EXACT
    assert fuzzy == FUZZY
