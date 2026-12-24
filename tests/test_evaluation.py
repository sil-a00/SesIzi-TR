import json
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from src.evaluation import (
    add_noise,
    detection_metrics,
    evaluate_analysis,
    find_detections,
    load_annotation,
    match_detections,
    normalize_text,
    run_evaluation,
    search_query,
    summarize,
    text_error_rates
)


def word(text, start, end, confidence=0.9):

    return {
        "word": text,
        "start": start,
        "end": end,
        "confidence": confidence
    }


ANNOTATION = {
    "audio_file": "test.wav",
    "transcript": "Bugün çoklu ortam dersinde bilgisayar kullandık.",
    "keywords": [
        {"keyword": "çoklu ortam", "start": 0.5, "end": 1.4},
        {"keyword": "bilgisayar", "start": 2.1, "end": 2.8}
    ],
    "distractors": ["matematik"]
}

PERFECT_WORDS = [
    word("Bugün", 0.0, 0.4),
    word("çoklu", 0.5, 0.9),
    word("ortam", 1.0, 1.4),
    word("dersinde", 1.5, 2.0),
    word("bilgisayar", 2.1, 2.8),
    word("kullandık.", 2.9, 3.5)
]


def analysis_from(words):

    return {
        "words": words,
        "text": " ".join(item["word"] for item in words),
        "performance": {"inference_time": 1.0, "rtf": 0.25},
        "noise": {
            "estimated_snr_db": 30.0,
            "recommend_noise_reduction": False
        }
    }


# ANNOTASYON

def test_load_annotation(tmp_path):

    path = tmp_path / "a.json"
    path.write_text(json.dumps(ANNOTATION), encoding="utf-8")

    assert load_annotation(path)["audio_file"] == "test.wav"


def test_load_annotation_missing_field(tmp_path):

    path = tmp_path / "a.json"
    path.write_text(json.dumps({"audio_file": "x.wav"}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_annotation(path)


def test_load_annotation_invalid_time(tmp_path):

    bad = dict(
        ANNOTATION,
        keywords=[{"keyword": "x", "start": 2.0, "end": 1.0}]
    )

    path = tmp_path / "a.json"
    path.write_text(json.dumps(bad), encoding="utf-8")

    with pytest.raises(ValueError):
        load_annotation(path)


def test_project_annotations_are_valid():

    from src.evaluation import ANNOTATION_DIR

    from pathlib import Path

    # Always validate the public example and any locally supplied annotations.
    fixture = Path(__file__).parent / "fixtures" / "example.json"
    paths = [fixture, *sorted(ANNOTATION_DIR.glob("*.json"))]

    assert fixture.is_file()

    for path in paths:
        annotation = load_annotation(path)
        assert annotation["keywords"]


def test_search_query_includes_distractors():

    query = search_query(ANNOTATION)

    assert "matematik" in query
    assert "çoklu ortam" in query


# METIN

def test_normalize_text():

    assert normalize_text("Merhaba, BUGÜN  Işık!") == "merhaba bugün ışık"


def test_perfect_transcript_has_zero_wer():

    rates = text_error_rates(
        ANNOTATION["transcript"],
        "bugün çoklu ortam dersinde bilgisayar kullandık"
    )

    assert rates == {"wer": 0.0, "cer": 0.0}


def test_wer_counts_wrong_words():

    rates = text_error_rates(
        "bir iki üç dört", "bir iki beş dört"
    )

    assert rates["wer"] == pytest.approx(0.25)


def test_empty_hypothesis():

    assert text_error_rates("bir iki", "")["wer"] == 1.0


# KELIME BULMA

def test_match_true_positive_false_positive_and_missed():

    detections = [
        {"keyword": "bilgisayar", "start": 2.2, "end": 2.7},
        {"keyword": "bilgisayar", "start": 9.0, "end": 9.5}
    ]

    result = match_detections(detections, ANNOTATION["keywords"])

    assert len(result["true_positives"]) == 1
    assert len(result["false_positives"]) == 1
    assert [item["keyword"] for item in result["false_negatives"]] == [
        "çoklu ortam"
    ]


def test_match_tolerance():

    detection = [{"keyword": "bilgisayar", "start": 3.1, "end": 3.4}]

    assert match_detections(
        detection, ANNOTATION["keywords"], tolerance=0.5
    )["true_positives"]

    assert not match_detections(
        detection, ANNOTATION["keywords"], tolerance=0.1
    )["true_positives"]


def test_one_truth_matches_only_once():

    detections = [
        {"keyword": "bilgisayar", "start": 2.1, "end": 2.8},
        {"keyword": "bilgisayar", "start": 2.1, "end": 2.8}
    ]

    result = match_detections(detections, ANNOTATION["keywords"])

    assert len(result["true_positives"]) == 1
    assert len(result["false_positives"]) == 1


def test_match_reports_start_error_of_true_positives():

    detections = [
        {"keyword": "bilgisayar", "start": 2.4, "end": 2.9},
        {"keyword": "çoklu ortam", "start": 0.3, "end": 1.4},
        {"keyword": "bilgisayar", "start": 9.0, "end": 9.5}
    ]

    result = match_detections(detections, ANNOTATION["keywords"])

    # Yanlis alarmin zamani hataya katilmaz
    assert result["start_errors"] == pytest.approx([0.3, 0.2])


def test_evaluate_analysis_reports_start_error():

    shifted = [
        dict(item, start=item["start"] + 0.2, end=item["end"] + 0.2)
        for item in PERFECT_WORDS
    ]

    scores = evaluate_analysis(analysis_from(shifted), ANNOTATION)

    assert scores["combined"]["start_error_mean"] == pytest.approx(0.2)
    assert scores["combined"]["start_error_max"] == pytest.approx(0.2)


def test_evaluate_analysis_start_error_none_without_detections():

    scores = evaluate_analysis(
        analysis_from([word("merhaba", 0.0, 0.5)]), ANNOTATION
    )

    assert scores["combined"]["start_error_mean"] is None


def test_summary_start_error_is_weighted_by_true_positives():

    rows = [
        {
            "added_snr_db": "orijinal", "noise_reduction": False,
            "auto_choice": True, "wer": 0.1,
            "tp": 3, "fp": 0, "fn": 0, "start_error_mean": 0.1
        },
        {
            "added_snr_db": "orijinal", "noise_reduction": False,
            "auto_choice": True, "wer": 0.1,
            "tp": 1, "fp": 0, "fn": 2, "start_error_mean": 0.5
        },
        {
            "added_snr_db": "orijinal", "noise_reduction": True,
            "auto_choice": False, "wer": 0.1,
            "tp": 0, "fp": 0, "fn": 3, "start_error_mean": None
        }
    ]

    summary = summarize(rows).iloc[0]

    # (3 * 0.1 + 1 * 0.5) / 4
    assert summary["start_error_kapali"] == pytest.approx(0.2)
    assert summary["start_error_acik"] is None or np.isnan(
        summary["start_error_acik"]
    )


def test_detection_metrics():

    metrics = detection_metrics(tp=3, fp=1, fn=1)

    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 0.75
    assert metrics["f1"] == 0.75


def test_detection_metrics_no_detections():

    metrics = detection_metrics(tp=0, fp=0, fn=2)

    assert metrics["precision"] is None
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_detection_metrics_nothing_to_find():

    assert detection_metrics(tp=0, fp=0, fn=0)["f1"] is None


def test_summary_pools_counts_instead_of_averaging_rates():

    # Bir kayitta hic bulma yok (precision tanimsiz), digerinde 1/2.
    # Oranlarin ortalamasi F1'i 0.67 gosterirdi; dogru deger 0.4.
    rows = [
        {
            "added_snr_db": 10, "noise_reduction": False,
            "auto_choice": True, "wer": 1.0,
            "tp": 0, "fp": 0, "fn": 3
        },
        {
            "added_snr_db": 10, "noise_reduction": False,
            "auto_choice": True, "wer": 0.5,
            "tp": 1, "fp": 0, "fn": 1
        },
        {
            "added_snr_db": 10, "noise_reduction": True,
            "auto_choice": False, "wer": 0.4,
            "tp": 2, "fp": 1, "fn": 2
        }
    ]

    summary = summarize(rows).iloc[0]

    assert summary["recall_kapali"] == pytest.approx(0.2)
    assert summary["precision_kapali"] == 1.0
    assert summary["f1_kapali"] == pytest.approx(0.3333, abs=1e-4)
    assert summary["wer_kapali"] == 0.75
    assert summary["recall_acik"] == 0.5
    assert summary["fp_acik"] == 1
    assert summary["recall_otomatik"] == summary["recall_kapali"]


def test_find_detections_exact_and_fuzzy():

    words = [word("çuklu", 0.5, 0.9), word("ortam", 1.0, 1.4)]

    exact_only = find_detections(words, "çoklu ortam", fuzzy=False)
    combined = find_detections(words, "çoklu ortam", fuzzy=True)

    assert exact_only == []
    assert combined[0]["match_type"] == "fuzzy"


def test_evaluate_perfect_analysis():

    scores = evaluate_analysis(analysis_from(PERFECT_WORDS), ANNOTATION)

    assert scores["wer"] == 0.0
    assert scores["exact"]["recall"] == 1.0
    assert scores["combined"]["precision"] == 1.0
    assert scores["combined"]["missed_list"] == []


def test_evaluate_fuzzy_improves_recall():

    words = [dict(item) for item in PERFECT_WORDS]
    words[1]["word"] = "çuklu"

    scores = evaluate_analysis(analysis_from(words), ANNOTATION)

    assert scores["exact"]["recall"] == 0.5
    assert scores["combined"]["recall"] == 1.0
    assert scores["wer"] > 0


# GURULTU

def test_add_noise_reaches_target_snr():

    t = np.arange(16000) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    noisy = add_noise(audio, 10)

    noise = noisy - audio
    snr = 10 * np.log10(np.mean(audio ** 2) / np.mean(noise ** 2))

    assert snr == pytest.approx(10, abs=0.3)
    assert noisy.dtype == np.float32


def test_add_noise_none_returns_copy():

    audio = np.ones(10, dtype=np.float32)

    result = add_noise(audio, None)

    assert np.array_equal(result, audio)
    assert result is not audio


def test_add_noise_is_reproducible():

    audio = np.zeros(100, dtype=np.float32) + 0.1

    assert np.array_equal(add_noise(audio, 5), add_noise(audio, 5))


# TAM DEGERLENDIRME

def fake_analyze(audio_path, noise_reduction=False, **kwargs):

    words = [dict(item) for item in PERFECT_WORDS]

    if not noise_reduction:
        words[4]["word"] = "bilgisyr"

    result = analysis_from(words)

    result["noise"] = {
        "estimated_snr_db": 8.0,
        "recommend_noise_reduction": True
    }

    return result


def test_run_evaluation_writes_results(tmp_path):

    annotation_dir = tmp_path / "annotations"
    audio_dir = tmp_path / "audio"
    output_dir = tmp_path / "out"

    annotation_dir.mkdir()
    audio_dir.mkdir()

    (annotation_dir / "test.json").write_text(
        json.dumps(ANNOTATION), encoding="utf-8"
    )

    sf.write(
        audio_dir / "test.wav",
        0.1 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000),
        16000
    )

    with patch(
        "src.evaluation.analyze_audio", side_effect=fake_analyze
    ) as mocked:

        details, summary = run_evaluation(
            annotation_dir, audio_dir, output_dir,
            snr_levels=(None, 5)
        )

    # 2 seviye x 2 mod
    assert mocked.call_count == 4
    assert len(details) == 4

    assert (output_dir / "evaluation_details.csv").is_file()
    assert (output_dir / "evaluation_summary.csv").is_file()

    off = details[~details["noise_reduction"]].iloc[0]
    on = details[details["noise_reduction"]].iloc[0]

    assert off["exact_recall"] == 0.5
    assert on["exact_recall"] == 1.0

    # Gurultu azaltma onerildigi icin otomatik secim "acik" satiridir
    assert bool(on["auto_choice"]) is True
    assert bool(off["auto_choice"]) is False

    assert list(summary["added_snr_db"]) == ["orijinal", 5]
    assert summary["wer_otomatik"].iloc[0] == summary["wer_acik"].iloc[0]


def test_run_evaluation_skips_missing_audio(tmp_path, capsys):

    annotation_dir = tmp_path / "annotations"
    annotation_dir.mkdir()

    (annotation_dir / "test.json").write_text(
        json.dumps(ANNOTATION), encoding="utf-8"
    )

    with patch("src.evaluation.analyze_audio") as mocked:

        details, summary = run_evaluation(
            annotation_dir, tmp_path / "yok", tmp_path / "out"
        )

    mocked.assert_not_called()
    assert details.empty
    assert "Atlandi" in capsys.readouterr().out


def test_run_evaluation_without_annotations(tmp_path):

    with pytest.raises(FileNotFoundError):
        run_evaluation(tmp_path, tmp_path, tmp_path / "out")


def test_summarize_empty():

    assert summarize([]).empty
