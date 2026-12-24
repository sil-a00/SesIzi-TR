"""Dogruluk ve performans degerlendirmesi.

data/annotations/ icindeki dogru metin ve kelime zamanlarini kullanarak
sistemi farkli gurultu seviyelerinde, gurultu azaltmali ve azaltmasiz
olarak olcer.

Kullanim:
    python -m src.evaluation
    python -m src.evaluation --snr 20 10 5 0 --model small
"""

import json
import tempfile
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from src.audio_processing import load_audio, save_audio
from src.keyword_search import (
    normalize_word,
    parse_keywords,
    search_keywords,
    search_fuzzy
)
from src.transcription import analyze_audio


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotations"
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"

# None: gurultu eklenmemis orijinal kayit
DEFAULT_SNR_LEVELS = (None, 20, 10, 5, 0)

# Bulunan kelime ile dogru zaman araligi arasinda izin verilen fark
TIME_TOLERANCE = 0.5


# ANNOTASYON

def load_annotation(path):

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        annotation = json.load(file)

    for field in ("audio_file", "transcript", "keywords"):
        if field not in annotation:
            raise ValueError(
                f"{path.name}: '{field}' alani eksik."
            )

    for item in annotation["keywords"]:
        if not item["start"] < item["end"]:
            raise ValueError(
                f"{path.name}: gecersiz zaman araligi {item}"
            )

    return annotation


def search_query(annotation):
    """Aranacak kelimeler: dogru kelimeler + olmayan (yaniltici) kelimeler."""

    keywords = [item["keyword"] for item in annotation["keywords"]]
    keywords += annotation.get("distractors", [])

    return ", ".join(keywords)


# METIN DOGRULUGU

def normalize_text(text):

    return " ".join(
        token for token in (
            normalize_word(word) for word in text.split()
        )
        if token
    )


def text_error_rates(reference, hypothesis):
    """Kelime (WER) ve karakter (CER) hata oranlari."""

    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)

    if not reference:
        raise ValueError("Dogru metin bos olamaz.")

    if not hypothesis:
        return {"wer": 1.0, "cer": 1.0}

    return {
        "wer": round(float(jiwer.wer(reference, hypothesis)), 4),
        "cer": round(float(jiwer.cer(reference, hypothesis)), 4)
    }


# KELIME BULMA DOGRULUGU

def find_detections(words, query, threshold=85, fuzzy=True):

    detections = [
        dict(item, match_type="exact")
        for item in search_keywords(words, query)["results"]
    ]

    if fuzzy:
        for keyword in parse_keywords(query):
            detections += search_fuzzy(words, keyword, threshold)

    return sorted(detections, key=lambda item: item["start"])


def _overlaps(detection, truth, tolerance):

    return (
        detection["start"] <= truth["end"] + tolerance
        and detection["end"] >= truth["start"] - tolerance
    )


def match_detections(detections, ground_truth, tolerance=TIME_TOLERANCE):
    """Bulunan kelimeleri dogru kelimelerle eslestirir.

    Ayni kelime ve ortusen zaman araligi -> dogru bulma (TP).
    Eslesmeyen bulma -> yanlis alarm (FP).
    Bulunamayan dogru kelime -> kacirilan (FN).
    """

    truths = [
        dict(item, keyword=normalize_word(item["keyword"]))
        for item in ground_truth
    ]

    used = [False] * len(truths)

    true_positives = []
    false_positives = []
    start_errors = []

    for detection in detections:

        keyword = normalize_word(detection["keyword"])

        match_index = next(
            (
                index for index, truth in enumerate(truths)
                if not used[index]
                and truth["keyword"] == keyword
                and _overlaps(detection, truth, tolerance)
            ),
            None
        )

        if match_index is None:
            false_positives.append(detection)
        else:
            used[match_index] = True
            true_positives.append(detection)
            start_errors.append(abs(
                float(detection["start"])
                - float(truths[match_index]["start"])
            ))

    false_negatives = [
        truth for truth, is_used in zip(truths, used)
        if not is_used
    ]

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        # Dogru bulunan her kelimenin baslangic zamani farki (sn)
        "start_errors": start_errors
    }


def detection_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    if tp:
        f1 = 2 * precision * recall / (precision + recall)
    elif tp + fp + fn:
        # Hic dogru bulma yoksa basari sifirdir
        f1 = 0.0
    else:
        f1 = None

    def _round(value):
        return round(value, 4) if value is not None else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1)
    }


def evaluate_analysis(analysis, annotation, threshold=85):
    """Tek bir analiz sonucunu dogru verilerle karsilastirir."""

    query = search_query(annotation)

    result = text_error_rates(
        annotation["transcript"], analysis["text"]
    )

    for name, fuzzy in (("exact", False), ("combined", True)):

        detections = find_detections(
            analysis["words"], query, threshold, fuzzy
        )

        matched = match_detections(detections, annotation["keywords"])

        result[name] = detection_metrics(
            len(matched["true_positives"]),
            len(matched["false_positives"]),
            len(matched["false_negatives"])
        )

        errors = matched["start_errors"]

        result[name]["start_error_mean"] = (
            round(float(np.mean(errors)), 4) if errors else None
        )
        result[name]["start_error_max"] = (
            round(float(np.max(errors)), 4) if errors else None
        )

        result[name]["false_positive_list"] = [
            f"{item['keyword']}@{float(item['start']):.2f}"
            for item in matched["false_positives"]
        ]

        result[name]["missed_list"] = [
            f"{item['keyword']}@{float(item['start']):.2f}"
            for item in matched["false_negatives"]
        ]

    return result


# GURULTU EKLEME

def add_noise(audio, snr_db, seed=0):
    """Sese istenen SNR'da beyaz gurultu ekler (tekrarlanabilir)."""

    if snr_db is None:
        return audio.copy()

    rng = np.random.default_rng(seed)

    signal_power = float(np.mean(audio.astype(np.float64) ** 2))

    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = rng.normal(0, np.sqrt(noise_power), len(audio))

    return (audio + noise).astype(np.float32)


# DEGERLENDIRME

def evaluate_file(
    annotation,
    audio_path,
    snr_levels=DEFAULT_SNR_LEVELS,
    threshold=85,
    noise_strength=0.75,
    **analysis_kwargs
):
    """Bir kaydi tum gurultu seviyelerinde ve iki modda degerlendirir."""

    audio, sample_rate = load_audio(audio_path)

    rows = []

    with tempfile.TemporaryDirectory() as temp_dir:

        for snr_db in snr_levels:

            noisy_path = Path(temp_dir) / f"snr_{snr_db}.wav"

            save_audio(
                add_noise(audio, snr_db), sample_rate, noisy_path
            )

            for noise_reduction in (False, True):

                analysis = analyze_audio(
                    str(noisy_path),
                    noise_reduction=noise_reduction,
                    noise_strength=noise_strength,
                    **analysis_kwargs
                )

                scores = evaluate_analysis(
                    analysis, annotation, threshold
                )

                noise = analysis["noise"]

                rows.append({
                    "file": annotation["audio_file"],
                    "added_snr_db": (
                        "orijinal" if snr_db is None else snr_db
                    ),
                    "estimated_snr_db": noise.get("estimated_snr_db"),
                    "noise_reduction": noise_reduction,
                    "auto_choice": bool(
                        noise.get("recommend_noise_reduction")
                    ) == noise_reduction,
                    "wer": scores["wer"],
                    "cer": scores["cer"],
                    "exact_precision": scores["exact"]["precision"],
                    "exact_recall": scores["exact"]["recall"],
                    "exact_f1": scores["exact"]["f1"],
                    "precision": scores["combined"]["precision"],
                    "recall": scores["combined"]["recall"],
                    "f1": scores["combined"]["f1"],
                    "tp": scores["combined"]["tp"],
                    "fp": scores["combined"]["fp"],
                    "fn": scores["combined"]["fn"],
                    "start_error_mean": scores["combined"][
                        "start_error_mean"
                    ],
                    "start_error_max": scores["combined"][
                        "start_error_max"
                    ],
                    "false_positives": "; ".join(
                        scores["combined"]["false_positive_list"]
                    ),
                    "missed": "; ".join(
                        scores["combined"]["missed_list"]
                    ),
                    "inference_time": analysis["performance"][
                        "inference_time"
                    ],
                    "rtf": analysis["performance"]["rtf"],
                    "hypothesis": analysis["text"]
                })

    return rows


def _pooled_metrics(subset):
    """Kayitlarin TP/FP/FN toplamlarindan metrik hesaplar.

    Oranlarin ortalamasi alinmaz: hic bulma olmayan kayitta precision
    tanimsizdir ve ortalamadan dusmesi sonucu oldugundan iyi gosterir.
    """

    metrics = detection_metrics(
        int(subset["tp"].sum()),
        int(subset["fp"].sum()),
        int(subset["fn"].sum())
    )

    # Ortalama zaman hatasi: her dogru bulma esit agirlikli
    tp = subset["tp"].astype(float)
    error_sum = (subset["start_error_mean"].astype(float) * tp).sum(
        min_count=1
    ) if "start_error_mean" in subset else None

    start_error = (
        round(float(error_sum / tp.sum()), 4)
        if error_sum is not None and pd.notna(error_sum) and tp.sum()
        else None
    )

    return pd.Series({
        "wer": round(float(subset["wer"].mean()), 4),
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "fp": metrics["fp"],
        "start_error": start_error
    })


def summarize(rows):
    """Gurultu seviyesine gore ozet: kapali / acik / otomatik."""

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        return dataframe

    noise_reduction = dataframe["noise_reduction"].astype(bool)
    auto_choice = dataframe["auto_choice"].astype(bool)

    modes = {
        "kapali": dataframe[~noise_reduction],
        "acik": dataframe[noise_reduction],
        "otomatik": dataframe[auto_choice]
    }

    level_order = list(dict.fromkeys(dataframe["added_snr_db"]))

    parts = []

    for mode, subset in modes.items():

        grouped = subset.groupby(
            "added_snr_db", sort=False
        ).apply(_pooled_metrics, include_groups=False)

        grouped.columns = [
            f"{metric}_{mode}" for metric in grouped.columns
        ]

        parts.append(grouped)

    summary = pd.concat(parts, axis=1).reindex(level_order)

    return summary.reset_index()


def run_evaluation(
    annotation_dir=ANNOTATION_DIR,
    audio_dir=AUDIO_DIR,
    output_dir=OUTPUT_DIR,
    snr_levels=DEFAULT_SNR_LEVELS,
    threshold=85,
    **analysis_kwargs
):

    annotation_paths = sorted(Path(annotation_dir).glob("*.json"))

    if not annotation_paths:
        raise FileNotFoundError(
            f"Annotasyon bulunamadi: {annotation_dir}"
        )

    rows = []

    for path in annotation_paths:

        annotation = load_annotation(path)

        audio_path = Path(audio_dir) / annotation["audio_file"]

        if not audio_path.is_file():
            print(f"Atlandi (ses dosyasi yok): {audio_path.name}")
            continue

        print(f"Degerlendiriliyor: {audio_path.name}")

        rows += evaluate_file(
            annotation,
            audio_path,
            snr_levels=snr_levels,
            threshold=threshold,
            **analysis_kwargs
        )

    details = pd.DataFrame(rows)
    summary = summarize(rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    details.to_csv(
        output_dir / "evaluation_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        output_dir / "evaluation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return details, summary


if __name__ == "__main__":

    import argparse
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--snr",
        nargs="*",
        type=float,
        default=[20, 10, 5, 0],
        help="Eklenecek gurultu seviyeleri (dB). Orijinal her zaman dahil."
    )

    parser.add_argument("--model", default="small")
    parser.add_argument("--threshold", type=int, default=85)

    parser.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "Whisper'i calistirmadan, kayitli "
            "evaluation_details.csv dosyasindan ozeti yeniden uretir."
        )
    )

    args = parser.parse_args()

    if args.summary_only:

        details = pd.read_csv(
            OUTPUT_DIR / "evaluation_details.csv",
            encoding="utf-8-sig"
        )

        summary = summarize(details)

        summary.to_csv(
            OUTPUT_DIR / "evaluation_summary.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.set_option("display.width", 200)

        print(summary.to_string(index=False))

        raise SystemExit(0)

    details, summary = run_evaluation(
        snr_levels=[None] + [
            int(value) if value.is_integer() else value
            for value in args.snr
        ],
        threshold=args.threshold,
        model_size=args.model,
        language="tr",
        vad_filter=True
    )

    pd.set_option("display.width", 200)

    print("\n--- OZET (gurultu seviyesine gore) ---\n")
    print(summary.to_string(index=False))

    print(f"\nSonuclar kaydedildi: {OUTPUT_DIR}")
