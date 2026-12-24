import math
from pathlib import Path
import pandas as pd


RESULT_COLUMNS = [
    "keyword",
    "start",
    "end",
    "duration",
    "confidence"
]


def create_results_table(results):
    dataframe = pd.DataFrame(
        results,
        columns=RESULT_COLUMNS
    )

    if dataframe.empty:
        return dataframe

    dataframe = dataframe.sort_values(
        by="start"
    ).reset_index(drop=True)

    return dataframe


def calculate_statistics(results):
    dataframe = create_results_table(results)

    if dataframe.empty:
        return {
            "total_matches": 0,
            "unique_keywords": 0,
            "total_duration": 0.0,
            "average_confidence": None
        }

    confidence = dataframe["confidence"].mean()

    return {
        "total_matches": len(dataframe),
        "unique_keywords": int(
            dataframe["keyword"].nunique()
        ),
        "total_duration": round(
            float(dataframe["duration"].sum()), 3
        ),
        "average_confidence": (
            round(float(confidence), 4)
            if pd.notna(confidence)
            else None
        )
    }


def create_csv_bytes(results):
    dataframe = create_results_table(results)

    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


COMBINED_COLUMNS = [
    "keyword", "matched_word", "start", "end", "duration",
    "confidence", "similarity", "match_type"
]


def create_combined_csv_bytes(results, fuzzy_results):
    """Tam ve yaklasik eslesmeleri tek UTF-8 BOM CSV dosyasina yazar.

    Tam eslesmede matched_word normalizasyon sonrasi eslesen ifadedir.
    Benzerlik metinsel bir skordur; model guveninden farklidir.
    """
    rows = [
        dict(item, matched_word=item.get("matched_word", item["keyword"]),
             similarity=100.0, match_type="exact")
        for item in results
    ]
    rows.extend(dict(item, match_type="fuzzy") for item in fuzzy_results)
    dataframe = pd.DataFrame(rows, columns=COMBINED_COLUMNS)
    dataframe = dataframe.sort_values(by="start", kind="stable")
    return dataframe.to_csv(index=False).encode("utf-8-sig")


FUZZY_COLUMN_LABELS = {
    "keyword": "Aranan kelime",
    "matched_word": "Algılanan ifade",
    "start": "Başlangıç (sn)",
    "end": "Bitiş (sn)",
    "duration": "Süre (sn)",
    "confidence": "Güven skoru",
    "similarity": "Benzerlik (%)"
}


def create_fuzzy_table(fuzzy_results):
    """Yaklasik eslesmeleri Turkce sutun adlariyla tabloya cevirir."""

    dataframe = pd.DataFrame(
        fuzzy_results,
        columns=list(FUZZY_COLUMN_LABELS)
    )

    if not dataframe.empty:
        dataframe = dataframe.sort_values(
            by="start"
        ).reset_index(drop=True)

    return dataframe.rename(columns=FUZZY_COLUMN_LABELS)


def create_playback_options(
    results,
    fuzzy_results,
    audio_duration,
    padding=0.3
):
    """Bulunan her eslesme icin dinleme araligi olusturur.

    Kelimenin basi ve sonu kesilmesin diye iki yana 'padding'
    saniye eklenir; aralik ses suresinin disina tasmaz.

    Streamlit oynaticisi baslangic ve bitisi tam saniyeye
    indirir (int). Bu yuzden baslangic asagi, bitis yukari
    yuvarlanir; boylece kelime hicbir zaman kesilmez.
    """

    options = []

    matches = (
        [dict(item, match_type="exact") for item in results]
        + [dict(item, match_type="fuzzy") for item in fuzzy_results]
    )

    for match in sorted(matches, key=lambda item: item["start"]):

        start = math.floor(max(0.0, float(match["start"]) - padding))
        end = math.ceil(
            min(float(audio_duration), float(match["end"]) + padding)
        )

        if end <= start:
            continue

        if match["match_type"] == "fuzzy":
            label = (
                f"{match['keyword']} ≈ \"{match['matched_word']}\" "
                f"(%{match['similarity']:.0f})"
            )
        else:
            label = f"{match['keyword']} (tam eşleşme)"

        options.append({
            "label": (
                f"{float(match['start']):.2f} sn - {label}"
            ),
            "keyword": match["keyword"],
            "match_type": match["match_type"],
            "start": start,
            "end": end,
            "word_start": float(match["start"]),
            "word_end": float(match["end"])
        })

    return options


def export_csv(results, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_bytes(
        create_csv_bytes(results)
    )

    return output_path


if __name__ == "__main__":
    import json
    from src.keyword_search import search_keywords

    project_root = Path(__file__).resolve().parents[1]

    with (
        project_root / "data" / "mock_data.json"
    ).open("r", encoding="utf-8") as file:
        words = json.load(file)

    query = input("Aranacak kelimeler: ")

    search_output = search_keywords(
        words, query
    )

    results = search_output["results"]

    dataframe = create_results_table(results)

    print("\n--- SONUC TABLOSU ---\n")

    print(dataframe.to_string(index=False))

    print("\n--- ISTATISTIKLER ---\n")

    print(json.dumps(
        calculate_statistics(results),
        indent=4,
        ensure_ascii=False
    ))

    print(
        "\nBulunamayan kelimeler:",
        search_output["missing_keywords"]
    )

    output = export_csv(
        results,
        project_root
        / "outputs"
        / "results"
        / "keyword_results.csv"
    )

    print(f"\nCSV kaydedildi: {output}")