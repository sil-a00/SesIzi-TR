
from pathlib import Path
from functools import lru_cache

import json
import time
import psutil
import numpy as np

from faster_whisper import WhisperModel
from src.adaptive_processing import adaptive_preprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AVAILABLE_MODELS = [
    "base",
    "small",
    "medium"
]


@lru_cache(maxsize=1)
def load_model(model_size="small"):

    if model_size not in AVAILABLE_MODELS:
        raise ValueError("Gecersiz model secimi.")

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(PROJECT_ROOT / "models")
    )

    return model


def analyze_audio(
    audio_path,
    model_size="small",
    language="tr",
    # VAD kapaliyken Whisper kaydin sonundaki sessizlige metin
    # uydurabiliyor (test kaydinda 14 kelime); bu yuzden varsayilan acik.
    vad_filter=True,
    normalize=False,
    noise_reduction=False,
    noise_strength=0.75
):

    total_start = time.perf_counter()

    process = psutil.Process()

    ram_before = process.memory_info().rss / (1024 ** 2)

    audio, sample_rate, noise_decision = adaptive_preprocess(
        audio_path,
        noise_reduction=noise_reduction,
        noise_strength=noise_strength,
        normalize=normalize
    )

    audio_duration = len(audio) / sample_rate

    model_start = time.perf_counter()

    model = load_model(model_size)

    model_loading_time = (
        time.perf_counter() - model_start
    )

    inference_start = time.perf_counter()

    words = []
    full_text = []

    detected_language = language

    if np.max(np.abs(audio)) > 0:

        segments, info = model.transcribe(
            audio,
            language=language,
            beam_size=5,
            word_timestamps=True,
            vad_filter=vad_filter
        )

        detected_language = info.language

        for segment in segments:

            full_text.append(segment.text.strip())

            for word in segment.words or []:

                words.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "confidence": round(
                        word.probability, 4
                    )
                })

    inference_time = (
        time.perf_counter() - inference_start
    )

    total_time = time.perf_counter() - total_start

    ram_after = process.memory_info().rss / (1024 ** 2)

    return {
        "words": words,
        "text": " ".join(full_text),

        "metadata": {
            "model": model_size,
            "language": detected_language,
            "audio_duration": round(
                audio_duration, 3
            ),
            "sample_rate": sample_rate,
            "word_count": len(words),
            "vad_filter": vad_filter,
            "normalize": normalize
        },

        "noise": noise_decision,

        "performance": {
            "model_loading_time": round(
                model_loading_time, 3
            ),
            "inference_time": round(
                inference_time, 3
            ),
            "total_time": round(total_time, 3),
            "rtf": round(
                inference_time / audio_duration, 4
            ),
            "ram_before_mb": round(ram_before, 2),
            "ram_after_mb": round(ram_after, 2),
            "ram_difference_mb": round(
                ram_after - ram_before, 2
            )
        }
    }


def transcribe_audio(audio_path, **kwargs):

    result = analyze_audio(
        audio_path,
        **kwargs
    )

    return result["words"]


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_path")

    parser.add_argument(
        "--model",
        choices=AVAILABLE_MODELS,
        default="small"
    )

    parser.add_argument(
        "--language",
        choices=["tr", "auto"],
        default="tr"
    )

    parser.add_argument(
        "--vad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Konusma olmayan bolumleri ayikla (varsayilan: acik)."
    )

    parser.add_argument(
        "--normalize",
        action="store_true"
    )

    parser.add_argument(
        "--noise-reduction",
        choices=["auto", "on", "off"],
        default="off"
    )

    args = parser.parse_args()

    noise_modes = {
        "auto": "auto",
        "on": True,
        "off": False
    }

    result = analyze_audio(
        args.audio_path,
        model_size=args.model,
        language=None
        if args.language == "auto"
        else args.language,
        vad_filter=args.vad,
        normalize=args.normalize,
        noise_reduction=noise_modes[args.noise_reduction]
    )

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    output = (
        PROJECT_ROOT
        / "outputs"
        / "results"
        / "transcription_result.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output.open("w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nSonuclar kaydedildi: {output}")
