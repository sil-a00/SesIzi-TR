
from pathlib import Path

import noisereduce as nr
import av
import numpy as np
import soundfile as sf

from faster_whisper.audio import decode_audio


TARGET_SAMPLE_RATE = 16000


def get_audio_info(audio_path):
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Ses dosyasi bulunamadi: {audio_path}"
        )

    with av.open(str(audio_path)) as container:

        if not container.streams.audio:
            raise ValueError("Dosyada ses akisi bulunamadi.")

        stream = container.streams.audio[0]

        if stream.duration is not None:
            duration = float(
                stream.duration * stream.time_base
            )
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = None

        return {
            "filename": audio_path.name,
            "duration": round(duration, 3)
            if duration is not None else None,
            "sample_rate": stream.codec_context.sample_rate,
            "channels": stream.codec_context.channels,
            "format": container.format.name,
            "codec": stream.codec_context.name,
            "file_size_bytes": audio_path.stat().st_size
        }


def load_audio(audio_path):
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Ses dosyasi bulunamadi: {audio_path}"
        )

    audio = decode_audio(
        str(audio_path),
        sampling_rate=TARGET_SAMPLE_RATE
    )

    if len(audio) == 0:
        raise ValueError("Ses dosyasi bos.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Gecersiz ses verisi.")

    return audio, TARGET_SAMPLE_RATE


def normalize_audio(audio):
    peak = np.max(np.abs(audio))

    if peak == 0:
        return audio.copy()

    return (audio / peak * 0.95).astype(np.float32)


def reduce_noise(audio, sample_rate, strength=0.75):

    if not 0 <= strength <= 1:
        raise ValueError("Gurultu azaltma seviyesi gecersiz.")

    if len(audio) == 0:
        raise ValueError("Ses verisi bos.")

    if np.max(np.abs(audio)) == 0:
        return audio.copy()

    cleaned_audio = nr.reduce_noise(
        y=audio,
        sr=sample_rate,
        stationary=False,
        prop_decrease=strength
    )

    return np.asarray(
        cleaned_audio,
        dtype=np.float32
    )




def preprocess_audio(
    audio_path,
    normalize=False,
    noise_reduction=False,
    noise_strength=0.75
):

    audio, sample_rate = load_audio(audio_path)

    if noise_reduction:
        audio = reduce_noise(
            audio,
            sample_rate,
            strength=noise_strength
        )

    if normalize:
        audio = normalize_audio(audio)

    return audio, sample_rate



def save_audio(audio, sample_rate, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    sf.write(
        str(output_path),
        audio,
        sample_rate,
        subtype="PCM_16"
    )

    return output_path


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 2:
        raise SystemExit(
            "Kullanim: python src/audio_processing.py SES_DOSYASI"
        )

    input_path = sys.argv[1]

    print("\n--- ORIJINAL SES BILGILERI ---")

    info = get_audio_info(input_path)

    print(json.dumps(info, indent=4, ensure_ascii=False))

    audio, sample_rate = preprocess_audio(
        input_path,
        normalize=False
    )

    print("\n--- ISLENMIS SES BILGILERI ---")

    print(f"Ornekleme frekansi: {sample_rate} Hz")
    print("Kanal sayisi: 1")
    print(f"Ornek sayisi: {len(audio)}")
    print(f"Ses suresi: {len(audio) / sample_rate:.3f} sn")
    print(f"Maksimum genlik: {np.max(np.abs(audio)):.4f}")

    output = save_audio(
        audio,
        sample_rate,
        "temp/processed_audio.wav"
    )

    print(f"\nKaydedilen dosya: {output}")
