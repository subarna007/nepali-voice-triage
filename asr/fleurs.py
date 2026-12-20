"""Load the Nepali (ne_np) split of Google FLEURS from its parquet files.

Audio is decoded with soundfile directly from the parquet bytes, which
avoids depending on the datasets Audio feature (and its decoder backends).
FLEURS ne_np: train 3,332 / validation 305 / test 726 utterances, 16 kHz.
"""

import io
from pathlib import Path

import numpy as np

PARQUET_URL = "https://huggingface.co/api/datasets/google/fleurs/parquet/ne_np/{split}/0.parquet"


def download(split, cache_dir="fleurs_ne"):
    import requests

    path = Path(cache_dir) / f"{split}.parquet"
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(PARQUET_URL.format(split=split), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


def decode_audio(audio_field, target_sr=16000):
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
    return data.astype(np.float32)


def load_split(split, cache_dir="fleurs_ne", limit=None):
    """Return a list of dicts: id, audio (float32 16 kHz), text, gender."""
    import pyarrow.parquet as pq

    table = pq.read_table(download(split, cache_dir), columns=["id", "audio", "transcription",
                                                             "raw_transcription", "gender"])
    rows = table.to_pylist()
    if limit:
        rows = rows[:limit]
    return [{"id": r["id"], "audio": decode_audio(r["audio"]),
             "text": r["raw_transcription"] or r["transcription"], "gender": r["gender"]}
            for r in rows]
