"""Zero-shot and fine-tuned Whisper evaluation on FLEURS Nepali (test split).

Example:
    python -m asr.evaluate_asr --models openai/whisper-small openai/whisper-large-v3-turbo \
        Dragneel/whisper-small-nepali outputs/whisper-small-ne
"""

import argparse
import json
import time
from pathlib import Path

import torch

from asr.fleurs import load_split
from asr.text_norm import normalize


def load_model(model_id, device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    return processor, model.to(device).eval()


def transcribe(processor, model, audios, device, batch_size=16, num_beams=1):
    texts = []
    dtype = next(model.parameters()).dtype
    for i in range(0, len(audios), batch_size):
        feats = processor.feature_extractor(audios[i:i + batch_size], sampling_rate=16000,
                                            return_tensors="pt").input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(feats, language="ne", task="transcribe",
                                 num_beams=num_beams, max_new_tokens=225)
        texts.extend(processor.batch_decode(ids, skip_special_tokens=True))
    return texts


def score(refs, hyps):
    import jiwer

    refs_n = [normalize(r) for r in refs]
    hyps_n = [normalize(h) for h in hyps]
    keep = [i for i, r in enumerate(refs_n) if r]
    refs_n = [refs_n[i] for i in keep]
    hyps_n = [hyps_n[i] for i in keep]
    return {"wer": jiwer.wer(refs_n, hyps_n), "cer": jiwer.cer(refs_n, hyps_n), "n": len(keep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="fleurs_ne")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_split(args.split, args.cache, args.limit)
    audios = [d["audio"] for d in data]
    refs = [d["text"] for d in data]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "asr_metrics.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for model_id in args.models:
        try:
            processor, model = load_model(model_id, device)
            start = time.time()
            hyps = transcribe(processor, model, audios, device, args.batch_size)
        except Exception as err:  # keep going if one model cannot be loaded
            print(f"{model_id}: skipped ({err})")
            continue
        secs = time.time() - start
        m = score(refs, hyps)
        for g, name in [(0, "male"), (1, "female")]:
            idx = [i for i, d in enumerate(data) if d["gender"] == g]
            if idx:
                m[f"wer_{name}"] = score([refs[i] for i in idx], [hyps[i] for i in idx])["wer"]
        audio_secs = sum(len(a) for a in audios) / 16000
        m["real_time_factor"] = secs / audio_secs
        m["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        summary[model_id] = m
        print(f"{model_id:50s} WER={m['wer']:.3f} CER={m['cer']:.3f} RTF={m['real_time_factor']:.3f}")
        safe = model_id.strip("/").replace("/", "_")
        with (out / f"asr_{safe}_{args.split}.jsonl").open("w", encoding="utf-8") as f:
            for d, h in zip(data, hyps):
                f.write(json.dumps({"id": d["id"], "ref": d["text"], "hyp": h}, ensure_ascii=False) + "\n")
        summary_path.write_text(json.dumps(summary, indent=2))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
