"""Evaluate triage systems on the Nepali case sets.

For every case (and every simulated ASR noise level) the LLM is called
once; from that single call two systems are scored:

    <model>          : LLM decision alone
    <model>+rules    : LLM decision with the red-flag safety floor

A rules-only system is always scored as well.

Example:
    python -m eval.run_triage_eval --backend hf --model Qwen/Qwen3-8B --noise 0 0.1 0.2 0.3
    python -m eval.run_triage_eval --backend gemini --noise 0 0.2
    python -m eval.run_triage_eval --backend rules
"""

import argparse
import json
import random
import time
import zlib
from collections import Counter
from pathlib import Path

from eval.asr_noise import add_asr_noise
from triage import redflags
from triage.protocol import LEVEL_RANK, LEVELS, combine

ROOT = Path(__file__).resolve().parents[1]
SETS = {"dev": ROOT / "data/triage_cases.jsonl", "heldout": ROOT / "data/triage_cases_heldout.jsonl"}


def load(name):
    return [json.loads(line) for line in SETS[name].open(encoding="utf-8")]


def metrics(gold, pred):
    n = len(gold)
    pred = [p if p in LEVEL_RANK else "soon" for p in pred]  # unparsed -> middle level
    correct = sum(g == p for g, p in zip(gold, pred))
    under = sum(LEVEL_RANK[p] < LEVEL_RANK[g] for g, p in zip(gold, pred))
    over = sum(LEVEL_RANK[p] > LEVEL_RANK[g] for g, p in zip(gold, pred))
    emerg = [p for g, p in zip(gold, pred) if g == "emergency"]
    f1s = []
    for lv in LEVELS:
        tp = sum(g == lv and p == lv for g, p in zip(gold, pred))
        fp = sum(g != lv and p == lv for g, p in zip(gold, pred))
        fn = sum(g == lv and p != lv for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    confusion = Counter(f"{g}->{p}" for g, p in zip(gold, pred))
    return {
        "n": n,
        "accuracy": correct / n,
        "macro_f1": sum(f1s) / len(f1s),
        "under_triage_rate": under / n,
        "over_triage_rate": over / n,
        "emergency_recall": sum(p == "emergency" for p in emerg) / len(emerg) if emerg else None,
        "confusion": dict(confusion),
    }


def bootstrap_ci(gold, pred, key, reps=1000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(gold)))
    vals = []
    for _ in range(reps):
        sample = [rng.choice(idx) for _ in idx]
        m = metrics([gold[i] for i in sample], [pred[i] for i in sample])
        if m[key] is not None:
            vals.append(m[key])
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def make_backend(args):
    if args.backend == "hf":
        from triage.llm import HFBackend
        return HFBackend(args.model)
    if args.backend == "gemini":
        from triage.llm import GeminiBackend
        return GeminiBackend(args.model)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rules", "hf", "gemini"], default="rules")
    ap.add_argument("--model", default=None)
    ap.add_argument("--sets", nargs="+", default=["dev", "heldout"])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0])
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between API calls")
    args = ap.parse_args()
    if args.backend == "hf" and not args.model:
        args.model = "Qwen/Qwen3-8B"

    backend = make_backend(args)
    tag = backend.name if backend else "rules"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {}
    for set_name in args.sets:
        cases = load(set_name)
        for wer in args.noise:
            gold, p_rules, p_llm, p_both = [], [], [], []
            for case in cases:
                text = add_asr_noise(case["text"], wer, seed=zlib.crc32(case["id"].encode())) if wer > 0 else case["text"]
                flags = redflags.detect(text)
                rule = "emergency" if flags else None
                llm = backend.triage(text) if backend else None
                if args.sleep:
                    time.sleep(args.sleep)
                llm_level = llm["urgency"] if llm else None
                gold.append(case["label"])
                p_rules.append(rule or "soon")
                p_llm.append(llm_level)
                p_both.append(combine(llm_level, rule))
                rows.append({
                    "set": set_name, "wer": wer, "id": case["id"], "type": case["type"],
                    "gold": case["label"], "text": text, "rule_flags": flags,
                    "llm": llm_level, "llm+rules": combine(llm_level, rule) if backend else None,
                    "parsed": llm["parsed"] if llm else None,
                    "reason_en": llm["reason_en"] if llm else None,
                })
            systems = {"rules": p_rules}
            if backend:
                systems[tag] = p_llm
                systems[f"{tag}+rules"] = p_both
            for sys_name, pred in systems.items():
                m = metrics(gold, pred)
                m["accuracy_ci95"] = bootstrap_ci(gold, pred, "accuracy")
                m["under_triage_ci95"] = bootstrap_ci(gold, pred, "under_triage_rate")
                summary[f"{set_name}|wer={wer}|{sys_name}"] = m
                print(f"{set_name:8s} wer={wer:.2f} {sys_name:28s} acc={m['accuracy']:.3f} "
                      f"macroF1={m['macro_f1']:.3f} under={m['under_triage_rate']:.3f} "
                      f"over={m['over_triage_rate']:.3f} emergR={m['emergency_recall']}")

    safe = tag.replace("/", "_")
    (out_dir / f"triage_{safe}_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (out_dir / f"triage_{safe}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
