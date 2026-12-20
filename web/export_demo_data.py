"""Export the red-flag rules and the case-level results for the browser demo.

Writes:
    rules.json : the red-flag patterns, negation words and number words, read by
                 a JavaScript port of triage/redflags.py
    data.json  : every case at every simulated ASR noise level, with the rule
                 decision and, when prediction files exist in results/, the
                 decisions of each LLM system

    python -m web.export_demo_data --out ../personalwebsite/projects/nepali-voice-triage
"""

import argparse
import glob
import json
import zlib
from pathlib import Path

from eval.asr_noise import add_asr_noise
from triage import redflags

ROOT = Path(__file__).resolve().parents[1]
NOISE = [0.0, 0.1, 0.2, 0.3]


def export_rules():
    return {
        "negations": list(redflags.NEGATIONS),
        "number_words": redflags.NUMBER_WORDS,
        "flags": {name: [{"stems": list(a.stems), "neg_ok": a.neg_ok, "whole_text": a.whole_text}
                         for a in alts] for name, alts in redflags.RED_FLAGS.items()},
    }


def load_llm_predictions():
    preds = {}  # (set, wer, id) -> {system: level}
    systems = []
    for path in sorted(glob.glob(str(ROOT / "results/triage_*_predictions.jsonl"))):
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        if not rows or rows[0].get("llm") is None and rows[0].get("llm+rules") is None:
            continue
        name = Path(path).name[len("triage_"):-len("_predictions.jsonl")]
        systems += [name, f"{name}+rules"]
        for r in rows:
            key = (r["set"], float(r["wer"]), r["id"])
            preds.setdefault(key, {})[name] = r["llm"]
            preds[key][f"{name}+rules"] = r["llm+rules"]
            preds[key][f"{name}__reason"] = r.get("reason_en")
    return preds, systems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    llm, systems = load_llm_predictions()
    cases = []
    for set_name, fname in [("dev", "triage_cases.jsonl"), ("heldout", "triage_cases_heldout.jsonl")]:
        for line in open(ROOT / "data" / fname, encoding="utf-8"):
            c = json.loads(line)
            c["set"] = set_name
            c["runs"] = {}
            for wer in NOISE:
                text = add_asr_noise(c["text"], wer, seed=zlib.crc32(c["id"].encode())) if wer else c["text"]
                flags = redflags.detect(text)
                run = {"text": text, "flags": flags, "rules": "emergency" if flags else "soon"}
                run.update(llm.get((set_name, wer, c["id"]), {}))
                c["runs"][f"{wer:g}"] = run
            cases.append(c)

    metrics, msystems = {}, []
    for f in sorted(glob.glob(str(ROOT / "results/triage_*_metrics.json"))):
        for k, v in json.load(open(f)).items():
            if "|" not in k:
                continue
            set_name, wer, sys_ = k.split("|")
            metrics[f"{set_name}|{float(wer.split('=')[1]):g}|{sys_}"] = {
                kk: v[kk] for kk in ("n", "accuracy", "under_triage_rate", "emergency_recall") if kk in v}
            if sys_ not in msystems:
                msystems.append(sys_)
    for s_ in msystems:
        if s_ not in systems and s_ != "rules":
            systems.append(s_)

    (out / "rules.json").write_text(json.dumps(export_rules(), ensure_ascii=False), encoding="utf-8")
    (out / "data.json").write_text(json.dumps({"systems": ["rules"] + systems, "noise": NOISE,
                                               "metrics": metrics, "cases": cases}, ensure_ascii=False), encoding="utf-8")
    print(f"exported {len(cases)} cases, systems: {['rules'] + systems}")


if __name__ == "__main__":
    main()
