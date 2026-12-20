"""Figures for the paper, from results/*.json."""

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figs"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

COL = {"rules": "#9AAAB6", "Qwen3-8B": "#1F6F9E", "Qwen3-8B+rules": "#C0273D"}
NAME = {"rules": "Rules only", "Qwen3-8B": "Qwen3-8B", "Qwen3-8B+rules": "Qwen3-8B + rules"}


def load_triage():
    m = {}
    for f in glob.glob(str(ROOT / "results/triage_*_metrics.json")):
        m.update(json.load(open(f)))
    return m


def fig_noise(m):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for ax, metric, title in [(axes[0], "emergency_recall", "Emergency recall"),
                              (axes[1], "under_triage_rate", "Under-triage rate")]:
        for sys_ in COL:
            pts = sorted((float(k.split("|")[1].split("=")[1]), v[metric]) for k, v in m.items()
                         if k.startswith("dev|") and k.endswith("|" + sys_))
            if pts:
                ax.plot([100 * w for w, _ in pts], [100 * v for _, v in pts], "o-", color=COL[sys_], label=NAME[sys_], lw=2)
        ax.set_title(title + " (development set)")
        ax.set_xlabel("Simulated word error rate (%)")
        ax.set_xticks([0, 10, 20, 30])
    axes[0].set_ylabel("%")
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "noise.pdf")
    fig.savefig(FIG / "noise.png", dpi=200)


def fig_asr():
    m = json.load(open(ROOT / "results/asr_metrics.json"))
    names = [k for k in m if not k.startswith("_")]
    labels = ["small\n(zero-shot)", "medium\n(zero-shot)", "large-v3-turbo\n(zero-shot)", "small\n(fine-tuned)"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [100 * m[n]["wer"] for n in names], 0.4, label="WER", color="#1F6F9E")
    ax.bar([i + 0.2 for i in x], [100 * m[n]["cer"] for n in names], 0.4, label="CER", color="#9AAAB6")
    for i, n in enumerate(names):
        ax.text(i - 0.2, 100 * m[n]["wer"] + 2, f"{100 * m[n]['wer']:.0f}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Error rate (%)")
    ax.axhline(100, color="#C0273D", lw=0.8, ls="--")
    ax.legend(frameon=False)
    ax.set_title("Whisper on FLEURS Nepali test (726 utterances)")
    fig.tight_layout()
    fig.savefig(FIG / "asr.pdf")
    fig.savefig(FIG / "asr.png", dpi=200)


if __name__ == "__main__":
    fig_noise(load_triage())
    fig_asr()
    print("figures written to", FIG)
