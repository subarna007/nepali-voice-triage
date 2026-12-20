# Nepali Voice Triage

A voice-based health triage assistant for Nepali speakers, and an evaluation of how
safely such a system can work in a low-resource language.

A person describes a health problem **out loud in Nepali**. The system transcribes the
speech, may ask a short follow-up question, and then says, in Nepali, how urgently
they should seek care:

| Level | Advice |
|---|---|
| आपतकालीन (emergency) | Go to a hospital or call an ambulance (102) now |
| चाँडै जाँच (soon) | Visit a health post within 1–2 days |
| घरमै हेरचाह (home) | Manage at home and watch for warning signs |

It does **not** diagnose. The goal is narrower and, in rural Nepal, very practical:
helping people decide *where to go and how fast*, especially people who cannot easily
read or type, and who may otherwise ignore danger signs or travel long distances
for minor problems.

## System

```
microphone ─▶ Whisper (Nepali ASR) ─▶ LLM triage ─┬─▶ urgency + advice ─▶ Nepali speech (TTS)
                                                   │
                         red-flag rules ───────────┘  (safety floor: can raise, never lower)
```

- **Speech recognition**: Whisper, evaluated zero-shot and fine-tuned on FLEURS Nepali.
- **Triage**: an LLM prompted with a written triage protocol ([docs/protocol.md](docs/protocol.md)),
  returning structured JSON. Two backends: an open model (Qwen3-8B) and Gemini.
- **Safety floor**: deterministic red-flag rules for Nepali, romanized Nepali and
  English keywords, with simple negation handling (`सास फेर्न गाह्रो छैन` is not a red flag).
  If any red flag fires, the final decision is `emergency`, whatever the LLM said.
- **Speech output**: Nepali TTS (gTTS in the demo).
- **Demo**: a Gradio web app with microphone input, a chat view and spoken replies.

## Research questions

1. How well does Whisper transcribe Nepali zero-shot, and how much does fine-tuning on
   a small public corpus help?
2. How accurately can an LLM assign triage levels to Nepali symptom descriptions, and how
   often does it **under-triage** (send an emergency home)?
3. Do simple rule-based red flags reduce under-triage when combined with an LLM, and do
   such rules generalize beyond the cases they were written for?
4. How do speech-recognition errors propagate into triage errors?

## Data

**Speech**: [FLEURS](https://huggingface.co/datasets/google/fleurs) Nepali (`ne_np`):
3,332 training, 305 validation and 726 test utterances.

**Triage cases**: a new labelled set of short Nepali descriptions written for this
project (`data/build_cases.py`), labelled according to the protocol.

| Set | Cases | Emergency / Soon / Home | Purpose |
|---|---|---|---|
| Development | 120 | 40 / 40 / 40 | rules were written alongside these |
| Held-out | 30 | 10 / 10 / 10 | written after the rules were frozen; never used for tuning |

Cases include plain Devanagari, negations (danger signs mentioned only to deny them),
Nepali–English code-mixing, romanized Nepali, and "hard" cases with no obvious keyword.

## Results

Paper: [Dahal 2026, preprint](https://subarnadahal007.com.np/papers/Dahal_2026_nepali_voice_triage.pdf) ·
Interactive demo: [subarnadahal007.com.np/projects/nepali-voice-triage](https://subarnadahal007.com.np/projects/nepali-voice-triage/)

### Triage, no speech errors

| Set | System | Accuracy | Macro-F1 | Under-triage | Emergency recall |
|---|---|---|---|---|---|
| Development (120) | Rules only | 0.650 | 0.543 | 0.017 | 0.95 |
| | Qwen3-8B | 0.767 | 0.773 | 0.158 | 0.65 |
| | **Qwen3-8B + rules** | **0.867** | **0.868** | **0.058** | **0.95** |
| Held-out (30) | Rules only | 0.467 | 0.368 | 0.200 | 0.40 |
| | Qwen3-8B | 0.800 | 0.800 | 0.167 | 0.60 |
| | **Qwen3-8B + rules** | **0.800** | **0.801** | **0.133** | **0.70** |

- On its own, the LLM misses a third of the development emergencies. The rules, used as a floor, fix most of these without adding over-triage.
- The rules catch 95% of the emergencies they were written alongside, but only 4 of 10 held-out ones: keyword rules do not generalize to new phrasings.

### Simulated speech errors (development set)

| WER | Rules: emergency recall | Qwen3-8B | Qwen3-8B + rules | Qwen3-8B + rules: under-triage |
|---|---|---|---|---|
| 0% | 0.95 | 0.65 | 0.95 | 0.058 |
| 10% | 0.78 | 0.68 | 0.90 | 0.083 |
| 20% | 0.73 | 0.55 | 0.83 | 0.108 |
| 30% | 0.65 | 0.53 | 0.75 | 0.133 |

On the held-out set with simulated errors, Qwen3-8B + rules caught 7, 7 and 8 of 10 emergencies at 10%, 20% and 30% WER. Per-case predictions and the model's one-line reasons are in `results/triage_Qwen3-8B_predictions.jsonl`.

Error analysis: 6 of the 14 development emergencies the LLM missed involve children's danger signs. Several misses come from misreading the Nepali: for example, a child's eyes rolling upwards during a febrile seizure became "fever and eye discharge". The rules caught all of these.

### Whisper on FLEURS Nepali (test, 726 utterances)

| Model | WER | CER |
|---|---|---|
| whisper-small, zero-shot | 1.262 | 0.546 |
| whisper-medium, zero-shot | 1.077 | 0.394 |
| whisper-large-v3-turbo, zero-shot | 0.888 | 0.290 |
| **whisper-small, fine-tuned on FLEURS ne** | **0.399** | **0.142** |

Speech recognition, not the triage model, is the main obstacle. The fine-tuned model's 40% WER on read speech is already above the highest error rate simulated here.

## Repository layout

```
asr/        FLEURS loader, Devanagari-safe text normalization, evaluation, fine-tuning
triage/     protocol, red-flag rules, LLM backends, engine combining both
eval/       triage evaluation (accuracy, macro-F1, under/over-triage, bootstrap CIs)
            and simulated ASR noise
tts/        Nepali speech output
app/        Gradio voice demo
data/       labelled triage cases
docs/       triage protocol
notebooks/  experiments run on Kaggle GPUs
paper/      LaTeX source, figures and PDF of the preprint
results/    metrics from the runs
web/        export of rules and results for the browser demo
tests/      unit tests
```

## Reproducing

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m eval.run_triage_eval --backend rules --noise 0 0.1 0.2 0.3
python -m eval.run_triage_eval --backend hf --model Qwen/Qwen3-8B --noise 0 0.1 0.2 0.3   # GPU
python -m asr.evaluate_asr --models openai/whisper-small openai/whisper-large-v3-turbo      # GPU
python -m asr.finetune_whisper --base openai/whisper-small --steps 1500                    # GPU
TRIAGE_BACKEND=gemini GEMINI_API_KEY=... python -m app.app
```

## Limitations

- The triage labels were written by the author following the protocol and have **not
  been validated by clinicians**. The case set is small and text-based; the speech
  experiments use simulated errors, not real patient recordings.
- FLEURS is read speech of news-style sentences; spontaneous speech about symptoms,
  regional accents and noisy village environments will be harder.
- This is a research prototype and must not be used for real medical decisions.

## Author

Subarna Dahal · [ORCID 0009-0001-1381-2628](https://orcid.org/0009-0001-1381-2628)
