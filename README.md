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

### Rules only (no LLM)

| Set | Simulated ASR WER | Accuracy | Under-triage | Emergency recall |
|---|---|---|---|---|
| Development | 0% | 0.650 | 0.017 | 0.95 |
| Development | 30% | 0.542 | 0.117 | 0.65 |
| Held-out | 0% | 0.467 | 0.200 | 0.40 |

The rules catch almost every emergency in the cases they were written for, but only
4 of 10 held-out emergencies: keyword rules do not generalize to new phrasings
(for example, a stroke described as *"हात खुट्टा लुला भयो"* rather than *"चल्दैन"*).
They also degrade quickly when the transcript contains recognition errors.

### Speech recognition and LLM triage

*To be added after the Kaggle runs* (`notebooks/01_asr_whisper_nepali.ipynb`,
`notebooks/02_triage_llm_eval.ipynb`).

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
