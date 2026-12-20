"""Voice triage demo: speak Nepali -> ASR -> triage (LLM + safety rules) -> Nepali speech.

Environment variables:
    ASR_MODEL        Whisper model id or local path (default openai/whisper-small)
    TRIAGE_BACKEND   gemini | hf | rules              (default gemini)
    GEMINI_API_KEY   needed for the gemini backend
    GEMINI_MODEL     Gemini model name                 (default gemini-2.5-flash)
    HF_LLM           model id for the hf backend       (default Qwen/Qwen3-8B)

Run:  python -m app.app
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr

from triage.engine import TriageEngine
from triage.protocol import DISCLAIMER_NE, LEVEL_NAME_NE
from tts.speak import speak_gtts

MAX_FOLLOW_UPS = 2
COLORS = {"emergency": "#c0392b", "soon": "#d68910", "home": "#1e8449"}

_asr = None


def get_asr():
    global _asr
    if _asr is None:
        import torch
        from transformers import pipeline

        _asr = pipeline("automatic-speech-recognition",
                        model=os.environ.get("ASR_MODEL", "openai/whisper-small"),
                        device=0 if torch.cuda.is_available() else -1)
    return _asr


def make_engine():
    kind = os.environ.get("TRIAGE_BACKEND", "gemini")
    if kind == "gemini":
        from triage.llm import GeminiBackend
        return TriageEngine(GeminiBackend())
    if kind == "hf":
        from triage.llm import HFBackend
        return TriageEngine(HFBackend(os.environ.get("HF_LLM", "Qwen/Qwen3-8B")))
    return TriageEngine(None)


ENGINE = make_engine()


def badge(level):
    if not level:
        return ""
    return (f"<div style='padding:14px;border-radius:10px;background:{COLORS[level]};color:white;"
            f"font-size:22px;text-align:center'>{LEVEL_NAME_NE[level]}</div>")


def respond(audio_path, typed, chat, state):
    state = state or {"history": [], "all_text": [], "follow_ups": 0}
    text = (typed or "").strip()
    if not text and audio_path:
        text = get_asr()(audio_path, generate_kwargs={"language": "ne", "task": "transcribe"})["text"].strip()
    if not text:
        return chat, state, None, "", None, ""

    state["all_text"].append(text)
    full_text = " ".join(state["all_text"])
    allow_question = state["follow_ups"] < MAX_FOLLOW_UPS
    result = ENGINE.decide(text, history=state["history"], dialogue=allow_question,
                           rules_text=full_text)

    if result["follow_up_ne"] and allow_question:
        reply = result["follow_up_ne"]
        state["follow_ups"] += 1
        level = None
    else:
        reply = result["advice_ne"]
        level = result["urgency"]

    state["history"] += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
    chat = (chat or []) + [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
    return chat, state, speak_gtts(reply), badge(level), None, ""


def reset():
    return [], None, None, "", None, ""


with gr.Blocks(title="नेपाली स्वास्थ्य सहायक") as demo:
    gr.Markdown("## नेपाली आवाज स्वास्थ्य सहायक\nआफ्नो समस्या बोलेर भन्नुहोस्। " + DISCLAIMER_NE)
    state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            try:
                chat = gr.Chatbot(type="messages", height=380, label="कुराकानी")
            except TypeError:  # gradio 6+: messages format is the default
                chat = gr.Chatbot(height=380, label="कुराकानी")
            level_box = gr.HTML()
            voice = gr.Audio(label="जवाफ", autoplay=True)
        with gr.Column(scale=2):
            mic = gr.Audio(sources=["microphone", "upload"], type="filepath", label="बोल्नुहोस्")
            typed = gr.Textbox(label="वा यहाँ लेख्नुहोस्", lines=2)
            send = gr.Button("पठाउनुहोस्", variant="primary")
            clear = gr.Button("नयाँ सुरु")
    send.click(respond, [mic, typed, chat, state], [chat, state, voice, level_box, mic, typed])
    clear.click(reset, None, [chat, state, voice, level_box, mic, typed])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
