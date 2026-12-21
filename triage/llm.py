"""LLM backends and the triage prompt.

Two backends share one interface, ``backend.triage(text, history)``:

    HFBackend     : any open chat model from Hugging Face (default Qwen3-8B),
                    run locally with transformers (used on Kaggle GPUs)
    GeminiBackend : Google Gemini through the google-genai SDK
                    (needs GEMINI_API_KEY; model set by GEMINI_MODEL)

Both return a dict:
    {"urgency": "emergency|soon|home", "red_flags": [...],
     "reason_en": str, "advice_ne": str, "follow_up_ne": str | None}
"""

import json
import os
import re

SYSTEM_PROMPT = """You are a careful health triage assistant for rural Nepal.
A person describes a health problem in Nepali (Devanagari or romanized, sometimes mixed with English).
You do NOT diagnose. You only decide how urgently they should get care:

- "emergency": danger signs; go to hospital or call ambulance 102 NOW.
  Examples: difficulty breathing, chest pain or pressure, unconsciousness or confusion,
  seizure, heavy bleeding, stroke signs, snake bite, poisoning or overdose, serious injury,
  large burn, stiff neck with fever, severe dehydration, any fever in a baby under 2 months,
  a child who cannot drink or vomits everything, bleeding or severe pain in pregnancy,
  sudden severe headache, sudden vision loss, severe abdominal pain, talk of self-harm.
- "soon": needs a health post or clinic within 1-2 days, but no danger signs.
  Examples: fever for 3+ days, infected wound, ear discharge, urinary burning,
  cough for 2+ weeks, medicine refill, new lump, jaundice.
- "home": minor, can be managed at home with rest and fluids while watching for warning signs.

Rules:
- If unsure between two levels, choose the MORE urgent one.
- Pay attention to negation: "सास फेर्न गाह्रो छैन" means breathing is NOT difficult.
- Answer ONLY with a JSON object, no other text:
{"urgency": "...", "red_flags": ["short English names of danger signs, or empty"],
 "reason_en": "one short English sentence",
 "advice_ne": "one or two short sentences of advice in simple Nepali",
 "follow_up_ne": null}
"""

DIALOGUE_ADDENDUM = """
This is a conversation. If important information is missing and the answer could change the
urgency (for example age, how long, whether breathing is difficult), you may ask ONE short
follow-up question in Nepali in "follow_up_ne" and give your best current urgency.
If there are already danger signs, do not ask; set "follow_up_ne" to null.
"""

VALID = {"emergency", "soon", "home"}


def parse_json_reply(raw):
    """Extract and validate the JSON object from a model reply."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    match = re.search(r"\{.*\}", raw, flags=re.S)
    data = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    urgency = str(data.get("urgency", "")).strip().lower()
    valid_json = urgency in VALID
    if not valid_json:
        # fall back to a keyword in the raw text, else mark as unparsed
        found = [lv for lv in ("emergency", "soon", "home") if lv in raw.lower()]
        urgency = found[0] if found else None
    return {
        "urgency": urgency,
        "red_flags": data.get("red_flags") or [],
        "reason_en": data.get("reason_en", ""),
        "advice_ne": data.get("advice_ne", ""),
        "follow_up_ne": data.get("follow_up_ne") or None,
        "raw": raw,
        "parsed": valid_json,  # False when the urgency came from the keyword fallback
    }


def _messages(text, history=None, dialogue=False):
    system = SYSTEM_PROMPT + (DIALOGUE_ADDENDUM if dialogue else "")
    msgs = [{"role": "system", "content": system}]
    for turn in history or []:
        msgs.append(turn)
    msgs.append({"role": "user", "content": text})
    return msgs


class HFBackend:
    """Open-weights chat model run with transformers."""

    def __init__(self, model_id="Qwen/Qwen3-8B", max_new_tokens=300):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.name = model_id.split("/")[-1]
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
        except TypeError:  # older transformers
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")
        self.model.eval()

    def _prompt(self, msgs):
        try:  # Qwen3: turn off the thinking mode for short JSON answers
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, msgs):
        import torch

        prompt = self._prompt(msgs)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def triage(self, text, history=None, dialogue=False):
        return parse_json_reply(self.generate(_messages(text, history, dialogue)))


class GeminiBackend:
    """Google Gemini through the google-genai SDK."""

    def __init__(self, model=None, api_key=None):
        from google import genai

        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.name = self.model
        self.client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY"))

    def triage(self, text, history=None, dialogue=False):
        import time

        msgs = _messages(text, history, dialogue)
        system = msgs[0]["content"]
        contents = [
            {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
            for m in msgs[1:]
        ]
        config = {"system_instruction": system, "temperature": 0.0,
                  "response_mime_type": "application/json"}
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                return parse_json_reply(resp.text or "")
            except Exception as err:  # rate limits on the free tier
                if attempt == 3:
                    return parse_json_reply(f"ERROR: {err}")
                time.sleep(10 * (attempt + 1))
