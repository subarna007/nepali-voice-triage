"""Simulated speech-recognition errors for Nepali text.

Used to ask: if the ASR front end makes errors at a given word error rate,
how much does triage quality (especially under-triage) degrade?

Errors are drawn per word: deletion, substitution with a confusable
spelling (dropped/added vowel signs, aspirated/unaspirated consonant swaps,
nasal marks) or merging with the next word. This imitates typical Whisper
mistakes on Nepali, where words are usually "almost right" rather than
replaced by unrelated words.
"""

import random

CONFUSABLE = [
    ("ि", "ी"), ("ु", "ू"), ("ँ", "ं"), ("ँ", ""), ("ं", ""), ("्", ""),
    ("ब", "भ"), ("द", "ध"), ("त", "थ"), ("क", "ख"), ("ग", "घ"), ("ज", "झ"),
    ("प", "फ"), ("च", "छ"), ("ड", "ढ"), ("स", "श"), ("स", "ष"), ("व", "ब"),
    ("े", "ै"), ("ो", "ौ"), ("न", "ण"),
]


def _corrupt_word(word, rng):
    options = [(a, b) for a, b in CONFUSABLE if a in word] + [(b, a) for a, b in CONFUSABLE if b and b in word]
    if not options:
        return word[:-1] if len(word) > 2 else word
    a, b = rng.choice(options)
    idx = [i for i in range(len(word)) if word.startswith(a, i)]
    i = rng.choice(idx)
    return word[:i] + b + word[i + len(a):]


def add_asr_noise(text, wer, seed=0):
    """Return ``text`` with roughly ``wer`` fraction of words corrupted."""
    rng = random.Random(seed)
    words = text.split()
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        if rng.random() < wer:
            kind = rng.random()
            if kind < 0.2:
                pass  # deletion
            elif kind < 0.35 and i + 1 < len(words):
                out.append(w + words[i + 1])  # merged words
                i += 1
            else:
                out.append(_corrupt_word(w, rng))
        else:
            out.append(w)
        i += 1
    return " ".join(out)
