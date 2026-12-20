"""Text normalization for Nepali WER/CER.

Whisper's BasicTextNormalizer removes Unicode combining marks, which
deletes Devanagari vowel signs and makes WER meaningless for Nepali.
This normalizer keeps all Devanagari characters and only removes
punctuation, unifies digits and collapses whitespace.
"""

import re
import unicodedata

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PUNCT = re.compile(r"[।॥,.;:!?\"'“”‘’()\[\]{}<>\-–—…/\\|]")
_ZW = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def normalize(text):
    text = unicodedata.normalize("NFC", text or "")
    text = _ZW.sub("", text)
    text = text.translate(_DIGITS).lower()
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
