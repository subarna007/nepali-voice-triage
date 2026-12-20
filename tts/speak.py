"""Nepali text-to-speech for the demo.

gTTS (Google Translate's speech service) has a Nepali voice and needs no
GPU, so it is used for the demo. Open Nepali TTS models exist but are
either gated or not yet reliable; swapping one in only requires another
function with the same signature.
"""

import tempfile


def speak_gtts(text, lang="ne"):
    """Return the path of an mp3 file speaking ``text``, or None on failure."""
    try:
        from gtts import gTTS

        path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
        gTTS(text=text, lang=lang).save(path)
        return path
    except Exception as err:
        print("TTS failed:", err)
        return None
