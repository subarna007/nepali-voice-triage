"""Rule-based red-flag detector for Nepali (Devanagari), romanized Nepali
and English symptom descriptions.

Each red flag is a list of *alternatives*. An alternative is a tuple of
stems that must all occur in the same clause. Matching is on substrings,
which works reasonably for Nepali because most inflection is suffixal
("दुख्छ", "दुखेको", "दुखिरहेको" all contain "दुख").

Simple negation handling: if a negation word ("छैन", "होइन", ...) appears
in the clause *after* the matched stems, the match is ignored. Some
alternatives describe an inability ("बोल्न सक्दैन") and already contain
the negative form; those are marked ``neg_ok`` and skip the check.

Any red flag maps to the ``emergency`` level. The rules are used as a
safety floor on top of an LLM, so false positives (over-triage) are
preferred to false negatives.
"""

import re
from dataclasses import dataclass

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

NEGATIONS = ("छैन", "छैनन्", "छैनौं", "होइन", "नभएको", "भएको छैन", "not ", "no ", "chaina", "chhaina")

NUMBER_WORDS = {
    "एक": 1, "दुई": 2, "तीन": 3, "तिन": 3, "चार": 4, "पाँच": 5,
    "छ": 6, "सात": 7, "आठ": 8, "नौ": 9, "दश": 10, "दस": 10,
    "डेढ": 1.5, "अढाई": 2.5,
}

# Rough length of each age unit in days, and the "young infant" cut-off
# (under 2 months) used for the fever rule.
AGE_UNIT_DAYS = {"दिन": 1, "हप्ता": 7, "महिना": 30}
YOUNG_INFANT_MAX_DAYS = 60


@dataclass(frozen=True)
class Alt:
    stems: tuple
    neg_ok: bool = False
    whole_text: bool = False  # stems may be spread over several clauses


def A(*stems, neg_ok=False, whole_text=False):
    return Alt(tuple(s.lower() for s in stems), neg_ok, whole_text)


RED_FLAGS = {
    "breathing_difficulty": [
        A("सास", "गाह्रो"), A("सास", "फेर्न सक्दैन", neg_ok=True),
        A("सास", "फेर्न सकिरहेको छैन", neg_ok=True), A("सास", "कमजोर"),
        A("सास", "घ्यारघ्यार"), A("सास", "रोकि"), A("स्वास", "गाह्रो"),
        A("saas", "garo"), A("sas", "garo"), A("difficulty breathing"),
        A("can't breathe", neg_ok=True), A("short of breath"),
    ],
    "chest_pain": [
        A("छाती", "दुख"), A("छाती", "थिचे"), A("छाती", "च्याप"),
        A("chest pain"), A("chati", "dukh"), A("chhati", "dukh"),
    ],
    "unconscious_or_confused": [
        A("बेहोस"), A("होस", "छैन", neg_ok=True), A("होस ठेगान", neg_ok=True),
        A("बोलाउँदा", "बोल्नु", neg_ok=True), A("ढलें"), A("ढल्नुभयो"), A("ढल्यो"),
        A("अलमल"), A("केही बुझ्नुहुन्न", neg_ok=True), A("behos"), A("unconscious"),
        A("बोल्न सक्दैन", neg_ok=True), A("बोल्न सकिरहेको छैन", neg_ok=True),
        A("बोल्न सक्नुहुन्न", neg_ok=True), A("लल्याक"),
    ],
    "seizure": [
        A("काम्ने रोग"), A("छारे"), A("कमाउँ"), A("फिँज"), A("मुखबाट फिज"),
        A("काम्न थाल्यो"), A("आँखा माथि फर्कि"), A("seizure"), A("chhare"),
    ],
    "heavy_bleeding": [
        A("रगत", "रोकिँदैन", neg_ok=True), A("रगत", "रोकिदैन", neg_ok=True),
        A("रगत", "धेरै"), A("रगत", "भिज्यो"), A("बान्ता", "रगत"),
        A("दिसा", "रगत"), A("खकार", "रगत"), A("heavy bleeding"),
    ],
    "stroke_signs": [
        A("अनुहार", "बाङ्गि"), A("मुख", "बाङ्गि"), A("बोली", "लरबर"),
        A("हात", "चल्दैन", neg_ok=True), A("खुट्टा", "चल्दैन", neg_ok=True),
        A("एकातिर", "चल्दैन", neg_ok=True), A("देख्न छाड"),
    ],
    "sudden_severe_headache": [
        A("अचानक", "टाउको", "कडा"), A("जीवनमै", "टाउको"),
    ],
    "meningitis_signs": [
        A("घाँटी", "अररो"), A("थिच्दा पनि", "धब्बा"),
    ],
    "injury_or_trauma": [
        A("सर्प"), A("snake"), A("sarpa"), A("करेन्ट लाग"), A("डुब"),
        A("हड्डी", "बाहिर"), A("गहिरो घाउ"), A("घाउ गहिरो"), A("कुकुरले", "टोक"),
        A("टाउको", "चोट", "बान्ता", whole_text=True), A("टाउको", "चोट", "निदाउँ", whole_text=True), A("टाउको", "रगत"), A("सिङले"),
    ],
    "poisoning": [
        A("विषादी"), A("किटनाशक"), A("विष खा"), A("विष पि"), A("poison"),
    ],
    "severe_burn": [
        A("पोल्यो", "छाला"), A("आधा शरीर", "पोल"), A("जल्यो"),
    ],
    "allergic_reaction": [
        A("अनुहार", "घाँटी", "फुल्यो"), A("माहुरी", "सास"), A("ओठ", "निलो"), A("निलो भएको"),
    ],
    "pregnancy_danger": [
        A("गर्भ", "रगत"), A("सुत्केरी", "रगत"), A("गर्भ", "धमिलो", whole_text=True), A("गर्भ", "काम्न"),
    ],
    "child_danger_signs": [
        A("दूध चुस्दैन", neg_ok=True), A("सबै बान्ता"), A("खान पिउन सक्दैन", neg_ok=True),
        A("पिसाब नै गरेको छैन", neg_ok=True), A("आँखा गडेको"), A("रुन पनि सक्दैन", neg_ok=True),
        A("नवजात", "ज्वरो"),
    ],
    "self_harm_risk": [
        A("बाँच्न चाहन्न", neg_ok=True), A("आत्महत्या"), A("आफूलाई चोट"),
    ],
}

_CLAUSE_SPLIT = re.compile(r"[।॥.?!,;\n]+|\s+तर\s+|\s+but\s+")


def _normalize(text):
    text = text.translate(DEVANAGARI_DIGITS).lower()
    return re.sub(r"\s+", " ", text).strip()


def _clause_matches(clause, alt):
    positions = []
    for stem in alt.stems:
        idx = clause.find(stem)
        if idx < 0:
            return False
        positions.append(idx + len(stem))
    if alt.neg_ok:
        return True
    tail = clause[max(positions):]
    return not any(neg in tail for neg in NEGATIONS)


def _young_infant_with_fever(text):
    """Fever in a baby under 2 months is a danger sign."""
    if "ज्वरो" not in text and "fever" not in text and "jwaro" not in text:
        return False
    pattern = r"(साढे\s+)?(\d+|[^\s\d]+)\s*(दिन|हप्ता|महिना)(को|का)\s*(बच्चा|शिशु|छोरा|छोरी|नानी)"
    for m in re.finditer(pattern, text):
        half, num_raw, unit = m.group(1), m.group(2), m.group(3)
        num = int(num_raw) if num_raw.isdigit() else NUMBER_WORDS.get(num_raw)
        if num is None:
            continue
        if half:  # "साढे दुई" = 2.5
            num += 0.5
        if num * AGE_UNIT_DAYS[unit] < YOUNG_INFANT_MAX_DAYS:
            return True
    return False


def detect(text):
    """Return a sorted list of red-flag names found in ``text``."""
    norm = _normalize(text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(norm) if c.strip()]
    found = set()
    for name, alts in RED_FLAGS.items():
        for alt in alts:
            scopes = [norm] if alt.whole_text else clauses
            if any(_clause_matches(c, alt) for c in scopes):
                found.add(name)
                break
    if _young_infant_with_fever(norm):
        found.add("young_infant_fever")
    return sorted(found)


def rule_level(text):
    """Urgency implied by the rules alone: 'emergency' or None."""
    return "emergency" if detect(text) else None
