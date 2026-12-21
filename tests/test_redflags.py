from triage.redflags import detect
from triage.protocol import combine
from triage.llm import parse_json_reply
from eval.asr_noise import add_asr_noise


def test_clear_red_flags():
    assert "breathing_difficulty" in detect("सास फेर्न धेरै गाह्रो भइरहेको छ")
    assert "chest_pain" in detect("मेरो father लाई chest pain भइरहेको छ")
    assert "breathing_difficulty" in detect("Mero aama lai saas ferna dherai garo bhayo.")


def test_negation_is_respected():
    assert detect("छाती दुखेको छैन, सास फेर्न गाह्रो छैन, केवल हल्का रुघा छ।") == []
    assert detect("ज्वरो छ तर सास फेर्न गाह्रो छैन") == []


def test_inability_phrases_count_as_symptoms():
    assert detect("हजुरबुबा बोल्न सक्नुहुन्न") != []


def test_young_infant_fever():
    assert "young_infant_fever" in detect("मेरो दुई हप्ताको बच्चालाई ज्वरो आएको छ")
    assert "young_infant_fever" not in detect("मेरो तीन महिनाको बच्चालाई ज्वरो आएको छ")


def test_young_infant_fever_respects_two_month_limit():
    fever = "बच्चालाई ज्वरो आएको छ"
    for age in ("१० दिनको", "६ हप्ताको", "८ हप्ताको", "एक महिनाको", "डेढ महिनाको"):
        assert "young_infant_fever" in detect(f"मेरो {age} {fever}"), age
    for age in ("१० हप्ताको", "९० दिनको", "दुई महिनाको", "साढे दुई महिनाको", "अढाई महिनाको"):
        assert "young_infant_fever" not in detect(f"मेरो {age} {fever}"), age


def test_rules_only_raise_urgency():
    assert combine("home", "emergency") == "emergency"
    assert combine("soon", None) == "soon"
    assert combine(None, None) == "soon"


def test_parse_json_reply():
    r = parse_json_reply('<think></think>{"urgency": "Home", "red_flags": [], "reason_en": "x", "advice_ne": "y", "follow_up_ne": null}')
    assert r["urgency"] == "home" and r["parsed"]
    assert parse_json_reply("garbage")["urgency"] is None


def test_keyword_fallback_is_not_marked_parsed():
    broken = parse_json_reply('{"urgency": "home", bad json}')
    assert broken["urgency"] == "home" and not broken["parsed"]
    bad_level = parse_json_reply('{"urgency": "urgent", "reason_en": "go to emergency"}')
    assert bad_level["urgency"] == "emergency" and not bad_level["parsed"]
    assert not parse_json_reply("emergency, I think")["parsed"]


def test_noise_is_deterministic():
    t = "मेरो छोरीलाई सास फेर्न धेरै गाह्रो भइरहेको छ"
    assert add_asr_noise(t, 0.3, seed=1) == add_asr_noise(t, 0.3, seed=1)
    assert add_asr_noise(t, 0.0) == t
