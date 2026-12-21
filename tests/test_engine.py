from triage.engine import TriageEngine
from triage.protocol import ADVICE_NE

RED_FLAG_TEXT = "सास फेर्न धेरै गाह्रो भइरहेको छ"
MILD_TEXT = "अलिकति रुघा लागेको छ"


class FakeBackend:
    def __init__(self, urgency, follow_up=None, advice=""):
        self.reply = {"urgency": urgency, "follow_up_ne": follow_up, "advice_ne": advice}
        self.calls = []

    def triage(self, text, history=None, dialogue=False):
        self.calls.append(text)
        return dict(self.reply)


def test_rules_only_fallback():
    engine = TriageEngine(backend=None)
    assert engine.decide(RED_FLAG_TEXT)["urgency"] == "emergency"
    out = engine.decide(MILD_TEXT)
    assert out["urgency"] == "soon" and out["rule_flags"] == []
    assert out["advice_ne"] == ADVICE_NE["soon"]


def test_red_flag_overrides_lower_llm_level():
    engine = TriageEngine(FakeBackend("home", follow_up="कति दिन भयो?", advice="आराम गर्नुहोस्।"))
    out = engine.decide(RED_FLAG_TEXT)
    assert out["urgency"] == "emergency" and out["llm_urgency"] == "home"
    assert out["overridden"] is True
    assert "breathing_difficulty" in out["rule_flags"]
    assert out["follow_up_ne"] is None  # never ask a question in an emergency
    assert out["advice_ne"] == ADVICE_NE["emergency"]  # LLM advice was for a different level


def test_llm_level_kept_when_no_red_flag():
    engine = TriageEngine(FakeBackend("home", follow_up="कति दिन भयो?", advice="आराम गर्नुहोस्।"))
    out = engine.decide(MILD_TEXT)
    assert out["urgency"] == "home" and out["overridden"] is False
    assert out["follow_up_ne"] == "कति दिन भयो?"
    assert out["advice_ne"].startswith("आराम गर्नुहोस्।")


def test_llm_emergency_is_not_marked_as_overridden():
    out = TriageEngine(FakeBackend("emergency")).decide(RED_FLAG_TEXT)
    assert out["urgency"] == "emergency" and out["overridden"] is False


def test_rules_text_sees_whole_conversation():
    backend = FakeBackend("soon")
    engine = TriageEngine(backend)
    out = engine.decide(MILD_TEXT, rules_text=RED_FLAG_TEXT + "। " + MILD_TEXT)
    assert out["urgency"] == "emergency"
    assert backend.calls == [MILD_TEXT]  # the LLM still gets only the latest turn


def test_use_rules_false_ignores_red_flags():
    out = TriageEngine(FakeBackend("home"), use_rules=False).decide(RED_FLAG_TEXT)
    assert out["urgency"] == "home" and out["rule_flags"] == []
