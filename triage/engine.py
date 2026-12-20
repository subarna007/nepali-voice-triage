"""Combines the LLM decision with the rule-based safety floor."""

from . import redflags
from .protocol import ADVICE_NE, combine


class TriageEngine:
    def __init__(self, backend=None, use_rules=True):
        self.backend = backend
        self.use_rules = use_rules

    def decide(self, text, history=None, dialogue=False, rules_text=None):
        """``rules_text`` lets the safety rules see the whole conversation so far."""
        flags = redflags.detect(rules_text or text) if self.use_rules else []
        rule = "emergency" if flags else None
        llm = self.backend.triage(text, history, dialogue) if self.backend else None
        llm_level = llm["urgency"] if llm else None

        if self.backend is None:
            final = rule or "soon"  # rules alone cannot tell soon from home
        else:
            final = combine(llm_level, rule)

        follow_up = None
        if llm and final != "emergency":
            follow_up = llm.get("follow_up_ne")
        advice = ADVICE_NE[final]
        if llm and llm.get("advice_ne") and final == llm_level:
            advice = llm["advice_ne"] + " " + advice
        return {
            "urgency": final,
            "llm_urgency": llm_level,
            "rule_flags": flags,
            "overridden": rule is not None and llm_level not in (None, "emergency"),
            "advice_ne": advice,
            "follow_up_ne": follow_up,
            "llm": llm,
        }
