"""Triage levels and the fixed advice text used by the system.

Three urgency levels are used throughout the project:

    emergency : go to a hospital / call an ambulance now
    soon      : visit a health post or clinic within 1-2 days
    home      : manage at home and watch for warning signs

The levels are ordered, so a decision can only be *raised* by the safety
rules, never lowered (see ``combine``).
"""

LEVELS = ["home", "soon", "emergency"]
LEVEL_RANK = {name: i for i, name in enumerate(LEVELS)}

LEVEL_NAME_NE = {
    "emergency": "आपतकालीन",
    "soon": "चाँडै जाँच",
    "home": "घरमै हेरचाह",
}

# Fixed Nepali advice shown/spoken for each level. 102 is the ambulance
# number in Nepal.
ADVICE_NE = {
    "emergency": (
        "यो आपतकालीन अवस्था हुन सक्छ। अहिले नै नजिकको अस्पताल जानुहोस् "
        "वा १०२ मा फोन गरेर एम्बुलेन्स बोलाउनुहोस्।"
    ),
    "soon": (
        "यो तुरुन्तै खतरनाक देखिँदैन, तर एक-दुई दिनभित्र नजिकको स्वास्थ्य "
        "चौकी वा अस्पतालमा जाँच गराउनुहोस्। अवस्था बिग्रिए तुरुन्तै जानुहोस्।"
    ),
    "home": (
        "यो घरमै हेरचाह गर्न सकिने जस्तो देखिन्छ। आराम गर्नुहोस्, पानी "
        "प्रशस्त पिउनुहोस्। दुई-तीन दिनमा ठीक नभए वा अवस्था बिग्रिए "
        "स्वास्थ्य चौकी जानुहोस्।"
    ),
}

DISCLAIMER_NE = (
    "यो प्रणालीले रोग पत्ता लगाउँदैन, केवल कहाँ र कति चाँडो जाने भनेर "
    "सुझाव दिन्छ। शंका लागे स्वास्थ्यकर्मीलाई सोध्नुहोस्।"
)


def max_level(*levels):
    """Return the most urgent of the given levels (None values ignored)."""
    valid = [lv for lv in levels if lv in LEVEL_RANK]
    if not valid:
        return None
    return max(valid, key=LEVEL_RANK.get)


def combine(model_level, rule_level):
    """Safety floor: rules can raise the model's decision but never lower it."""
    return max_level(model_level, rule_level) or "soon"
