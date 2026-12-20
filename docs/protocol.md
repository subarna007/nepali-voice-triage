# Triage protocol used for labelling

The system does not diagnose. It answers one question: **where should this
person go, and how fast?** Three levels are used.

| Level | Nepali | Meaning |
|---|---|---|
| `emergency` | आपतकालीन | Danger signs. Go to a hospital or call an ambulance (102) now. |
| `soon` | चाँडै जाँच | No danger signs, but needs a health post or clinic within 1–2 days. |
| `home` | घरमै हेरचाह | Minor problem. Rest, fluids, watch for warning signs; visit a health post if not better in 2–3 days. |

## Emergency (danger) signs

A case is labelled `emergency` if any of these is described:

- difficulty breathing, blue lips or face, noisy or weak breathing
- chest pain or pressure, especially with sweating or spreading to arm or jaw
- unconsciousness, fainting with collapse, confusion, unable to speak
- seizure (fits)
- heavy or uncontrolled bleeding; vomiting blood; black or bloody stool
- stroke signs: face drooping, one-sided weakness, slurred speech, sudden vision loss
- sudden, worst-ever headache
- fever with stiff neck, or fever with a rash that does not fade on pressure
- serious injury: deep wound, open fracture, head injury followed by vomiting or drowsiness,
  snake bite, deep dog bite, electric shock, near drowning
- poisoning or overdose
- large burns
- severe allergic reaction (face or throat swelling, breathing difficulty)
- pregnancy or after delivery: bleeding, severe abdominal pain, severe headache with blurred vision
- child danger signs (adapted from the WHO IMCI general danger signs): unable to drink or feed,
  vomits everything, convulsions, lethargy, signs of severe dehydration; any fever in a baby
  under 2 months
- severe abdominal pain with inability to walk, or rigid abdomen
- talk of self-harm or not wanting to live

## Soon

No danger sign, but a health worker should see the person within 1–2 days:
fever for 3 or more days, infected wound, ear discharge, painful urination,
cough for 2 or more weeks, spreading rash, new lump, jaundice, medicine refill
for a chronic condition, possible fracture without deformity, worsening chronic pain.

## Home

Minor, self-limiting problems with no danger sign and the person eating and
drinking normally: common cold, mild headache that settles, small cuts that
stopped bleeding, a single episode of vomiting or loose stool, minor skin problems.

## Safety design

The red-flag rules (`triage/redflags.py`) encode a subset of the emergency signs.
They are applied as a **floor**: they can raise the LLM's decision to
`emergency` but can never lower it. When in doubt, the system prefers the
more urgent level.
