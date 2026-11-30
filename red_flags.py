"""Rule-based red-flag (emergency) detection.

This module is intentionally independent of the LLM: it uses plain regular
expressions so that life-threatening symptoms are always caught, even if the
AI service is down or gives a wrong answer.

Text is normalised to lowercase ASCII first (Turkish letters are mapped, e.g.
"göğüs" -> "gogus"), so the patterns below only need to be written once.
"""

import re
from dataclasses import dataclass

# Turkish -> ASCII mapping (applied after lowercasing)
_TR_MAP = str.maketrans("çğıöşüâî", "cgiosuai")


def normalize(text: str) -> str:
    text = text.replace("I", "ı").replace("İ", "i")  # Turkish-aware lowercasing
    return text.lower().translate(_TR_MAP).replace("’", "'")


# category -> list of regex patterns (written for normalised text)
PATTERNS = {
    "chest_pain": [
        r"chest (pain|tightness|pressure)",
        r"pain in (my |the )?chest",
        r"crushing (pain|feeling) in (my |the )?chest",
        r"\bgogu?s\w*(\s+\w+){0,2}\s+(agri|sanci|sikis|baski|yanma)\w*",
        r"\b(agri|sanci|sikisma|baski)\w*(\s+\w+){0,2}\s+gogu?s\w*",
    ],
    "breathing": [
        r"short(ness)? of breath",
        r"can'?t breathe|can ?not breathe|unable to breathe",
        r"(difficulty|trouble|struggling to|hard to) breath(e|ing)",
        r"gasping for (air|breath)",
        r"nefes\s+darlig\w*",
        r"nefes\w*\s+ala\w*m[ia]yor\w*",
        r"nefes\s+almakta\s+zorlan\w*",
        r"nefes\w*\s+daral\w*",
        r"nefessiz\s+kal\w*",
        r"\bbogul\w*",
    ],
    "consciousness": [
        r"\bpass(ed|es|ing)? out\b",
        r"\bfaint(ed|ing)?\b",
        r"\bunconscious\b|lost consciousness|loss of consciousness",
        r"\bunresponsive\b",
        r"\bseizure",
        r"\bbayil\w*",
        r"\bbilinc\w*\s+(kayb|kapan|bulan)\w*",
        r"\bbilinc\w*\s+kaybet\w*",
        r"kendinden\s+gec\w*",
        r"\bnobet\s+geci\w*|\bhavale\b",
    ],
    "stroke": [
        r"\bface\b.{0,15}\bdroop\w*|facial droop",
        r"slurred speech|speech is slurred",
        r"can'?t (speak|talk) (properly|clearly)?",
        r"sudden (numbness|weakness)",
        r"(numb|weak)\w* on one side|one side of (my|the|his|her) body",
        r"\bstroke\b",
        r"\byuz\w*\s+(kay|sark|egil)\w*",
        r"\bagz\w*\s+(kay|egil)\w*",
        r"konusma\w*\s+(bozul|peltek|anlasilm)\w*",
        r"konusamiyor\w*",
        r"(kol|bacak)\w*\s+(aniden\s+)?(uyus|gucsuz|tutmuyor|hissetm)\w*",
        r"tek\s+tarafl\w*",
        r"\bfelc\w*",
        r"\binme\s+(gecir|belirti)\w*",
    ],
    "bleeding": [
        r"(heavy|severe|uncontrolled|a lot of|massive) bleeding",
        r"bleeding (heavily|a lot|profusely|won'?t stop|that won'?t stop|doesn'?t stop|will not stop)",
        r"vomiting blood|coughing (up )?blood|throwing up blood",
        r"(cok|asiri|siddetli|durmayan|fazla|yogun)\s+kanama\w*",
        r"kanama\w*\s+durmuyor\w*",
        r"\bkan\s+kus\w*|kanli\s+kus\w*",
        r"\bkan\s+tukur\w*",
    ],
}

_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in PATTERNS.items()}

# A negation word in the same clause cancels the match ("no chest pain", "göğüs ağrım yok")
_NEGATION = re.compile(
    r"\b(no|not|without|never|denies|deny|don'?t|doesn'?t|didn'?t|haven'?t|hasn'?t"
    r"|yok|degil|olmadi|olmuyor|hayir)\b"
)
_CLAUSE_SPLIT = re.compile(r"[.,;!?\n]+|\b(?:but|ama|fakat|ancak|and|ve)\b")


@dataclass(frozen=True)
class RedFlag:
    category: str  # e.g. "chest_pain"
    matched: str   # the text fragment that triggered it


def check(text: str) -> list[RedFlag]:
    """Return the red flags found in `text` (empty list if none)."""
    found: dict[str, RedFlag] = {}
    for clause in _CLAUSE_SPLIT.split(normalize(text or "")):
        if not clause or not clause.strip():
            continue
        for cat, patterns in _COMPILED.items():
            if cat in found:
                continue
            for pat in patterns:
                m = pat.search(clause)
                if not m:
                    continue
                rest = clause[: m.start()] + " " + clause[m.end():]
                if _NEGATION.search(rest):
                    continue  # negated, e.g. "I don't have chest pain"
                found[cat] = RedFlag(cat, m.group(0).strip())
                break
    return list(found.values())


def enforce(triage: dict, flags) -> dict:
    """Rules beat the LLM: if any red flag was seen, urgency is forced to EMERGENCY."""
    if flags:
        triage = dict(triage)
        triage["urgency"] = "EMERGENCY"
        triage["red_flags"] = sorted({f.category if isinstance(f, RedFlag) else f for f in flags})
    return triage
