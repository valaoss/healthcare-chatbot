"""Unit tests for the rule-based red-flag module (offline, no API key needed)."""

import pytest

from red_flags import RedFlag, check, enforce, normalize


def cats(text):
    return {f.category for f in check(text)}


@pytest.mark.parametrize("text, expected", [
    # chest pain
    ("Göğsümde baskı tarzı ağrı var", "chest_pain"),
    ("I have crushing chest pain", "chest_pain"),
    ("Göğüs ağrısı sol koluma yayılıyor", "chest_pain"),
    # breathing
    ("NEFES ALAMIYORUM", "breathing"),
    ("I am short of breath when I lie down", "breathing"),
    ("Nefes darlığım var", "breathing"),
    # consciousness
    ("Annem bayıldı", "consciousness"),
    ("He passed out for a minute", "consciousness"),
    ("Babam bilincini kaybetti", "consciousness"),
    # stroke
    ("My face is drooping and I have slurred speech", "stroke"),
    ("Kolum aniden uyuştu", "stroke"),
    ("Konuşmam bozuldu, ağzım kaydı", "stroke"),
    # bleeding
    ("The bleeding won't stop", "bleeding"),
    ("Çok kanama var", "bleeding"),
    ("I am vomiting blood", "bleeding"),
])
def test_detects_red_flags(text, expected):
    assert expected in cats(text)


@pytest.mark.parametrize("text", [
    "I have a mild cold and a runny nose",
    "3 gündür boğazım ağrıyor",
    "Hafif baş ağrım var",
    "My knee hurts after running",
    "",
])
def test_no_false_alarm_on_mild_symptoms(text):
    assert check(text) == []


@pytest.mark.parametrize("text", [
    "I don't have chest pain, just a headache",
    "Göğüs ağrım yok ama öksürüyorum",
    "No shortness of breath",
    "Bayılma olmadı",
])
def test_negation_is_respected(text):
    assert check(text) == []


def test_multiple_flags_in_one_message():
    assert cats("Göğsümde ağrı var ve nefes alamıyorum") == {"chest_pain", "breathing"}


def test_turkish_normalisation():
    assert normalize("GÖĞÜS İĞNE IŞIK") == "gogus igne isik"


def test_enforce_overrides_llm_urgency():
    llm_result = {"urgency": "HOME_CARE", "department": "Family Medicine"}
    out = enforce(llm_result, [RedFlag("chest_pain", "chest pain")])
    assert out["urgency"] == "EMERGENCY"
    assert out["red_flags"] == ["chest_pain"]
    assert llm_result["urgency"] == "HOME_CARE"  # original dict not mutated


def test_enforce_keeps_result_without_flags():
    llm_result = {"urgency": "ROUTINE"}
    assert enforce(llm_result, []) == llm_result
