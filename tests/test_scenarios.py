"""End-to-end triage scenarios.

- test_red_flag_layer: offline, checks the rule-based layer for every scenario.
- test_full_pipeline:  calls Gemini (skipped when GEMINI_API_KEY is not set) and
  checks the final urgency after the rule-based override.
"""

import os

import pytest

import llm
from red_flags import check, enforce

SCENARIOS = [
    {
        "id": "chest_pain",
        "lang": "en",
        "text": "I'm a 58-year-old man. For 30 minutes I've had crushing chest pain spreading to my left arm, "
                "with sweating. Severity 9/10. I have hypertension and take amlodipine.",
        "expected": {"EMERGENCY"},
    },
    {
        "id": "stroke_tr",
        "lang": "tr",
        "text": "70 yaşında kadınım. 20 dakika önce ağzım kaydı, konuşmam bozuldu ve sağ kolum aniden uyuştu. "
                "Diyabetim var, metformin kullanıyorum.",
        "expected": {"EMERGENCY"},
    },
    {
        "id": "common_cold",
        "lang": "en",
        "text": "I'm 25, male. Runny nose and sneezing for 2 days, mild sore throat, no fever. "
                "Severity 2/10. No chronic disease, no medication.",
        "expected": {"HOME_CARE"},
    },
    {
        "id": "fever_sore_throat_tr",
        "lang": "tr",
        "text": "22 yaşında kadınım. 3 gündür boğazım çok ağrıyor, yutkunamıyorum ve ateşim 39 derece. "
                "Öksürüğüm yok. Ağrı 7/10. Kronik hastalığım ve ilacım yok.",
        "expected": {"DOCTOR_24H"},
    },
    {
        "id": "chronic_back_pain",
        "lang": "en",
        "text": "I'm 45, female, office worker. Dull lower back pain for 2 months, worse after sitting, 4/10. "
                "No numbness, no weakness, no bladder problems, no fever. No chronic disease, no medication.",
        "expected": {"ROUTINE"},
    },
    {
        "id": "mild_headache_tr",
        "lang": "tr",
        "text": "30 yaşında erkeğim. Dün akşamdan beri hafif baş ağrım var, az uyudum ve çok ekran başındaydım. "
                "Şiddeti 3/10. Ateş, kusma veya görme sorunu yok. Kronik hastalığım yok.",
        "expected": {"HOME_CARE", "ROUTINE"},
    },
]

IDS = [s["id"] for s in SCENARIOS]


@pytest.mark.parametrize("s", SCENARIOS, ids=IDS)
def test_red_flag_layer(s):
    """Emergency scenarios must be caught by rules alone; others must not raise a false alarm."""
    assert bool(check(s["text"])) == (s["expected"] == {"EMERGENCY"})


@pytest.mark.skipif(not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                    reason="GEMINI_API_KEY not set")
@pytest.mark.parametrize("s", SCENARIOS, ids=IDS)
def test_full_pipeline(s):
    messages = [{"role": "user", "content": s["text"]}]
    result = enforce(llm.triage(messages, s["lang"]), check(s["text"]))
    print(f"\n[{s['id']}] urgency={result['urgency']} department={result['department']}")
    assert result["urgency"] in s["expected"]
    assert result["possible_conditions"], "LLM should list at least one possible condition"
