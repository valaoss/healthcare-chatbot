"""Offline tests for the live probability panel and the browser history context (no network)."""

import llm


def test_hyp_sorts_clamps_and_limits():
    raw = [{"name": "Gerilim", "p": 30}, {"name": "Migren", "p": "50%"}, {"name": "", "p": 10},
           {"name": "Sinüzit", "p": 150}, {"name": "X", "p": "abc"}, {"name": "A", "p": 1}, {"name": "B", "p": 1}]
    out = llm._hyp(raw)
    assert len(out) <= 4
    assert [h["p"] for h in out] == sorted((h["p"] for h in out), reverse=True)
    assert out[0]["name"] == "Sinüzit"
    assert sum(h["p"] for h in out) <= 100 + len(out)  # rounding may add at most 1 per item
    assert all(0 < h["p"] <= 100 for h in out)


def test_hyp_accepts_models_and_bad_input():
    assert llm._hyp([llm.Hypothesis(name="Migren", p=60)]) == [{"name": "Migren", "p": 60}]
    assert llm._hyp(None) == [] and llm._hyp("x") == []
    assert llm._hyp([{"name": "Y", "p": 0}]) == []


def test_parse_turn_keeps_hypotheses_and_recall():
    turn = llm._parse_turn('{"reply": "Ne zaman başladı?", "hypotheses": [{"name": "Migren", "p": 40}],'
                           ' "recall": "Geçen hafta da baş ağrısı demiştiniz."}')
    assert llm._hyp(turn.hypotheses) == [{"name": "Migren", "p": 40}]
    assert turn.recall.startswith("Geçen hafta")


def test_past_summary():
    hist = [{"date": f"2026-11-{d:02d}", "complaint": f"şikâyet {d}", "urgency": "ROUTINE",
             "department": "Dahiliye", "top": "Migren" if d == 7 else ""} for d in range(1, 8)]
    hist.insert(0, {"nope": 1})
    text = llm.past_summary(hist)
    lines = text.splitlines()
    assert len(lines) == 5 and lines[0].startswith("- 2026-11-03")
    assert lines[-1].endswith("considered: Migren")
    assert llm.past_summary([]) == "" and llm.past_summary(None) == ""
