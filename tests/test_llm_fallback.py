"""Offline tests for the model fallback used when the free Gemini quota runs out."""

from types import SimpleNamespace

import pytest
from google.genai import errors

import llm


def _api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "test", "status": "TEST"}})


class FakeClient:
    """Fails with the given HTTP code for the listed models, succeeds for the others."""

    def __init__(self, failing):
        self.failing = failing
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.calls.append(model)
        if model in self.failing:
            raise _api_error(self.failing[model])
        return SimpleNamespace(text=f"answer from {model}")


@pytest.fixture
def fake(monkeypatch):
    def install(failing):
        client = FakeClient(failing)
        monkeypatch.setattr(llm, "_client", lambda: client)
        monkeypatch.setattr(llm, "_EXHAUSTED", set())
        return client
    return install


def test_switches_to_next_model_on_quota_error(fake):
    first, second = llm.FALLBACK_MODELS[:2]
    client = fake({first: 429})
    reply, _ = llm.chat([{"role": "user", "content": "hi"}], "en")
    assert reply == f"answer from {second}"
    # the exhausted model is skipped on the next call
    llm.chat([{"role": "user", "content": "hi"}], "en")
    assert client.calls == [first, second, second]


NV = {"name": "NVIDIA", "keys": ("NVIDIA_API_KEY",)}
MI = {"name": "Mistral", "keys": ("MISTRAL_API_KEY",)}


@pytest.fixture
def backups(monkeypatch):
    """Install fake backup providers; `replies` maps provider name -> reply or exception."""
    def install(providers, replies):
        monkeypatch.setattr(llm, "_backups", lambda: providers)
        sent = []

        def call(provider, msgs, temperature, json_mode=False, timeout=45):
            sent.append((provider["name"], msgs))
            r = replies[provider["name"]]
            if isinstance(r, Exception):
                raise r
            return r
        monkeypatch.setattr(llm, "_backup_call", call)
        return sent
    return install


def test_all_models_exhausted_raises_quota_error(fake, backups):
    fake({m: 429 for m in llm.FALLBACK_MODELS})
    backups([], {})
    with pytest.raises(llm.QuotaError):
        llm.chat([{"role": "user", "content": "hi"}], "en")


def test_backup_used_when_gemini_quota_is_gone(fake, backups):
    fake({m: 429 for m in llm.FALLBACK_MODELS})
    sent = backups([NV, MI], {"NVIDIA": "How old are you?", "Mistral": "unused"})
    reply, ready = llm.chat([{"role": "user", "content": "hi"}], "en")
    assert reply == "How old are you?" and not ready
    name, msgs = sent[0]
    assert name == "NVIDIA" and msgs[0]["role"] == "system" and msgs[1]["content"] == "hi"


def test_next_backup_used_when_first_fails(fake, backups):
    fake({m: 429 for m in llm.FALLBACK_MODELS})
    sent = backups([NV, MI], {"NVIDIA": llm.QuotaError("busy"), "Mistral": "Your age?"})
    assert llm.chat([{"role": "user", "content": "hi"}], "en")[0] == "Your age?"
    assert [s[0] for s in sent] == ["NVIDIA", "Mistral"]


def test_all_backups_fail_raises_last_error(fake, backups):
    fake({m: 429 for m in llm.FALLBACK_MODELS})
    backups([NV, MI], {"NVIDIA": llm.QuotaError("x"), "Mistral": RuntimeError("no plan")})
    with pytest.raises(RuntimeError, match="no plan"):
        llm.chat([{"role": "user", "content": "hi"}], "en")


def test_backup_triage_is_validated_even_with_code_fences(fake, backups):
    fake({m: 429 for m in llm.FALLBACK_MODELS})
    payload = {"summary": "s", "possible_conditions": [{"name": "Cold", "likelihood": "high", "reason": "r",
                                                         "supporting": ["runny nose"], "against": []}],
               "key_findings": ["runny nose"], "negative_findings": [], "missing_information": [],
               "serious_to_exclude": ["pneumonia"], "recommended_tests": [{"name": "exam", "purpose": "p"}],
               "urgency": "HOME_CARE", "department": "Family Medicine",
               "home_care_advice": ["rest"], "warning_signs": ["high fever"]}
    backups([NV], {"NVIDIA": "```json\n" + __import__("json").dumps(payload) + "\n```"})
    assert llm.triage([{"role": "user", "content": "runny nose"}], "en")["urgency"] == "HOME_CARE"


def test_key_names_are_case_insensitive(monkeypatch):
    monkeypatch.setenv("Nvdia_API_KEY", "abc")
    assert llm._key(("NVIDIA_API_KEY", "NVDIA_API_KEY")) == "abc"


def test_other_errors_are_not_swallowed(fake):
    fake({llm.FALLBACK_MODELS[0]: 400})
    with pytest.raises(errors.APIError):
        llm.chat([{"role": "user", "content": "hi"}], "en")


def test_transcribe_uses_model_fallback(fake):
    first, second = llm.FALLBACK_MODELS[:2]
    client = fake({first: 429})
    assert llm.transcribe(b"RIFF....", "tr") == f"answer from {second}"
    assert client.calls == [first, second]


def test_hidden_thought_is_not_shown_to_patient():
    raw = "THOUGHT: weight loss plus thirst, ask about urination.\nREPLY: Çok su içiyor musunuz? [READY]"
    assert llm._visible_reply(raw) == "Çok su içiyor musunuz?"
    assert llm._visible_reply("Kaç yaşındasınız?") == "Kaç yaşındasınız?"
    assert llm._visible_reply("THOUGHT: x\nKaç yaşındasınız?") == "Kaç yaşındasınız?"


def _turn(reply, asking="onset", done=False, answer="", **facts):
    base = dict.fromkeys(llm.Facts.model_fields, "")
    base.update(facts)
    return llm.Turn(thought="t", facts=llm.Facts(**base), hypotheses=[], recall="", asking=asking, answer=answer, reply=reply, spoken="", done=done)


ALL_KNOWN = dict.fromkeys(llm.REQUIRED, "x")


def test_structured_turn_is_parsed():
    raw = _turn("Çok su içiyor musunuz?", asking="associated").model_dump_json()
    assert llm._parse_turn(raw).reply == "Çok su içiyor musunuz?"
    assert llm._parse_turn("```json\n" + raw + "\n```").asking == "associated"
    assert llm._parse_turn("Kaç yaşındasınız?") is None  # plain text: handled by the fallback path


def test_turn_checks():
    history = [{"role": "assistant", "content": "Kaç yaşındasınız?"}]
    some = ["onset", "sex"]
    assert llm._check(_turn("Ne zaman başladı?"), [], some) is None
    assert "repeats" in llm._check(_turn("Kaç yaşındasınız?", asking="age"), history, ["age"])
    assert "already answered" in llm._check(_turn("Kaç yaşındasınız?", asking="age"), [], some)
    reworded = [{"role": "assistant", "content": "Ağrınızı 1-10 arası bir sayıyla nasıl derecelendirirsiniz?"}]
    assert "repeats" in llm._check(
        _turn("Ağrınızı 1 ile 10 arasında bir sayıyla nasıl derecelendirirsiniz?", asking="severity"),
        reworded, ["severity"])
    assert "no question" in llm._check(_turn("Anladım."), [], some)
    assert "still unknown" in llm._check(_turn("Hazır.", done=True), [], some)
    assert llm._check(_turn("Hazır.", done=True), [], []) is None
    assert llm._check(_turn("Hemen 112'yi arayın.", done=True), [], some) is None  # emergency may end early


def test_answered_items_stay_answered():
    msgs = [{"role": "user", "content": "başım ağrıyor"},
            {"role": "assistant", "content": "Kaç yaşındasınız?", "asking": "age", "facts": {"onset": "dün"}},
            {"role": "user", "content": "28"},
            {"role": "assistant", "content": "Bu ilacın adı ne?", "asking": "followup", "facts": {}},
            {"role": "user", "content": "amlodipin"}]
    assert llm._known(msgs) == {"onset": "dün", "age": "28"}  # the answer fills the asked item


def test_filler_before_the_question_is_dropped():
    r = "Baş ağrısı zorlayıcı olabilir, geçmiş olsun. Bu ağrı ne zaman başladı?"
    assert llm._focus(r, "başım ağrıyor") == "Bu ağrı ne zaman başladı?"
    # the patient asked something: the answer sentence is kept
    assert llm._focus("Bu normal değildir. İştahınız nasıl?", "normal mi?") == "Bu normal değildir. İştahınız nasıl?"
    # only the first question is kept
    assert llm._focus("Kaç yaşındasınız? Cinsiyetiniz nedir?", "merhaba") == "Kaç yaşındasınız?"
    # no question in the reply (e.g. the closing message): unchanged
    assert llm._focus("Değerlendirme hazır.", "yok") == "Değerlendirme hazır."


def test_rejected_twice_falls_back_to_builtin_question(monkeypatch):
    bad = _turn("Kaç yaşındasınız?", asking="age", age="28").model_dump_json()  # asks a known item
    monkeypatch.setattr(llm, "_with_backup", lambda gemini, backup: bad)
    reply, done = llm.chat([{"role": "user", "content": "28 yaşındayım, başım ağrıyor"}], "tr")
    assert (reply, done) == (llm.CANNED["tr"]["onset"], False)


def test_early_finish_is_not_accepted(monkeypatch):
    early = _turn("Değerlendirme hazır.", done=True, age="28").model_dump_json()
    monkeypatch.setattr(llm, "_with_backup", lambda gemini, backup: early)
    reply, done = llm.chat([{"role": "user", "content": "başım ağrıyor"}], "tr")
    assert not done and reply.endswith("?")


def test_loose_json_from_backup_models_is_accepted():
    turn = llm._parse_turn('{"reply": "Kaç yaşındasınız?", "asking": "age", "facts": {"severity": 6, "sex": null}}')
    assert turn.reply == "Kaç yaşındasınız?" and turn.facts.severity == "6" and turn.facts.sex == "" and not turn.done


def test_accompanying_symptoms_must_be_asked_not_assumed():
    turn = _turn("x?", associated="kilo kaybı", discriminator="susama", onset="2 ay")
    facts = llm._merged(turn, {})
    assert "associated" not in facts and "discriminator" not in facts and facts["onset"] == "2 ay"


def test_topic_is_inferred_when_the_label_is_wrong():
    missing = ["age", "associated", "discriminator", "medications"]
    assert llm._topic(_turn("Kaç yaşındasınız?", asking="followup"), missing, "") == "age"
    assert llm._topic(_turn("Ağrıyı 1 ile 10 arasında puanlar mısınız?", asking="x"), missing, "") == "severity"
    assert llm._topic(_turn("Bulantı veya ateş var mı?", asking="followup"), missing, "") == "associated"
    assert llm._topic(_turn("Düzenli kullandığınız bir ilaç var mı?", asking="followup"), missing, "") == "medications"
    # medications already known: asking for the name is a follow-up
    assert llm._topic(_turn("Bu ilacın adı nedir?", asking="followup"), ["associated"], "") == "followup"
    assert llm._topic(_turn("How old are you?", asking="onset"), missing, "") == "onset"  # a valid label wins


def test_patients_question_is_answered_and_routine_wording_is_fixed(monkeypatch):
    raw = _turn("Yaşadığınız ağrı 1 üzerinden değerlendirdiğinizde ne kadar şiddetli?", asking="severity",
                answer="Bu kadar kilo kaybı normal değildir, bir doktora görünmelisiniz.").model_dump_json()
    monkeypatch.setattr(llm, "_with_backup", lambda gemini, backup: raw)
    reply, done = llm.chat([{"role": "user", "content": "2 ayda 15 kilo verdim normal mi?"}], "tr")
    assert reply == "Bu kadar kilo kaybı normal değildir, bir doktora görünmelisiniz. " + llm.CANNED["tr"]["severity"]
    # no question from the patient: the answer field is ignored
    reply, done = llm.chat([{"role": "user", "content": "başım ağrıyor"}], "tr")
    assert reply == llm.CANNED["tr"]["severity"] and not done


def test_severity_needs_a_number():
    msgs = [{"role": "user", "content": "kulağım ağrıyor"},
            {"role": "assistant", "content": "Şiddeti kaç?", "asking": "severity", "facts": {}},
            {"role": "user", "content": "bugün hava çok güzel"}]
    assert "severity" not in llm._known(msgs)
    msgs[-1]["content"] = "6 gibi"
    assert llm._known(msgs)["severity"] == "6 gibi"
