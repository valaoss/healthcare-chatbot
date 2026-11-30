"""LLM wrapper: follow-up questions + structured (JSON) triage.

Google Gemini is the main provider. NVIDIA (build.nvidia.com, free) is an optional backup that
is used only when Gemini has no key or its free quota is used up (set NVIDIA_API_KEY).
"""

import json
import os
import urllib.error
import urllib.request
from enum import Enum

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

load_dotenv()


def _secret(name: str):
    """Read a value from Streamlit secrets (used on Streamlit Community Cloud); None if absent."""
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:  # no secrets.toml, or not running under Streamlit
        return None


MODEL = os.getenv("GEMINI_MODEL") or _secret("GEMINI_MODEL") or "gemini-2.5-flash"
# The free tier gives each model its own small daily quota. When one model's quota is
# used up (HTTP 429) or a model is not available (404), the next one is tried.
FALLBACK_MODELS = [m for m in dict.fromkeys(
    [MODEL, "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])]
READY_TAG = "[READY]"
LANG_NAME = {"tr": "Turkish", "en": "English"}

CHAT_PROMPT = """You are a careful, empathetic clinical pre-assessment assistant.
Your job is to take a structured history from a patient. You are NOT a doctor: never state a
diagnosis, never name the disease you suspect, and never prescribe medication or doses.

REQUIRED items (every one must be known before you may finish):
1. age and sex
2. onset and duration: when it started, sudden or gradual, getting better or worse
3. severity as a number from 1 to 10
4. character of the main symptom: where exactly, what it feels like, constant or comes and goes
5. what makes it better or worse
6. accompanying symptoms: ask explicitly about the ones that matter for THIS complaint
7. medical history: chronic diseases, past surgeries
8. medications taken regularly or recently, and allergies

ASK ONLY WHEN RELEVANT to this complaint (0-3 extra questions in total):
- family history (hereditary, cardiovascular, neurological disease, cancer)
- lifestyle and environment (smoking, alcohol, work, travel, contact with sick people, pregnancy)
- tests, examinations or treatments already done for this problem

How to interview:
- Ask exactly ONE question per message: one topic, one question mark, max 2 short sentences.
  Never combine items (wrong: "How old are you, and how bad is it?"). The only exception is
  age and sex, which may be asked together.
- For item 6, name 3-4 specific symptoms that would matter for this complaint and ask if any is present.
- Choose the next question from the patient's previous answers, not mechanically from the list.
  Use the answers to explore both common and serious causes; do not fixate on your first idea.
- Before each reply re-read the whole conversation. NEVER ask again for something the patient
  has already answered, even partly. "No", "none" or "I don't know" is an answer - move on.
- An item counts as known only if the patient said it. Never invent or assume symptoms or
  history. If something was not mentioned, ask about it.
- Do not reassure the patient that it is "nothing serious".
- Always answer in {language}, in plain words without medical jargon.

Emergencies: if the patient describes a possible emergency (chest pain, trouble breathing,
fainting, confusion, sudden weakness or speech problems, worst headache of their life, severe
bleeding, severe abdominal pain, stiff neck with fever, rapidly worsening state), stop the routine
questions, say briefly why this needs urgent care, tell them to call 112 now, and end with {tag}

Finishing: if any REQUIRED item is still unknown, ask about it and do NOT use the tag.
Only when all REQUIRED items are known, thank the patient, say that the assessment is ready,
and end your message with the exact tag {tag}
"""

TRIAGE_PROMPT = """You are a clinical triage assistant producing a structured preliminary
assessment in JSON from the interview below. It is a screening aid, NOT a diagnosis.

Reasoning rules:
- Use only what the patient actually said. Never invent symptoms, findings or history.
- Do not jump to the most common disease: weigh the evidence, consider several organ systems,
  and include a rarer condition when age, pattern, family history or findings justify it.
- Avoid anchoring on the first idea. A medication or psychological history is never proof that
  the symptoms are psychological.
- Separate "most likely" from "dangerous and must not be missed".
- When in doubt, choose the MORE urgent level. Never reassure when a serious cause is not excluded.

Urgency levels:
- EMERGENCY: possibly life-threatening, call 112 / go to the emergency department now
- DOCTOR_24H: should see a doctor within 24 hours
- ROUTINE: book a routine appointment in the coming days/weeks
- HOME_CARE: self-limiting, can be managed at home with simple measures

Fields (write all free text in {language}, in plain words):
- summary: 2-3 sentences: age, sex, main complaint, duration, severity, relevant history and risks.
- key_findings: 3-8 short facts the patient reported.
- negative_findings: important things the patient said they do NOT have (may be empty).
- missing_information: facts not collected that could change the assessment (may be empty).
- possible_conditions: 3-5 items, most likely first (fewer only if the picture is very clear). For each:
  name; likelihood low/medium/high as a rough qualitative estimate from the evidence, not a
  calculated probability; reason = why it is considered; supporting = findings that fit;
  against = findings that do not fit or are missing (may be empty).
- serious_to_exclude: 1-4 dangerous conditions a doctor should rule out, each with a few words why.
- department: one hospital department (e.g. Internal Medicine, ENT, Cardiology, Neurology, Emergency).
- recommended_tests: 0-5 examinations or tests a doctor might order, only if justified; purpose =
  the clinical question it answers. Present them as options for the doctor, not as mandatory.
- home_care_advice: 2-5 practical, safe tips (no drug doses). warning_signs: 2-4 signs that
  should prompt urgent care.

Conversation:
{conversation}
"""


class Urgency(str, Enum):
    EMERGENCY = "EMERGENCY"
    DOCTOR_24H = "DOCTOR_24H"
    ROUTINE = "ROUTINE"
    HOME_CARE = "HOME_CARE"


class Likelihood(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Condition(BaseModel):
    name: str
    likelihood: Likelihood
    reason: str
    supporting: list[str]
    against: list[str]


class Test(BaseModel):
    name: str
    purpose: str


class Triage(BaseModel):
    summary: str
    key_findings: list[str]
    negative_findings: list[str]
    missing_information: list[str]
    possible_conditions: list[Condition]
    serious_to_exclude: list[str]
    urgency: Urgency
    department: str
    recommended_tests: list[Test]
    home_care_advice: list[str]
    warning_signs: list[str]


class MissingKeyError(RuntimeError):
    pass


class QuotaError(RuntimeError):
    """Every model in FALLBACK_MODELS is out of free quota or unavailable."""


_CLIENT = None
_EXHAUSTED: set[str] = set()  # models that returned 429/404 in this process


def _client() -> genai.Client:
    """Create the client once and keep it (a temporary client gets closed before the request ends)."""
    global _CLIENT
    if _CLIENT is None:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or _secret("GEMINI_API_KEY")
        if not key:
            raise MissingKeyError("GEMINI_API_KEY is not set")
        # v1beta is needed for system instructions and JSON schema output
        _CLIENT = genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))
    return _CLIENT


def _generate(contents, config):
    """Call Gemini, switching to the next model when one is out of quota or unavailable."""
    candidates = [m for m in FALLBACK_MODELS if m not in _EXHAUSTED] or list(FALLBACK_MODELS)
    last_err = None
    for model in candidates:
        try:
            return _client().models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in (404, 429, 503):
                raise
            if e.code != 503:  # 503 = temporarily busy, may work again on the next message
                _EXHAUSTED.add(model)
            last_err = e
    raise QuotaError(str(last_err))


def _to_contents(messages):
    """messages: [{'role': 'user'|'assistant', 'content': str}] -> Gemini contents."""
    return [
        types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
        for m in messages
    ]


# ---------------- backup providers (OpenAI-compatible APIs) ----------------
# Used in this order only when Gemini has no key or no free quota left. A provider is
# skipped when its key is not set. "keys" are matched case-insensitively.
BACKUPS = [
    {"name": "NVIDIA", "url": "https://integrate.api.nvidia.com/v1/chat/completions",
     # models are tried in order; one that is retired, times out or returns nothing is skipped
     "models": [m for m in dict.fromkeys([os.getenv("NVIDIA_MODEL") or _secret("NVIDIA_MODEL"),
                "nvidia/nemotron-3-ultra-550b-a55b", "mistralai/mistral-large-4-1t-a52b"]) if m],
     "keys": ("NVIDIA_API_KEY", "NVDIA_API_KEY"), "json_mode": False},
]


def _key(names) -> str | None:
    """Find an API key in env/.env or Streamlit secrets, ignoring capitalisation."""
    for name, value in os.environ.items():
        if name.upper() in names and value.strip():
            return value.strip()
    try:
        import streamlit as st
        for name in st.secrets:
            if name.upper() in names and str(st.secrets[name]).strip():
                return str(st.secrets[name]).strip()
    except Exception:
        pass
    return None


def _backups():
    return [p for p in BACKUPS if _key(p["keys"])]


def _backup_call(provider, messages, temperature: float, json_mode: bool = False) -> str:
    """messages: OpenAI-style [{'role': 'system'|'user'|'assistant', 'content': str}]."""
    name = provider["name"]
    last = None
    for model in provider["models"]:
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 4096}
        if json_mode and provider["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            provider["url"], data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {_key(provider['keys'])}", "Content-Type": "application/json",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180 if json_mode else 60) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise QuotaError(f"{name} rate limit / quota exceeded") from e
            if e.code == 402:
                raise RuntimeError(f"{name} key has no active plan or credits left.") from e
            last = RuntimeError(f"{name} API error {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
            if e.code in (404, 410):  # model retired -> try the next model
                continue
            raise last from e
        except (TimeoutError, urllib.error.URLError) as e:  # slow / unreachable -> next model
            last = RuntimeError(f"{name} model {model} did not answer: {e}")
            continue
        text = (data["choices"][0]["message"].get("content") or "").strip()
        if text:
            return text
        last = RuntimeError(f"{name} model {model} returned an empty answer")
    raise last


def _json_from(text: str):
    """Parse JSON from a model reply that may be wrapped in ```json fences or extra text."""
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1] if start != -1 and end > start else text)


def _with_backup(gemini_call, backup_call):
    """Try Gemini first; if it has no key or no quota left, try each configured backup provider."""
    try:
        return gemini_call()
    except (QuotaError, MissingKeyError) as e:
        err = e
        for provider in _backups():
            try:
                return backup_call(provider)
            except (QuotaError, RuntimeError, ValueError, OSError) as backup_err:
                err = backup_err  # try the next provider
        raise err


# ---------------- public API ----------------
def chat(messages, lang: str = "en") -> tuple[str, bool]:
    """Return (assistant_reply, ready). `ready` is True when the bot has enough info."""
    system = CHAT_PROMPT.format(language=LANG_NAME[lang], tag=READY_TAG)
    text = _with_backup(
        lambda: _generate(
            _to_contents(messages),
            types.GenerateContentConfig(system_instruction=system, temperature=0.4),
        ).text,
        lambda p: _backup_call(p, [{"role": "system", "content": system}] + list(messages), 0.4),
    )
    text = (text or "").strip()
    ready = READY_TAG in text
    return text.replace(READY_TAG, "").strip(), ready


def transcribe(audio: bytes, lang: str = "en", mime_type: str = "audio/wav") -> str:
    """Turn a recorded voice message into text with Gemini (the backup provider has no audio)."""
    system = ("You are a speech-to-text engine. Reply with the spoken words only, written once, "
              f"in {LANG_NAME[lang]}. Never add comments, quotes or explanations. "
              "If there is no clear speech, reply with an empty message.")
    resp = _generate([types.Part.from_bytes(data=audio, mime_type=mime_type), "Transcribe this recording."],
                     types.GenerateContentConfig(system_instruction=system, temperature=0))
    return (resp.text or "").strip()


def triage(messages, lang: str = "en") -> dict:
    """Return the structured triage result as a plain dict."""
    conversation = "\n".join(
        f"{'Patient' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages
    )
    prompt = TRIAGE_PROMPT.format(language=LANG_NAME[lang], conversation=conversation)

    def gemini():
        resp = _generate(prompt, types.GenerateContentConfig(
            temperature=0.1, response_mime_type="application/json", response_schema=Triage))
        return resp.parsed if resp.parsed is not None else Triage.model_validate(json.loads(resp.text))

    def backup(provider):
        schema = json.dumps(Triage.model_json_schema())
        raw = _backup_call(provider, [{"role": "user", "content": prompt + "\nReply ONLY with a JSON object "
                           f"that matches this JSON schema (urgency must be one of the enum values):\n{schema}"}],
                           0.1, json_mode=True)
        return Triage.model_validate(_json_from(raw))

    return _with_backup(gemini, backup).model_dump(mode="json")
