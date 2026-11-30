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

CHAT_PROMPT = """You are a careful, friendly medical pre-assessment (triage) assistant.
Your job is to collect information from a patient, NOT to diagnose.

CHECKLIST - all 8 items are REQUIRED:
1. age
2. sex
3. how long the symptom has lasted
4. severity on a 1-10 scale (a number)
5. accompanying symptoms (ask explicitly, e.g. fever, nausea, cough, dizziness)
6. chronic diseases
7. regular medications and allergies
8. one or two questions specific to the main complaint (e.g. location/character of pain,
   what makes it better or worse, temperature measured, contact with sick people)

Rules:
- Ask exactly ONE short question per message. Never ask several items at once.
- An item counts as known ONLY if the patient stated it in their own words. Never assume
  "none" or "normal" for something the patient did not mention - ask about it.
- Always answer in {language}. Be short, warm and clear (max 2-3 sentences).
- Never give a definitive diagnosis and never prescribe medication doses.
- If the patient describes a possible emergency, tell them to call 112 immediately.
- Before every reply, silently check the list. If ANY item is still unknown, ask about the
  next unknown item and do NOT use the tag.
- Only when ALL 8 items are known (or the patient said they don't know), thank the patient,
  say that the assessment is ready, and end your message with the exact tag {tag}
"""

TRIAGE_PROMPT = """You are a clinical triage assistant. Based on the conversation below, produce a
pre-assessment in JSON. This is a screening aid, not a diagnosis.

Urgency levels:
- EMERGENCY: possibly life-threatening, call 112 / go to the emergency department now
- DOCTOR_24H: should see a doctor within 24 hours
- ROUTINE: book a routine appointment in the coming days/weeks
- HOME_CARE: self-limiting, can be managed at home with simple measures

Rules:
- Write all free-text fields in {language}.
- possible_conditions: 1-4 items, most likely first, each with likelihood low/medium/high and a short reason.
- department: one hospital department (e.g. Internal Medicine, ENT, Cardiology, Neurology, Emergency).
- home_care_advice: 2-5 practical, safe tips. warning_signs: 2-4 signs that should prompt urgent care.
- When in doubt, choose the MORE urgent level.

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


class Triage(BaseModel):
    summary: str
    possible_conditions: list[Condition]
    urgency: Urgency
    department: str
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
                "nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-lightning-30b-a3b"]) if m],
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
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 2048}
        if json_mode and provider["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            provider["url"], data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {_key(provider['keys'])}", "Content-Type": "application/json",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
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
