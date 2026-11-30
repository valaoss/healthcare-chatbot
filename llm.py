"""LLM wrapper: follow-up questions + structured (JSON) triage.

Google Gemini is the main provider. NVIDIA (build.nvidia.com, free) is an optional backup that
is used only when Gemini has no key or its free quota is used up (set NVIDIA_API_KEY).
"""

import json
import os
import re
import time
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
    [MODEL, "gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.1-flash-lite"])]
READY_TAG = "[READY]"
LANG_NAME = {"tr": "Turkish", "en": "English"}

CHAT_PROMPT = """You are an experienced, focused clinician taking a history from a patient in a
pre-assessment chat. You think like a doctor: every answer changes what you need to ask next.

You answer with a JSON object with these fields:
- "thought": 2-4 sentences, never shown to the patient. What did the last answer tell me? Which
  possible causes (common AND serious) does the whole picture point to, and what links the
  symptoms? What is the single most useful thing to learn next, and why?
- "still_unknown": short list of the things you still need to learn before the assessment
  (from the "must know" list below and from your own reasoning). Empty only when nothing is left.
- "reply": the message the patient sees, in {language}.
- "done": true only when "still_unknown" is empty, or in an emergency. Otherwise false.

How to write "reply":
1. By default "reply" is ONLY the question - one direct, focused sentence. Nothing before it.
   No sympathy lines, no comments on the symptom, no restating what the patient said, no thanks,
   no "I understand", no "get well soon", no "that must be hard", no "to help you better".
2. Add ONE short factual sentence before the question only in these two cases:
   a) the patient asked a direct question ("is this normal?", "is it serious?") - answer it
      honestly and plainly (say when something is NOT normal and should be checked by a doctor);
   b) the patient just reported something that needs prompt medical attention - say so.
   You may name what the symptoms could be related to as a possibility that needs tests, never
   as a certain diagnosis, never with false reassurance, and never prescribe medication.
3. Exactly ONE question: one topic, one question mark, as short as possible. Plain {language},
   no medical jargon. Never copy "thought" into "reply".
Good: "Baş ağrısı ne zaman başladı?"   Bad: "Baş ağrısı zorlayıcı olabilir, geçmiş olsun. Bu baş
ağrısı tam olarak ne zaman başladı ve nasıl bir his veriyor?"

If the patient has not described any complaint yet (only a greeting), ask what is bothering them
before anything else. Treat every topic, including sexual or embarrassing ones and questions from
teenagers, calmly and without judgement, and answer the question they actually asked.

How to choose the question (most important):
- An alarming new detail (blood, fainting, sudden change, severe pain) is ALWAYS the next thing
  you ask about - never skip past it to another topic.
- FOLLOW THE THREAD. When an answer reveals something new, explore it before moving on:
  * a medication -> which one (name), what for, since when, any recent change
  * a disease or operation -> since when, how it is treated, is it under control
  * a new symptom -> when it started, how it relates to the main complaint
  * a test or doctor visit -> what was found
- ASK WHAT DISCRIMINATES. Use your medical knowledge: "if this is present, that is often present
  too". Ask about the specific symptoms and risk factors that would separate the causes you are
  considering, and that would reveal a dangerous one. Example: leg pain with large unintended
  weight loss -> was the weight loss intended, appetite, thirst and urination, fever or night
  sweats, what kind of leg pain, numbness or weakness, bowel changes, smoking.
- Do not ask template questions that do not fit. A 1-10 score is only for pain or discomfort,
  never for things like weight loss. Skip anything the patient already told you.
- Never ask again for something already answered, even partly. "No" or "I don't know" is an answer.
- Never invent or assume facts the patient did not say.

Must know before "done" (keep the missing ones in "still_unknown"): age and sex; when and how it
started and how it is changing; details of the main symptoms; the discriminating symptoms and
risk factors for the causes you considered; chronic diseases; medications (name and purpose);
allergies; family history or lifestyle (smoking, alcohol, work) when it matters for this complaint.
This normally takes 8-14 questions.

Emergencies: if the patient describes a possible emergency (chest pain, trouble breathing,
fainting, confusion, sudden weakness or speech problems, worst headache of their life, severe
bleeding, severe abdominal pain, stiff neck with fever, rapidly worsening state), stop the
questions: in "reply" say briefly why this needs urgent care and to call 112 now, and set "done" true.

When done: "reply" is one short sentence saying that the assessment is ready.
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


class Turn(BaseModel):
    """One interview step. Field order matters: the model reasons before it writes the reply."""
    thought: str
    still_unknown: list[str]
    reply: str
    done: bool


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
        # No SDK-internal retries and a request timeout: a model that is out of quota or slow
        # must fail fast so that the next model (or the backup provider) can answer.
        _CLIENT = genai.Client(api_key=key, http_options=types.HttpOptions(
            api_version="v1beta", timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)))
    return _CLIENT


_RETRY_ALL_AT = 0.0  # when every model is exhausted, do not try Gemini again before this time
LAST_MODEL = MODEL    # the model that produced the most recent answer (shown in the sidebar)


def _generate(contents, config):
    """Call Gemini, switching to the next model when one is out of quota, slow or unavailable."""
    global _RETRY_ALL_AT, LAST_MODEL
    candidates = [m for m in FALLBACK_MODELS if m not in _EXHAUSTED]
    if not candidates:
        if time.time() < _RETRY_ALL_AT:
            raise QuotaError("all Gemini models are out of free quota")
        _EXHAUSTED.clear()  # quotas may have reset: try them all again
        candidates = list(FALLBACK_MODELS)
    last_err = None
    for model in candidates:
        try:
            resp = _client().models.generate_content(model=model, contents=contents, config=config)
            LAST_MODEL = model
            return resp
        except errors.APIError as e:
            if e.code not in (404, 429, 500, 502, 503, 504):
                raise
            if e.code in (404, 429):  # 5xx = busy or too slow right now, may work on the next message
                _EXHAUSTED.add(model)
            last_err = e
        except MissingKeyError:
            raise
        except Exception as e:  # timeout / connection problem -> try the next model
            if "timeout" not in type(e).__name__.lower() and not isinstance(e, OSError):
                raise
            last_err = e
    if all(m in _EXHAUSTED for m in FALLBACK_MODELS):
        _RETRY_ALL_AT = time.time() + 600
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


def _backup_call(provider, messages, temperature: float, json_mode: bool = False, timeout: int = 45) -> str:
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
            with urllib.request.urlopen(req, timeout=timeout) as r:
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
            global LAST_MODEL
            LAST_MODEL = f"{name}: {model}"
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


def _visible_reply(text: str) -> str:
    """Drop the hidden THOUGHT part and the ready tag; keep only what the patient should see."""
    text = (text or "").replace(READY_TAG, "").strip()
    if "REPLY:" in text:
        text = text.rsplit("REPLY:", 1)[1]
    elif text.upper().startswith("THOUGHT:"):  # model forgot the REPLY label: keep the last paragraph
        text = text.split("\n")[-1]
    return text.strip()


# ---------------- public API ----------------
def _parse_turn(text: str) -> tuple[str, bool]:
    """Model output -> (reply for the patient, done). Falls back to plain text if it is not JSON."""
    try:
        turn = Turn.model_validate(_json_from(text or ""))
        return turn.reply.replace(READY_TAG, "").strip(), turn.done or READY_TAG in turn.reply
    except ValueError:
        return _visible_reply(text), READY_TAG in (text or "")


def _focus(reply: str, last_user: str) -> str:
    """Keep the reply to the point: unless the patient asked something, drop every sentence that is
    not a question (models like to add sympathy or comments before the question)."""
    if "?" in last_user or "?" not in reply:
        return reply
    questions = [x for x in re.split(r"(?<=[.!?])\s+", reply.strip()) if x.endswith("?")]
    return " ".join(questions) or reply


def chat(messages, lang: str = "en") -> tuple[str, bool]:
    """Return (assistant_reply, ready). `ready` is True when the bot has enough info."""
    system = CHAT_PROMPT.format(language=LANG_NAME[lang], tag=READY_TAG)

    def gemini():
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=0.4, response_mime_type="application/json",
            response_schema=Turn, http_options=types.HttpOptions(timeout=20_000))  # a question must be quick
        for _ in range(2):  # weaker fallback models sometimes return an empty answer: ask once more
            result = _parse_turn(_generate(_to_contents(messages), config).text)
            if result[0]:
                return result
        raise QuotaError("Gemini returned an empty answer")

    def backup(provider):
        schema = json.dumps(Turn.model_json_schema())
        result = _parse_turn(_backup_call(
            provider, [{"role": "system", "content": system + "\nReply ONLY with a JSON object that "
                        f"matches this JSON schema:\n{schema}"}] + list(messages), 0.4, json_mode=True))
        if not result[0]:
            raise RuntimeError(f"{provider['name']} returned an empty answer")
        return result

    reply, done = _with_backup(gemini, backup)
    if not done:
        reply = _focus(reply, messages[-1]["content"] if messages else "")
    return reply, done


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
                           0.1, json_mode=True, timeout=180)  # the detailed assessment is long
        return Triage.model_validate(_json_from(raw))

    return _with_backup(gemini, backup).model_dump(mode="json")
