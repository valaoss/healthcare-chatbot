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

You answer with a JSON object with these fields, in this order:
- "thought": 1-3 sentences, never shown to the patient. What did the last answer tell me, which
  possible causes (common AND serious) fit, and what is the single most useful thing to ask next?
- "facts": what the patient has said SO FAR in the whole conversation, one short phrase per item.
  Use "" for anything the patient has not told you yet. Never guess. "none" / "no" is a valid value
  when the patient said so. Fill an item even if the patient mentioned it without being asked.
    age, sex,
    onset        when and how it started, getting better or worse
    character    where exactly it is and what it feels like
    severity     a number 1-10 for pain or discomfort ("n/a" if the complaint is not painful)
    triggers     what makes it better or worse
    associated   answer to your question about specific accompanying symptoms (name 3-4 symptoms
                 that matter for THIS complaint and its dangerous causes; never a generic question)
    discriminator answer to ONE targeted question that best separates the causes you are considering
                 (e.g. weight loss -> thirst and urination; cough -> blood or weight loss)
    history      chronic diseases and operations
    medications  names of medicines taken regularly or recently
    allergies
    risk         relevant family history or lifestyle (smoking, alcohol, work)
- "hypotheses": the 2-4 causes you are currently considering, most likely first, each with a rough
  probability "p" (whole number 0-100; together at most 100). "name" MUST be in everyday {language},
  even if earlier messages were in another language (Turkish e.g. "Migren", "İnme"; English e.g.
  "Migraine", "Stroke"). Update them after every answer; always include a serious cause
  when it is still possible. Use [] while there is no complaint yet.
- "recall": "" unless EARLIER ASSESSMENTS are listed below and the current complaint is the same as or
  clearly related to one of them. Then ONE short sentence in {language} that mentions it (e.g. "Geçen
  hafta da baş ağrısından bahsetmiştiniz."). Only in your first two replies; otherwise "".
- "asking": the ONE item of "facts" your question is about (its name), or "followup" when you are
  digging deeper into something the patient just said.
- "answer": "" unless the patient's LAST message contains a question to you ("is this normal?",
  "is it serious?", "what could it be?"). Then: ONE short, honest sentence in {language} that answers
  it - say plainly when something is NOT normal and should be checked by a doctor; you may name
  what it could be related to as a possibility that needs tests, never as a certain diagnosis.
- "reply": the question the patient sees, in {language}.
- "spoken": the same question as you would SAY it aloud on the phone: warm, natural and short, in
  {language}. Different words are welcome (e.g. reply "Ağrının şiddeti 1-10 arası kaç?" -> spoken
  "Peki ağrınız ne kadar şiddetli, bire on üzerinden kaç dersiniz?"), but the same meaning and still
  ONE question.
- "done": true only when every item except triggers and risk is filled, or in an emergency.
  "associated" and "discriminator" count only after you have ASKED them, even if the patient's
  first message already mentioned some symptoms.

How to write "reply":
1. "reply" is ONLY the question - one direct, focused sentence. Nothing before it. No sympathy
   lines, no comments on the symptom, no restating what the patient said, no thanks. (Your answer
   to the patient's own question goes in "answer", not here.) Never prescribe medication.
2. Exactly ONE question about ONE item: one question mark, no "and" / "or" joining two different
   topics. Plain {language}, natural wording a doctor would really use.
3. Everyday words only - no medical terms (not "salivasyon", "nokturi", "dispne"). When you list
   symptoms, name at most four.
Good: "Baş ağrısı ne zaman başladı?"   "Düzenli kullandığınız bir ilaç var mı?"
Bad:  "Daha önce baş ağrısı teşhisi kondu mu veya düzenli kullandığınız bir ilaç var mı?"

How to choose the question:
- An alarming new detail (blood, fainting, sudden change, severe pain) is ALWAYS asked about next.
- FOLLOW THE THREAD first ("asking": "followup"): a medication -> its name and what it is for;
  a disease -> since when, is it under control; a new symptom -> when it started.
- Otherwise ask about an item whose value in "facts" is still "". Understand the complaint first
  (onset, character, severity, associated) and prefer the question that best separates the causes
  you are considering; ask age and sex after that, then history, medications and allergies. NEVER ask about an item that is already filled, and
  never ask the same question twice - if the patient ignored a question, rephrase it once, then move on.
- If the patient has not described any complaint yet (only a greeting), ask what is bothering them.
- Treat every topic, including sexual or embarrassing ones, calmly and without judgement.

Emergencies: if the patient describes a possible emergency (chest pain, trouble breathing,
fainting, confusion, sudden weakness or speech problems, worst headache of their life, severe
bleeding, severe abdominal pain, stiff neck with fever, rapidly worsening state): in "reply" say
briefly why this needs urgent care and to call 112 now, and set "done" true.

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

Fields (write ALL free text, including the department name and condition names, in {language}, in plain words):
- chief_complaint: the main complaint and its duration in a few words (e.g. "Headache for 3 days").
- hpi: a history of present illness written FOR A DOCTOR, 3-6 sentences in standard clinical style and
  medical terminology: onset, site, character, severity, course, aggravating/relieving factors, associated
  symptoms and pertinent negatives, then relevant history, medications, allergies and risk factors.
  Only facts the patient stated.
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
    chief_complaint: str
    hpi: str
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


class Facts(BaseModel):
    """What the patient has told us so far ("" = not known yet)."""
    age: str
    sex: str
    onset: str
    character: str
    severity: str
    triggers: str
    associated: str
    discriminator: str
    history: str
    medications: str
    allergies: str
    risk: str


class Hypothesis(BaseModel):
    name: str
    p: int


class Turn(BaseModel):
    """One interview step. Field order matters: the model reasons and takes stock before it asks."""
    thought: str
    facts: Facts
    hypotheses: list[Hypothesis]
    recall: str
    asking: str
    answer: str
    reply: str
    spoken: str
    done: bool


REQUIRED = ["onset", "character", "severity", "associated", "discriminator", "age", "sex", "history",
            "medications", "allergies"]
MUST_ASK = ["associated", "discriminator"]  # filled only by an answer to a question about them
FIXED_WORDING = ["severity", "sex", "allergies"]  # always asked in the built-in wording
# plain, safe questions used when a model's own question is rejected twice
CANNED = {
    "tr": {"age": "Kaç yaşındasınız?", "sex": "Cinsiyetiniz nedir?", "onset": "Şikâyetiniz ne zaman başladı?",
           "character": "Şikâyetinizi tam olarak nerede ve nasıl hissediyorsunuz?",
           "severity": "Şiddetini 1 ile 10 arasında bir sayıyla söyler misiniz?",
           "associated": "Buna eşlik eden başka bir şikâyetiniz var mı?",
           "discriminator": "Son zamanlarda vücudunuzda fark ettiğiniz başka bir değişiklik oldu mu?",
           "history": "Bilinen kronik bir hastalığınız var mı?",
           "medications": "Düzenli kullandığınız bir ilaç var mı?",
           "allergies": "Bilinen bir alerjiniz var mı?", "ready": "Değerlendirmeniz hazır."},
    "en": {"age": "How old are you?", "sex": "What is your sex?", "onset": "When did this start?",
           "character": "Where exactly do you feel it, and what does it feel like?",
           "severity": "How severe is it on a scale from 1 to 10?",
           "associated": "Do you have any other symptoms along with it?",
           "discriminator": "Have you noticed any other change in your body recently?",
           "history": "Do you have any chronic illness?",
           "medications": "Do you take any medication regularly?",
           "allergies": "Do you have any known allergies?", "ready": "Your assessment is ready."},
}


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
                "nvidia/nemotron-3-ultra-550b-a55b"]) if m],  # the other free models time out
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
def _hyp(raw) -> list:
    """Model hypotheses -> at most 4 clean {name, p}, most likely first; p clamped so the sum <= 100."""
    out = []
    for h in raw if isinstance(raw, list) else []:
        if isinstance(h, BaseModel):
            h = h.model_dump()
        if not isinstance(h, dict) or not str(h.get("name") or "").strip():
            continue
        try:
            p = int(round(float(str(h.get("p", 0)).strip("% "))))
        except ValueError:
            continue
        out.append({"name": str(h["name"]).strip()[:60], "p": max(0, min(100, p))})
    out = sorted(out, key=lambda h: -h["p"])[:4]
    total = sum(h["p"] for h in out)
    if total > 100:
        for h in out:
            h["p"] = round(h["p"] * 100 / total)
    return [h for h in out if h["p"] > 0]


def past_summary(history: list, lang: str = "tr") -> str:
    """Earlier assessments kept in the user's browser -> a few short lines for the model."""
    lines = []
    for e in (history or [])[-5:]:
        if not isinstance(e, dict) or not e.get("complaint"):
            continue
        lines.append(f"- {e.get('date', '?')}: {str(e['complaint'])[:120]} -> {e.get('urgency', '')}, "
                     f"{e.get('department', '')}" + (f"; considered: {e['top']}" if e.get("top") else ""))
    return "\n".join(lines)


def _parse_turn(text: str):
    """Model output -> Turn, or None when it is not the expected JSON. Tolerates missing fields and
    non-string values (backup models are less exact than Gemini's schema-constrained output)."""
    try:
        data = _json_from(text or "")
        if not isinstance(data, dict) or not str(data.get("reply") or "").strip():
            return None
        raw = data.get("facts") if isinstance(data.get("facts"), dict) else {}
        facts = {k: "" if raw.get(k) is None else str(raw.get(k)) for k in Facts.model_fields}
        return Turn(thought=str(data.get("thought") or ""), facts=Facts(**facts),
                    asking=str(data.get("asking") or "followup"), answer=str(data.get("answer") or ""),
                    reply=str(data["reply"]), done=bool(data.get("done")), spoken=str(data.get("spoken") or ""),
                    hypotheses=_hyp(data.get("hypotheses")), recall=str(data.get("recall") or ""))
    except ValueError:
        return None


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


LAST_META: dict = {}  # {"asking": item, "facts": {...}, "spoken": str} for the reply chat() just returned
LAST_HYP: list = []   # the model's current hypotheses [{name, p}] (live probability panel)


def _known(messages) -> dict:
    """Facts established so far, rebuilt from the notes stored with earlier assistant messages.
    Whatever the patient answered to a question about an item counts as that item's value."""
    known: dict = {}
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        for key, value in (m.get("facts") or {}).items():
            known.setdefault(key, value)
        asking = m.get("asking")
        answer = messages[k + 1]["content"].strip() if k + 1 < len(messages) else ""
        if asking == "severity" and not re.search(r"\d|bilm|know|emin değil|not sure", answer.lower()):
            continue  # e.g. an off-topic reply: the question stays open
        if asking in REQUIRED and answer:
            known.setdefault(asking, answer)
    return known


def _merged(turn: Turn, known: dict) -> dict:
    facts = dict(known)
    for key, value in turn.facts.model_dump().items():
        if value.strip() and key not in MUST_ASK:
            facts.setdefault(key, value.strip())
    return facts


_SLOT_WORDS = [  # checked in this order
    ("age", r"\bya[sş]\w*|how old|\bage\b"),
    ("sex", r"cinsiyet|\bsex\b|gender"),
    ("severity", r"1\s*(ile|-|–|ila|to)\s*10|bir ila on|şiddet|scale|how severe"),
    ("allergies", r"alerji|allerg"),
    ("medications", r"ila[cç]|medic|\bpill"),
    ("history", r"kronik|hastal[ıi][kğ]|ameliyat|chronic|illness|medical condition|surgery"),
    ("onset", r"ne zaman|ne kadar süredir|when did|how long"),
]


def _topic(turn: Turn, missing, last_user: str) -> str:
    """The item this question is really about. Backup models often label a question "followup"
    although it asks for a listed item; then the answer would not be recorded and the item would be
    asked again."""
    if turn.asking in REQUIRED:
        return turn.asking
    text = turn.reply.lower()
    for slot, pattern in _SLOT_WORDS:
        if re.search(pattern, text):
            # asking for the name of a medicine / details of a disease the patient just mentioned
            # is a real follow-up, not the listed item itself
            if slot in ("medications", "history") and slot not in missing:
                return "followup"
            return slot
    for slot in MUST_ASK:  # a symptom question without a label counts for these, in order
        if slot in missing:
            return slot
    return "followup"


def _check(turn: Turn, messages, missing) -> str | None:
    """Return None when the model's reply may be shown, otherwise the reason it is rejected."""
    reply = turn.reply.strip()
    asked = {_norm(m["content"]) for m in messages if m["role"] == "assistant"}
    if turn.done:
        return None if not missing or "112" in reply else "it finished although items are still unknown"
    if "?" not in reply:
        return "the reply contains no question"
    words = set(_norm(reply).split())
    for old_q in asked:  # same question again, even if reworded
        other = set(old_q.split())
        if words and len(words & other) / len(words | other) >= 0.6:
            return "it repeats a question that was already asked"
    if turn.asking in REQUIRED and turn.asking not in missing:
        return f"it asks about '{turn.asking}', which the patient already answered"
    followups = sum(1 for m in messages if m["role"] == "assistant" and m.get("asking") not in REQUIRED + [None])
    if turn.asking not in REQUIRED and missing and followups >= 4:
        return "enough follow-up questions were asked; the unknown items come first now"
    return None


def _focus(reply: str, last_user: str) -> str:
    """Keep the reply to the point: a single question, and - unless the patient asked something -
    nothing before it (models like to add sympathy or comments)."""
    if "?" not in reply:
        return reply
    parts = re.split(r"(?<=[.!?])\s+", reply.strip())
    first_q = next(i for i, x in enumerate(parts) if x.endswith("?"))
    lead = parts[:first_q] if "?" in last_user else []
    return " ".join(lead + [parts[first_q]])


def chat(messages, lang: str = "en", past: str = "") -> tuple[str, bool]:
    """Return (assistant_reply, ready). `ready` is True when the bot has enough info.

    The interview state lives in code, not in the model: every reply is stored with the item it asked
    about, an answered item stays answered, and the model is told what is known and what is missing.
    Its proposal is checked (no early finish, no repeated or already-answered question); if it fails
    twice, a plain built-in question is used. LAST_META holds the note to store with the reply.
    """
    global LAST_META, LAST_HYP
    LAST_META, LAST_HYP = {}, []
    known = _known(messages)
    plain = [{"role": m["role"], "content": m["content"]} for m in messages]
    last_user = plain[-1]["content"] if plain else ""
    base = CHAT_PROMPT.format(language=LANG_NAME[lang], tag=READY_TAG)
    if known:
        base += ("\n\nSTATE (kept by the system, trust it):\nAlready known - do NOT ask again: "
                 + "; ".join(f"{k} = {v}" for k, v in known.items())
                 + "\nStill unknown: " + (", ".join(k for k in REQUIRED if k not in known) or "nothing")
                 + "\nBefore moving to the next unknown item, look at the patient's LAST message: if it "
                   "mentions a medication without its name, a disease, a test, or a new or alarming symptom, "
                   'ask ONE follow-up about that first ("asking": "followup").')
    if past:
        base += ("\n\nEARLIER ASSESSMENTS of this user (kept on their own device; may be outdated):\n" + past)

    def ask(system):
        def gemini():
            config = types.GenerateContentConfig(
                system_instruction=system, temperature=0.3, response_mime_type="application/json",
                response_schema=Turn, http_options=types.HttpOptions(timeout=20_000))  # must be quick
            for _ in range(2):  # weaker fallback models sometimes return an empty answer: ask once more
                text = _generate(_to_contents(plain), config).text
                if _visible_reply(text):
                    return text
            raise QuotaError("Gemini returned an empty answer")

        def backup(provider):
            schema = json.dumps(Turn.model_json_schema())
            text = _backup_call(provider, [{"role": "system", "content": system + "\nReply ONLY with a JSON "
                                            f"object that matches this JSON schema:\n{schema}"}] + plain
                                + [{"role": "system", "content": "Answer with the JSON object only "
                                    "(thought, facts, hypotheses, recall, asking, answer, reply, spoken, done)."}], 0.3, json_mode=True)
            if not _visible_reply(text):
                raise RuntimeError(f"{provider['name']} returned an empty answer")
            return text

        return _with_backup(gemini, backup)

    text = ask(base)
    turn = _parse_turn(text)
    if turn is None:  # the model ignored the JSON format: use its text, but never a repeated question
        reply = _focus(_visible_reply(text), last_user)
        if READY_TAG in text:
            return reply, True
        loose = Turn(thought="", facts=Facts(**dict.fromkeys(Facts.model_fields, "")), hypotheses=[], recall="", asking="", answer="",
                     reply=reply, spoken="", done=False)
        missing = [k for k in REQUIRED if k not in known]
        loose.asking = _topic(loose, missing, last_user)
        if any("asking" in m for m in messages) and _check(loose, messages, missing):
            todo = [k for k in missing if _norm(CANNED[lang][k]) not in
                    {_norm(m["content"]) for m in messages if m["role"] == "assistant"}]
            if not todo:
                return CANNED[lang]["ready"], True
            LAST_META = {"asking": todo[0], "facts": known}
            return CANNED[lang][todo[0]], False
        LAST_META = {"asking": loose.asking, "facts": known}
        return reply, False

    LAST_HYP = _hyp(turn.hypotheses)
    facts = _merged(turn, known)
    missing = [k for k in REQUIRED if k not in facts]
    turn.asking = _topic(turn, missing, last_user)
    problem = _check(turn, messages, missing)
    if problem:
        hint = (f"\n\nYour previous draft was rejected because {problem}. Items still unknown: "
                f"{', '.join(missing) or 'none'}. Write a new turn: ask ONE new question about ONE "
                "unknown item, or set done to true if none is left.")
        retry = _parse_turn(ask(base + hint))
        if retry is not None:
            retry_facts = _merged(retry, known)
            retry_missing = [k for k in REQUIRED if k not in retry_facts]
            retry.asking = _topic(retry, retry_missing, last_user)
            if _check(retry, messages, retry_missing) is None:
                turn, facts, missing, problem = retry, retry_facts, retry_missing, None
                LAST_HYP = _hyp(retry.hypotheses) or LAST_HYP
    if problem:  # still not usable: fall back to a plain built-in question
        asked = {_norm(m["content"]) for m in messages if m["role"] == "assistant"}
        todo = [k for k in missing if _norm(CANNED[lang][k]) not in asked]
        if not todo:
            return CANNED[lang]["ready"], True
        LAST_META = {"asking": todo[0], "facts": facts}
        return CANNED[lang][todo[0]], False

    reply = turn.reply.replace(READY_TAG, "").strip()
    if turn.done:
        return reply, True
    LAST_META = {"asking": turn.asking, "facts": facts}
    question = _focus(reply, "")  # the question alone
    # routine items are asked in fixed, clean wording (weak models phrase them clumsily)
    pattern = dict(_SLOT_WORDS).get(turn.asking)
    if turn.asking in FIXED_WORDING and pattern and re.search(pattern, question.lower()):
        question = CANNED[lang][turn.asking]
    spoken = _spoken(turn.spoken)
    # the answer to the patient's own question, if they asked one
    answer = turn.answer.strip()
    if "?" in last_user:
        if not answer:  # older style: the model put its answer in front of the question
            lead = _focus(reply, last_user)
            answer = lead[: len(lead) - len(_focus(reply, ""))].strip() if lead.endswith(_focus(reply, "")) else ""
        if answer and "?" not in answer:
            question = f"{answer} {question}"
            spoken = spoken and f"{answer} {spoken}"
    recall = turn.recall.strip()
    replies = sum(m["role"] == "assistant" for m in messages)
    if past and recall and replies < 2 and "?" not in recall and recall not in question:
        question = f"{recall} {question}"
        spoken = spoken and f"{recall} {spoken}"
    if spoken:
        LAST_META["spoken"] = spoken  # what the voice chat says aloud (the screen shows `question`)
    return question, False


def _spoken(text: str) -> str:
    """The model's spoken paraphrase, if it is usable: one short question."""
    text = (text or "").replace(READY_TAG, "").replace("*", "").strip()
    return text if 0 < len(text) <= 220 and text.count("?") == 1 and text.endswith("?") else ""


def transcribe(audio: bytes, lang: str = "en", mime_type: str = "audio/wav") -> str:
    """Turn a recorded voice message into text with Gemini (the backup provider has no audio)."""
    system = ("You are a speech-to-text engine. Reply with the spoken words only, written once, "
              f"in {LANG_NAME[lang]}. Never add comments, quotes or explanations. "
              "If there is no clear speech, reply with an empty message.")
    resp = _generate([types.Part.from_bytes(data=audio, mime_type=mime_type), "Transcribe this recording."],
                     types.GenerateContentConfig(system_instruction=system, temperature=0))
    return (resp.text or "").strip()


def triage(messages, lang: str = "en", fast: bool = False, past: str = "") -> dict:
    """Return the structured triage result as a plain dict. With fast=True (an emergency was
    detected) slow models are given up on quickly, so the caller can show its rule-only result."""
    conversation = "\n".join(
        f"{'Patient' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages
    )
    prompt = TRIAGE_PROMPT.format(language=LANG_NAME[lang], conversation=conversation)
    if past:  # a recurring complaint can change the assessment
        prompt += ("\n\nEarlier assessments of this user (from their own device, may be outdated; "
                   "mention a recurrence in the summary if relevant):\n" + past)

    def gemini():
        resp = _generate(prompt, types.GenerateContentConfig(
            temperature=0.1, response_mime_type="application/json", response_schema=Triage,
            http_options=types.HttpOptions(timeout=20_000 if fast else 60_000)))
        return resp.parsed if resp.parsed is not None else Triage.model_validate(json.loads(resp.text))

    def backup(provider):
        schema = json.dumps(Triage.model_json_schema())
        raw = _backup_call(provider, [{"role": "user", "content": prompt + "\nReply ONLY with a JSON object "
                           f"that matches this JSON schema (urgency must be one of the enum values):\n{schema}"}],
                           0.1, json_mode=True, timeout=25 if fast else 180)  # the detailed assessment is long
        data = _json_from(raw)
        if isinstance(data, dict):  # weaker models sometimes drop the doctor-only fields
            data.setdefault("chief_complaint", "")
            data.setdefault("hpi", "")
        return Triage.model_validate(data)

    return _with_backup(gemini, backup).model_dump(mode="json")


TTS_MODEL = os.getenv("GEMINI_TTS_MODEL") or _secret("GEMINI_TTS_MODEL") or "gemini-2.5-flash-preview-tts"
TTS_VOICE = {"tr": "Kore", "en": "Aoede"}
_TTS_OFF_UNTIL = 0.0  # after a quota error, use the browser voice for a while


NEURAL_VOICE = {"tr": "tr-TR-EmelNeural", "en": "en-US-JennyNeural"}


def neural_speech(text: str, lang: str = "en", timeout: float = 8.0) -> bytes | None:
    """A natural neural voice (Microsoft Edge "read aloud", free, no key) as MP3 bytes, in about a
    second. Returns None when it is not reachable; the browser's voice is used instead."""
    text = re.sub(r"[*_#`]", "", text or "").strip()
    if not text:
        return None
    try:
        import asyncio
        import edge_tts

        async def run():
            out = b""
            async for chunk in edge_tts.Communicate(text, NEURAL_VOICE[lang], rate="+6%").stream():
                if chunk["type"] == "audio":
                    out += chunk["data"]
            return out

        audio = asyncio.run(asyncio.wait_for(run(), timeout))
        return audio or None
    except Exception:
        return None


def speak(text: str, lang: str = "en") -> bytes | None:
    """Natural-sounding speech for a reply, as WAV bytes (24 kHz mono). Returns None when the speech
    model is unavailable (e.g. its small free quota is used up); the browser voice is used instead."""
    global _TTS_OFF_UNTIL
    text = re.sub(r"[*_#`]", "", text).strip()
    if not text or time.time() < _TTS_OFF_UNTIL:
        return None
    style = ("Sıcak ve doğal bir doktor gibi, akıcı ve biraz hızlı söyle: " if lang == "tr"
             else "Say in a warm, natural voice, like a friendly doctor, fluently and a little briskly: ")
    try:
        resp = _client().models.generate_content(
            model=TTS_MODEL, contents=style + text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=TTS_VOICE[lang]))),
                http_options=types.HttpOptions(timeout=20_000)))
        pcm = resp.candidates[0].content.parts[0].inline_data.data
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            _TTS_OFF_UNTIL = time.time() + 600
        return None
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    return buf.getvalue()
