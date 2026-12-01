"""Healthcare Chatbot with Symptom Analysis — Streamlit UI.

Run:  streamlit run app.py
"""

import html
import json
import re

import streamlit as st
import streamlit.components.v1 as components

import llm
import red_flags
import report_export
from i18n import TEXT, URGENCY, flag_names

st.set_page_config(page_title="semptom.", page_icon="🩺", layout="centered", initial_sidebar_state="collapsed")

# ---------------- look & feel: white, quiet, rounded ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp div, .stApp li, .stApp button, .stApp textarea, .stApp input {
  font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], footer { display: none !important; }
.block-container { max-width: 740px; padding-top: 1.6rem; padding-bottom: 7rem; }
[data-testid="stBottomBlockContainer"] { max-width: 740px; padding-bottom: 1.4rem; }

.brand { font-size: 1.2rem; font-weight: 600; letter-spacing: -.02em; color: #111; }
.brand span { color: #2563EB; }
.hero { text-align: center; margin: 17vh 0 1.2rem; }
.hero h1 { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; font-size: clamp(1.9rem, 6vw, 2.6rem); font-weight: 600; letter-spacing: -.035em; line-height: 1.15; color: #111;
           margin: 0 0 .6rem; padding: 0; }
.hero p { color: #6B7280; font-size: 1rem; margin: 0; }
.note { text-align: center; color: #9CA3AF; font-size: .78rem; margin-top: 1.6rem; }

.row { display: flex; margin: .45rem 0; }
.row.u { justify-content: flex-end; }
.bub { max-width: 80%; padding: .7rem 1.05rem; border-radius: 22px; font-size: .98rem; line-height: 1.5; }
.a .bub { background: #F3F4F6; color: #111; border-bottom-left-radius: 6px; }
.u .bub { background: #111; color: #fff; border-bottom-right-radius: 6px; }

.alert { background: #FEF2F2; color: #991B1B; border-radius: 18px; padding: 1rem 1.2rem; margin: .4rem 0 1rem;
         font-size: .95rem; line-height: 1.5; }
.alert .tt { display: block; font-size: 1.05rem; font-weight: 600; margin-bottom: .25rem; color: #7F1D1D; }

[data-testid="stChatInput"] > div { border-radius: 28px; background: #F3F4F6; border-color: transparent; }
[data-testid="stChatInput"] textarea { background: transparent; }
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button { border-radius: 999px; }
[data-testid="stBaseButton-primary"] { padding: .65rem 1.8rem; font-weight: 500; margin-top: .6rem; }

.card-title { color: #6B7280; font-size: .8rem; font-weight: 500; letter-spacing: .04em; margin-bottom: .6rem; }
.urg { color: #fff; border-radius: 18px; padding: 1rem 1.2rem; font-size: 1.3rem; font-weight: 600;
       letter-spacing: -.01em; }
.urg small { display: block; font-size: .85rem; font-weight: 400; opacity: .9; margin-top: .15rem; }
.sec { color: #6B7280; font-size: .8rem; font-weight: 500; letter-spacing: .04em; margin: 1.3rem 0 .45rem; }
.cond { border: 1px solid #ECEEF1; border-radius: 16px; padding: .85rem 1rem; margin-bottom: .55rem; }
.cond .nm { font-weight: 600; color: #111; }
.pill { display: inline-block; background: #F3F4F6; color: #374151; border-radius: 999px; padding: .1rem .6rem;
        font-size: .75rem; margin-left: .4rem; vertical-align: 2px; }
.cond .why { color: #374151; font-size: .93rem; margin: .3rem 0; }
.cond .ev { color: #6B7280; font-size: .85rem; line-height: 1.5; }
.cond .ev i { font-style: normal; color: #111; font-weight: 500; }
</style>
""", unsafe_allow_html=True)


def reset():
    st.session_state.messages = []     # [{'role': 'user'|'assistant', 'content': str}]
    st.session_state.flags = []        # red-flag categories seen in this session
    st.session_state.ready = False     # bot says it has enough information
    st.session_state.result = None     # final triage dict


if "messages" not in st.session_state:
    reset()


def rich(text: str) -> str:
    """Escape text for HTML and keep **bold** and line breaks."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text)).replace("\n", "<br>")


# ---------------- top bar ----------------
with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.markdown('<div class="brand">semptom<span>.</span></div>', unsafe_allow_html=True, width="stretch")
    lang = (st.segmented_control("lang", ["tr", "en"], default="tr", format_func=str.upper,
                                 label_visibility="collapsed", width="content") or "tr")
    t = TEXT[lang]
    st.button("", icon=":material/refresh:", on_click=reset, help=t["new"], width="content")
    with st.popover("", icon=":material/tune:", width="content"):
        speak = st.toggle(t["voice_reply"], value=False)
        st.caption(f"Model: `{llm.LAST_MODEL}`")

if st.session_state.flags:
    st.markdown(f"<div class='alert'><span class='tt'>{html.escape(t['emergency_title'])}</span>"
                + rich(t["emergency_body"].format(flags=flag_names(st.session_state.flags, lang))) + "</div>",
                unsafe_allow_html=True)


def emergency_fallback(flags, lang):
    """Rule-only result used when the AI service is unavailable but a red flag was detected."""
    tr = lang == "tr"
    return {
        "summary": ("Kural tabanlı modül acil belirtiler tespit etti." if tr
                    else "The rule-based module detected emergency symptoms."),
        "possible_conditions": [],
        "urgency": "EMERGENCY",
        "department": "Acil Servis" if tr else "Emergency Department",
        "home_care_advice": ["112'yi arayın ve operatörün talimatlarını izleyin." if tr
                             else "Call 112 and follow the operator's instructions."],
        "warning_signs": [],
        "red_flags": list(flags),
    }


def section(title, items=None):
    st.markdown(f"<div class='sec'>{html.escape(title)}</div>", unsafe_allow_html=True)
    if items:
        st.markdown("\n".join(f"- {x}" for x in items))


def show_result(result, lang):
    t = TEXT[lang]
    u = URGENCY[result["urgency"]]
    with st.container(border=True):
        st.markdown(f"<div class='card-title'>{html.escape(t['result'])}</div>"
                    f"<div class='urg' style='background:{u['color']}'>{html.escape(u[lang])}"
                    f"<small>{html.escape(t['department'])}: {html.escape(result['department'])}</small></div>",
                    unsafe_allow_html=True)
        if result.get("red_flags"):
            section(t["red_flags"], [flag_names(result["red_flags"], lang)])
        if result.get("summary"):
            st.markdown(f"<div class='sec'>{html.escape(t['summary'])}</div>", unsafe_allow_html=True)
            st.markdown(result["summary"])
        if result.get("possible_conditions"):
            section(t["conditions"])
            for c in result["possible_conditions"]:
                ev = ""
                if c.get("supporting"):
                    ev += f"<div class='ev'><i>+ {html.escape(t['supporting'])}:</i> " \
                          + html.escape("; ".join(c["supporting"])) + "</div>"
                if c.get("against"):
                    ev += f"<div class='ev'><i>− {html.escape(t['against'])}:</i> " \
                          + html.escape("; ".join(c["against"])) + "</div>"
                st.markdown(
                    f"<div class='cond'><span class='nm'>{html.escape(c['name'])}</span>"
                    f"<span class='pill'>{html.escape(t['likelihood'][c['likelihood']])}</span>"
                    f"<div class='why'>{html.escape(c['reason'])}</div>{ev}</div>", unsafe_allow_html=True)
        if result.get("serious_to_exclude"):
            section(t["serious"], result["serious_to_exclude"])
        if result.get("recommended_tests"):
            section(t["tests"], [f"**{x['name']}** — {x['purpose']}" for x in result["recommended_tests"]])
        if result.get("home_care_advice"):
            section(t["home_care"], result["home_care_advice"])
        if result.get("warning_signs"):
            section(t["warning_signs"], result["warning_signs"])
        details = [(k, result.get(k)) for k in ("key_findings", "negative_findings", "missing_information")]
        if any(v for _, v in details):
            with st.expander(t["details"]):
                for k, v in details:
                    if v:
                        section(t[k], v)
        d1, d2 = st.columns(2)
        d1.download_button(t["download_pdf"], report_export.to_pdf(result, lang),
                           "triage_result.pdf", "application/pdf", use_container_width=True)
        d2.download_button(t["download_txt"], report_export.to_text(result, lang).encode("utf-8"),
                           "triage_result.txt", "text/plain", use_container_width=True)


# ---------------- hero or chat history ----------------
if not st.session_state.messages:
    st.markdown(f"<div class='hero'><h1>{html.escape(t['hero'])}</h1><p>{html.escape(t['hero_sub'])}</p></div>",
                unsafe_allow_html=True)
else:
    st.markdown("".join(
        f"<div class='row {'u' if m['role'] == 'user' else 'a'}'><div class='bub'>{rich(m['content'])}</div></div>"
        for m in st.session_state.messages), unsafe_allow_html=True)


# ---------------- new user message (typed or spoken) ----------------
def handle(prompt):
    msgs = st.session_state.messages
    msgs.append({"role": "user", "content": prompt})

    # 1) Rule-based red-flag check runs FIRST and does not depend on the LLM
    new = [f.category for f in red_flags.check(prompt) if f.category not in st.session_state.flags]
    if new:
        st.session_state.flags += new
        msgs.append({"role": "assistant", "content": t["emergency_chat"]})
        st.session_state.ready = True
    else:
        # 2) Otherwise ask Gemini for the next follow-up question
        try:
            with st.spinner(t["thinking"]):
                reply, ready = llm.chat(msgs, lang)
            msgs.append({"role": "assistant", "content": reply, **llm.LAST_META})
            st.session_state.ready = st.session_state.ready or ready
        except llm.MissingKeyError:
            msgs.pop()
            st.session_state.error = t["no_key"]
            return
        except llm.QuotaError:
            msgs.pop()
            st.session_state.error = t["quota"]
            return
        except Exception as e:  # network errors
            msgs.pop()
            st.session_state.error = t["llm_error"].format(err=e)
            return
    st.session_state.say = msgs[-1]["content"]  # read aloud after the rerun (if enabled)


# the chat box has a small microphone button: the user can type or record an answer
if sent := st.chat_input(t["input"], accept_audio=True, disabled=st.session_state.result is not None):
    text = (sent.text or "").strip()
    if not text and sent.audio is not None:
        try:
            with st.spinner(t["transcribing"]):
                text = llm.transcribe(sent.audio.getvalue(), lang, sent.audio.type or "audio/wav")
            if not text:
                st.session_state.error = t["voice_empty"]
        except llm.MissingKeyError:
            st.session_state.error = t["no_key"]
        except Exception:
            st.session_state.error = t["voice_error"]
    if text:
        handle(text)
    st.rerun()

# read the newest assistant message aloud with the browser's built-in speech synthesis
if (say := st.session_state.pop("say", None)) and speak:
    components.html(
        "<script>const u = new SpeechSynthesisUtterance(" + json.dumps(say.replace("*", "")) + ");"
        f"u.lang = '{'tr-TR' if lang == 'tr' else 'en-US'}';"
        "const s = (window.parent.speechSynthesis || window.speechSynthesis); s.cancel(); s.speak(u);</script>",
        height=0)

if err := st.session_state.pop("error", None):
    st.error(err)

# ---------------- finish & result ----------------
# the button appears only at the end: when the bot is done (or a red flag was raised); after many
# questions it is offered anyway so the user is never stuck
asked = sum(m["role"] == "user" for m in st.session_state.messages)
if st.session_state.result is None and (st.session_state.ready or asked >= 12):
    with st.container(horizontal=True, horizontal_alignment="center"):
        finish = st.button(t["finish"], type="primary", width="content")
    if finish:
        try:
            with st.spinner(t["analyzing"]):
                result = llm.triage(st.session_state.messages, lang, fast=bool(st.session_state.flags))
        except Exception as e:
            if not st.session_state.flags:
                if isinstance(e, llm.MissingKeyError):
                    st.error(t["no_key"])
                elif isinstance(e, llm.QuotaError):
                    st.error(t["quota"])
                else:
                    st.error(t["llm_error"].format(err=e))
                st.stop()
            result = emergency_fallback(st.session_state.flags, lang)
        st.session_state.result = red_flags.enforce(result, st.session_state.flags)
        st.rerun()

if st.session_state.result:
    show_result(st.session_state.result, lang)

st.markdown(f"<div class='note'>{html.escape(t['note'])}</div>", unsafe_allow_html=True)
