"""Healthcare Chatbot with Symptom Analysis — Streamlit UI.

Run:  streamlit run app.py
"""

import json

import streamlit as st
import streamlit.components.v1 as components

import llm
import red_flags
import report_export
from i18n import TEXT, URGENCY, flag_names

st.set_page_config(page_title="Symptom Pre-Assessment", page_icon="🩺", layout="centered")


def reset():
    st.session_state.messages = []     # [{'role': 'user'|'assistant', 'content': str}]
    st.session_state.flags = []        # red-flag categories seen in this session
    st.session_state.ready = False     # bot says it has enough information
    st.session_state.result = None     # final triage dict
    st.session_state.voice_n = st.session_state.get("voice_n", 0) + 1  # new key = empty recorder


if "messages" not in st.session_state:
    reset()

# ---------------- sidebar ----------------
with st.sidebar:
    lang = st.radio(TEXT["tr"]["language"], ["tr", "en"],
                    format_func=lambda x: "🇹🇷 Türkçe" if x == "tr" else "🇬🇧 English", horizontal=True)
    t = TEXT[lang]
    st.button(t["new"], on_click=reset, use_container_width=True)
    speak = st.toggle(t["voice_reply"], value=False)
    st.divider()
    st.caption(t["disclaimer"])
    st.caption(f"Model: `{llm.MODEL}`")

# ---------------- header ----------------
st.title("🩺 " + t["title"])
st.caption(t["subtitle"])
st.warning(t["disclaimer"])

if st.session_state.flags:
    st.error(f"### {t['emergency_title']}\n\n"
             + t["emergency_body"].format(flags=flag_names(st.session_state.flags, lang)))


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


def show_result(result, lang):
    t = TEXT[lang]
    u = URGENCY[result["urgency"]]
    with st.container(border=True):
        st.subheader("📋 " + t["result"])
        st.markdown(
            f"<div style='background:{u['color']};color:white;padding:12px 16px;border-radius:8px;"
            f"font-size:1.2rem;font-weight:600'>{u['icon']} {t['urgency']}: {u[lang]}</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.markdown(f"**🏥 {t['department']}:** {result['department']}")
        if result.get("red_flags"):
            c2.markdown(f"**🚩 {t['red_flags']}:** {flag_names(result['red_flags'], lang)}")
        if result.get("summary"):
            st.markdown(f"**{t['summary']}:** {result['summary']}")
        if result.get("possible_conditions"):
            st.markdown(f"**🔎 {t['conditions']}**")
            for c in result["possible_conditions"]:
                line = f"- **{c['name']}** ({t['likelihood'][c['likelihood']]}) — {c['reason']}"
                if c.get("supporting"):
                    line += f"\n    - ✅ *{t['supporting']}:* " + "; ".join(c["supporting"])
                if c.get("against"):
                    line += f"\n    - ❌ *{t['against']}:* " + "; ".join(c["against"])
                st.markdown(line)
        if result.get("serious_to_exclude"):
            st.markdown(f"**❗ {t['serious']}**")
            st.markdown("\n".join(f"- {x}" for x in result["serious_to_exclude"]))
        if result.get("recommended_tests"):
            st.markdown(f"**🧪 {t['tests']}**")
            st.markdown("\n".join(f"- **{x['name']}** — {x['purpose']}" for x in result["recommended_tests"]))
        details = [(k, result.get(k)) for k in ("key_findings", "negative_findings", "missing_information")]
        if any(v for _, v in details):
            with st.expander("🗂️ " + t["details"]):
                for k, v in details:
                    if v:
                        st.markdown(f"**{t[k]}**\n" + "\n".join(f"- {x}" for x in v))
        if result.get("home_care_advice"):
            st.markdown(f"**🏠 {t['home_care']}**")
            st.markdown("\n".join(f"- {x}" for x in result["home_care_advice"]))
        if result.get("warning_signs"):
            st.markdown(f"**⚠️ {t['warning_signs']}**")
            st.markdown("\n".join(f"- {x}" for x in result["warning_signs"]))
        st.caption(t["disclaimer"])
        d1, d2 = st.columns(2)
        d1.download_button(t["download_pdf"], report_export.to_pdf(result, lang),
                           "triage_result.pdf", "application/pdf", use_container_width=True)
        d2.download_button(t["download_txt"], report_export.to_text(result, lang).encode("utf-8"),
                           "triage_result.txt", "text/plain", use_container_width=True)


# ---------------- chat history ----------------
with st.chat_message("assistant"):
    st.markdown(t["greeting"])
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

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
            msgs.append({"role": "assistant", "content": reply})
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


if st.session_state.result is None:
    audio = st.audio_input(t["voice_input"], key=f"voice_{st.session_state.voice_n}")
    if audio is not None:
        st.session_state.voice_n += 1  # clear the recorder for the next answer
        try:
            with st.spinner(t["transcribing"]):
                spoken = llm.transcribe(audio.getvalue(), lang, audio.type or "audio/wav")
        except llm.MissingKeyError:
            spoken, st.session_state.error = None, t["no_key"]
        except Exception:
            spoken, st.session_state.error = None, t["voice_error"]
        if spoken:
            handle(spoken)
        elif spoken is not None:
            st.session_state.error = t["voice_empty"]
        st.rerun()

if prompt := st.chat_input(t["input"], disabled=st.session_state.result is not None):
    handle(prompt)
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
if st.session_state.messages and st.session_state.result is None:
    if st.session_state.ready:
        st.info(t["ready_hint"])
    if st.button(t["finish"], type="primary", use_container_width=True):
        try:
            with st.spinner(t["analyzing"]):
                result = llm.triage(st.session_state.messages, lang)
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
