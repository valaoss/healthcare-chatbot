"""Healthcare Chatbot with Symptom Analysis — Streamlit UI.

Run:  streamlit run app.py
"""

import base64
import datetime
import html
import re
import time
import uuid

import pandas as pd
import pydeck as pdk
import streamlit as st
import llm
import places
import red_flags
import report_export
import voice
import widgets
from i18n import TEXT, URGENCY, flag_names

st.set_page_config(page_title="Semptom", page_icon="🩺", layout="centered", initial_sidebar_state="collapsed")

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

.st-key-topbar { flex-wrap: nowrap !important; padding-bottom: .4rem; border-bottom: 1px solid #F1F2F4; }
.st-key-controls { flex-wrap: nowrap !important; }
.brand { display: flex; align-items: center; gap: .55rem; white-space: nowrap; text-decoration: none; }
.brand .mk { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
             flex: none; }
.brand .wm { font-size: 1.08rem; font-weight: 600; letter-spacing: -.025em; color: #111; line-height: 1; }
.brand .wm small { display: block; font-size: .66rem; font-weight: 500; letter-spacing: .02em; color: #9CA3AF;
                   margin-top: .2rem; }
.st-key-newbtn button { background: #111; color: #fff; border-color: #111; padding: .25rem .85rem; }
.st-key-newbtn button:hover { background: #333; color: #fff; border-color: #333; }
.st-key-heroVoice button { background: #fff; border: 1px solid #E5E7EB; padding: .45rem 1.1rem; color: #111; }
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

.st-key-semptom_hist { display: none; }
.hero.small { margin-top: 5vh; }
.body-or { text-align: center; color: #9CA3AF; font-size: .8rem; margin: .4rem 0 .2rem; }
.hyp { border: 1px solid #ECEEF1; border-radius: 18px; padding: .85rem 1.05rem; margin: .9rem 0 .4rem; }
.hyp .hd { display: flex; justify-content: space-between; align-items: baseline; gap: .6rem; flex-wrap: wrap;
           margin-bottom: .55rem; }
.hyp .hd b { font-size: .8rem; font-weight: 500; letter-spacing: .04em; color: #6B7280; }
.hyp .hd span { font-size: .72rem; color: #9CA3AF; }
.hyp .it { display: grid; grid-template-columns: minmax(0, 11rem) 1fr 3.6rem; gap: .7rem; align-items: center;
           margin: .32rem 0; font-size: .9rem; color: #111; }
.hyp .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hyp .tr { height: 8px; border-radius: 999px; background: #F3F4F6; overflow: hidden; }
.hyp .br { height: 100%; border-radius: 999px; background: #9CA3AF; animation: grow .6s ease-out; }
.hyp .it.top .br { background: #111; }
.hyp .pc { text-align: right; font-variant-numeric: tabular-nums; color: #374151; font-size: .85rem; }
.hyp .pc i { font-style: normal; font-size: .7rem; margin-left: .15rem; }
.hyp .up { color: #DC2626; } .hyp .dn { color: #059669; }
@keyframes grow { from { width: 0; } }
.hist { border-bottom: 1px solid #F1F2F4; padding: .5rem 0; font-size: .9rem; }
.hist small { color: #9CA3AF; }

/* phones: everything fits the width, and the message box sits above the "Hosted with Streamlit" badge
   that Streamlit Cloud pins to the bottom-right corner (it covered the send button) */
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; padding-bottom: 9rem; }
  [data-testid="stBottomBlockContainer"] { padding-left: .9rem; padding-right: .9rem;
                                           padding-bottom: calc(4.2rem + env(safe-area-inset-bottom)); }
  .st-key-controls { gap: .35rem !important; }
  .st-key-newbtn button { padding: .25rem .6rem; }
  .st-key-newbtn button [data-testid="stMarkdownContainer"] { display: none; }
  .brand .wm { font-size: 1rem; }
  .hero { margin-top: 6vh; }
  .hero p { font-size: .92rem; }
  .bub { max-width: 88%; }
  .hyp .it { grid-template-columns: minmax(0, 7.5rem) 1fr 3.2rem; gap: .5rem; }
}
</style>
""", unsafe_allow_html=True)


def reset():
    st.session_state.messages = []     # [{'role': 'user'|'assistant', 'content': str}]
    st.session_state.flags = []        # red-flag categories seen in this session
    st.session_state.ready = False     # bot says it has enough information
    st.session_state.result = None     # final triage dict
    st.session_state.voice = False     # hands-free voice chat on/off
    st.session_state.tts = {}          # message index -> base64 WAV of the natural voice
    st.session_state.hist_save = None  # entry to add to the browser history (after a result)


def start_voice():
    st.session_state.voice = True
    st.session_state.voice_from = len(st.session_state.messages)  # only newer replies are spoken
    st.session_state.voice_nonce = 0


@st.cache_data(max_entries=500, show_spinner=False)
def neural_b64(text: str, lang: str):
    """The natural neural voice for a text (MP3, base64); the same text is made only once."""
    mp3 = llm.neural_speech(text, lang)
    return base64.b64encode(mp3).decode() if mp3 else None


def speech(text: str, lang: str):
    """(base64 audio, mime) for a text: the Gemini voice, or the neural voice if Gemini's quota is used up.
    Made once per text and session."""
    cache = st.session_state.setdefault("tts", {})
    if (lang, text) not in cache:
        wav = llm.speak(text, lang) if text else None
        cache[(lang, text)] = ((base64.b64encode(wav).decode(), "audio/wav") if wav
                               else (neural_b64(text, lang) if text else None, "audio/mpeg"))
    return cache[(lang, text)]


if "voice" not in st.session_state:
    reset()


def rich(text: str) -> str:
    """Escape text for HTML and keep **bold** and line breaks."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text)).replace("\n", "<br>")


# ---------------- top bar ----------------
# a stethoscope whose chest piece is a speech bubble: a chatbot that listens like a doctor
LOGO = ('<svg width="27" height="30" viewBox="8 5 36 40"><g fill="none" stroke="#111" stroke-width="2.6" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M12 8v9a6 6 0 0 0 12 0V8"/>'
        '<path d="M18 23v5a7 7 0 0 0 7 7h2"/></g><path d="M29 28h9a3.5 3.5 0 0 1 3.5 3.5v5a3.5 3.5 0 0 1-3.5 '
        '3.5h-4l-3.5 3v-3H29a3.5 3.5 0 0 1-3.5-3.5v-5A3.5 3.5 0 0 1 29 28z" fill="#E11D48"/><g fill="#fff">'
        '<circle cx="30.5" cy="34" r="1.3"/><circle cx="33.5" cy="34" r="1.3"/><circle cx="36.5" cy="34" r="1.3"/>'
        '</g></svg>')
with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", key="topbar"):
    lang = st.session_state.get("lang") or "tr"
    st.markdown(f'<div class="brand"><div class="mk">{LOGO}</div><div class="wm">Semptom</div></div>',
                unsafe_allow_html=True, width="content")
    with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content", key="controls"):
        lang = (st.segmented_control("lang", ["tr", "en"], default="tr", format_func=str.upper, key="lang",
                                     label_visibility="collapsed", width="content") or "tr")
        t = TEXT[lang]
        with st.popover("", icon=":material/tune:", width="content"):
            speak = st.toggle(t["voice_reply"], value=False)
            st.caption(f"Model: `{llm.LAST_MODEL}`")
        if st.session_state.messages and not st.session_state.voice and st.session_state.result is None:
            st.button("", icon=":material/graphic_eq:", on_click=start_voice, help=t["voice_mode"], key="topVoice")
        st.button(t["new_short"], icon=":material/add:", on_click=reset, help=t["new"], width="content",
                  key="newbtn")

if st.session_state.flags:
    st.markdown(f"<div class='alert'><span class='tt'>{html.escape(t['emergency_title'])}</span>"
                + rich(t["emergency_body"].format(flags=flag_names(st.session_state.flags, lang))) + "</div>",
                unsafe_allow_html=True)


# ---------------- history kept in the browser (localStorage) ----------------
def clear_history():
    st.session_state.hist_clear = time.time()


_items = widgets.history(st.session_state.get("hist_save"), st.session_state.get("hist_clear"))
if _items is not None:
    st.session_state.hist_items = _items
HISTORY = st.session_state.get("hist_items") or []
_current = (st.session_state.get("hist_save") or {}).get("id")
PAST = llm.past_summary([e for e in HISTORY if e.get("id") != _current], lang)


def save_history(result, msgs):
    first = next((m["content"] for m in msgs if m["role"] == "user"), "")
    conds = result.get("possible_conditions") or []
    st.session_state.hist_save = {
        "id": uuid.uuid4().hex[:12], "date": datetime.date.today().isoformat(),
        "complaint": (result.get("chief_complaint") or first)[:140], "urgency": result.get("urgency", ""),
        "department": result.get("department", ""), "top": conds[0]["name"] if conds else ""}


def show_history(lang):
    t = TEXT[lang]
    with st.popover(f"{t['hist_btn']} ({len(HISTORY)})", icon=":material/history:"):
        st.markdown(f"**{t['hist_title']}**")
        if not HISTORY:
            st.caption(t["hist_empty"])
        for e in reversed(HISTORY):
            u = URGENCY.get(e.get("urgency"), URGENCY["ROUTINE"])
            st.markdown(f"<div class='hist'><small>{html.escape(str(e.get('date', '')))}</small><br>"
                        f"{html.escape(str(e.get('complaint', '')))}<br>"
                        f"<span class='pill' style='margin:0;background:{u['color']};color:#fff'>"
                        f"{html.escape(u[lang])}</span> <small>{html.escape(str(e.get('department', '')))}</small>"
                        f"</div>", unsafe_allow_html=True)
        st.caption(t["hist_note"])
        if HISTORY:
            st.button(t["hist_clear"], icon=":material/delete:", on_click=clear_history, key="histClear")


def hypotheses_panel(msgs, lang):
    """Live estimate of the possible causes, from the model's latest hypotheses."""
    pct = (lambda p: f"%{p}") if lang == "tr" else (lambda p: f"{p}%")
    hyps = [m["hyp"] for m in msgs if m["role"] == "assistant" and m.get("hyp")]
    if not hyps:
        return
    now = hyps[-1]
    before = {h["name"].lower(): h["p"] for h in hyps[-2]} if len(hyps) > 1 else {}
    rows = ""
    for i, h in enumerate(now):
        d = h["p"] - before.get(h["name"].lower(), h["p"])
        arrow = "<i class='up'>▲</i>" if d >= 5 else "<i class='dn'>▼</i>" if d <= -5 else ""
        name = html.escape(h["name"])
        rows += (f"<div class='it{' top' if i == 0 else ''}'><span class='nm' title='{name}'>{name}</span>"
                 f"<div class='tr'><div class='br' style='width:{h['p']}%'></div></div>"
                 f"<span class='pc'>{pct(h['p'])}{arrow}</span></div>")
    t = TEXT[lang]
    st.markdown(f"<div class='hyp'><div class='hd'><b>{html.escape(t['hyp_title'].upper())}</b>"
                f"<span>{html.escape(t['hyp_note'])}</span></div>{rows}</div>", unsafe_allow_html=True)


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


def show_places(result, lang):
    """Nearby emergency departments, hospitals and pharmacies on a map (OpenStreetMap)."""
    t = TEXT[lang]
    with st.container(border=True):
        st.markdown(f"<div class='card-title'>{html.escape(t['map_title'])}</div>"
                    f"<div class='why'>{html.escape(t['map_sub'])}</div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.4], vertical_alignment="center")
        with c1:
            res = places.locate_button(t["map_locate"], t["map_wait"])
        loc, err = getattr(res, "loc", None), getattr(res, "error", None)
        if loc:
            st.session_state.place = (loc["lat"], loc["lon"], t["map_here"])
        if err:
            st.caption(t["map_denied"])
        with c2:
            q = st.text_input(t["map_city"], placeholder=t["map_city"], label_visibility="collapsed",
                              key="placeQ").strip()
        if q and q != st.session_state.get("placeQdone"):
            st.session_state.placeQdone = q
            try:
                hit = places.geocode(q)
            except Exception:
                hit = None
            if hit:
                st.session_state.place = hit
            else:
                st.caption(t["map_notfound"])
        place = st.session_state.get("place")
        if not place:
            return
        lat, lon, label = place
        try:
            with st.spinner(t["map_loading"]):
                found = places.nearby(round(lat, 3), round(lon, 3))
        except Exception:
            st.warning(t["map_error"])
            return
        ranked = places.rank(found, result["urgency"])
        if not ranked:
            st.caption(t["map_none"])
            return
        def rgb(h):
            return [int(h[i:i + 2], 16) for i in (1, 3, 5)] + [230]

        pts = [{"lat": p["lat"], "lon": p["lon"], "rgb": rgb(places.COLORS[p["kind"]]), "r": 70,
                "name": html.escape(p["name"]), "kind": html.escape(t["kind_" + p["kind"]]),
                "info": html.escape(f"{p['km']:.1f} km" + (f" · {p['phone']}" if p["phone"] else ""))}
               for p in ranked]
        pts.append({"lat": lat, "lon": lon, "rgb": [17, 17, 17, 255], "r": 90,
                    "name": html.escape(t["map_you"]), "kind": html.escape(label or ""), "info": ""})
        layer = pdk.Layer("ScatterplotLayer", data=pd.DataFrame(pts), get_position="[lon, lat]",
                          get_fill_color="rgb", get_radius="r", radius_min_pixels=6, radius_max_pixels=14,
                          stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2,
                          pickable=True, auto_highlight=True)
        tip = {"html": "<b>{name}</b><br/><span style='opacity:.8'>{kind}</span><br/>{info}",
               "style": {"backgroundColor": "#111", "color": "#fff", "fontSize": "12px", "borderRadius": "8px",
                         "padding": "6px 9px", "fontFamily": "Inter, sans-serif"}}
        st.pydeck_chart(pdk.Deck(layers=[layer], tooltip=tip, map_style="light",
                                 initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=12)),
                        height=340)
        st.markdown(" ".join(f"<span class='pill' style='background:{places.COLORS[k]};color:#fff'>"
                             f"{html.escape(t['kind_' + k])}</span>" for k in places.COLORS)
                    + f" <span class='pill' style='background:#111;color:#fff'>{html.escape(t['map_you'])}</span>",
                    unsafe_allow_html=True)
        lines = []
        for p in ranked[:10]:
            phone = f" · [{p['phone']}](tel:{re.sub(r'[^0-9+]', '', p['phone'])})" if p["phone"] else ""
            lines.append(f"- **{p['name']}** — {t['kind_' + p['kind']]}, {p['km']:.1f} km · "
                         f"[{t['map_route']}]({places.directions_url(p['lat'], p['lon'])}){phone}")
        st.markdown("\n".join(lines))
        st.caption(t["map_pharmacy_note"])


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
        msgs = st.session_state.messages
        st.download_button(t["doctor_pdf"],
                           report_export.to_doctor_pdf(result, msgs, llm._known(msgs), lang),
                           "doctor_report.pdf", "application/pdf", icon=":material/stethoscope:",
                           type="primary", width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button(t["download_pdf"], report_export.to_pdf(result, lang),
                           "triage_result.pdf", "application/pdf", width="stretch")
        d2.download_button(t["download_txt"], report_export.to_text(result, lang).encode("utf-8"),
                           "triage_result.txt", "text/plain", width="stretch")
    show_places(result, lang)
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.button(t["new"], icon=":material/add:", on_click=reset, key="newAfter")


# ---------------- hero or chat history ----------------
picked = None
if not st.session_state.messages:
    small = "" if st.session_state.voice else " small"
    st.markdown(f"<div class='hero{small}'><h1>{html.escape(t['hero'])}</h1><p>{html.escape(t['hero_sub'])}</p>"
                f"</div>", unsafe_allow_html=True)
    if not st.session_state.voice:
        picked = widgets.body_map(t["body"], "")
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.button(t["voice_mode"], icon=":material/graphic_eq:", on_click=start_voice, key="heroVoice")
            show_history(lang)
else:
    st.markdown("".join(
        f"<div class='row {'u' if m['role'] == 'user' else 'a'}'><div class='bub'>{rich(m['content'])}</div></div>"
        for m in st.session_state.messages), unsafe_allow_html=True)
    if st.session_state.result is None and not st.session_state.flags:
        hypotheses_panel(st.session_state.messages, lang)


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
                reply, ready = llm.chat(msgs, lang, past=PAST)
            msgs.append({"role": "assistant", "content": reply, **llm.LAST_META, "hyp": llm.LAST_HYP})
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


if picked in widgets.REGIONS and not st.session_state.messages:
    handle(t["body_msg"][picked])  # a click on the body map starts the interview for that region
    st.rerun()


def voice_to_text(audio: bytes, mime: str) -> str:
    try:
        with st.spinner(t["transcribing"]):
            text = llm.transcribe(audio, lang, mime)
        if not text:
            st.session_state.error = t["voice_empty"]
        return text
    except llm.MissingKeyError:
        st.session_state.error = t["no_key"]
    except Exception:
        st.session_state.error = t["voice_error"]
    return ""


if st.session_state.voice and st.session_state.result is None:
    # hands-free voice chat: speak the newest reply, listen, send, repeat (like a phone call)
    st.markdown("<style>.block-container { padding-bottom: 15rem; }</style>", unsafe_allow_html=True)
    msgs = st.session_state.messages
    idx = len(msgs) - 1
    if idx >= st.session_state.voice_from and msgs[idx]["role"] == "assistant":
        # spoken in other, more natural words when the model gave them; the screen shows the exact question
        text = (msgs[idx].get("spoken") or msgs[idx]["content"]).replace("*", "")
    elif not msgs:
        idx, text = -1, t["v_greet"]
    else:
        text = ""
    # the Gemini voice (the most natural); when its small free quota is used up, the neural Edge voice
    audio, mime = speech(text, lang)
    res = voice.loop({
        "id": f"{idx}-{st.session_state.voice_nonce}", "text": text, "audio": audio, "mime": mime,
        "lang": lang,
        "final": bool(st.session_state.ready) and idx >= st.session_state.voice_from,
        "labels": {"listening": t["v_listening"], "thinking": t["v_thinking"], "speaking": t["v_speaking"],
                   "end": t["v_end"], "hint": t["v_hint"], "mic": t["v_mic"], "paused": t["v_paused"],
                   "spk_off": t["v_spk_off"], "spk_on": t["v_spk_on"],
                   "mic_off": t["v_mic_off"], "mic_on": t["v_mic_on"]}})
    if res.stop:
        st.session_state.voice = False
        st.rerun()
    if u := res.utterance:
        # the browser usually recognises the speech itself (instant); otherwise Gemini transcribes the recording
        said = (u.get("text") or "").strip()
        if not said and u.get("b64"):
            said = voice_to_text(base64.b64decode(u["b64"]), u.get("mime") or "audio/webm")
        if said:
            handle(said)
            st.session_state.pop("say", None)
        elif st.session_state.get("error") == t["voice_error"]:
            st.session_state.voice = False  # transcription is not working: show the chat box
        else:
            st.session_state.voice_nonce += 1  # nothing understood: listen again
        st.rerun()
else:
    # the chat box has a small microphone button: the user can type or record an answer
    if sent := st.chat_input(t["input"], accept_audio=True, disabled=st.session_state.result is not None):
        text = (sent.text or "").strip()
        if not text and sent.audio is not None:
            text = voice_to_text(sent.audio.getvalue(), sent.audio.type or "audio/wav")
        if text:
            handle(text)
        st.rerun()

# text mode with "read answers aloud": the newest reply in the natural voice
if (say := st.session_state.pop("say", None)) and speak and not st.session_state.voice:
    i = len(st.session_state.messages) - 1
    said = (st.session_state.messages[i].get("spoken") or say).replace("*", "")
    voice.play({"id": f"say-{i}", "text": said, "audio": speech(said, lang)[0], "mime": speech(said, lang)[1], "lang": lang})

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
                result = llm.triage(st.session_state.messages, lang, fast=bool(st.session_state.flags),
                                    past=PAST)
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
        save_history(st.session_state.result, st.session_state.messages)
        st.rerun()

if st.session_state.result:
    show_result(st.session_state.result, lang)

st.markdown(f"<div class='note'>{html.escape(t['note'])}</div>", unsafe_allow_html=True)
