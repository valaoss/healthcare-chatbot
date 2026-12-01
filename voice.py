"""Voice chat in the browser: plays the reply with a natural voice, then listens, detects the end of
speech by a short silence and sends the recording to Python. Built with st.components.v2, which lets
inline JavaScript send values back to the app."""

import streamlit as st

_SPEAK_JS = r"""
function bestVoice(lang) {
  const vs = speechSynthesis.getVoices().filter(v => v.lang.toLowerCase().startsWith(lang));
  const score = v => (/natural|neural|online/i.test(v.name) ? 4 : 0) + (/google/i.test(v.name) ? 2 : 0)
                   + (v.localService ? 0 : 1);
  return vs.sort((a, b) => score(b) - score(a))[0];
}
function say(S, data, done) {
  try { S.audio && S.audio.pause(); } catch (e) {}
  try { speechSynthesis.cancel(); } catch (e) {}
  clearTimeout(S.sayTimer);
  // `done` runs exactly once. Browsers sometimes never fire onended / onend (autoplay blocked,
  // Chrome speech-synthesis bug), which used to leave the voice chat stuck on "speaking".
  let fin = false;
  const finish = () => { if (fin) return; fin = true; clearTimeout(S.sayTimer); S.skip = null; done(); };
  const guard = ms => { clearTimeout(S.sayTimer); S.sayTimer = setTimeout(finish, ms); };
  S.skip = () => { try { S.audio && S.audio.pause(); } catch (e) {} try { speechSynthesis.cancel(); } catch (e) {} finish(); };
  if (S.spkOff) { setTimeout(finish, 0); return; }  // speaker muted: the text is on screen
  guard(4000 + (data.text || '').length * 110);
  const browser = () => {
    if (fin) return;
    if (!data.text || !window.speechSynthesis) { finish(); return; }
    const u = new SpeechSynthesisUtterance(data.text);
    u.lang = data.lang === 'tr' ? 'tr-TR' : 'en-US';
    const v = bestVoice(data.lang); if (v) u.voice = v;
    u.rate = 1.0; u.onend = finish; u.onerror = finish;
    S.utt = u;  // keep a reference: Chrome may drop onend of a garbage-collected utterance
    setTimeout(() => { if (!fin) speechSynthesis.speak(u); }, 60);  // speak right after cancel can hang
  };
  if (data.audio) {
    const a = S.audio = new Audio('data:' + (data.mime || 'audio/wav') + ';base64,' + data.audio);
    a.onended = finish; a.onerror = browser;
    a.onloadedmetadata = () => { if (isFinite(a.duration)) guard(a.duration * 1000 + 2500); };
    a.play().catch(browser);
  } else browser();
}
"""

_VOICE_JS = _SPEAK_JS + r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement.querySelector('.vc');
  const orb = root.querySelector('.orb'), label = root.querySelector('.lbl'), hint = root.querySelector('.hint');
  const L = data.labels;
  const S = window.__semptomVoice || (window.__semptomVoice = { handled: null, state: 'thinking' });
  hint.textContent = L.hint;
  const end = root.querySelector('.end'), spk = root.querySelector('.spk'), mic = root.querySelector('.mic');
  const heard = root.querySelector('.heard');
  end.textContent = L.end;
  const paint = () => {
    spk.classList.toggle('off', !!S.spkOff); mic.classList.toggle('off', !!S.micOff);
    spk.title = S.spkOff ? L.spk_on : L.spk_off; mic.title = S.micOff ? L.mic_on : L.mic_off;
    spk.setAttribute('aria-label', spk.title); mic.setAttribute('aria-label', mic.title);
  };
  paint();

  function setState(s) {
    S.state = s; orb.className = 'orb ' + s;
    label.textContent = { listening: L.listening, thinking: L.thinking, speaking: L.speaking, paused: L.paused }[s] || '';
    if (s !== 'listening') heard.textContent = '';
  }
  spk.onclick = () => { S.spkOff = !S.spkOff; paint(); if (S.spkOff && S.state === 'speaking' && S.skip) S.skip(); };
  mic.onclick = () => {
    S.micOff = !S.micOff; paint();
    if (S.micOff) { if (S.abort) S.abort(); setState('paused'); }
    else if (S.state === 'paused' && S.handled) listen(S.handled);
  };
  function stopAll() {
    S.cancelled = true; clearTimeout(S.sayTimer);
    try { S.audio && S.audio.pause(); } catch (e) {}
    try { speechSynthesis.cancel(); } catch (e) {}
    try { S.rec && S.rec.state !== 'inactive' && S.rec.stop(); } catch (e) {}
    try { S.sr && S.sr.abort(); } catch (e) {}
    if (S.stream) { S.stream.getTracks().forEach(t => t.stop()); S.stream = null; }
  }
  end.onclick = () => { stopAll(); S.handled = null; setTriggerValue('stop', Date.now()); };
  orb.onclick = () => { if (S.state === 'speaking' && S.skip) S.skip(); };  // tap to interrupt and answer

  function toB64(blob) {
    return new Promise(res => { const r = new FileReader(); r.onload = () => res(String(r.result).split(',')[1]); r.readAsDataURL(blob); });
  }

  // Virtual devices (Steam, VB-Cable, Voicemeeter...) are often picked by the browser but carry no voice;
  // if the browser gave us one, switch to a real microphone.
  const VIRTUAL = /steam|virtual|vb-audio|cable output|voicemeeter|stereo mix|obs/i;
  async function openMic() {
    const opts = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    let s = await navigator.mediaDevices.getUserMedia({ audio: opts });
    const t = s.getAudioTracks()[0];
    if (t && VIRTUAL.test(t.label || '')) {
      try {
        const mics = (await navigator.mediaDevices.enumerateDevices())
          .filter(d => d.kind === 'audioinput' && d.label && !VIRTUAL.test(d.label));
        const pick = mics.find(d => d.deviceId === 'default') || mics[0];
        if (pick) {
          const s2 = await navigator.mediaDevices.getUserMedia(
            { audio: { ...opts, deviceId: { exact: pick.deviceId } } });
          s.getTracks().forEach(x => x.stop());
          s = s2;
        }
      } catch (e) {}
    }
    return s;
  }

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

  async function listen(myId) {
    if (S.cancelled || myId !== S.handled) return;
    if (S.micOff) { setState('paused'); return; }
    setState('listening');
    try {
      if (!S.stream) S.stream = await openMic();
    } catch (e) { label.textContent = L.mic; orb.className = 'orb off'; return; }
    const ctx = S.ctx || (S.ctx = new (window.AudioContext || window.webkitAudioContext)());
    try { await ctx.resume(); } catch (e) {}
    const src = ctx.createMediaStreamSource(S.stream), an = ctx.createAnalyser();
    an.fftSize = 1024; src.connect(an);
    const buf = new Float32Array(an.fftSize);
    const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find(m => MediaRecorder.isTypeSupported(m)) || '';
    const rec = new MediaRecorder(S.stream, mime ? { mimeType: mime } : undefined);
    S.rec = rec;
    const chunks = [];
    rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    let spoke = false, voiced = 0, last = performance.now(), noise = 0, n = 0, stopping = false, aborted = false;
    let said = '', interim = '', recDone = false, srDone = true, sent = false;
    const start = performance.now();
    const text = () => (said + ' ' + interim).replace(/\s+/g, ' ').trim();

    // 1) the browser's own speech recognition: the words arrive while the patient is speaking
    let sr = null;
    if (SR && !S.noSR) {
      sr = S.sr = new SR();
      sr.lang = data.lang === 'tr' ? 'tr-TR' : 'en-US';
      sr.continuous = true; sr.interimResults = true; sr.maxAlternatives = 1;
      sr.onresult = e => {
        interim = '';
        for (let i = e.resultIndex; i < e.results.length; i++) {
          const r = e.results[i];
          if (r.isFinal) said += ' ' + r[0].transcript; else interim += ' ' + r[0].transcript;
        }
        if (text()) { spoke = true; last = performance.now(); heard.textContent = text(); }
      };
      sr.onerror = e => { if (/not-allowed|service-not-allowed|network|language-not-supported/.test(e.error)) S.noSR = true; };
      sr.onend = () => {
        if (!stopping && !aborted && rec.state === 'recording' && !S.noSR) {  // Chrome ends after a long pause
          try { sr.start(S.stream.getAudioTracks()[0]); return; } catch (e) { try { sr.start(); return; } catch (e2) {} }
        }
        srDone = true; send();
      };
      srDone = false;
      try { sr.start(S.stream.getAudioTracks()[0]); }  // newer Chrome: recognise our (real) microphone
      catch (e) { try { sr.start(); } catch (e2) { srDone = true; sr = null; } }
    }

    // 2) send the recognised text; if the browser could not recognise anything, send the recording
    async function send() {
      if (sent || !recDone || !srDone) return;
      sent = true; S.abort = null;
      try { src.disconnect(); } catch (e) {}
      orb.style.setProperty('--lvl', 0);
      if (aborted || S.cancelled || myId !== S.handled) return;
      const t = text();
      if (t) { setState('thinking'); setTriggerValue('utterance', { text: t, id: Date.now() }); return; }
      if (!spoke) { listen(myId); return; }
      setState('thinking');
      const type = (rec.mimeType || 'audio/webm').split(';')[0];
      const b64 = await toB64(new Blob(chunks, { type }));
      setTriggerValue('utterance', { b64, mime: type, id: Date.now() });
    }
    const finish = () => {
      if (stopping) return;
      stopping = true;
      try { rec.stop(); } catch (e) { recDone = true; }
      if (sr) { try { sr.stop(); } catch (e) { srDone = true; } setTimeout(() => { srDone = true; send(); }, 1500); }
    };
    S.abort = () => { aborted = true; finish(); };
    rec.onstop = () => { recDone = true; send(); };
    rec.start(200);
    const tick = () => {
      if (rec.state !== 'recording' || stopping) return;
      an.getFloatTimeDomainData(buf);
      let s = 0; for (const v of buf) s += v * v;
      const rms = Math.sqrt(s / buf.length), now = performance.now();
      if (now - start < 350) { noise = (noise * n + rms) / (n + 1); n++; }
      const thr = Math.min(0.04, Math.max(0.01, noise * 2.5));
      if (rms > thr) { voiced++; last = now; if (voiced > 3) spoke = true; }
      orb.style.setProperty('--lvl', Math.min(1, rms * 10).toFixed(3));
      if (spoke && now - last > 1100) finish();
      else if (!spoke && now - start > 20000) finish();
      else if (now - start > 45000) finish();
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  if (data.id !== S.handled) {
    S.handled = data.id; S.cancelled = false;
    const myId = data.id;
    const next = () => {
      if (S.cancelled || myId !== S.handled) return;
      if (data.final) { stopAll(); S.handled = null; setTriggerValue('stop', Date.now()); }
      else listen(myId);
    };
    if (data.text) { setState('speaking'); say(S, data, next); } else next();
  } else setState(S.state);
}
"""

_SPEAKER_JS = _SPEAK_JS + r"""
export default function (component) {
  const { data } = component;
  const S = window.__semptomSpeaker || (window.__semptomSpeaker = { id: null });
  if (!data || !data.id || data.id === S.id) return;
  S.id = data.id;
  say(S, data, () => {});
}
"""

_CSS = """
.vc { position: fixed; left: 0; right: 0; bottom: 0; z-index: 999990; display: flex; flex-direction: column;
      align-items: center; gap: .65rem; padding: 3rem 1rem 1.5rem;
      background: linear-gradient(to top, #fff 72%, rgba(255,255,255,0));
      font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif; }
.orb { --lvl: 0; width: 78px; height: 78px; border-radius: 50%;
       background: radial-gradient(circle at 34% 28%, #93C5FD 0%, #3B82F6 38%, #1D4ED8 70%, #172554 100%);
       box-shadow: 0 12px 36px rgba(37, 99, 235, .35); transform: scale(calc(1 + var(--lvl) * .4));
       transition: transform .08s linear; }
.orb.thinking { animation: think 1.1s ease-in-out infinite; filter: saturate(.5) brightness(1.1); }
.orb.speaking { animation: breathe 1.5s ease-in-out infinite; cursor: pointer; }
.orb.off { filter: grayscale(1); }
@keyframes think { 50% { transform: scale(.9); opacity: .6; } }
@keyframes breathe { 50% { transform: scale(1.12); } }
.lbl { font-size: .95rem; font-weight: 600; color: #111; letter-spacing: -.01em; text-align: center; max-width: 420px; }
.hint { font-size: .76rem; color: #9CA3AF; }
.end { border: 0; background: #111; color: #fff; border-radius: 999px; padding: .55rem 1.5rem; cursor: pointer;
       font: 500 .88rem 'Inter', -apple-system, 'Segoe UI', sans-serif; }
.end:hover { background: #333; }
.row { display: flex; align-items: center; gap: .6rem; }
.ic { width: 40px; height: 40px; border-radius: 50%; border: 1px solid #E5E7EB; background: #fff; color: #111;
      display: grid; place-items: center; cursor: pointer; padding: 0; }
.ic:hover { background: #F3F4F6; }
.ic svg { width: 19px; height: 19px; }
.ic .x { display: none; }
.ic.off { background: #FEE2E2; border-color: #FCA5A5; color: #B91C1C; }
.ic.off .x { display: inline; }
.ic.off .w { display: none; }
.orb.paused { filter: grayscale(1); opacity: .55; }
.heard { min-height: 1.1em; font-size: .85rem; color: #4B5563; text-align: center; max-width: 520px; }
"""

_SPK = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M11 5 6 9H2v6h4l5 4z"/><path class="w" d="M15.5 8.5a5 5 0 0 1 0 7"/>'
        '<path class="x" d="M22 9l-6 6M16 9l6 6"/></svg>')
_MIC = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0M12 17v4"/>'
        '<path class="x" d="M3 3l18 18"/></svg>')
_HTML = ('<div class="vc"><div class="orb thinking"></div><div class="lbl"></div><div class="heard"></div>'
         f'<div class="row"><button class="ic spk">{_SPK}</button><button class="end"></button>'
         f'<button class="ic mic">{_MIC}</button></div><div class="hint"></div></div>')

_voice = st.components.v2.component("semptom_voice", html=_HTML, css=_CSS, js=_VOICE_JS)
_speaker = st.components.v2.component("semptom_speaker", js=_SPEAKER_JS)


def loop(data: dict):
    """Mount the voice-chat panel; returns the component result (.utterance / .stop triggers)."""
    return _voice(data=data, key="semptom_voice", on_utterance_change=lambda: None, on_stop_change=lambda: None)


def play(data: dict):
    """Read one reply aloud (text mode)."""
    _speaker(data=data, key="semptom_speaker")
