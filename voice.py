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
    const a = S.audio = new Audio('data:audio/wav;base64,' + data.audio);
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
  const end = root.querySelector('.end');
  end.textContent = L.end;

  function setState(s) {
    S.state = s; orb.className = 'orb ' + s;
    label.textContent = { listening: L.listening, thinking: L.thinking, speaking: L.speaking }[s] || '';
  }
  function stopAll() {
    S.cancelled = true; clearTimeout(S.sayTimer);
    try { S.audio && S.audio.pause(); } catch (e) {}
    try { speechSynthesis.cancel(); } catch (e) {}
    try { S.rec && S.rec.state !== 'inactive' && S.rec.stop(); } catch (e) {}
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

  async function listen(myId) {
    if (S.cancelled || myId !== S.handled) return;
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
    let spoke = false, voiced = 0, last = performance.now(), noise = 0, n = 0;
    const start = performance.now();
    rec.onstop = async () => {
      try { src.disconnect(); } catch (e) {}
      orb.style.setProperty('--lvl', 0);
      if (S.cancelled || myId !== S.handled) return;
      if (!spoke) { listen(myId); return; }
      setState('thinking');
      const type = (rec.mimeType || 'audio/webm').split(';')[0];
      const b64 = await toB64(new Blob(chunks, { type }));
      setTriggerValue('utterance', { b64, mime: type, id: Date.now() });
    };
    rec.start(200);
    const tick = () => {
      if (rec.state !== 'recording') return;
      an.getFloatTimeDomainData(buf);
      let s = 0; for (const v of buf) s += v * v;
      const rms = Math.sqrt(s / buf.length), now = performance.now();
      if (now - start < 350) { noise = (noise * n + rms) / (n + 1); n++; }
      const thr = Math.min(0.04, Math.max(0.01, noise * 2.5));
      if (rms > thr) { voiced++; last = now; if (voiced > 3) spoke = true; }
      orb.style.setProperty('--lvl', Math.min(1, rms * 10).toFixed(3));
      if (spoke && now - last > 1300) rec.stop();
      else if (!spoke && now - start > 20000) rec.stop();
      else if (now - start > 45000) rec.stop();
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
"""

_HTML = ('<div class="vc"><div class="orb thinking"></div><div class="lbl"></div>'
         '<button class="end"></button><div class="hint"></div></div>')

_voice = st.components.v2.component("semptom_voice", html=_HTML, css=_CSS, js=_VOICE_JS)
_speaker = st.components.v2.component("semptom_speaker", js=_SPEAKER_JS)


def loop(data: dict):
    """Mount the voice-chat panel; returns the component result (.utterance / .stop triggers)."""
    return _voice(data=data, key="semptom_voice", on_utterance_change=lambda: None, on_stop_change=lambda: None)


def play(data: dict):
    """Read one reply aloud (text mode)."""
    _speaker(data=data, key="semptom_speaker")
