"""Two small browser components (st.components.v2, inline JavaScript):

- body_map: a clickable body silhouette on the start screen; a click starts the interview for that region.
- history: earlier assessments kept in the browser's localStorage (no server, no account), so the
  assistant can say "last week you also mentioned a headache". Nothing is stored on the server."""

import streamlit as st

REGIONS = ["head", "throat", "chest", "abdomen", "pelvis", "arms", "legs", "back", "skin", "general"]

# ---------------- body map ----------------
_BODY_HTML = """<div class="bm">
<svg viewBox="0 0 200 400" role="img" aria-label="body map">
  <ellipse class="shadow" cx="100" cy="396" rx="46" ry="3.5"/>
  <g class="r" data-k="head">
    <path d="M100 8 C114 8 122 19 122 34 C122 46 117 55 110 60 C106 63 94 63 90 60 C83 55 78 46 78 34 C78 19 86 8 100 8 Z"/>
    <ellipse cx="77.5" cy="36" rx="3.5" ry="7"/><ellipse cx="122.5" cy="36" rx="3.5" ry="7"/>
  </g>
  <path class="r" data-k="throat" d="M91 57 C95 62 105 62 109 57 C109 66 110 72 114 78 L86 78 C90 72 91 66 91 57 Z"/>
  <path class="r" data-k="chest" d="M86 78 L114 78 C126 82 140 84 146 92 C148 96 146 104 142 112 L142 150 L58 150 L58 112 C54 104 52 96 54 92 C60 84 74 82 86 78 Z"/>
  <path class="r" data-k="abdomen" d="M58 150 L142 150 C141 168 138 182 138 196 L140 210 L60 210 L62 196 C62 182 59 168 58 150 Z"/>
  <path class="r" data-k="pelvis" d="M60 210 L140 210 C143 222 145 234 145 246 L104 257 Q100 260 96 257 L55 246 C55 234 57 222 60 210 Z"/>
  <g class="r" data-k="arms"><path d="M53 93 C44 96 40 108 40 124 C39 140 37 152 36 164 C34 182 32 198 30 212 C26 220 24 230 26 238 C28 245 35 245 37 240 C39 232 41 224 42 214 C45 198 48 182 50 168 C52 152 53 136 54 118 Z"/><path d="M53 93 C44 96 40 108 40 124 C39 140 37 152 36 164 C34 182 32 198 30 212 C26 220 24 230 26 238 C28 245 35 245 37 240 C39 232 41 224 42 214 C45 198 48 182 50 168 C52 152 53 136 54 118 Z" transform="matrix(-1 0 0 1 200 0)"/></g>
  <g class="r" data-k="legs"><path d="M55 246 C52 272 58 296 66 318 C62 334 63 352 72 376 L70 386 C68 391 72 394 80 394 L90 393 C93 391 90 384 87 378 C92 356 93 336 90 318 C93 300 96 280 96 257 Z"/><path d="M55 246 C52 272 58 296 66 318 C62 334 63 352 72 376 L70 386 C68 391 72 394 80 394 L90 393 C93 391 90 384 87 378 C92 356 93 336 90 318 C93 300 96 280 96 257 Z" transform="matrix(-1 0 0 1 200 0)"/></g>
  <g class="d">
    <path d="M92 31 Q95 29 97 31 M103 31 Q105 29 108 31 M96 46 Q100 49 104 46"/>
    <path d="M88 85 Q76 86 64 93 M112 85 Q124 86 136 93"/>
    <path d="M68 126 Q82 138 98 131 M132 126 Q118 138 102 131 M100 104 L100 178"/>
    <path d="M78 164 Q100 168 122 164 M80 180 Q100 183 120 180"/>
    <circle cx="100" cy="194" r="1.8"/>
    <path d="M70 226 Q84 240 98 252 M130 226 Q116 240 102 252"/>
    <path d="M38 162 Q43 160 49 164 M162 162 Q157 160 151 164"/>
    <path d="M68 318 Q78 314 88 318 M132 318 Q122 314 112 318"/>
  </g>
</svg>
<div class="side"><div class="lbl"></div><div class="chips"></div></div>
</div>"""

_BODY_CSS = """
.bm { display: flex; align-items: center; justify-content: center; gap: 1.6rem; flex-wrap: wrap;
      font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }
svg { width: 170px; height: 340px; overflow: visible; }
.r { fill: #F3F4F6; stroke: #D9DCE1; stroke-width: 1.2; stroke-linejoin: round; cursor: pointer;
     transition: fill .15s, stroke .15s; }
.r.on { fill: #111; stroke: #111; }
.d { fill: none; stroke: #C9CDD3; stroke-width: 1; stroke-linecap: round; pointer-events: none; }
.d circle { fill: #C9CDD3; stroke: none; }
.shadow { fill: #F3F4F6; }
.side { display: flex; flex-direction: column; gap: .7rem; max-width: 260px; }
.lbl { font-size: .95rem; color: #6B7280; min-height: 1.4rem; }
.lbl b { color: #111; font-weight: 600; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; }
.chips button { border: 1px solid #E5E7EB; background: #fff; color: #111; border-radius: 999px;
                padding: .4rem .9rem; font: 500 .85rem 'Inter', -apple-system, 'Segoe UI', sans-serif; cursor: pointer; }
.chips button:hover { background: #111; color: #fff; border-color: #111; }
@media (max-width: 520px) { svg { width: 130px; height: 260px; } .side { max-width: 100%; align-items: center; } }
"""

_BODY_JS = r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const L = data.labels, lbl = parentElement.querySelector('.lbl');
  const regions = [...parentElement.querySelectorAll('.r')];
  const idle = () => { lbl.textContent = data.hint; regions.forEach(r => r.classList.remove('on')); };
  const show = k => { lbl.innerHTML = '<b></b>'; lbl.firstChild.textContent = L[k];
                      regions.forEach(r => r.classList.toggle('on', r.dataset.k === k)); };
  idle();
  regions.forEach(r => {
    r.onmouseenter = () => show(r.dataset.k);
    r.onmouseleave = idle;
    r.onclick = () => setTriggerValue('region', r.dataset.k);
  });
  const chips = parentElement.querySelector('.chips');
  chips.innerHTML = '';
  for (const k of data.chips) {
    const b = document.createElement('button');
    b.textContent = L[k];
    b.onclick = () => setTriggerValue('region', k);
    chips.appendChild(b);
  }
}
"""

_body = st.components.v2.component("semptom_body", html=_BODY_HTML, css=_BODY_CSS, js=_BODY_JS)


def body_map(labels: dict, hint: str):
    """Returns the region key the user clicked (only in the run right after the click), else None."""
    res = _body(data={"labels": labels, "hint": hint, "chips": ["back", "skin", "general"]},
                key="semptom_body", on_region_change=lambda: None)
    return getattr(res, "region", None)


# ---------------- history in localStorage ----------------
_HIST_JS = r"""
export default function (component) {
  const { data, setStateValue } = component;
  const K = 'semptom_history';
  const S = window.__semptomHist || (window.__semptomHist = { clear: null, sent: null });
  let items = [];
  try { items = JSON.parse(localStorage.getItem(K) || '[]'); } catch (e) {}
  if (!Array.isArray(items)) items = [];
  let changed = false;
  if (data.clear && data.clear !== S.clear) { S.clear = data.clear; items = []; changed = true; }
  if (data.save && !items.some(e => e.id === data.save.id)) { items.push(data.save); items = items.slice(-20); changed = true; }
  if (changed) { try { localStorage.setItem(K, JSON.stringify(items)); } catch (e) {} }
  const j = JSON.stringify(items);
  if (j !== S.sent) { S.sent = j; setStateValue('entries', items); }
}
"""

_hist = st.components.v2.component("semptom_hist", html="<span></span>", js=_HIST_JS)


def history(save: dict | None = None, clear=None) -> list | None:
    """Sync with the browser: optionally add an entry / clear everything; returns the stored list
    (None until the browser has answered once)."""
    res = _hist(data={"save": save, "clear": clear}, key="semptom_hist", on_entries_change=lambda: None)
    items = res.get("entries") if hasattr(res, "get") else getattr(res, "entries", None)
    return items if isinstance(items, list) else None
