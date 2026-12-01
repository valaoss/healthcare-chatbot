"""Two small browser components (st.components.v2, inline JavaScript):

- body_map: a clickable body silhouette on the start screen; a click starts the interview for that region.
- history: earlier assessments kept in the browser's localStorage (no server, no account), so the
  assistant can say "last week you also mentioned a headache". Nothing is stored on the server."""

import streamlit as st

REGIONS = ["head", "throat", "chest", "abdomen", "pelvis", "arms", "legs", "back", "skin", "general"]

# ---------------- body map ----------------
_BODY_HTML = """<div class="bm">
<svg viewBox="0 0 200 400" role="img" aria-label="body map">
  <ellipse class="r" data-k="head" cx="100" cy="40" rx="26" ry="30"/>
  <rect class="r" data-k="throat" x="87" y="70" width="26" height="20" rx="7"/>
  <rect class="r" data-k="chest" x="60" y="92" width="80" height="66" rx="20"/>
  <rect class="r" data-k="abdomen" x="64" y="160" width="72" height="54" rx="12"/>
  <rect class="r" data-k="pelvis" x="64" y="216" width="72" height="34" rx="14"/>
  <rect class="r" data-k="arms" x="36" y="96" width="20" height="138" rx="10" transform="rotate(9 46 96)"/>
  <rect class="r" data-k="arms" x="144" y="96" width="20" height="138" rx="10" transform="rotate(-9 154 96)"/>
  <rect class="r" data-k="legs" x="66" y="252" width="31" height="142" rx="14"/>
  <rect class="r" data-k="legs" x="103" y="252" width="31" height="142" rx="14"/>
</svg>
<div class="side"><div class="lbl"></div><div class="chips"></div></div>
</div>"""

_BODY_CSS = """
.bm { display: flex; align-items: center; justify-content: center; gap: 1.6rem; flex-wrap: wrap;
      font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }
svg { width: 150px; height: 300px; }
.r { fill: #F3F4F6; stroke: #E5E7EB; stroke-width: 1.5; cursor: pointer; transition: fill .15s; }
.r.on { fill: #111; stroke: #111; }
.side { display: flex; flex-direction: column; gap: .7rem; max-width: 260px; }
.lbl { font-size: .95rem; color: #6B7280; min-height: 1.4rem; }
.lbl b { color: #111; font-weight: 600; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; }
.chips button { border: 1px solid #E5E7EB; background: #fff; color: #111; border-radius: 999px;
                padding: .4rem .9rem; font: 500 .85rem 'Inter', -apple-system, 'Segoe UI', sans-serif; cursor: pointer; }
.chips button:hover { background: #111; color: #fff; border-color: #111; }
@media (max-width: 520px) { svg { width: 120px; height: 240px; } .side { max-width: 100%; align-items: center; } }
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
