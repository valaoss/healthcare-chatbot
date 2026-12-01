"""Nearby hospitals, emergency departments and pharmacies from OpenStreetMap (free, no API key).

- The location comes from the browser (the user allows it) or from a typed city / district,
  which is turned into coordinates with Nominatim.
- Places are searched with the Overpass API around that point.
Only the coordinates (or the typed place name) are sent; nothing about the conversation."""

import math

import requests
import streamlit as st

UA = {"User-Agent": "semptom-student-project/1.0 (healthcare triage demo)"}
OVERPASS = ["https://overpass-api.de/api/interpreter",          # public mirrors, tried in order
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
NOMINATIM = "https://nominatim.openstreetmap.org/search"

# kind -> map colour (RGBA)
COLORS = {"emergency": "#DC2626", "hospital": "#2563EB", "clinic": "#7C3AED", "pharmacy": "#059669"}
# which kinds come first for each urgency level
PRIORITY = {
    "EMERGENCY": ["emergency", "hospital"],
    "DOCTOR_24H": ["emergency", "hospital", "clinic", "pharmacy"],
    "ROUTINE": ["hospital", "clinic", "emergency", "pharmacy"],
    "HOME_CARE": ["pharmacy", "clinic", "hospital", "emergency"],
}


def distance_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance (haversine)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def kind_of(tags: dict) -> str | None:
    amenity = tags.get("amenity") or tags.get("healthcare") or ""
    if amenity == "pharmacy":
        return "pharmacy"
    if amenity == "hospital":
        return "emergency" if tags.get("emergency") == "yes" else "hospital"
    if amenity in ("clinic", "doctors"):
        return "clinic"
    return None


def parse(elements: list, lat: float, lon: float) -> list[dict]:
    """Overpass elements -> [{name, kind, lat, lon, km, phone}], nearest first, duplicates removed."""
    out, seen = [], set()
    for e in elements:
        tags = e.get("tags") or {}
        kind = kind_of(tags)
        plat = e.get("lat") or (e.get("center") or {}).get("lat")
        plon = e.get("lon") or (e.get("center") or {}).get("lon")
        name = tags.get("name") or tags.get("name:tr") or tags.get("name:en")
        if not (kind and plat and plon and name):
            continue
        key = (name.lower(), kind)
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "kind": kind, "lat": plat, "lon": plon,
                    "km": round(distance_km(lat, lon, plat, plon), 2),
                    "phone": tags.get("phone") or tags.get("contact:phone") or ""})
    return sorted(out, key=lambda p: p["km"])


def rank(places: list[dict], urgency: str, per_kind: int = 4) -> list[dict]:
    """Keep the nearest few of each kind, ordered by what fits the urgency."""
    order = PRIORITY.get(urgency, PRIORITY["ROUTINE"])
    result = []
    for k in order:
        result += [p for p in places if p["kind"] == k][:per_kind]
    return result


def directions_url(lat, lon) -> str:
    return f"https://www.google.com/maps/dir/?api=1&destination={lat:.6f},{lon:.6f}"


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(query: str) -> tuple[float, float, str] | None:
    r = requests.get(NOMINATIM, params={"q": query, "format": "json", "limit": 1}, headers=UA, timeout=10)
    r.raise_for_status()
    hits = r.json()
    if not hits:
        return None
    return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0].get("display_name", query)


def from_nominatim(hits: list) -> list:
    """Nominatim search results -> Overpass-like elements, so parse() handles both."""
    out = []
    for h in hits:
        tags = dict(h.get("extratags") or {})
        tags[h.get("category", "amenity")] = h.get("type", "")
        if h.get("name"):
            tags["name"] = h["name"]
        out.append({"lat": float(h["lat"]), "lon": float(h["lon"]), "tags": tags})
    return out


def _nominatim_nearby(lat: float, lon: float) -> list[dict]:
    """Fast path: a few bounded Nominatim searches (hospitals wide, pharmacies close by)."""
    elements = []
    for amenity, d in (("hospital", 0.05), ("clinic", 0.03), ("pharmacy", 0.015)):
        for box in (d, d * 3):
            r = requests.get(NOMINATIM, headers=UA, timeout=12, params={
                "amenity": amenity, "format": "jsonv2", "limit": 40, "bounded": 1, "extratags": 1,
                "viewbox": f"{lon - box},{lat + box},{lon + box},{lat - box}"})
            r.raise_for_status()
            hits = r.json()
            if len(hits) >= 2 or amenity == "clinic":
                break
        elements += from_nominatim(hits)
    return parse(elements, lat, lon)


@st.cache_data(ttl=3600, show_spinner=False)
def nearby(lat: float, lon: float) -> list[dict]:
    """Nominatim first (fast); the Overpass API is the fallback."""
    try:
        found = _nominatim_nearby(lat, lon)
        if found:
            return found
    except Exception:
        pass
    return _overpass_nearby(lat, lon)


def _overpass_nearby(lat: float, lon: float, radius_m: int = 5000) -> list[dict]:
    """Hospitals within the radius, pharmacies / doctors within a third of it; widens the search once if almost nothing is found."""
    for radius in (radius_m, radius_m * 3):
        q = (f"[out:json][timeout:20];("
             f'nwr(around:{radius},{lat},{lon})["amenity"~"^(hospital|clinic)$"];'
             f'nwr(around:{radius // 3},{lat},{lon})["amenity"~"^(doctors|pharmacy)$"];'
             f'nwr(around:{radius},{lat},{lon})["healthcare"="hospital"];'
             f");out center tags;")
        last = None
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": q}, headers=UA, timeout=(5, 25))
                r.raise_for_status()
                places = parse(r.json().get("elements", []), lat, lon)
                break
            except Exception as e:  # try the mirror
                last = e
        else:
            raise last
        if sum(p["kind"] in ("hospital", "emergency") for p in places) >= 2:
            return places
    return places


# ---------- browser location (a tiny component: one button, sends back the coordinates) ----------
_GEO_JS = r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const b = parentElement.querySelector('button');
  b.textContent = data.label;
  b.onclick = () => {
    if (!navigator.geolocation) { setTriggerValue('error', 'unsupported'); return; }
    b.disabled = true; b.textContent = data.wait;
    navigator.geolocation.getCurrentPosition(
      p => { b.disabled = false; b.textContent = data.label;
             setTriggerValue('loc', { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy }); },
      e => { b.disabled = false; b.textContent = data.label; setTriggerValue('error', String(e.code)); },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 300000 });
  };
}
"""
_GEO_CSS = """
button { width: 100%; border: 0; background: #111; color: #fff; border-radius: 999px; padding: .6rem 1rem;
         cursor: pointer; font: 500 .9rem 'Inter', -apple-system, 'Segoe UI', sans-serif; }
button:hover { background: #333; } button:disabled { opacity: .6; cursor: wait; }
"""
_geo = st.components.v2.component("semptom_geo", html="<button></button>", css=_GEO_CSS, js=_GEO_JS)


def locate_button(label: str, wait: str):
    """Returns the component result: .loc = {lat, lon, acc} or .error = code, after a click."""
    return _geo(data={"label": label, "wait": wait}, key="semptom_geo",
                on_loc_change=lambda: None, on_error_change=lambda: None)
