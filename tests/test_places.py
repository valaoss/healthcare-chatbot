"""Offline tests for the nearby-places helpers (no network)."""

import places

HERE = (41.0082, 28.9784)  # Istanbul, Sultanahmet

ELEMENTS = [
    {"type": "node", "lat": 41.0100, "lon": 28.9800,
     "tags": {"amenity": "pharmacy", "name": "Merkez Eczanesi", "phone": "+90 212 000 00 00"}},
    {"type": "way", "center": {"lat": 41.0300, "lon": 28.9900},
     "tags": {"amenity": "hospital", "emergency": "yes", "name": "Devlet Hastanesi"}},
    {"type": "node", "lat": 41.0200, "lon": 28.9700, "tags": {"amenity": "hospital", "name": "Özel Klinik Hastanesi"}},
    {"type": "node", "lat": 41.0150, "lon": 28.9750, "tags": {"amenity": "clinic", "name": "Aile Sağlığı Merkezi"}},
    {"type": "node", "lat": 41.0101, "lon": 28.9801, "tags": {"amenity": "pharmacy", "name": "Merkez Eczanesi"}},
    {"type": "node", "lat": 41.0110, "lon": 28.9810, "tags": {"amenity": "pharmacy"}},          # no name
    {"type": "node", "lat": 41.0110, "lon": 28.9810, "tags": {"amenity": "dentist", "name": "X"}},  # other kind
]


def test_distance_known_value():
    # Istanbul -> Ankara is about 350 km in a straight line
    assert 340 < places.distance_km(41.0082, 28.9784, 39.9334, 32.8597) < 360
    assert places.distance_km(*HERE, *HERE) == 0


def test_kind_of():
    assert places.kind_of({"amenity": "hospital", "emergency": "yes"}) == "emergency"
    assert places.kind_of({"amenity": "hospital"}) == "hospital"
    assert places.kind_of({"healthcare": "hospital"}) == "hospital"
    assert places.kind_of({"amenity": "doctors"}) == "clinic"
    assert places.kind_of({"amenity": "pharmacy"}) == "pharmacy"
    assert places.kind_of({"amenity": "dentist"}) is None


def test_parse_sorts_dedupes_and_skips_unnamed():
    ps = places.parse(ELEMENTS, *HERE)
    assert [p["name"] for p in ps].count("Merkez Eczanesi") == 1
    assert all(p["name"] for p in ps) and len(ps) == 4
    assert [p["km"] for p in ps] == sorted(p["km"] for p in ps)
    assert next(p for p in ps if p["name"] == "Devlet Hastanesi")["kind"] == "emergency"


def test_rank_follows_urgency():
    ps = places.parse(ELEMENTS, *HERE)
    emergency = places.rank(ps, "EMERGENCY")
    assert emergency[0]["kind"] == "emergency"
    assert all(p["kind"] in ("emergency", "hospital") for p in emergency)
    assert places.rank(ps, "HOME_CARE")[0]["kind"] == "pharmacy"


def test_directions_url():
    url = places.directions_url(41.01, 28.98)
    assert url.startswith("https://www.google.com/maps/dir/?api=1&destination=41.010000,28.980000")


def test_from_nominatim_feeds_parse():
    hits = [{"lat": "41.03", "lon": "28.99", "category": "amenity", "type": "hospital",
             "name": "Şehir Hastanesi", "extratags": {"emergency": "yes", "phone": "112"}},
            {"lat": "41.01", "lon": "28.98", "category": "amenity", "type": "pharmacy", "name": "Eczane"}]
    ps = places.parse(places.from_nominatim(hits), *HERE)
    assert [(p["name"], p["kind"]) for p in ps] == [("Eczane", "pharmacy"), ("Şehir Hastanesi", "emergency")]
    assert ps[1]["phone"] == "112"
