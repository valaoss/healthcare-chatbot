"""Export a triage result as plain text or PDF."""

from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from i18n import TEXT, URGENCY, flag_names

FONT_DIR = Path(__file__).parent / "fonts"


def _sections(result: dict, lang: str):
    """Yield (heading, [lines]) pairs shared by the TXT and PDF exports."""
    t = TEXT[lang]
    u = URGENCY[result["urgency"]][lang]
    yield t["urgency"], [u]
    if result.get("red_flags"):
        yield t["red_flags"], [flag_names(result["red_flags"], lang)]
    yield t["department"], [result.get("department", "-")]
    if result.get("summary"):
        yield t["summary"], [result["summary"]]
    for key in ("key_findings", "negative_findings", "missing_information"):
        if result.get(key):
            yield t[key], result[key]
    conditions = []
    for c in result.get("possible_conditions", []):
        line = f"{c['name']} ({t['likelihood'].get(c['likelihood'], c['likelihood'])}): {c['reason']}"
        if c.get("supporting"):
            line += f" | {t['supporting']}: " + "; ".join(c["supporting"])
        if c.get("against"):
            line += f" | {t['against']}: " + "; ".join(c["against"])
        conditions.append(line)
    yield t["conditions"], conditions
    if result.get("serious_to_exclude"):
        yield t["serious"], result["serious_to_exclude"]
    if result.get("recommended_tests"):
        yield t["tests"], [f"{x['name']}: {x['purpose']}" for x in result["recommended_tests"]]
    yield t["home_care"], result.get("home_care_advice", [])
    yield t["warning_signs"], result.get("warning_signs", [])


def to_text(result: dict, lang: str) -> str:
    t = TEXT[lang]
    out = [t["result"].upper(), f"{t['generated']}: {datetime.now():%Y-%m-%d %H:%M}", ""]
    for heading, lines in _sections(result, lang):
        out.append(f"{heading}:")
        out += [f"  - {line}" for line in lines] or ["  -"]
        out.append("")
    out.append(t["disclaimer"].replace("⚠️ ", ""))
    return "\n".join(out)


def to_pdf(result: dict, lang: str) -> bytes:
    t = TEXT[lang]
    pdf = FPDF()
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_page()
    pdf.set_auto_page_break(True, margin=15)

    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(0, 10, t["result"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(0, 6, f"{t['generated']}: {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")

    # coloured urgency banner
    color = URGENCY[result["urgency"]]["color"].lstrip("#")
    pdf.set_fill_color(*(int(color[i:i + 2], 16) for i in (0, 2, 4)))
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DejaVu", "B", 13)
    pdf.ln(2)
    pdf.cell(0, 10, f"  {t['urgency']}: {URGENCY[result['urgency']][lang]}", fill=True,
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    for heading, lines in list(_sections(result, lang))[1:]:
        pdf.set_font("DejaVu", "B", 11)
        pdf.cell(0, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 10)
        for line in lines:
            pdf.multi_cell(0, 5.5, f"• {line}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    pdf.ln(4)
    pdf.set_font("DejaVu", "", 8)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 4.5, t["disclaimer"].replace("⚠️ ", ""))
    return bytes(pdf.output())
