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


FACT_ORDER = ["onset", "character", "severity", "triggers", "associated", "discriminator",
              "history", "medications", "allergies", "risk"]


def to_doctor_pdf(result: dict, messages: list, facts: dict, lang: str) -> bytes:
    """A one-to-two page handoff for the clinician, in the usual order of a case note:
    patient, chief complaint, history (clinical summary + the patient's own answers),
    findings, assessment (differential), plan; the full interview is attached at the end."""
    t = TEXT[lang]
    pdf = FPDF()
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    w = pdf.w - pdf.l_margin - pdf.r_margin

    def h(text):
        pdf.ln(2)
        pdf.set_font("DejaVu", "B", 10.5)
        pdf.set_text_color(17, 17, 17)
        pdf.cell(0, 6.5, text.upper(), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(225, 228, 232)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + w, pdf.get_y())
        pdf.ln(1.5)
        pdf.set_font("DejaVu", "", 9.5)
        pdf.set_text_color(40, 40, 40)

    def p(text):
        pdf.multi_cell(0, 5, text, new_x="LMARGIN", new_y="NEXT")

    def bullets(items):
        for x in items:
            pdf.multi_cell(0, 5, f"• {x}", new_x="LMARGIN", new_y="NEXT")

    def kv(label, value):
        pdf.set_font("DejaVu", "B", 9.5)
        pdf.cell(48, 5, label)
        pdf.set_font("DejaVu", "", 9.5)
        pdf.multi_cell(0, 5, value or "—", new_x="LMARGIN", new_y="NEXT")

    # header
    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 8, t["doctor_title"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 8.5)
    pdf.set_text_color(110, 110, 110)
    pdf.cell(0, 5, f"{t['generated']}: {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    color = URGENCY[result["urgency"]]["color"].lstrip("#")
    pdf.set_fill_color(*(int(color[i:i + 2], 16) for i in (0, 2, 4)))
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DejaVu", "B", 11)
    line = f"  {t['urgency']}: {URGENCY[result['urgency']][lang]}   ·   {t['department']}: {result.get('department', '-')}"
    pdf.cell(0, 9, line, fill=True, new_x="LMARGIN", new_y="NEXT")
    if result.get("red_flags"):
        pdf.set_text_color(160, 20, 20)
        pdf.set_font("DejaVu", "B", 9.5)
        pdf.ln(1)
        pdf.multi_cell(0, 5, f"{t['red_flags']}: {flag_names(result['red_flags'], lang)}",
                       new_x="LMARGIN", new_y="NEXT")

    h(t["patient"])
    kv(t["age"], facts.get("age", ""))
    kv(t["sex"], facts.get("sex", ""))

    h(t["chief_complaint"])
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    p(result.get("chief_complaint") or first)

    if result.get("hpi"):
        h(t["hpi"])
        p(result["hpi"])

    rows = [(t[f"f_{k}"], facts.get(k, "")) for k in FACT_ORDER if facts.get(k)]
    if rows:
        h(t["anamnesis"])
        for label, value in rows:
            kv(label, value)

    if result.get("key_findings") or result.get("negative_findings"):
        h(f"{t['key_findings']} / {t['negative_findings']}")
        bullets([f"(+) {x}" for x in result.get("key_findings", [])]
                + [f"(−) {x}" for x in result.get("negative_findings", [])])

    h(t["assessment"])
    if result.get("summary"):
        p(result["summary"])
        pdf.ln(1)
    for c in result.get("possible_conditions", []):
        pdf.set_font("DejaVu", "B", 9.5)
        pdf.multi_cell(0, 5, f"{c['name']}  ({t['likelihood'].get(c['likelihood'], c['likelihood'])})",
                       new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9.5)
        text = c["reason"]
        if c.get("supporting"):
            text += f"\n  + {t['supporting']}: " + "; ".join(c["supporting"])
        if c.get("against"):
            text += f"\n  − {t['against']}: " + "; ".join(c["against"])
        p(text)
    if result.get("serious_to_exclude"):
        pdf.ln(1)
        pdf.set_font("DejaVu", "B", 9.5)
        p(t["serious"] + ":")
        pdf.set_font("DejaVu", "", 9.5)
        bullets(result["serious_to_exclude"])

    h(t["plan"])
    kv(t["urgency"], URGENCY[result["urgency"]][lang])
    kv(t["department"], result.get("department", ""))
    if result.get("recommended_tests"):
        pdf.set_font("DejaVu", "B", 9.5)
        p(t["tests"] + ":")
        pdf.set_font("DejaVu", "", 9.5)
        bullets([f"{x['name']}: {x['purpose']}" for x in result["recommended_tests"]])
    if result.get("missing_information"):
        pdf.set_font("DejaVu", "B", 9.5)
        p(t["missing_information"] + ":")
        pdf.set_font("DejaVu", "", 9.5)
        bullets(result["missing_information"])

    h(t["transcript"])
    pdf.set_font("DejaVu", "", 8.5)
    for m in messages:
        who = t["patient_word"] if m["role"] == "user" else t["assistant_word"]
        pdf.multi_cell(0, 4.5, f"{who}: {m['content'].replace('**', '')}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("DejaVu", "", 7.5)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 4, t["doctor_note"] + " " + t["disclaimer"].replace("⚠️ ", ""))
    return bytes(pdf.output())
