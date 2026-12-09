"""PDF report generation for analyzed classroom sessions."""
from __future__ import annotations

from io import BytesIO


def build_pdf_report(data: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=34, leftMargin=34, topMargin=34, bottomMargin=34)
    styles = getSampleStyleSheet()
    story = [Paragraph("Multimodal Attendance &amp; Engagement Agent", styles["Title"]),
             Paragraph(f"Session: {data['session_name']}", styles["Heading2"]), Spacer(1, 10)]
    rows = [["Participant ID", "Presence (s)", "Frames", "Attendance"]]
    for row in data["attendance"]:
        rows.append([row["participant_id"], str(row["presence_seconds"]), str(row["frames_seen"]), row["attendance"]])
    if len(rows) == 1:
        rows.append(["No face tracks detected", "-", "-", "-"])
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                               ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#94a3b8")),
                               ("PADDING", (0, 0), (-1, -1), 7)]))
    story += [Paragraph("Attendance", styles["Heading2"]), table, Spacer(1, 12),
              Paragraph("Teaching suggestions", styles["Heading2"])]
    story += [Paragraph("• " + suggestion, styles["BodyText"]) for suggestion in data["suggestions"]]
    story += [Spacer(1, 10), Paragraph(
        "Engagement scores are activity proxies, not validated measurements of attention or learning. "
        "Do not use them for grading or disciplinary decisions.", styles["Italic"])]
    doc.build(story)
    return buffer.getvalue()
