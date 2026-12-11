"""PDF report generation with safe text escaping and complete RAG provenance."""
from datetime import datetime
import unicodedata
from xml.sax.saxutils import escape
import io

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as ReportImage


def _paragraph_text(value):
    return escape(unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()).replace("\n", "<br/>")


def build_pdf(pil_image, domain, result):
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="BioVision AI 2.0 Image Review",
        author="BioVision AI 2.0",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("BioVision AI 2.0 — Image Review", styles["Title"]),
        Paragraph(
            f"Domain: {_paragraph_text(str(domain).title())} · Generated: "
            f"{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    if pil_image is not None:
        from PIL import Image
        safe_image = pil_image.copy().convert("RGB")
        safe_image.thumbnail((900, 700))
        image_buffer = io.BytesIO()
        safe_image.save(image_buffer, format="JPEG", quality=88)
        image_buffer.seek(0)
        story.append(ReportImage(image_buffer, width=10 * cm, height=7 * cm, kind="proportional"))
        story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            f"Image relevant: {_paragraph_text(result.get('image_relevant', 'Unknown'))} · "
            f"Quality: {_paragraph_text(result.get('image_quality', 'Unknown'))}",
            styles["Heading2"],
        )
    )
    story.append(Paragraph(_paragraph_text(result.get("verification_reason", "")), styles["BodyText"]))
    story.append(Paragraph(f"Model: {_paragraph_text(result.get('model', 'Not recorded'))}", styles["Normal"]))

    sections = [
        ("Visible observations", "visible_observations"),
        ("Possible findings (not a diagnosis)", "possible_findings"),
        ("Recommended next steps", "recommended_next_steps"),
        ("Limitations", "limitations"),
    ]
    for heading, key in sections:
        story.append(Spacer(1, 7))
        story.append(Paragraph(heading, styles["Heading3"]))
        values = result.get(key, [])
        if key == "possible_findings":
            values = [
                "{} — {} Caution: {}".format(
                    item.get("name", ""),
                    item.get("supporting_visual_evidence", ""),
                    item.get("caution", ""),
                )
                for item in values if isinstance(item, dict)
            ]
        safe_values = [_paragraph_text(value) for value in values]
        story.append(
            Paragraph("<br/>".join("- " + value for value in safe_values) or "Not available", styles["BodyText"])
        )

    story.append(Spacer(1, 8))
    story.append(Paragraph("Retrieved RAG references", styles["Heading3"]))
    references = result.get("retrieved_references", [])
    if references:
        for reference in references:
            line = "{} — {}. {}".format(
                reference.get("id", ""),
                reference.get("title", ""),
                reference.get("source", ""),
            )
            story.append(Paragraph(_paragraph_text(line), styles["BodyText"]))
    else:
        story.append(Paragraph("No references recorded.", styles["BodyText"]))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Important: Gemini output is not a calibrated probability or confirmed diagnosis. "
            "This educational prototype does not replace a clinician, veterinarian, or qualified "
            "plant-health specialist. Do not use it for emergency decisions, prescribing, or treatment selection.",
            styles["Italic"],
        )
    )
    document.build(story)
    return output.getvalue()
