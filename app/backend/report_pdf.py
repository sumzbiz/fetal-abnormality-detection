"""The PDF report (ReportLab, built-in Helvetica only: no downloads)."""

from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0f2342")
INK = colors.HexColor("#191919")
INK_2 = colors.HexColor("#5b6472")
LINE = colors.HexColor("#d9dee6")
TEAL = colors.HexColor("#0f8b8d")
TRACK = colors.HexColor("#e8edf3")
AMBER_BG = colors.HexColor("#fff4e0")
AMBER = colors.HexColor("#a45a00")
GREEN_BG = colors.HexColor("#e7f6ee")
GREEN = colors.HexColor("#17663d")

DISCLAIMER = (
    "Research prototype for decision support. Not a diagnostic device and not validated for "
    "clinical use. A qualified specialist must interpret every scan; the clinician decides."
)


DECISION_TEXT = {
    "agree": "agreed with the suggestion",
    "disagree": "disagreed with the suggestion",
    "uncertain": "was unsure about the suggestion",
}


def _styles() -> dict[str, ParagraphStyle]:
    base = {"fontName": "Helvetica", "textColor": INK, "alignment": TA_LEFT}
    return {
        "title": ParagraphStyle(
            "title", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.white
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#c9d6ea"),
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=NAVY,
            spaceBefore=4,
            spaceAfter=4,
        ),
        "body": ParagraphStyle("body", fontSize=9.5, leading=13.5, **base),
        "small": ParagraphStyle("small", fontSize=8, leading=11, **{**base, "textColor": INK_2}),
        "label": ParagraphStyle("label", fontSize=7.5, leading=10, **{**base, "textColor": INK_2}),
        "value": ParagraphStyle(
            "value", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=INK
        ),
        "big": ParagraphStyle(
            "big", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=INK
        ),
    }


def _bar(probability: float, width: float = 62 * mm, height: float = 4.2 * mm) -> Drawing:
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=TRACK, strokeColor=None, rx=2, ry=2))
    d.add(
        Rect(
            0,
            0,
            max(1.5, width * probability),
            height,
            fillColor=TEAL,
            strokeColor=None,
            rx=2,
            ry=2,
        )
    )
    return d


def _png(data: bytes, size: float) -> Image:
    return Image(io.BytesIO(data), width=size, height=size)


PATIENT_FIELDS = [
    ("patient_reference", "Patient reference"),
    ("gestational_age", "Gestational age"),
    ("scan_date", "Scan date"),
    ("sonographer", "Sonographer"),
]


def build_report(
    record: dict, images: dict[str, bytes], version: dict, details: dict | None = None
) -> bytes:
    """``record``: the audit row; ``images``: PNG bytes for 'scan' and 'overlay' (optional);
    ``details``: optional patient details, printed only (empty fields stay blank for writing)."""
    s = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title=f"FetalScan Check report {record['id']}",
        author="FetalScan Check (local)",
        subject="Decision-support report",
    )
    width = A4[0] - doc.leftMargin - doc.rightMargin
    story = []

    head = Table(
        [
            [Paragraph("FetalScan Check: decision-support report", s["title"])],
            [
                Paragraph(
                    "Axial fetal brain ultrasound, AI suggestion with explanation. "
                    "Research prototype, not a diagnostic device.",
                    s["subtitle"],
                )
            ],
        ],
        colWidths=[width],
    )
    head.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
            ]
        )
    )
    story += [head, Spacer(1, 5 * mm)]

    details = details or {}
    patient = [
        [Paragraph(label, s["label"]), Paragraph(escape(details.get(key, "")), s["value"])]
        for key, label in PATIENT_FIELDS
    ]
    pgrid = [patient[0] + patient[1], patient[2] + patient[3]]
    pt = Table(pgrid, colWidths=[28 * mm, width / 2 - 28 * mm, 28 * mm, width / 2 - 28 * mm])
    pt.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                ("LINEBELOW", (1, 0), (1, -1), 0.6, INK_2),
                ("LINEBELOW", (3, 0), (3, -1), 0.6, INK_2),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story += [Paragraph("Patient", s["h2"]), pt, Spacer(1, 5 * mm)]

    created = datetime.fromisoformat(record["created_at"])
    meta = [
        ("Report ID", record["id"]),
        ("Date and time", created.strftime("%d %b %Y, %H:%M")),
        ("File", record.get("file_name") or "uploaded image"),
        ("File SHA-256", (record["file_sha256"][:24] + "...")),
        (
            "Classifier",
            f"{version.get('arch_display_name', '')} ({record.get('model_version', '')})",
        ),
        ("Plane check", "passed" if record["accepted"] else "not passed"),
        (
            "Plane type (model)",
            f"{record['plane_type']} ({record['plane_type_probability']:.0%})"
            if record.get("plane_type") and record.get("plane_type_probability") is not None
            else "not named",
        ),
        ("App version", version.get("app_version", "")),
    ]
    # Paragraph parses XML-like markup, so text from the upload or the user is escaped.
    cells = [[Paragraph(k, s["label"]), Paragraph(escape(str(v)), s["value"])] for k, v in meta]
    grid = [cells[i] + cells[i + 1] for i in range(0, len(cells), 2)]
    t = Table(grid, colWidths=[24 * mm, width / 2 - 24 * mm, 24 * mm, width / 2 - 24 * mm])
    t.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story += [t, Spacer(1, 5 * mm)]

    img_size = (width - 8 * mm) / 2
    if images.get("scan"):
        row = [_png(images["scan"], img_size)]
        caps = [Paragraph("Scan area used by the model (after preprocessing)", s["small"])]
        if images.get("overlay"):
            row.append(_png(images["overlay"], img_size))
            caps.append(
                Paragraph(
                    "Where the model looked (class activation map for the top "
                    "suggestion; warmer = more influence)",
                    s["small"],
                )
            )
        it = Table([row, caps], colWidths=[img_size + 4 * mm] * len(row))
        it.setStyle(
            TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")])
        )
        story += [it, Spacer(1, 4 * mm)]

    if record["accepted"]:
        top3 = record.get("top3") or []
        result = [
            [Paragraph("Model suggests", s["label"])],
            [
                Paragraph(
                    f"{record['top_display_name']} "
                    f"<font color='#5b6472' size='11'>(confidence {record['top_probability']:.0%})"
                    "</font>",
                    s["big"],
                )
            ],
        ]
        rows = [
            [
                Paragraph(f"{i + 1}. {c['display_name']}", s["body"]),
                _bar(c["probability"]),
                Paragraph(f"{c['probability']:.1%}", s["value"]),
            ]
            for i, c in enumerate(top3)
        ]
        tt = Table(rows, colWidths=[width - 62 * mm - 22 * mm, 64 * mm, 20 * mm])
        tt.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        rt = Table(result, colWidths=[width])
        rt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story += [
            KeepTogether(
                [
                    Paragraph("Result", s["h2"]),
                    rt,
                    Spacer(1, 2 * mm),
                    Paragraph("Top three (calibrated probabilities)", s["label"]),
                    tt,
                ]
            )
        ]
        story.append(Spacer(1, 4 * mm))
        refer = bool(record["referred"])
        box = Table(
            [
                [
                    Paragraph(
                        (
                            "Refer to fetal medicine specialist"
                            if refer
                            else "No referral suggested by the model"
                        ),
                        ParagraphStyle(
                            "rb",
                            parent=s["value"],
                            fontSize=11,
                            textColor=AMBER if refer else GREEN,
                        ),
                    )
                ],
                [Paragraph(escape(record.get("referral_reason") or ""), s["body"])],
            ],
            colWidths=[width],
        )
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG if refer else GREEN_BG),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, AMBER if refer else GREEN),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, 0), 7),
                    ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
                ]
            )
        )
        story += [box, Spacer(1, 4 * mm)]
    else:
        story += [
            Paragraph("Not classified", s["h2"]),
            Paragraph(escape(record.get("rejection_reason") or ""), s["body"]),
            Spacer(1, 4 * mm),
        ]

    story.append(Paragraph("How to read this report", s["h2"]))
    pictures, single = version.get("dataset_pictures"), version.get("single_case_classes")
    data_line = "The suggestion comes from a deep-learning model trained on a small public dataset"
    data_line += f" ({pictures} distinct pictures across 16 classes)." if pictures else "."
    if single:
        data_line += (
            f" {single} rare classes had a single case each; the model has seen very few "
            "examples of them."
        )
    for line in (
        data_line,
        "Confidence is calibrated on validation data (temperature scaling), but with so little "
        "data it is only a rough guide.",
        "The heatmap shows which image regions most influenced the suggestion. It is not a "
        "lesion outline and can highlight irrelevant structures.",
        DISCLAIMER,
    ):
        story.append(Paragraph(f"&bull;&nbsp; {line}", s["body"]))
    story.append(Spacer(1, 4 * mm))

    review = [Paragraph("Clinician review", s["h2"])]
    if record.get("clinician_decision"):
        who = escape(record.get("clinician_name") or "The clinician")
        what = DECISION_TEXT.get(record["clinician_decision"], escape(record["clinician_decision"]))
        text = f"Recorded in the app: {who} <b>{what}</b>."
        if record.get("clinician_notes"):
            text += f" Notes: {escape(record['clinician_notes'])}"
        review.append(Paragraph(text, s["body"]))
        review.append(Spacer(1, 2 * mm))
    lines = [["Clinician name", ""], ["Signature", ""], ["Date", ""], ["Remarks", ""], ["", ""]]
    lt = Table(
        [[Paragraph(a, s["label"]), b] for a, b in lines],
        colWidths=[30 * mm, width - 30 * mm],
        rowHeights=[9 * mm] * len(lines),
    )
    lt.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (1, 0), (1, -1), 0.6, INK_2),
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    review.append(lt)
    story.append(KeepTogether(review))

    def footer(canvas, doc_) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(INK_2)
        canvas.drawString(
            doc.leftMargin,
            10 * mm,
            f"Generated locally by FetalScan Check {version.get('app_version', '')} "
            "on this computer. Not for diagnostic use.",
        )
        canvas.drawRightString(A4[0] - doc.rightMargin, 10 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
