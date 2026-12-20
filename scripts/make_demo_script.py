"""Write the demo script for the review: what to click, what to say, and short answers.

Every number comes from the measured reports, so the script stays in step with the results:
reports/test_metrics.json (the one-time test run), selection.json, val_comparison.json,
referral_threshold.json and plane_type_test.json. Writes docs/demo_script.md and
docs/demo_script.pdf (A4, printable; the release ships the PDF as DEMO_SCRIPT.pdf).

    uv run python scripts/make_demo_script.py
"""

from __future__ import annotations

import re
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from fetalscan.io_utils import read_json, write_text
from fetalscan.paths import REPO_ROOT

REPORTS = REPO_ROOT / "reports"
OUT_MD = REPO_ROOT / "docs" / "demo_script.md"
OUT_PDF = REPO_ROOT / "docs" / "demo_script.pdf"
NAVY = colors.HexColor("#0f2342")
INK = colors.HexColor("#191919")
INK_2 = colors.HexColor("#5b6472")
LINE = colors.HexColor("#d9dee6")
TRACK = colors.HexColor("#eef2f7")
SOURCES = (
    "reports/test_metrics.json, selection.json, val_comparison.json, referral_threshold.json "
    "and plane_type_test.json"
)


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def words(n: int) -> str:
    """Small counts in words, as in running text."""
    names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    return names[n] if 0 <= n < len(names) else str(n)


def content() -> dict:
    t = read_json(REPORTS / "test_metrics.json")
    sel = read_json(REPORTS / "selection.json")
    comp = read_json(REPORTS / "val_comparison.json")
    thr = read_json(REPORTS / "referral_threshold.json")["chosen"]["threshold"]
    pt = read_json(REPORTS / "plane_type_test.json")

    names = {k: v["display_name"] for k, v in comp["architectures"].items()}
    n_arch = len(comp["architectures"])
    seeds = {len(v["seeds"]) for v in comp["architectures"].values()}
    seeds_text = f"{words(seeds.pop())} seeds each" if len(seeds) == 1 else "several seeds each"
    chosen, top = names[sel["chosen_arch"]], names[sel["top_by_val_macro_f1"]]
    near = [names[a] for a in sel["within_one_sd_of_top"] if a != sel["top_by_val_macro_f1"]]
    near_text = ", ".join(near[:-1]) + f" and {near[-1]}" if len(near) > 1 else near[0]

    ci = t["ci95"]
    ref = t["referral"]
    nva = t["normal_vs_abnormal"]
    pc = t["plane_check"]["fetal_planes_db_test"]
    n_classes = len(t["classes"])
    untested = n_classes - len(t["macro_f1_classes"])
    abnormal = round(ref["abnormal_pictures"])
    missed = round(ref["missed_abnormal_pictures"])
    caught = f"all {abnormal}" if missed == 0 else f"{abnormal - missed} of {abnormal}"
    recall = pt["per_class"]["recall"]
    tv_recall = next(
        r for c, r in zip(pt["classes"], recall, strict=True) if "ventricular" in c.lower()
    )
    speed = t["latency_full_pipeline"]["threads_2"]["median_ms"] / 1000

    before = [
        "Plug in the charger and close other programs.",
        "Double-click **FetalScan Check** on the desktop. Wait for the green dot at the top "
        "right: “ready, on this computer”.",
        "Press **F11** for full screen (F11 again leaves it). Practise the steps once.",
    ]
    steps = [
        (
            "The **Analyse** page (the app opens on it)",
            "“FetalScan Check takes one axial fetal brain ultrasound image. It checks that the "
            f"image is a brain plane, suggests one of {n_classes} classes, normal or one of "
            f"{n_classes - 1} anomalies, with a calibrated confidence, shows a heatmap of where it "
            "looked, and advises whether to refer. It runs only on this laptop: images are not "
            "sent anywhere and not stored.”",
        ),
        (
            "The second **Normal** sample (top row)",
            "“The plane check passed, and a second model named the plane. The model suggests "
            "Normal, with the confidence in the ring, so no referral is suggested. The green tick "
            "shows that the dataset’s own label agrees.”",
        ),
        (
            "The **Arachnoid cyst** sample",
            "“Here the top suggestion is an abnormality, so the app advises referral to a fetal "
            "medicine specialist. The rule: refer whenever the top class is not normal, or when "
            f"it suggests normal with a calibrated confidence below {pct(thr)}.”",
        ),
        (
            "**Compare**, then drag the **Heatmap** slider",
            "“The heatmap, made with Grad-CAM, marks the parts of the image that drove the "
            "suggestion. On the test set, on average "
            f"{pct(t['gradcam']['energy_inside_scan_mean'])} of the heatmap fell inside the scan "
            "area. The dataset has no lesion outlines, so whether it falls on the lesion itself "
            "cannot be measured.”",
        ),
        (
            "**Steps**, then the play button",
            "“These are the real intermediate pictures: the upload, the scan area the app found, "
            "the scan cleaned of text and calipers, the 224 × 224 picture the networks see, and "
            "the heatmap.”",
        ),
        (
            f"**Show all {n_classes}**",
            f"“All {n_classes} calibrated scores. When the top two are within 10 percentage "
            "points, the app flags a close call.”",
        ),
        (
            "**Add patient details to the report**, type TEST-1, then **Download report (PDF)**",
            "“The report has the images, the result, the referral advice, the disclaimer and lines "
            "for the clinician’s name, signature and remarks. Patient details are printed on the "
            "report but never stored.”",
        ),
        (
            "The **Abdomen (not a brain view)** sample",
            "“If the image is not an axial fetal brain view, the app refuses to classify it "
            "instead of guessing. On the FETAL_PLANES_DB test patients the plane check accepted "
            f"{pct(pc['brain_accepted'])} of brain images and rejected "
            f"{pct(pc['other_rejected'], 1)} of other views.”",
        ),
        (
            "**History**",
            "“Every analysis is logged with a fingerprint of the file, not the image, the result, "
            "the model version and the clinician’s assessment.”",
        ),
        (
            "**Model performance**",
            "“These results come from a held-out test set, evaluated once, after the model was "
            f"chosen on validation data. The referral rule sent {caught} abnormal test pictures "
            f"to a specialist. The exact class was right {pct(t['accuracy'])} of the time, and the "
            "ranges are wide because the test set is small.”",
        ),
    ]
    qa = [
        (
            "Is this a diagnosis?",
            "No. It is a research prototype for decision support: the model suggests, the "
            "clinician decides. It has not been tested on hospital scans and is not a medical "
            "device.",
        ),
        (
            "Which model did you use, and why?",
            f"{chosen}. {words(n_arch).capitalize()} architectures were trained with {seeds_text}. {top} had the "
            f"highest mean validation macro-F1, but {near_text} were within one standard "
            "deviation of it, and the rule fixed in advance picks the fastest of those.",
        ),
        (
            "How accurate is it?",
            f"On the held-out test set ({t['test_pictures']} distinct pictures from "
            f"{t['test_cases']} cases), the referral rule sent {caught} abnormal pictures to a "
            f"specialist and did not refer {pct(ref['specificity'])} of the normal ones (95% range "
            f"{pct(ci['referral_specificity'][0])} to {pct(ci['referral_specificity'][1])}). "
            f"Normal versus abnormal: sensitivity {pct(nva['sensitivity'])}, specificity "
            f"{pct(nva['specificity'])}. The exact class out of {n_classes} was right "
            f"{pct(t['accuracy'])} of the time (95% range {pct(ci['accuracy'][0])} to "
            f"{pct(ci['accuracy'][1])}); macro-F1 {t['macro_f1']:.2f}.",
        ),
        (
            "Why is the exact-class score low?",
            f"Some anomalies have only a few distinct pictures, and {words(untested)} of the {n_classes} "
            "classes have no test pictures at all. That is why the main output is the referral "
            f"advice, which sent {caught} abnormal test pictures to a specialist.",
        ),
        (
            "Why is the confidence sometimes below 50%?",
            "The confidences are calibrated on validation data (temperature scaling), so they are "
            f"not inflated. With {n_classes} classes, a low top score means the model is unsure "
            "between classes; the referral rule still sends any abnormal suggestion to a "
            "specialist.",
        ),
        (
            "How does it name the plane?",
            f"A second {chosen} trained on FETAL_PLANES_DB names trans-thalamic, "
            f"trans-ventricular or trans-cerebellar. It was right on {pct(pt['accuracy'])} of "
            f"{sum(pt['images'].values()):,} test images, and weakest on trans-ventricular views "
            f"({pct(tv_recall)} found).",
        ),
        (
            "What data did you use?",
            "“Fetal Brain Abnormalities Ultrasound” from Roboflow Universe (CC BY 4.0) for the "
            f"{n_classes} classes, and FETAL_PLANES_DB (Burgos-Artizzu et al., 2020, CC BY 4.0) "
            "for the plane check and plane naming. Duplicates were grouped so that no picture is "
            "in both training and test.",
        ),
        (
            "What are the limitations?",
            f"The test set is small, so the ranges are wide, and {words(untested)} classes are untested. "
            "The dataset’s normal pictures are FETAL_PLANES_DB images while the anomalies come "
            "from another source, so the normal-versus-abnormal numbers are probably too "
            "optimistic. It has not been tried on real hospital scans, and the heatmaps could not "
            "be checked against lesion positions.",
        ),
        (
            "How fast is it, and does it need the internet?",
            f"About {speed:.2f} s per scan on the development laptop; benchmark.bat measures this "
            "laptop (the target is under 2 s). After set-up it needs no internet.",
        ),
    ]
    advice = (
        "Say “the model suggests”, “decision support”, “research prototype” and “refer to a "
        "specialist”. Do not say “diagnosis” or “diagnoses”, and give numbers with their ranges."
    )
    return {
        "before": before,
        "steps": steps,
        "qa": qa,
        "words": advice,
        "model_version": t["model_version"],
    }


def to_markdown(c: dict) -> str:
    lines = [
        "# FetalScan Check: demo script",
        "",
        "For the review: about six minutes. Click what is in bold; say the rest in your own words.",
        f"Numbers come from {SOURCES}; written by `scripts/make_demo_script.py` "
        f"(model {c['model_version']}). A printable copy is [demo_script.pdf](demo_script.pdf).",
        "",
        "## Before you start",
        "",
        *[f"- {b}" for b in c["before"]],
        "",
        "## The demo",
        "",
        "| | Click | Say |",
        "|---|---|---|",
        *[f"| {i} | {click} | {say} |" for i, (click, say) in enumerate(c["steps"], 1)],
        "",
        "## If they ask",
        "",
    ]
    for q, a in c["qa"]:
        lines += [f"**{q}** {a}", ""]
    lines += ["## Words to use", "", c["words"], ""]
    return "\n".join(lines)


def rl(text: str) -> str:
    """Escape for ReportLab and turn **bold** into <b>bold</b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text, quote=False))


def to_pdf(c: dict) -> None:
    base = {"fontName": "Helvetica", "textColor": INK}
    st = {
        "title": ParagraphStyle(
            "title", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=NAVY
        ),
        "sub": ParagraphStyle("sub", **{**base, "textColor": INK_2}, fontSize=9.5, leading=13),
        "h2": ParagraphStyle(
            "h2",
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=NAVY,
            spaceBefore=9,
            spaceAfter=4,
        ),
        "body": ParagraphStyle("body", **base, fontSize=9.3, leading=12.3),
        "cell": ParagraphStyle("cell", **base, fontSize=9, leading=11.6),
        "head": ParagraphStyle(
            "head", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=INK_2
        ),
        "bullet": ParagraphStyle(
            "bullet", **base, fontSize=9.3, leading=12.3, leftIndent=10, bulletIndent=0
        ),
        "q": ParagraphStyle(
            "q", fontName="Helvetica-Bold", fontSize=9.3, leading=12.3, textColor=NAVY
        ),
        "a": ParagraphStyle("a", **base, fontSize=9.3, leading=12.3, spaceAfter=6),
        "foot": ParagraphStyle("foot", **{**base, "textColor": INK_2}, fontSize=7.3, leading=9.5),
    }
    width = A4[0] - 32 * mm
    story = [
        Paragraph("FetalScan Check: demo script", st["title"]),
        Paragraph(
            "For the review: about six minutes. Click what is in bold; say the rest in your own words.",
            st["sub"],
        ),
        Paragraph("Before you start", st["h2"]),
        *[Paragraph(rl(b), st["bullet"], bulletText="•") for b in c["before"]],
        Paragraph("The demo", st["h2"]),
    ]
    rows = [
        [Paragraph("", st["head"]), Paragraph("Click", st["head"]), Paragraph("Say", st["head"])]
    ]
    rows += [
        [
            Paragraph(str(i), st["cell"]),
            Paragraph(rl(click), st["cell"]),
            Paragraph(rl(say), st["cell"]),
        ]
        for i, (click, say) in enumerate(c["steps"], 1)
    ]
    table = Table(rows, colWidths=[9 * mm, 47 * mm, width - 56 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), TRACK),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story += [
        table,
        Spacer(1, 7),
        Paragraph(
            f"Numbers come from {escape(SOURCES)}; written by scripts/make_demo_script.py "
            f"(model {escape(c['model_version'])}).",
            st["foot"],
        ),
        PageBreak(),
        Paragraph("If they ask", st["h2"]),
    ]
    for q, a in c["qa"]:
        story.append(KeepTogether([Paragraph(rl(q), st["q"]), Paragraph(rl(a), st["a"])]))
    story += [Paragraph("Words to use", st["h2"]), Paragraph(rl(c["words"]), st["body"])]
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="FetalScan Check: demo script",
        author="Preethi D",
        invariant=1,
    )
    doc.build(story)


def main() -> None:
    c = content()
    write_text(OUT_MD, to_markdown(c))
    to_pdf(c)
    print(f"wrote {OUT_MD.relative_to(REPO_ROOT)} and {OUT_PDF.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
