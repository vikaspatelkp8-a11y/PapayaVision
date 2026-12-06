#!/usr/bin/env python3
"""Build Word and PDF reports from the latest held-out classifier metrics."""

import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("AGROVISION_OUTPUT_DIR", BASE_DIR)
OUTPUT_DIR = os.path.join(RESULTS_DIR, "metric_graphs")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "models_comparison.json")
MODEL_LABELS = {
    "efficientnetv2_b2": "EfficientNetV2-B2",
    "mobilenet_v2": "MobileNetV2",
    "baseline_cnn": "Baseline CNN",
}


def load_comparison():
    with open(COMPARISON_PATH, "r", encoding="utf-8") as source:
        comparison = json.load(source)
    if not comparison.get("models") or not comparison.get("classes"):
        raise ValueError(f"No classifier evaluation data found in {COMPARISON_PATH}")
    return comparison


def report_tables(comparison):
    models = comparison["models"]
    classes = comparison["classes"]
    model_keys = [key for key in MODEL_LABELS if key in models]

    benchmarks = [["Model", "Accuracy", "Macro F1", "Weighted F1", "Latency (ms)", "Params (M)", "Size (MB)"]]
    per_class = [["Model", "Class", "Precision", "Recall", "F1-score", "Support"]]
    confusion = [["Model", "True class", *(f"Predicted {name}" for name in classes)]]
    for key in model_keys:
        model = models[key]
        benchmarks.append([
            MODEL_LABELS[key],
            f"{model['accuracy_pct']:.2f}%",
            f"{model['macro_f1']:.4f}",
            f"{model['weighted_f1']:.4f}",
            f"{model['latency_ms']:.2f}",
            f"{model['params_million']:.2f}",
            f"{model['model_size_mb']:.2f}",
        ])
        for class_index, class_name in enumerate(classes):
            scores = model["per_class"][class_name]
            per_class.append([
                MODEL_LABELS[key],
                class_name,
                f"{scores['precision']:.3f}",
                f"{scores['recall']:.3f}",
                f"{scores['f1']:.3f}",
                str(scores["support"]),
            ])
            confusion.append([
                MODEL_LABELS[key],
                class_name,
                *(str(value) for value in model["confusion_matrix"][class_index]),
            ])
    return benchmarks, per_class, confusion


def add_word_table(document, rows):
    table = document.add_table(rows=1, cols=len(rows[0]))
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, rows[0]):
        cell.text = str(value)
    for values in rows[1:]:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = str(value)
    document.add_paragraph()


def build_word_report(comparison, tables):
    document = Document()
    title = document.add_heading("Papaya Classifier Evaluation", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    dataset = comparison.get("dataset_summary", {})
    document.add_paragraph(
        f"Classes: {', '.join(comparison['classes'])}. "
        f"Images: {dataset.get('total_images', 'N/A')}; "
        f"training: {dataset.get('train_size', 'N/A')}; "
        f"held-out validation: {dataset.get('val_size', 'N/A')}."
    )
    best = comparison.get("best_model", {})
    document.add_paragraph(
        f"Active trained classifier: {best.get('name', 'N/A')}."
    )

    document.add_heading("Overall held-out performance", level=1)
    add_word_table(document, tables[0])
    document.add_heading("Per-class metrics", level=1)
    add_word_table(document, tables[1])
    document.add_heading("Confusion matrix counts", level=1)
    add_word_table(document, tables[2])

    chart_paths = [
        ("Model comparison", "model_comparison_scores.png"),
        ("Validation accuracy and loss comparison", "model_comparison_accuracy_loss.png"),
        ("EfficientNetV2-B2 evaluation", "efficientnetv2_b2_metrics.png"),
        ("MobileNetV2 evaluation", "mobilenet_v2_metrics.png"),
        ("Baseline CNN evaluation", "baseline_cnn_metrics.png"),
    ]
    existing_charts = [
        (title_text, os.path.join(OUTPUT_DIR, filename))
        for title_text, filename in chart_paths
        if os.path.isfile(os.path.join(OUTPUT_DIR, filename))
    ]
    if existing_charts:
        document.add_heading("Evaluation charts", level=1)
        for title_text, chart_path in existing_charts:
            document.add_heading(title_text, level=2)
            document.add_picture(chart_path, width=Inches(6.2))

    document.save(os.path.join(OUTPUT_DIR, "updated_model_performance_figures_and_tables.docx"))


def build_pdf_report(comparison, tables):
    output_path = os.path.join(OUTPUT_DIR, "updated_model_performance_figures_and_tables.pdf")
    document = SimpleDocTemplate(
        output_path,
        pagesize=landscape(A4),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.4 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], alignment=TA_CENTER)
    story = [Paragraph("Papaya Classifier Evaluation", title_style), Spacer(1, 0.15 * inch)]
    dataset = comparison.get("dataset_summary", {})
    story.append(Paragraph(
        f"Classes: {', '.join(comparison['classes'])}. "
        f"Dataset: {dataset.get('total_images', 'N/A')} images; "
        f"{dataset.get('train_size', 'N/A')} training and "
        f"{dataset.get('val_size', 'N/A')} held-out validation images.",
        styles["BodyText"],
    ))
    best = comparison.get("best_model", {})
    story.append(Paragraph(
        f"Active trained classifier: {best.get('name', 'N/A')}.",
        styles["BodyText"],
    ))
    story.append(Spacer(1, 0.15 * inch))

    for title_text, rows in zip(
        ["Overall held-out performance", "Per-class metrics", "Confusion matrix counts"],
        tables,
    ):
        story.append(Paragraph(title_text, styles["Heading2"]))
        table = Table(rows, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173d2b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7e1da")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f6f2")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([table, Spacer(1, 0.12 * inch)])

    chart_paths = [
        ("Model comparison", "model_comparison_scores.png"),
        ("Validation accuracy and loss comparison", "model_comparison_accuracy_loss.png"),
        ("EfficientNetV2-B2 evaluation", "efficientnetv2_b2_metrics.png"),
        ("MobileNetV2 evaluation", "mobilenet_v2_metrics.png"),
        ("Baseline CNN evaluation", "baseline_cnn_metrics.png"),
    ]
    existing_charts = [
        (title_text, os.path.join(OUTPUT_DIR, filename))
        for title_text, filename in chart_paths
        if os.path.isfile(os.path.join(OUTPUT_DIR, filename))
    ]
    if existing_charts:
        story.append(Paragraph("Evaluation charts", styles["Heading2"]))
        for title_text, chart_path in existing_charts:
            story.append(Paragraph(title_text, styles["Heading3"]))
            story.append(Image(chart_path, width=8.2 * inch, height=5.0 * inch))
    document.build(story)


def main():
    comparison = load_comparison()
    tables = report_tables(comparison)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    build_word_report(comparison, tables)
    build_pdf_report(comparison, tables)
    print(f"Generated Word and PDF evaluation reports in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
