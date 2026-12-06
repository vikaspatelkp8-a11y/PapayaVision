#!/usr/bin/env python3
"""Generate comparison tables and confidence intervals from held-out metrics."""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("AGROVISION_OUTPUT_DIR", BASE_DIR)
OUTPUT_DIR = os.path.join(RESULTS_DIR, "metric_graphs")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "models_comparison.json")
CONFIDENCE_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "model_confidence_intervals.json")
MODEL_LABELS = {
    "efficientnetv2_b2": "EfficientNetV2-B2",
    "mobilenet_v2": "MobileNetV2",
    "baseline_cnn": "Baseline CNN",
}


def wilson_interval(correct, total, confidence=0.95):
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(
        proportion * (1 - proportion) / total + z**2 / (4 * total**2)
    ) / denominator
    return max(0, center - margin), min(1, center + margin)


def bootstrap_f1_intervals(confusion_matrix, confidence=0.95, samples=10000, seed=42):
    matrix = np.asarray(confusion_matrix, dtype=int)
    total = int(matrix.sum())
    class_count = matrix.shape[0]
    cell_probabilities = matrix.ravel() / total
    rng = np.random.default_rng(seed)
    bootstrap_matrices = rng.multinomial(
        total,
        cell_probabilities,
        size=samples,
    ).reshape(samples, class_count, class_count)

    true_positives = np.diagonal(bootstrap_matrices, axis1=1, axis2=2)
    supports = bootstrap_matrices.sum(axis=2)
    predicted_counts = bootstrap_matrices.sum(axis=1)
    denominators = supports + predicted_counts
    class_f1 = np.divide(
        2 * true_positives,
        denominators,
        out=np.zeros_like(true_positives, dtype=float),
        where=denominators > 0,
    )
    macro_f1 = class_f1.mean(axis=1)
    weighted_f1 = (class_f1 * supports).sum(axis=1) / total

    alpha = (1 - confidence) / 2
    quantiles = [alpha, 1 - alpha]
    return {
        "macro_f1": np.quantile(macro_f1, quantiles).tolist(),
        "weighted_f1": np.quantile(weighted_f1, quantiles).tolist(),
        "per_class": np.quantile(class_f1, quantiles, axis=0).T.tolist(),
    }


def render_table(title, headers, rows, filename):
    fig, axis = plt.subplots(
        figsize=(max(9, len(headers) * 1.55), max(2.4, 1.4 + len(rows) * 0.34)),
        dpi=180,
    )
    fig.patch.set_facecolor("white")
    axis.axis("off")
    axis.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=16, color="#173d2b")
    table = axis.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0, 1, 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.2)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e1da")
        if row == 0:
            cell.set_facecolor("#173d2b")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f6f2" if row % 2 == 0 else "white")
            if column == 0:
                cell.set_text_props(weight="bold", color="#173d2b")
    output_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


def render_dataset_statistics(comparison):
    summary = comparison.get("dataset_summary", {})
    classes = comparison["classes"]
    totals = summary.get("class_distribution", {})
    train_counts = summary.get("train_distribution", {})
    validation_counts = summary.get("validation_distribution", {})
    total_images = int(summary.get("total_images", 0))
    train_size = int(summary.get("train_size", 0))
    validation_size = int(summary.get("val_size", 0))
    if not total_images or not train_size or not validation_size:
        raise ValueError("Dataset summary is missing total, training, or validation counts.")

    rows = []
    for class_name in classes:
        total = int(totals[class_name])
        train = int(train_counts[class_name])
        validation = int(validation_counts[class_name])
        if train + validation != total:
            raise ValueError(f"{class_name} split counts do not match its total.")
        rows.append([
            class_name,
            f"{train:,}",
            f"{validation:,}",
            f"{total:,}",
            f"{total / total_images * 100:.2f}%",
        ])
    if sum(int(totals[name]) for name in classes) != total_images:
        raise ValueError("Class counts do not match the dataset total.")
    rows.append([
        "Total",
        f"{train_size:,}",
        f"{validation_size:,}",
        f"{total_images:,}",
        "100.00%",
    ])

    fig, axis = plt.subplots(figsize=(10.5, 3.2), dpi=180)
    fig.patch.set_facecolor("white")
    axis.axis("off")
    axis.set_title(
        "Dataset Statistics: Stratified Train/Validation Split",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=16,
        color="#173d2b",
    )
    table = axis.table(
        cellText=rows,
        colLabels=["Class", "Training", "Validation", "Total", "Dataset share"],
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0.22, 1, 0.68],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e1da")
        if row == 0:
            cell.set_facecolor("#173d2b")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f6f2" if row % 2 == 0 else "white")
            if column == 0:
                cell.set_text_props(weight="bold", color="#173d2b")
            if row == len(rows):
                cell.set_text_props(weight="bold")

    split_percent = train_size / total_images * 100
    dedup_note = (
        f"Split: {split_percent:.2f}% train / {100 - split_percent:.2f}% validation. "
        f"Deduplication: {summary.get('cross_class_conflict_hashes', 0)} cross-class "
        f"duplicate groups ({summary.get('cross_class_conflict_images_excluded', 0)} images) "
        f"excluded; {summary.get('same_class_duplicate_images_removed', 0)} same-class "
        "duplicate images removed."
    )
    axis.text(0, 0.06, dedup_note, fontsize=8.5, color="#475569", transform=axis.transAxes)
    output_path = os.path.join(OUTPUT_DIR, "dataset_statistics.png")
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


def main():
    with open(COMPARISON_PATH, "r", encoding="utf-8") as source:
        comparison = json.load(source)
    models = comparison["models"]
    classes = comparison["classes"]
    if set(models) != set(MODEL_LABELS):
        raise ValueError("Expected fresh EfficientNetV2-B2, MobileNetV2, and baseline CNN metrics.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    render_dataset_statistics(comparison)

    benchmark_rows = []
    class_rows = []
    matrix_rows = []
    confidence_rows = []
    per_class_ci_rows = []
    csv_rows = []
    confidence_results = {}

    for model_key, model_label in MODEL_LABELS.items():
        model = models[model_key]
        benchmark_rows.append([
            model_label,
            f"{model['accuracy_pct']:.2f}%",
            f"{model['macro_f1']:.4f}",
            f"{model['weighted_f1']:.4f}",
            f"{model['latency_ms']:.2f}",
            f"{model['params_million']:.2f}",
            f"{model['model_size_mb']:.2f}",
        ])
        for class_index, class_name in enumerate(classes):
            scores = model["per_class"][class_name]
            class_rows.append([
                model_label,
                class_name,
                f"{scores['precision']:.3f}",
                f"{scores['recall']:.3f}",
                f"{scores['f1']:.3f}",
                str(scores["support"]),
            ])
            matrix_rows.append([
                model_label,
                class_name,
                *(str(value) for value in model["confusion_matrix"][class_index]),
            ])
            csv_rows.append({
                "model": model_label,
                "class": class_name,
                "precision": scores["precision"],
                "recall": scores["recall"],
                "f1": scores["f1"],
                "support": scores["support"],
            })

        matrix = np.asarray(model["confusion_matrix"], dtype=int)
        total = int(matrix.sum())
        correct = int(np.trace(matrix))
        accuracy = correct / total
        accuracy_ci = wilson_interval(correct, total)
        bootstrap_ci = bootstrap_f1_intervals(matrix)
        macro_f1 = float(model["macro_f1"])
        weighted_f1 = float(model["weighted_f1"])

        confidence_rows.extend([
            [
                model_label,
                "Accuracy",
                f"{accuracy * 100:.2f}%",
                f"{accuracy_ci[0] * 100:.2f}% to {accuracy_ci[1] * 100:.2f}%",
                "Wilson",
            ],
            [
                model_label,
                "Macro F1",
                f"{macro_f1 * 100:.2f}%",
                f"{bootstrap_ci['macro_f1'][0] * 100:.2f}% to {bootstrap_ci['macro_f1'][1] * 100:.2f}%",
                "Bootstrap",
            ],
            [
                model_label,
                "Weighted F1",
                f"{weighted_f1 * 100:.2f}%",
                f"{bootstrap_ci['weighted_f1'][0] * 100:.2f}% to {bootstrap_ci['weighted_f1'][1] * 100:.2f}%",
                "Bootstrap",
            ],
        ])
        for class_index, class_name in enumerate(classes):
            per_class_ci_rows.append([
                model_label,
                class_name,
                f"{model['per_class'][class_name]['f1'] * 100:.2f}%",
                f"{bootstrap_ci['per_class'][class_index][0] * 100:.2f}% to {bootstrap_ci['per_class'][class_index][1] * 100:.2f}%",
                str(model["per_class"][class_name]["support"]),
            ])

        confidence_results[model_key] = {
            "model": model_label,
            "confidence_level": 0.95,
            "validation_samples": total,
            "accuracy": {
                "correct": correct,
                "accuracy_pct": round(accuracy * 100, 4),
                "wilson_ci_pct": [round(value * 100, 4) for value in accuracy_ci],
            },
            "f1_scores": {
                "macro_f1": macro_f1,
                "macro_f1_bootstrap_ci": bootstrap_ci["macro_f1"],
                "weighted_f1": weighted_f1,
                "weighted_f1_bootstrap_ci": bootstrap_ci["weighted_f1"],
                "per_class": {
                    class_name: {
                        "f1": model["per_class"][class_name]["f1"],
                        "bootstrap_ci": bootstrap_ci["per_class"][index],
                        "support": model["per_class"][class_name]["support"],
                    }
                    for index, class_name in enumerate(classes)
                },
            },
        }

    render_table(
        "Model performance on the shared held-out split",
        ["Model", "Accuracy", "Macro F1", "Weighted F1", "Latency (ms)", "Parameters (M)", "Size (MB)"],
        benchmark_rows,
        "model_performance_table.png",
    )
    render_table(
        "Per-class held-out classification metrics",
        ["Model", "Class", "Precision", "Recall", "F1-score", "Support"],
        class_rows,
        "model_per_class_metrics_table.png",
    )
    render_table(
        "Confusion matrix summary (rows: true class)",
        ["Model", "True class", *(f"Predicted {name}" for name in classes)],
        matrix_rows,
        "model_confusion_matrix_table.png",
    )
    render_table(
        "Held-out confidence intervals (95%)",
        ["Model", "Metric", "Score", "95% CI", "Method"],
        confidence_rows,
        "model_confidence_intervals.png",
    )
    render_table(
        "Per-class F1 bootstrap intervals (95%)",
        ["Model", "Class", "F1-score", "95% Bootstrap CI", "Support"],
        per_class_ci_rows,
        "model_per_class_f1_confidence_intervals.png",
    )
    with open(os.path.join(OUTPUT_DIR, "evaluation_metrics.csv"), "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["model", "class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(CONFIDENCE_OUTPUT_PATH, "w", encoding="utf-8") as output:
        json.dump(confidence_results, output, indent=2)
    print(f"Generated model comparison tables and confidence intervals in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
