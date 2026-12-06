#!/usr/bin/env python3
"""Generate three-model comparison artifacts from complete five-fold results."""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "metric_graphs")
RESULTS_PATH = os.path.join(BASE_DIR, "five_fold_cv_results.json")
METRICS = ("accuracy", "precision", "recall", "f1")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}


def load_comparison_data():
    with open(RESULTS_PATH, "r", encoding="utf-8") as source:
        results = json.load(source)

    expected_models = {"baseline_cnn", "efficientnetv2_b2", "mobilenet_v2"}
    if set(results.get("evaluated_models", [])) != expected_models:
        raise ValueError("Expected complete five-fold results for all three models.")

    models = {}
    for model_id in results["evaluated_models"]:
        model = results["models"][model_id]
        if len(model["folds"]) != 5:
            raise ValueError(f"{model['name']} must have exactly five fold records.")
        models[model_id] = {
            "name": model["name"],
            "metric_basis": "Macro-averaged precision, recall, and F1; exact five-fold results",
            "fold_metrics": [
                {
                    "fold": fold["fold"],
                    "accuracy": fold["metrics"]["accuracy"],
                    "precision": fold["metrics"]["macro_precision"],
                    "recall": fold["metrics"]["macro_recall"],
                    "f1": fold["metrics"]["macro_f1"],
                }
                for fold in model["folds"]
            ],
        }

    for model in models.values():
        fold_ids = [record["fold"] for record in model["fold_metrics"]]
        if fold_ids != [1, 2, 3, 4, 5]:
            raise ValueError(f"{model['name']} fold records must be ordered 1 through 5.")
        for record in model["fold_metrics"]:
            for metric in METRICS:
                value = float(record[metric])
                if not np.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{model['name']} fold {record['fold']} has invalid {metric}.")

    metric_definition_note = (
        "All scores are from the completed five-fold runs; precision, recall, and F1 are macro-averaged."
    )
    return (
        int(results["dataset_summary"]["total_images"]),
        int(results["seed"]),
        models,
        metric_definition_note,
    )


def summarize_models(models):
    rows = []
    fold_rows = []
    for model_id, model in models.items():
        values_by_metric = {
            metric: np.asarray(
                [fold[metric] for fold in model["fold_metrics"]],
                dtype=np.float64,
            )
            for metric in METRICS
        }
        summary = {
            metric: {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
            for metric, values in values_by_metric.items()
        }
        model["mean_std"] = summary
        rows.append({
            "model_id": model_id,
            "model": model["name"],
            "metric_basis": model["metric_basis"],
            **{
                f"{metric}_{stat}": summary[metric][stat]
                for metric in METRICS
                for stat in ("mean", "std")
            },
        })
        fold_rows.extend(
            {
                "model_id": model_id,
                "model": model["name"],
                "fold": fold["fold"],
                **{metric: fold[metric] for metric in METRICS},
            }
            for fold in model["fold_metrics"]
        )
    return rows, fold_rows


def save_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_summary_table(rows, metric_definition_note):
    headers = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Metric basis",
    ]
    table_rows = []
    for row in rows:
        table_rows.append([
            row["model"],
            *(
                f"{row[f'{metric}_mean'] * 100:.2f}% ± "
                f"{row[f'{metric}_std'] * 100:.2f}%"
                for metric in METRICS
            ),
            row["metric_basis"],
        ])

    fig, axis = plt.subplots(figsize=(16, max(2.8, 1.6 + len(rows) * 0.65)), dpi=180)
    fig.patch.set_facecolor("white")
    axis.axis("off")
    axis.set_title(
        "Five-Fold Model Comparison (fold mean ± sample standard deviation)",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=18,
        color="#173d2b",
    )
    table = axis.table(
        cellText=table_rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0.18, 1, 0.72],
        colWidths=[0.16, 0.15, 0.15, 0.15, 0.12, 0.27],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e1da")
        if row == 0:
            cell.set_facecolor("#173d2b")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f6f2" if row % 2 == 0 else "white")
            if column == 0:
                cell.set_text_props(weight="bold", color="#173d2b")
    axis.text(
        0,
        0.04,
        metric_definition_note,
        fontsize=8,
        color="#475569",
        transform=axis.transAxes,
    )
    output_path = os.path.join(OUTPUT_DIR, "five_fold_all_models_comparison.png")
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


def render_fold_plot(models):
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4.4), dpi=180, sharey=True)
    fig.patch.set_facecolor("white")
    colors = ("#059669", "#0284c7", "#d97706")
    for axis, (model, color) in zip(axes, zip(models.values(), colors)):
        folds = model["fold_metrics"]
        for metric_index, (metric, marker) in enumerate(
            zip(METRICS, ("o", "s", "^", "D"))
        ):
            scores = [fold[metric] * 100 for fold in folds]
            axis.plot(
                [fold["fold"] for fold in folds],
                scores,
                marker=marker,
                linewidth=1.8,
                markersize=4,
                label=METRIC_LABELS[metric],
            )
            label_offset = (7, 2, -4, -10)[metric_index]
            for fold, score in zip(folds, scores):
                axis.annotate(
                    f"{score:.1f}%",
                    (fold["fold"], score),
                    xytext=(0, label_offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=5,
                    color=color,
                )
        axis.set_title(model["name"], fontsize=10, fontweight="bold")
        axis.set_xticks(range(1, 6), [f"Fold {index}" for index in range(1, 6)])
        axis.set_ylim(85, 100)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelrotation=25, labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
    axes[0].set_ylabel("Score (%)")
    axes[-1].legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle("Five-Fold Metrics by Model and Fold", fontsize=14, fontweight="bold", color="#173d2b")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    output_path = os.path.join(OUTPUT_DIR, "five_fold_all_models_fold_scores.png")
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    total_images, seed, models, metric_definition_note = load_comparison_data()
    summary_rows, fold_rows = summarize_models(models)
    results = {
        "folds": 5,
        "dataset_total_images": total_images,
        "seed": seed,
        "metric_definition_note": metric_definition_note,
        "models": models,
    }
    results_path = os.path.join(BASE_DIR, "five_fold_all_models_comparison.json")
    with open(results_path, "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)

    save_csv(
        os.path.join(BASE_DIR, "five_fold_all_models_summary.csv"),
        [
            "model_id",
            "model",
            "metric_basis",
            *(f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")),
        ],
        summary_rows,
    )
    save_csv(
        os.path.join(BASE_DIR, "five_fold_all_models_fold_metrics.csv"),
        ["model_id", "model", "fold", *METRICS],
        fold_rows,
    )
    render_summary_table(summary_rows, metric_definition_note)
    render_fold_plot(models)
    print(f"Combined five-fold summaries saved to {BASE_DIR}")
    print(f"Comparison tables and fold plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
