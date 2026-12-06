#!/usr/bin/env python3
"""Generate visualizations from the completed five-fold out-of-fold results."""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, "five_fold_cv_results.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "metric_graphs")
MODEL_COLORS = {
    "baseline_cnn": "#d97706",
    "efficientnetv2_b2": "#059669",
    "mobilenet_v2": "#0284c7",
}
METRICS = (
    ("accuracy", "Accuracy"),
    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro recall"),
    ("macro_f1", "Macro F1"),
    ("weighted_precision", "Weighted precision"),
    ("weighted_recall", "Weighted recall"),
    ("weighted_f1", "Weighted F1"),
)
CLASS_METRICS = (
    ("precision", "Precision", "per_class_precision"),
    ("recall", "Recall", "per_class_recall"),
    ("f1", "F1", "per_class_f1"),
)
os.environ["AGROVISION_OUTPUT_DIR"] = BASE_DIR
from generate_paper_tables import render_table


def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as source:
        results = json.load(source)
    if results.get("folds") != 5 or len(results.get("models", {})) != 3:
        raise ValueError("Expected complete five-fold results for all three models.")
    return results


def save_figure(fig, filename):
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=180, bbox_inches="tight")
    plt.close(fig)


def style_axis(axis):
    axis.grid(axis="y", alpha=0.25)
    axis.set_ylim(85, 100)
    axis.set_ylabel("Score (%)")
    axis.tick_params(labelsize=8)


def plot_fold_mean_std(results):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    for axis, (metric, label) in zip(axes.flat, METRICS):
        names = []
        means = []
        deviations = []
        colors = []
        for model_id in results["evaluated_models"]:
            model = results["models"][model_id]
            names.append(model["name"])
            means.append(model["mean_std"][metric]["mean"] * 100)
            deviations.append(model["mean_std"][metric]["std"] * 100)
            colors.append(MODEL_COLORS[model_id])
        bars = axis.bar(
            range(len(names)),
            means,
            yerr=deviations,
            color=colors,
            capsize=4,
            edgecolor="white",
            linewidth=0.8,
        )
        axis.bar_label(
            bars,
            labels=[f"{mean:.2f}%" for mean in means],
            padding=2,
            fontsize=6,
        )
        axis.set_title(label, fontsize=10, fontweight="bold")
        axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
        style_axis(axis)
    axes.flat[-1].axis("off")
    fig.suptitle("Five-Fold Metrics: Mean ± Sample Standard Deviation", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "five_fold_cv_mean_std_metrics.png")


def plot_fold_metrics(results):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    folds = range(1, 6)
    for axis, (metric, label) in zip(axes.flat, METRICS):
        for model_index, model_id in enumerate(results["evaluated_models"]):
            model = results["models"][model_id]
            values = [
                fold["metrics"][metric] * 100
                for fold in sorted(model["folds"], key=lambda item: item["fold"])
            ]
            axis.plot(
                folds,
                values,
                marker="o",
                linewidth=1.8,
                markersize=3.5,
                color=MODEL_COLORS[model_id],
                label=model["name"],
            )
            label_offset = (7, 0, -8)[model_index]
            for fold_number, value in zip(folds, values):
                axis.annotate(
                    f"{value:.1f}%",
                    (fold_number, value),
                    xytext=(0, label_offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=5.5,
                    color=MODEL_COLORS[model_id],
                )
        axis.set_title(label, fontsize=10, fontweight="bold")
        axis.set_xticks(list(folds))
        style_axis(axis)
    axes.flat[-1].axis("off")
    axes.flat[-2].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("All Seven Metrics by Validation Fold", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "five_fold_cv_all_metrics_by_fold.png")


def plot_pooled_metrics(results):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    for axis, (metric, label) in zip(axes.flat, METRICS):
        names = []
        values = []
        colors = []
        for model_id in results["evaluated_models"]:
            model = results["models"][model_id]
            names.append(model["name"])
            values.append(model["out_of_fold_metrics"][metric] * 100)
            colors.append(MODEL_COLORS[model_id])
        bars = axis.bar(range(len(names)), values, color=colors)
        axis.bar_label(
            bars,
            labels=[f"{value:.2f}%" for value in values],
            padding=2,
            fontsize=6,
        )
        axis.set_title(label, fontsize=10, fontweight="bold")
        axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
        style_axis(axis)
    axes.flat[-1].axis("off")
    fig.suptitle("Pooled Out-of-Fold Metrics by Model", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "five_fold_oof_all_metrics_comparison.png")


def plot_per_class_metrics(results, classes):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    x = np.arange(len(classes))
    width = 0.24
    for axis, (metric, label, values_key) in zip(axes, CLASS_METRICS):
        for model_index, model_id in enumerate(results["evaluated_models"]):
            model = results["models"][model_id]
            values = np.asarray(model["out_of_fold_metrics"][values_key]) * 100
            bars = axis.bar(
                x + (model_index - 1) * width,
                values,
                width,
                label=model["name"],
                color=MODEL_COLORS[model_id],
            )
            axis.bar_label(
                bars,
                labels=[f"{value:.1f}%" for value in values],
                padding=1,
                fontsize=6,
                rotation=90,
            )
        axis.set_title(label, fontsize=11, fontweight="bold")
        axis.set_xticks(x, classes)
        style_axis(axis)
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Pooled Out-of-Fold Per-Class Metrics", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, "five_fold_oof_per_class_comparison.png")


def plot_confusion_matrices(results, classes):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, model_id in zip(axes, results["evaluated_models"]):
        model = results["models"][model_id]
        matrix = np.asarray(model["out_of_fold_confusion_matrix"], dtype=np.int64)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=row_totals != 0,
        )
        image = axis.imshow(normalized, cmap="Greens", vmin=0, vmax=1)
        axis.set_title(model["name"], fontsize=11, fontweight="bold")
        axis.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        for row in range(len(classes)):
            for column in range(len(classes)):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]}\n{normalized[row, column] * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if normalized[row, column] > 0.65 else "#173d2b",
                )
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.04, label="Recall within true class")
    fig.suptitle("Pooled Out-of-Fold Confusion Matrices (counts and row %)", fontsize=14, fontweight="bold")
    save_figure(fig, "five_fold_oof_confusion_heatmaps.png")


def plot_overall_confidence_intervals(results):
    metric_names = [label for _, label in METRICS]
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(11, 16), sharex=True)
    model_ids = results["evaluated_models"]
    offsets = np.linspace(-0.2, 0.2, len(model_ids))
    for axis, (metric, label) in zip(axes, METRICS):
        for model_index, model_id in enumerate(model_ids):
            model = results["models"][model_id]
            score = model["out_of_fold_metrics"][metric] * 100
            low, high = model["bootstrap_95_ci"][metric]
            axis.errorbar(
                score,
                offsets[model_index],
                xerr=[[score - low * 100], [high * 100 - score]],
                fmt="o",
                capsize=3,
                color=MODEL_COLORS[model_id],
                label=model["name"],
            )
            axis.annotate(
                f"{score:.2f}%",
                (score, offsets[model_index]),
                xytext=(0, 5 + model_index * 6),
                textcoords="offset points",
                ha="center",
                fontsize=6,
                color=MODEL_COLORS[model_id],
            )
        axis.set_title(label, loc="left", fontsize=9, fontweight="bold")
        axis.set_yticks([])
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlim(85, 100)
    axes[-1].set_xlabel("Pooled OOF score with 95% bootstrap CI (%)")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    fig.suptitle("Pooled OOF Metrics and 95% Bootstrap Confidence Intervals", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "five_fold_oof_overall_confidence_intervals.png")


def plot_per_class_confidence_intervals(results, classes):
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharex=True)
    model_ids = results["evaluated_models"]
    offsets = np.linspace(-0.22, 0.22, len(model_ids))
    class_count = len(classes)
    y_base = np.arange(class_count)

    for axis, (metric, label, score_key) in zip(axes, CLASS_METRICS):
        for model_index, model_id in enumerate(model_ids):
            model = results["models"][model_id]
            scores = model["out_of_fold_metrics"][score_key]
            intervals = model["bootstrap_95_ci"]["per_class"][metric]
            for class_index in range(class_count):
                score = scores[class_index] * 100
                low, high = intervals[class_index]
                axis.errorbar(
                    score,
                    y_base[class_index] + offsets[model_index],
                    xerr=[[score - low * 100], [high * 100 - score]],
                    fmt="o",
                    capsize=2,
                    color=MODEL_COLORS[model_id],
                    label=model["name"] if class_index == 0 else None,
                )
                axis.annotate(
                    f"{score:.1f}%",
                    (score, y_base[class_index] + offsets[model_index]),
                    xytext=(0, 4 + model_index * 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6,
                    color=MODEL_COLORS[model_id],
                )
        axis.set_title(label, fontsize=11, fontweight="bold")
        axis.set_yticks(y_base, classes)
        axis.invert_yaxis()
        axis.set_xlim(85, 100)
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlabel("Score and 95% CI (%)")
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Pooled OOF Per-Class Metrics and Bootstrap Confidence Intervals", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, "five_fold_oof_per_class_confidence_intervals.png")


def plot_validation_accuracy_comparison(results):
    model_ids = results["evaluated_models"]
    names = [results["models"][model_id]["name"] for model_id in model_ids]
    means = [
        results["models"][model_id]["mean_std"]["accuracy"]["mean"] * 100
        for model_id in model_ids
    ]
    deviations = [
        results["models"][model_id]["mean_std"]["accuracy"]["std"] * 100
        for model_id in model_ids
    ]
    colors = [MODEL_COLORS[model_id] for model_id in model_ids]
    fig, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(range(len(names)), means, yerr=deviations, capsize=6, color=colors)
    axis.bar_label(
        bars,
        labels=[f"{mean:.2f}% ± {std:.2f}%" for mean, std in zip(means, deviations)],
        padding=5,
        fontsize=8,
        fontweight="bold",
    )
    axis.set_xticks(range(len(names)), names)
    axis.set_ylim(85, 100)
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_title("Comparative Five-Fold Validation Accuracy\nMean ± sample SD", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "five_fold_validation_accuracy_comparison.png")


def plot_accuracy_by_fold(results):
    fig, axis = plt.subplots(figsize=(9, 5.5))
    label_offsets = (8, 0, -9)
    for model_index, model_id in enumerate(results["evaluated_models"]):
        model = results["models"][model_id]
        folds = sorted(model["folds"], key=lambda item: item["fold"])
        fold_numbers = [fold["fold"] for fold in folds]
        values = [fold["metrics"]["accuracy"] * 100 for fold in folds]
        mean = model["mean_std"]["accuracy"]["mean"] * 100
        deviation = model["mean_std"]["accuracy"]["std"] * 100
        axis.plot(
            fold_numbers,
            values,
            marker="o",
            linewidth=2,
            markersize=6,
            color=MODEL_COLORS[model_id],
            label=f"{model['name']} ({mean:.2f}% ± {deviation:.2f}%)",
        )
        for fold_number, value in zip(fold_numbers, values):
            axis.annotate(
                f"{value:.2f}%",
                (fold_number, value),
                xytext=(0, label_offsets[model_index]),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=MODEL_COLORS[model_id],
            )
    axis.set_xticks(range(1, 6), [f"Fold {index}" for index in range(1, 6)])
    axis.set_ylim(90, 100)
    axis.set_ylabel("Accuracy (%) — displayed range 90–100")
    axis.set_title("Five-Fold Validation Accuracy by Model", fontweight="bold")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "five_fold_accuracy_by_fold.png")


def plot_dataset_statistics(results, classes):
    summary = results["dataset_summary"]
    distribution = summary["class_distribution"]
    counts = [int(distribution[name]) for name in classes]
    total = int(summary["total_images"])
    percentages = [count / total * 100 for count in counts]
    colors = ("#d97706", "#059669", "#0284c7")
    fig, axis = plt.subplots(figsize=(9, 5.5))
    bars = axis.bar(classes, counts, color=colors)
    axis.bar_label(
        bars,
        labels=[
            f"{count:,} ({percentage:.1f}%)"
            for count, percentage in zip(counts, percentages)
        ],
        padding=4,
        fontsize=9,
        fontweight="bold",
    )
    axis.set_ylim(0, max(counts) * 1.24)
    axis.set_ylabel("Verified images")
    axis.set_title(
        f"Dataset Class Distribution — {summary['dataset_name']} ({total:,} images)",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25)
    duplicate_note = (
        f"Excluded {summary['cross_class_conflict_images_excluded']:,} files "
        f"({summary['cross_class_conflict_hashes']:,} cross-class duplicate hashes); "
        f"removed {summary['same_class_duplicate_images_removed']:,} same-class duplicate files."
    )
    fig.text(0.5, 0.02, duplicate_note, ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save_figure(fig, "five_fold_dataset_statistics.png")

    with open(
        os.path.join(BASE_DIR, "five_fold_dataset_statistics.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["category", "name", "count", "percentage"],
        )
        writer.writeheader()
        for class_name, count, percentage in zip(classes, counts, percentages):
            writer.writerow({
                "category": "class",
                "name": class_name,
                "count": count,
                "percentage": percentage,
            })
        for name, count in (
            ("total_verified_images", total),
            ("cross_class_duplicate_hashes", summary["cross_class_conflict_hashes"]),
            ("cross_class_duplicate_files_excluded", summary["cross_class_conflict_images_excluded"]),
            ("same_class_duplicate_files_removed", summary["same_class_duplicate_images_removed"]),
        ):
            writer.writerow({
                "category": "dataset",
                "name": name,
                "count": count,
                "percentage": "",
            })


def plot_model_diagnostic_dashboard(results, model_id, classes):
    model = results["models"][model_id]
    metrics = model["out_of_fold_metrics"]
    folds = sorted(model["folds"], key=lambda item: item["fold"])
    confusion = np.asarray(model["out_of_fold_confusion_matrix"], dtype=np.int64)
    row_totals = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        row_totals,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_totals != 0,
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    accuracy_values = [fold["metrics"]["accuracy"] * 100 for fold in folds]
    f1_values = [fold["metrics"]["macro_f1"] * 100 for fold in folds]
    axes[0, 0].plot(
        [fold["fold"] for fold in folds],
        accuracy_values,
        marker="o",
        label="Accuracy",
        color="#0284c7",
    )
    axes[0, 0].plot(
        [fold["fold"] for fold in folds],
        f1_values,
        marker="s",
        label="Macro F1",
        color="#059669",
    )
    for fold, value in zip(folds, accuracy_values):
        axes[0, 0].annotate(
            f"{value:.1f}%",
            (fold["fold"], value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="#0284c7",
        )
    for fold, value in zip(folds, f1_values):
        axes[0, 0].annotate(
            f"{value:.1f}%",
            (fold["fold"], value),
            xytext=(0, -10),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="#059669",
        )
    axes[0, 0].set_title("Validation scores by fold", fontweight="bold")
    axes[0, 0].set_xticks(range(1, 6))
    axes[0, 0].set_ylim(85, 100)
    axes[0, 0].set_ylabel("Score (%)")
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False)

    image = axes[0, 1].imshow(normalized, cmap="Greens", vmin=0, vmax=1)
    axes[0, 1].set_title("Pooled OOF confusion matrix", fontweight="bold")
    axes[0, 1].set_xticks(range(len(classes)), classes, rotation=20, ha="right")
    axes[0, 1].set_yticks(range(len(classes)), classes)
    axes[0, 1].set_xlabel("Predicted class")
    axes[0, 1].set_ylabel("True class")
    for row in range(len(classes)):
        for column in range(len(classes)):
            axes[0, 1].text(
                column,
                row,
                f"{confusion[row, column]}\n{normalized[row, column] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalized[row, column] > 0.65 else "#173d2b",
            )
    fig.colorbar(image, ax=axes[0, 1], fraction=0.046, pad=0.04)

    x = np.arange(len(classes))
    width = 0.24
    for metric_index, (key, label, values_key) in enumerate(CLASS_METRICS):
        bars = axes[1, 0].bar(
            x + (metric_index - 1) * width,
            np.asarray(metrics[values_key]) * 100,
            width,
            label=label,
            color=("#059669", "#0284c7", "#d97706")[metric_index],
        )
        axes[1, 0].bar_label(
            bars,
            labels=[f"{value * 100:.1f}%" for value in metrics[values_key]],
            padding=1,
            fontsize=6,
            rotation=90,
        )
    axes[1, 0].set_title("Pooled per-class metrics", fontweight="bold")
    axes[1, 0].set_xticks(x, classes)
    axes[1, 0].set_ylim(85, 100)
    axes[1, 0].set_ylabel("Score (%)")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.25)

    selected_metrics = (
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro P"),
        ("macro_recall", "Macro R"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
    )
    x = np.arange(len(selected_metrics))
    values = [model["mean_std"][key]["mean"] * 100 for key, _ in selected_metrics]
    errors = [model["mean_std"][key]["std"] * 100 for key, _ in selected_metrics]
    bars = axes[1, 1].bar(x, values, yerr=errors, capsize=3, color=MODEL_COLORS[model_id])
    axes[1, 1].bar_label(
        bars,
        labels=[f"{value:.1f}%" for value in values],
        padding=2,
        fontsize=6,
    )
    axes[1, 1].set_title("Fold mean ± sample SD", fontweight="bold")
    axes[1, 1].set_xticks(x, [label for _, label in selected_metrics], rotation=20, ha="right")
    axes[1, 1].set_ylim(85, 100)
    axes[1, 1].set_ylabel("Score (%)")
    axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"{model['name']} — Five-Fold Diagnostic Dashboard",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, f"five_fold_{model_id}_diagnostic_dashboard.png")


def plot_model_confusion_matrices(results, classes):
    for model_id in results["evaluated_models"]:
        model = results["models"][model_id]
        matrix = np.asarray(model["out_of_fold_confusion_matrix"], dtype=np.int64)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=row_totals != 0,
        )
        fig, axis = plt.subplots(figsize=(6, 5))
        image = axis.imshow(normalized, cmap="Greens", vmin=0, vmax=1)
        axis.set_title(f"{model['name']} — Pooled OOF Confusion Matrix", fontweight="bold")
        axis.set_xticks(range(len(classes)), classes, rotation=20, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        for row in range(len(classes)):
            for column in range(len(classes)):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]}\n{normalized[row, column] * 100:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if normalized[row, column] > 0.65 else "#173d2b",
                )
        fig.colorbar(image, ax=axis, label="Recall within true class")
        fig.tight_layout()
        save_figure(fig, f"five_fold_confusion_matrix_{model_id}.png")


def generate_requested_tables(results, classes):
    performance_rows = []
    performance_csv_rows = []
    validation_f1_rows = []
    per_class_f1_rows = []
    for model_id in results["evaluated_models"]:
        model = results["models"][model_id]
        metrics = model["out_of_fold_metrics"]
        bootstrap = model["bootstrap_95_ci"]
        summary = model["mean_std"]
        performance_row = [model["name"]]
        performance_csv_row = {"model": model["name"]}
        for key, label in METRICS:
            mean = summary[key]["mean"]
            deviation = summary[key]["std"]
            performance_row.append(f"{mean * 100:.2f}% ± {deviation * 100:.2f}%")
            performance_csv_row[f"{key}_mean"] = mean
            performance_csv_row[f"{key}_std"] = deviation
            performance_csv_row[f"{key}_pooled_oof"] = metrics[key]
        performance_rows.append(performance_row)
        performance_csv_rows.append(performance_csv_row)

        f1_low, f1_high = bootstrap["macro_f1"]
        validation_f1_rows.append({
            "model": model["name"],
            "fold_mean": summary["macro_f1"]["mean"],
            "fold_std": summary["macro_f1"]["std"],
            "pooled_oof_f1": metrics["macro_f1"],
            "ci_95_lower": f1_low,
            "ci_95_upper": f1_high,
            "samples": metrics["samples"],
        })
        for class_index, class_name in enumerate(classes):
            low, high = bootstrap["per_class"]["f1"][class_index]
            per_class_f1_rows.append({
                "model": model["name"],
                "class": class_name,
                "f1": metrics["per_class_f1"][class_index],
                "ci_95_lower": low,
                "ci_95_upper": high,
                "support": int(sum(model["out_of_fold_confusion_matrix"][class_index])),
            })

    performance_columns = ["model"] + [
        f"{key}_{stat}"
        for key, _ in METRICS
        for stat in ("mean", "std", "pooled_oof")
    ]
    for filename, rows, columns in (
        (
            "five_fold_comparative_model_performance.csv",
            performance_csv_rows,
            performance_columns,
        ),
        (
            "five_fold_validation_f1_bootstrap_ci.csv",
            validation_f1_rows,
            ["model", "fold_mean", "fold_std", "pooled_oof_f1", "ci_95_lower", "ci_95_upper", "samples"],
        ),
        (
            "five_fold_per_class_f1_bootstrap_ci.csv",
            per_class_f1_rows,
            ["model", "class", "f1", "ci_95_lower", "ci_95_upper", "support"],
        ),
    ):
        with open(os.path.join(BASE_DIR, filename), "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    render_table(
        "Comparative Five-Fold Model Performance (fold mean ± sample SD)",
        ["Model", *(label for _, label in METRICS)],
        performance_rows,
        "five_fold_comparative_model_performance.png",
    )
    render_table(
        "Pooled Out-of-Fold Macro F1 with 95% Bootstrap Confidence Intervals",
        ["Model", "Fold mean ± SD", "Pooled OOF F1", "95% Bootstrap CI", "Samples"],
        [
            [
                row["model"],
                f"{row['fold_mean'] * 100:.2f}% ± {row['fold_std'] * 100:.2f}%",
                f"{row['pooled_oof_f1'] * 100:.2f}%",
                f"{row['ci_95_lower'] * 100:.2f}% to {row['ci_95_upper'] * 100:.2f}%",
                str(row["samples"]),
            ]
            for row in validation_f1_rows
        ],
        "five_fold_validation_f1_bootstrap_ci.png",
    )
    render_table(
        "Pooled Per-Class F1 with 95% Bootstrap Confidence Intervals",
        ["Model", "Class", "OOF F1", "95% Bootstrap CI", "Support"],
        [
            [
                row["model"],
                row["class"],
                f"{row['f1'] * 100:.2f}%",
                f"{row['ci_95_lower'] * 100:.2f}% to {row['ci_95_upper'] * 100:.2f}%",
                str(row["support"]),
            ]
            for row in per_class_f1_rows
        ],
        "five_fold_per_class_f1_bootstrap_ci.png",
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = load_results()
    classes = list(results["dataset_summary"]["class_distribution"])
    plot_fold_mean_std(results)
    plot_fold_metrics(results)
    plot_pooled_metrics(results)
    plot_per_class_metrics(results, classes)
    plot_confusion_matrices(results, classes)
    plot_overall_confidence_intervals(results)
    plot_per_class_confidence_intervals(results, classes)
    plot_validation_accuracy_comparison(results)
    plot_accuracy_by_fold(results)
    plot_dataset_statistics(results, classes)
    for model_id in results["evaluated_models"]:
        plot_model_diagnostic_dashboard(results, model_id, classes)
    plot_model_confusion_matrices(results, classes)
    generate_requested_tables(results, classes)
    print("Generated five-fold metric graphs and requested report tables.")


if __name__ == "__main__":
    main()
