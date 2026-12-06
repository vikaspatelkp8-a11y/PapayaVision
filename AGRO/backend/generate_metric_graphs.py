#!/usr/bin/env python3
"""Generate labeled model and comparison charts from held-out evaluation metrics."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("AGROVISION_OUTPUT_DIR", BASE_DIR)
OUTPUT_DIR = os.path.join(RESULTS_DIR, "metric_graphs")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "models_comparison.json")
MODEL_LABELS = {
    "efficientnetv2_b2": "EfficientNetV2-B2",
    "mobilenet_v2": "MobileNetV2",
    "baseline_cnn": "Baseline CNN",
}
MODEL_COLORS = {
    "efficientnetv2_b2": "#059669",
    "mobilenet_v2": "#0284c7",
    "baseline_cnn": "#d97706",
}


def load_evaluation():
    with open(COMPARISON_PATH, "r", encoding="utf-8") as source:
        comparison = json.load(source)
    models = comparison.get("models", {})
    if set(models) != set(MODEL_LABELS) or not comparison.get("classes"):
        raise ValueError(
            "Expected fresh EfficientNetV2-B2, MobileNetV2, and baseline CNN metrics "
            f"in {COMPARISON_PATH}"
        )
    return models, comparison["classes"]


def label_line_points(axis, epochs, values, color, formatter, offset):
    for epoch, value in zip(epochs, values):
        axis.annotate(
            formatter(value),
            (epoch, value),
            textcoords="offset points",
            xytext=(0, offset),
            ha="center",
            color=color,
            fontsize=6.5,
        )


def plot_training_curves(axis, model, model_id, metric, ylabel, ylim=None):
    history = model.get("history", {})
    epochs = history.get("epochs", [])
    color = MODEL_COLORS[model_id]
    if metric == "loss":
        series = [
            ("Train", history.get("train_loss", []), color, "o", 7),
            ("Validation", history.get("val_loss", []), "#dc2626", "s", -11),
        ]
        formatter = lambda value: f"{value:.3f}"
    else:
        series = [
            ("Train", history.get("train_acc", []), color, "o", 7),
            ("Validation", history.get("val_acc", []), "#16a34a", "s", -11),
        ]
        formatter = lambda value: f"{value:.1f}%"

    for label, values, line_color, marker, offset in series:
        if len(values) != len(epochs):
            raise ValueError(f"{MODEL_LABELS[model_id]} has inconsistent {metric} history.")
        axis.plot(epochs, values, marker=marker, label=label, color=line_color)
        label_line_points(axis, epochs, values, line_color, formatter, offset)

    axis.set(
        title=f"{MODEL_LABELS[model_id]} {ylabel} by epoch",
        xlabel="Epoch",
        ylabel=ylabel,
    )
    if ylim:
        axis.set_ylim(*ylim)
    axis.legend(title="Training phase")
    axis.grid(axis="y", linestyle=":", alpha=0.4)


def plot_class_scores(axis, model, model_id, classes):
    per_class = model.get("per_class", {})
    positions = np.arange(len(classes))
    width = 0.24
    for offset, metric, color in [
        (-width, "precision", "#38bdf8"),
        (0, "recall", "#fbbf24"),
        (width, "f1", "#34d399"),
    ]:
        values = [per_class.get(name, {}).get(metric, 0) * 100 for name in classes]
        bars = axis.bar(positions + offset, values, width, label=metric.title(), color=color)
        axis.bar_label(bars, fmt="%.2f%%", padding=2, fontsize=6.5, rotation=90)
    axis.set(
        title=f"{MODEL_LABELS[model_id]} per-class scores",
        xlabel="Class",
        ylabel="Score (%)",
        ylim=(0, 110),
    )
    axis.set_xticks(positions, labels=classes, rotation=12, ha="right")
    axis.legend(title="Metric")
    axis.grid(axis="y", linestyle=":", alpha=0.4)


def plot_confusion_matrix(axis, model, model_id, classes):
    matrix = np.asarray(model["confusion_matrix"], dtype=int)
    image = axis.imshow(matrix, cmap="Greens", interpolation="nearest")
    axis.figure.colorbar(
        image,
        ax=axis,
        fraction=0.046,
        pad=0.04,
        label="Number of images",
    )
    axis.set_title(f"{MODEL_LABELS[model_id]} held-out confusion matrix")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_xticks(range(len(classes)), labels=classes, rotation=15, ha="right")
    axis.set_yticks(range(len(classes)), labels=classes)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "#18231d",
                fontweight="bold",
            )


def plot_overall_scores(axis, model, model_id):
    labels = ["Accuracy", "Macro F1", "Weighted F1"]
    values = [
        model.get("accuracy_pct", 0),
        model.get("macro_f1", 0) * 100,
        model.get("weighted_f1", 0) * 100,
    ]
    bars = axis.bar(labels, values, color=MODEL_COLORS[model_id], label=MODEL_LABELS[model_id])
    axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    axis.set(
        title=f"{MODEL_LABELS[model_id]} held-out scores",
        xlabel="Metric",
        ylabel="Score (%)",
        ylim=(0, 110),
    )
    axis.legend(title="Model")
    axis.grid(axis="y", linestyle=":", alpha=0.4)


def plot_model_facts(axis, model, model_id):
    facts = [
        ("Inference latency", f"{model.get('latency_ms', 0):.2f} ms"),
        ("Parameters", f"{model.get('params_million', 0):.2f} M"),
        ("Checkpoint size", f"{model.get('model_size_mb', 0):.2f} MB"),
    ]
    axis.axis("off")
    axis.set_title(f"{MODEL_LABELS[model_id]} deployment metrics", fontweight="bold")
    for index, (label, value) in enumerate(facts):
        y = 0.76 - index * 0.28
        axis.text(0.08, y, label, fontsize=11, fontweight="bold", transform=axis.transAxes)
        axis.text(
            0.92,
            y,
            value,
            fontsize=11,
            color=MODEL_COLORS[model_id],
            fontweight="bold",
            ha="right",
            transform=axis.transAxes,
        )


def save_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches="tight")
    plt.close(fig)


def generate_model_charts(model, model_id, classes):
    prefix = model_id
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=180)
    plot_training_curves(axes[0, 0], model, model_id, "loss", "Loss")
    plot_training_curves(axes[0, 1], model, model_id, "accuracy", "Accuracy (%)", (0, 110))
    plot_class_scores(axes[0, 2], model, model_id, classes)
    plot_confusion_matrix(axes[1, 0], model, model_id, classes)
    plot_overall_scores(axes[1, 1], model, model_id)
    plot_model_facts(axes[1, 2], model, model_id)
    fig.suptitle(f"{MODEL_LABELS[model_id]} Evaluation Dashboard", fontsize=18, fontweight="bold")
    save_fig(fig, f"{prefix}_metrics.png")

    for metric, ylabel, ylim, filename in [
        ("loss", "Loss", None, f"{prefix}_loss_curve.png"),
        ("accuracy", "Accuracy (%)", (0, 110), f"{prefix}_accuracy_curve.png"),
    ]:
        fig, axis = plt.subplots(figsize=(9, 5), dpi=180)
        plot_training_curves(axis, model, model_id, metric, ylabel, ylim)
        save_fig(fig, filename)

    fig, axis = plt.subplots(figsize=(9, 5), dpi=180)
    plot_class_scores(axis, model, model_id, classes)
    save_fig(fig, f"{prefix}_per_class_metrics.png")

    fig, axis = plt.subplots(figsize=(7, 6), dpi=180)
    plot_confusion_matrix(axis, model, model_id, classes)
    save_fig(fig, f"{prefix}_confusion_matrix.png")

    fig, axis = plt.subplots(figsize=(8, 5), dpi=180)
    plot_overall_scores(axis, model, model_id)
    save_fig(fig, f"{prefix}_overall_scores.png")

    benchmark_specs = [
        ("Inference latency", "latency_ms", "ms"),
        ("Parameter count", "params_million", "M"),
        ("Checkpoint size", "model_size_mb", "MB"),
    ]
    fig, axes = plt.subplots(1, len(benchmark_specs), figsize=(12, 4.5), dpi=180)
    for axis, (title, metric, unit) in zip(axes, benchmark_specs):
        value = model.get(metric, 0)
        bars = axis.bar(
            [MODEL_LABELS[model_id]],
            [value],
            color=MODEL_COLORS[model_id],
            label=MODEL_LABELS[model_id],
        )
        axis.bar_label(bars, labels=[f"{value:.2f} {unit}"], padding=3)
        axis.set(title=title, ylabel=unit)
        axis.legend(title="Model")
        axis.grid(axis="y", linestyle=":", alpha=0.4)
    save_fig(fig, f"{prefix}_inference_benchmarks.png")


def generate_comparison_chart(models):
    metric_labels = ["Accuracy", "Macro F1", "Weighted F1"]
    positions = np.arange(len(metric_labels))
    width = 0.25
    fig, axis = plt.subplots(figsize=(10, 5.5), dpi=180)
    for index, model_id in enumerate(MODEL_LABELS):
        model = models[model_id]
        values = [
            model["accuracy_pct"],
            model["macro_f1"] * 100,
            model["weighted_f1"] * 100,
        ]
        bars = axis.bar(
            positions + (index - (len(MODEL_LABELS) - 1) / 2) * width,
            values,
            width,
            color=MODEL_COLORS[model_id],
            label=MODEL_LABELS[model_id],
        )
        axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    axis.set_title("Held-out Model Comparison")
    axis.set_xlabel("Metric")
    axis.set_ylabel("Score (%)")
    axis.set_xticks(positions, labels=metric_labels)
    axis.set_ylim(0, 110)
    axis.legend(title="Model")
    axis.grid(axis="y", linestyle=":", alpha=0.4)
    save_fig(fig, "model_comparison_scores.png")

    benchmark_specs = [
        ("Inference latency", "latency_ms", "ms"),
        ("Parameter count", "params_million", "M"),
        ("Checkpoint size", "model_size_mb", "MB"),
    ]
    fig, axes = plt.subplots(1, len(benchmark_specs), figsize=(13, 4.5), dpi=180)
    for axis, (title, metric, unit) in zip(axes, benchmark_specs):
        labels = [MODEL_LABELS[model_id] for model_id in MODEL_LABELS]
        values = [models[model_id][metric] for model_id in MODEL_LABELS]
        colors = [MODEL_COLORS[model_id] for model_id in MODEL_LABELS]
        bars = axis.bar(labels, values, color=colors)
        axis.bar_label(bars, labels=[f"{value:.2f} {unit}" for value in values], padding=3)
        axis.set(title=title, ylabel=unit)
        axis.tick_params(axis="x", labelrotation=12)
        axis.legend(
            handles=[
                Patch(color=MODEL_COLORS[model_id], label=MODEL_LABELS[model_id])
                for model_id in MODEL_LABELS
            ],
            title="Model",
        )
        axis.grid(axis="y", linestyle=":", alpha=0.4)
    fig.suptitle("Model Deployment Benchmark Comparison", fontweight="bold")
    save_fig(fig, "model_comparison_deployment_metrics.png")


def generate_accuracy_loss_comparison(models):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)
    for model_id, label_offset in zip(MODEL_LABELS, [(8, 8), (8, -14), (8, 8)]):
        history = models[model_id].get("history", {})
        epochs = history.get("epochs", [])
        accuracy = history.get("val_acc", [])
        loss = history.get("val_loss", [])
        if not epochs or len(accuracy) != len(epochs) or len(loss) != len(epochs):
            raise ValueError(f"{MODEL_LABELS[model_id]} has inconsistent validation history.")

        color = MODEL_COLORS[model_id]
        axes[0].plot(epochs, accuracy, marker="o", color=color, label=MODEL_LABELS[model_id])
        axes[1].plot(epochs, loss, marker="o", color=color, label=MODEL_LABELS[model_id])
        for axis, values, formatter, offset in [
            (axes[0], accuracy, lambda value: f"{value:.1f}%", label_offset),
            (axes[1], loss, lambda value: f"{value:.4f}", (8, 8)),
        ]:
            axis.annotate(
                formatter(values[-1]),
                (epochs[-1], values[-1]),
                textcoords="offset points",
                xytext=offset,
                color=color,
                fontweight="bold",
                fontsize=8,
            )

    axes[0].set(title="Validation Accuracy by Epoch", xlabel="Epoch", ylabel="Accuracy (%)")
    axes[0].set_ylim(85, 101)
    axes[1].set(title="Validation Loss by Epoch", xlabel="Epoch", ylabel="Loss")
    for axis in axes:
        axis.legend(title="Model")
        axis.grid(axis="y", linestyle=":", alpha=0.4)
    fig.suptitle("Three-Model Validation Accuracy and Loss Comparison", fontweight="bold")
    save_fig(fig, "model_comparison_accuracy_loss.png")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    models, classes = load_evaluation()
    for model_id in MODEL_LABELS:
        generate_model_charts(models[model_id], model_id, classes)
    generate_comparison_chart(models)
    generate_accuracy_loss_comparison(models)
    print(f"Generated labeled model metric charts in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
