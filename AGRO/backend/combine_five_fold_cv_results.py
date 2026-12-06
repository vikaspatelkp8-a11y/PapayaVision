#!/usr/bin/env python3
"""Combine compatible per-model five-fold results and regenerate comparison tables."""

import csv
import json
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RERUN_DIR = os.path.join(BASE_DIR, "five_fold_models_rerun")
OUTPUT_DIR = os.path.join(BASE_DIR, "metric_graphs")
METRIC_NAMES = (
    ("accuracy", "Accuracy"),
    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro recall"),
    ("macro_f1", "Macro F1"),
    ("weighted_precision", "Weighted precision"),
    ("weighted_recall", "Weighted recall"),
    ("weighted_f1", "Weighted F1"),
)
CLASS_METRICS = (
    ("precision", "per_class_precision"),
    ("recall", "per_class_recall"),
    ("f1", "per_class_f1"),
)

os.environ["AGROVISION_OUTPUT_DIR"] = BASE_DIR
from generate_paper_tables import render_table


def load_json(path):
    with open(path, "r", encoding="utf-8") as source:
        return json.load(source)


def save_csv(filename, fieldnames, rows):
    with open(os.path.join(BASE_DIR, filename), "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def combine_results():
    baseline = load_json(os.path.join(BASE_DIR, "five_fold_cv_results.json"))
    rerun = load_json(os.path.join(RERUN_DIR, "five_fold_cv_results.json"))

    if baseline.get("folds") != 5 or rerun.get("folds") != 5:
        raise ValueError("Both input results must contain five folds.")
    if baseline.get("seed") != rerun.get("seed"):
        raise ValueError("The Baseline CNN and rerun must use the same split seed.")
    if baseline.get("dataset_summary") != rerun.get("dataset_summary"):
        raise ValueError("The Baseline CNN and rerun dataset summaries do not match.")
    existing_models = set(baseline.get("evaluated_models", []))
    expected_models = {"baseline_cnn", "efficientnetv2_b2", "mobilenet_v2"}
    if existing_models not in ({"baseline_cnn"}, expected_models):
        raise ValueError("Expected Baseline CNN results, optionally already combined with both rerun models.")
    if set(rerun.get("evaluated_models", [])) != {"efficientnetv2_b2", "mobilenet_v2"}:
        raise ValueError("Expected the rerun file to contain EfficientNetV2-B2 and MobileNetV2.")

    combined = dict(baseline)
    combined["evaluated_models"] = [
        "baseline_cnn",
        "efficientnetv2_b2",
        "mobilenet_v2",
    ]
    combined["models"] = dict(baseline["models"])
    combined["models"].update(rerun["models"])

    expected_fold_sizes = None
    expected_total = int(combined["dataset_summary"]["total_images"])
    for model_id in combined["evaluated_models"]:
        model = combined["models"].get(model_id)
        if model is None or len(model.get("folds", [])) != 5:
            raise ValueError(f"{model_id} must have exactly five fold records.")
        if sum(sum(row) for row in model["out_of_fold_confusion_matrix"]) != expected_total:
            raise ValueError(f"{model_id} OOF confusion matrix has an unexpected sample count.")
        fold_sizes = [
            fold["validation_samples"]
            for fold in sorted(model["folds"], key=lambda item: item["fold"])
        ]
        if expected_fold_sizes is None:
            expected_fold_sizes = fold_sizes
        elif fold_sizes != expected_fold_sizes:
            raise ValueError("Model folds have different validation sizes.")

    combined_path = os.path.join(BASE_DIR, "five_fold_cv_results.json")
    with open(combined_path, "w", encoding="utf-8") as output:
        json.dump(combined, output, indent=2)
    return combined


def regenerate_tables(results):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    class_names = list(results["dataset_summary"]["class_distribution"])
    fold_rows = []
    summary_rows = []
    per_class_rows = []
    confusion_rows = []
    confidence_rows = []
    performance_rows = []

    for model_id in results["evaluated_models"]:
        model = results["models"][model_id]
        name = model["name"]
        metrics = model["out_of_fold_metrics"]
        confusion = model["out_of_fold_confusion_matrix"]
        bootstrap = model["bootstrap_95_ci"]
        summary = model["mean_std"]

        performance_rows.append([
            name,
            *(
                f"{summary[key]['mean'] * 100:.2f}% ± "
                f"{summary[key]['std'] * 100:.2f}%"
                for key, _ in METRIC_NAMES
            ),
        ])

        for fold in sorted(model["folds"], key=lambda item: item["fold"]):
            fold_rows.append({
                "model": name,
                "fold": fold["fold"],
                "validation_samples": fold["validation_samples"],
                **{
                    key: fold["metrics"][key]
                    for key, _ in METRIC_NAMES
                },
            })

        for key, label in METRIC_NAMES:
            summary_rows.append({
                "model": name,
                "metric": label,
                "fold_mean": summary[key]["mean"],
                "fold_std": summary[key]["std"],
                "pooled_oof": metrics[key],
                "samples": metrics["samples"],
            })
            interval = bootstrap[key]
            confidence_rows.append({
                "model": name,
                "metric": label,
                "oof_score": metrics[key],
                "ci_95_lower": interval[0],
                "ci_95_upper": interval[1],
                "samples": metrics["samples"],
            })

        for index, class_name in enumerate(class_names):
            support = int(sum(confusion[index]))
            per_class_rows.append({
                "model": name,
                "class": class_name,
                "precision": metrics["per_class_precision"][index],
                "recall": metrics["per_class_recall"][index],
                "f1": metrics["per_class_f1"][index],
                "support": support,
            })
            confusion_rows.append({
                "model": name,
                "true_class": class_name,
                **{
                    f"predicted_{predicted_class}": int(confusion[index][column])
                    for column, predicted_class in enumerate(class_names)
                },
            })
            for metric, score_key in CLASS_METRICS:
                interval = bootstrap["per_class"][metric][index]
                confidence_rows.append({
                    "model": name,
                    "metric": f"{class_name} {metric}",
                    "oof_score": metrics[score_key][index],
                    "ci_95_lower": interval[0],
                    "ci_95_upper": interval[1],
                    "samples": support,
                })

    save_csv(
        "five_fold_cv_fold_metrics.csv",
        ["model", "fold", "validation_samples", *(key for key, _ in METRIC_NAMES)],
        fold_rows,
    )
    save_csv(
        "five_fold_cv_summary.csv",
        ["model", "metric", "fold_mean", "fold_std", "pooled_oof", "samples"],
        summary_rows,
    )
    save_csv(
        "five_fold_oof_per_class_metrics.csv",
        ["model", "class", "precision", "recall", "f1", "support"],
        per_class_rows,
    )
    save_csv(
        "five_fold_oof_confusion_matrix.csv",
        ["model", "true_class", *(f"predicted_{name}" for name in class_names)],
        confusion_rows,
    )
    save_csv(
        "five_fold_oof_bootstrap_ci.csv",
        ["model", "metric", "oof_score", "ci_95_lower", "ci_95_upper", "samples"],
        confidence_rows,
    )

    render_table(
        "Five-Fold Cross-Validation Performance (fold mean ± standard deviation)",
        ["Model", *(label for _, label in METRIC_NAMES)],
        performance_rows,
        "five_fold_cv_performance.png",
    )
    render_table(
        "Five-Fold Out-of-Fold Metrics with 95% Bootstrap Confidence Intervals",
        ["Model", "Metric", "OOF score", "95% Bootstrap CI", "Samples"],
        [
            [
                row["model"],
                row["metric"],
                f"{row['oof_score'] * 100:.2f}%",
                f"{row['ci_95_lower'] * 100:.2f}% to {row['ci_95_upper'] * 100:.2f}%",
                str(row["samples"]),
            ]
            for row in confidence_rows
        ],
        "five_fold_oof_bootstrap_ci.png",
    )
    render_table(
        "Five-Fold Pooled Out-of-Fold Per-Class Metrics",
        ["Model", "Class", "Precision", "Recall", "F1-score", "Support"],
        [
            [
                row["model"],
                row["class"],
                f"{row['precision'] * 100:.2f}%",
                f"{row['recall'] * 100:.2f}%",
                f"{row['f1'] * 100:.2f}%",
                str(row["support"]),
            ]
            for row in per_class_rows
        ],
        "five_fold_oof_per_class_metrics.png",
    )
    render_table(
        "Five-Fold Pooled Out-of-Fold Confusion Matrices",
        ["Model", "True class", *(f"Predicted {name}" for name in class_names)],
        [
            [
                row["model"],
                row["true_class"],
                *(str(row[f"predicted_{name}"]) for name in class_names),
            ]
            for row in confusion_rows
        ],
        "five_fold_oof_confusion_matrix.png",
    )


def main():
    results = combine_results()
    regenerate_tables(results)
    print("Combined five-fold results and all-model metric tables regenerated.")


if __name__ == "__main__":
    main()
