#!/usr/bin/env python3
"""Run fresh five-fold cross-validation and save performance/CI tables."""

import argparse
import csv
import json
import os
import shutil
import tempfile

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import train as training
from generate_paper_tables import render_table


MODEL_IDS = ("efficientnetv2_b2", "mobilenet_v2", "baseline_cnn")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("AGROVISION_OUTPUT_DIR", BASE_DIR)
OUTPUT_DIR = os.path.join(RESULTS_DIR, "metric_graphs")


def metrics_from_confusion(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) != 0,
    )
    total = int(matrix.sum())
    weighted_precision = float(np.average(precision, weights=support))
    weighted_recall = float(np.average(recall, weights=support))
    weighted_f1 = float(np.average(f1, weights=support))
    return {
        "accuracy": float(true_positive.sum() / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "samples": total,
    }


def bootstrap_metric_intervals(confusion_matrix, samples=10000, seed=42):
    matrix = np.asarray(confusion_matrix, dtype=np.int64)
    total = int(matrix.sum())
    class_count = matrix.shape[0]
    rng = np.random.default_rng(seed)
    bootstrap_matrices = rng.multinomial(
        total,
        matrix.ravel() / total,
        size=samples,
    ).reshape(samples, class_count, class_count)

    true_positive = np.diagonal(bootstrap_matrices, axis1=1, axis2=2)
    support = bootstrap_matrices.sum(axis=2)
    predicted = bootstrap_matrices.sum(axis=1)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=support != 0,
    )
    f1 = np.divide(
        2 * true_positive,
        support + predicted,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=(support + predicted) != 0,
    )
    accuracy = true_positive.sum(axis=1) / total
    macro_precision = precision.mean(axis=1)
    macro_recall = recall.mean(axis=1)
    macro_f1 = f1.mean(axis=1)
    weighted_precision = (precision * support).sum(axis=1) / total
    weighted_recall = (recall * support).sum(axis=1) / total
    weighted_f1 = (f1 * support).sum(axis=1) / total
    quantiles = [0.025, 0.975]

    intervals = {
        key: np.quantile(values, quantiles).tolist()
        for key, values in {
            "accuracy": accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
        }.items()
    }
    intervals["per_class"] = {
        metric: np.quantile(values, quantiles, axis=0).T.tolist()
        for metric, values in {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }.items()
    }
    return intervals


def create_loaders(train_samples, validation_samples, batch_size, num_workers):
    train_dataset = training.ProduceDataset(
        train_samples,
        transform=training.train_transforms,
    )
    validation_dataset = training.ProduceDataset(
        validation_samples,
        transform=training.val_transforms,
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": training.device.type == "cuda",
        "persistent_workers": num_workers > 0,
        "worker_init_fn": training.initialize_data_worker,
    }
    if num_workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        **loader_options,
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    targets = [target for _, target in train_samples]
    counts = np.bincount(targets, minlength=len(training.CANONICAL_CLASSES))
    weights = 1.0 / (counts.astype(np.float32) + 1e-5)
    weights = weights / weights.sum() * len(training.CANONICAL_CLASSES)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=training.device)
    return train_loader, validation_loader, class_weights


def run_cross_validation(args):
    if not args.dataset_root:
        raise ValueError("Pass --dataset-root or set AGROVISION_DATASET_ROOT.")
    if not args.models:
        raise ValueError("Select at least one model with --models.")
    if args.batch_size < 1 or args.epochs_warmup < 0 or args.epochs_finetune < 1:
        raise ValueError("Batch size must be positive, warmup non-negative, and fine-tune positive.")
    if args.num_workers < 0:
        raise ValueError("DataLoader worker count cannot be negative.")
    if args.bootstrap_samples < 1000:
        raise ValueError("Use at least 1,000 bootstrap samples for 95% confidence intervals.")

    model_ids = tuple(dict.fromkeys(args.models))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    training.BATCH_SIZE = args.batch_size
    training.EPOCHS_WARMUP = args.epochs_warmup
    training.EPOCHS_FINETUNE = args.epochs_finetune
    training.TOTAL_EPOCHS = args.epochs_warmup + args.epochs_finetune
    training.NUM_WORKERS = args.num_workers

    base_train_loader, _, _, base_validation_samples, dataset_summary = (
        training.load_combined_data(args.dataset_root)
    )
    all_samples = base_train_loader.dataset.samples + base_validation_samples
    targets = np.asarray([target for _, target in all_samples], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_predictions_count = np.zeros(len(all_samples), dtype=np.int8)

    fold_results = {model_id: [] for model_id in model_ids}
    out_of_fold_confusions = {
        model_id: np.zeros(
            (len(training.CANONICAL_CLASSES), len(training.CANONICAL_CLASSES)),
            dtype=np.int64,
        )
        for model_id in model_ids
    }

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(np.zeros(len(targets)), targets),
        start=1,
    ):
        fold_predictions_count[validation_indices] += 1
        train_samples = [all_samples[index] for index in train_indices]
        validation_samples = [all_samples[index] for index in validation_indices]
        train_loader, validation_loader, class_weights = create_loaders(
            train_samples,
            validation_samples,
            args.batch_size,
            args.num_workers,
        )
        print(
            f"\n===== Fold {fold_number}/5: "
            f"{len(train_samples)} train, {len(validation_samples)} validation ====="
        )

        for model_id in model_ids:
            training.set_seed(args.seed + fold_number)
            config = training.MODEL_CONFIGS[model_id]
            with tempfile.TemporaryDirectory(
                prefix=f"cv_{model_id}_fold_{fold_number}_",
                dir=OUTPUT_DIR,
            ) as checkpoint_dir:
                save_path = os.path.join(checkpoint_dir, f"{model_id}.pt")
                stats = training.train_single_model(
                    model=config["builder"](),
                    model_id=model_id,
                    model_name=config["name"],
                    save_path=save_path,
                    train_loader=train_loader,
                    val_loader=validation_loader,
                    class_weights=class_weights,
                    freeze_backbone=config["freeze_backbone"],
                    select_best_checkpoint=False,
                )

            confusion = np.asarray(stats["confusion_matrix"], dtype=np.int64)
            metrics = metrics_from_confusion(confusion)
            out_of_fold_confusions[model_id] += confusion
            fold_results[model_id].append({
                "fold": fold_number,
                "validation_samples": len(validation_samples),
                "metrics": metrics,
            })
            print(
                f"{config['name']}: accuracy={metrics['accuracy'] * 100:.2f}%, "
                f"macro F1={metrics['macro_f1']:.4f}, "
                f"weighted F1={metrics['weighted_f1']:.4f}"
            )

        del train_loader, validation_loader, class_weights
        if training.device.type == "cuda":
            torch.cuda.empty_cache()

    if not np.all(fold_predictions_count == 1):
        raise RuntimeError("Each deduplicated sample must appear in validation exactly once.")

    performance_rows = []
    confidence_rows = []
    model_results = {}
    metric_names = (
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_f1", "Macro F1"),
        ("weighted_precision", "Weighted precision"),
        ("weighted_recall", "Weighted recall"),
        ("weighted_f1", "Weighted F1"),
    )
    fold_csv_rows = []
    summary_csv_rows = []
    per_class_rows = []
    confusion_rows = []
    confidence_rows = []

    for model_id in model_ids:
        folds = fold_results[model_id]
        fold_metrics = [entry["metrics"] for entry in folds]
        summary = {}
        for key, label in metric_names:
            values = np.asarray([metrics[key] for metrics in fold_metrics])
            summary[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
        name = training.MODEL_CONFIGS[model_id]["name"]
        performance_rows.append([
            name,
            *(f"{summary[key]['mean'] * 100:.2f}% ± {summary[key]['std'] * 100:.2f}%"
              for key, _ in metric_names),
        ])

        confusion = out_of_fold_confusions[model_id]
        bootstrap = bootstrap_metric_intervals(
            confusion,
            samples=args.bootstrap_samples,
            seed=args.seed,
        )
        oof_metrics = metrics_from_confusion(confusion)
        for fold in folds:
            fold_csv_rows.append({
                "model": name,
                "fold": fold["fold"],
                "validation_samples": fold["validation_samples"],
                **{
                    key: fold["metrics"][key]
                    for key, _ in metric_names
                },
            })
        for key, label in metric_names:
            summary_csv_rows.append({
                "model": name,
                "metric": label,
                "fold_mean": summary[key]["mean"],
                "fold_std": summary[key]["std"],
                "pooled_oof": oof_metrics[key],
                "samples": oof_metrics["samples"],
            })
            confidence_rows.append([
                name,
                label,
                f"{oof_metrics[key] * 100:.2f}%",
                f"{bootstrap[key][0] * 100:.2f}% to {bootstrap[key][1] * 100:.2f}%",
                str(oof_metrics["samples"]),
            ])

        for class_index, class_name in enumerate(training.CANONICAL_CLASSES):
            class_metrics = {
                "precision": oof_metrics["per_class_precision"][class_index],
                "recall": oof_metrics["per_class_recall"][class_index],
                "f1": oof_metrics["per_class_f1"][class_index],
            }
            per_class_rows.append([
                name,
                class_name,
                f"{class_metrics['precision']:.4f}",
                f"{class_metrics['recall']:.4f}",
                f"{class_metrics['f1']:.4f}",
                str(int(confusion[class_index].sum())),
            ])
            for metric, value in class_metrics.items():
                confidence_rows.append([
                    name,
                    f"{class_name} {metric}",
                    f"{value * 100:.2f}%",
                    f"{bootstrap['per_class'][metric][class_index][0] * 100:.2f}% to "
                    f"{bootstrap['per_class'][metric][class_index][1] * 100:.2f}%",
                    str(int(confusion[class_index].sum())),
                ])
            confusion_rows.append([
                name,
                class_name,
                *(int(value) for value in confusion[class_index]),
            ])

        model_results[model_id] = {
            "name": name,
            "folds": folds,
            "mean_std": summary,
            "out_of_fold_confusion_matrix": confusion.tolist(),
            "out_of_fold_metrics": oof_metrics,
            "bootstrap_95_ci": bootstrap,
        }

    render_table(
        "Five-Fold Cross-Validation Performance (mean ± standard deviation)",
        ["Model", *(label for _, label in metric_names)],
        performance_rows,
        "five_fold_cv_performance.png",
    )
    render_table(
        "Five-Fold Out-of-Fold Metrics with 95% Bootstrap Confidence Intervals",
        ["Model", "Metric", "OOF score", "95% Bootstrap CI", "Samples"],
        confidence_rows,
        "five_fold_oof_bootstrap_ci.png",
    )
    render_table(
        "Five-Fold Pooled Out-of-Fold Per-Class Metrics",
        ["Model", "Class", "Precision", "Recall", "F1-score", "Support"],
        per_class_rows,
        "five_fold_oof_per_class_metrics.png",
    )
    render_table(
        "Five-Fold Pooled Out-of-Fold Confusion Matrices",
        ["Model", "True class", *(f"Predicted {name}" for name in training.CANONICAL_CLASSES)],
        confusion_rows,
        "five_fold_oof_confusion_matrix.png",
    )

    results = {
        "folds": 5,
        "evaluated_models": list(model_ids),
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "dataset_summary": {
            "dataset_name": dataset_summary["dataset_name"],
            "total_images": len(all_samples),
            "class_distribution": dataset_summary["class_distribution"],
            "cross_class_conflict_hashes": dataset_summary["cross_class_conflict_hashes"],
            "cross_class_conflict_images_excluded": dataset_summary[
                "cross_class_conflict_images_excluded"
            ],
            "same_class_duplicate_images_removed": dataset_summary[
                "same_class_duplicate_images_removed"
            ],
        },
        "models": model_results,
    }
    results_path = os.path.join(RESULTS_DIR, "five_fold_cv_results.json")
    with open(results_path, "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
    csv_outputs = (
        (
            "five_fold_cv_fold_metrics.csv",
            ["model", "fold", "validation_samples", *(key for key, _ in metric_names)],
            fold_csv_rows,
        ),
        (
            "five_fold_cv_summary.csv",
            ["model", "metric", "fold_mean", "fold_std", "pooled_oof", "samples"],
            summary_csv_rows,
        ),
        (
            "five_fold_oof_per_class_metrics.csv",
            ["model", "class", "precision", "recall", "f1", "support"],
            [
                {
                    "model": row[0],
                    "class": row[1],
                    "precision": row[2],
                    "recall": row[3],
                    "f1": row[4],
                    "support": row[5],
                }
                for row in per_class_rows
            ],
        ),
        (
            "five_fold_oof_confusion_matrix.csv",
            ["model", "true_class", *(f"predicted_{name}" for name in training.CANONICAL_CLASSES)],
            [
                {
                    "model": row[0],
                    "true_class": row[1],
                    **{
                        f"predicted_{class_name}": row[index + 2]
                        for index, class_name in enumerate(training.CANONICAL_CLASSES)
                    },
                }
                for row in confusion_rows
            ],
        ),
    )
    for filename, fieldnames, rows in csv_outputs:
        with open(os.path.join(RESULTS_DIR, filename), "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"\nFive-fold results saved to {results_path}")
    print(f"Five-fold CSV tables and PNG tables saved to {RESULTS_DIR} and {OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Train selected models independently across five stratified folds."
    )
    parser.add_argument(
        "--dataset-root",
        default=os.environ.get("AGROVISION_DATASET_ROOT"),
        help="Folder containing Ripen, Unripen, and Defective subfolders.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-warmup", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=training.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_IDS,
        default=MODEL_IDS,
        help="Model IDs to evaluate; defaults to all three model architectures.",
    )
    run_cross_validation(parser.parse_args())


if __name__ == "__main__":
    main()
