#!/usr/bin/env python3
"""
AgroVision Confidence Interval Calculator
Computes statistical confidence intervals for:
  1. Proportion / Classification Accuracies (Wilson Score, Agresti-Coull, Wald Normal Approximation)
  2. Per-class metrics (Recall / Precision)
  3. Continuous measurements (Mean, Standard Error, Student's t / Normal CI)
  4. Project model benchmarks loaded automatically from models_comparison.json
"""

import os
import sys
import json
import math
import argparse

Z_VALUES = {
    0.90: 1.64485362695,
    0.95: 1.95996398454,
    0.98: 2.32634787404,
    0.99: 2.57582930355,
    0.999: 3.29052673149
}

def get_z(confidence=0.95):
    if confidence in Z_VALUES:
        return Z_VALUES[confidence]
    # Approximation for arbitrary confidence levels
    # Using Beasley-Springer-Moro or simple lookup
    alpha = 1.0 - confidence
    # Standard normal quantile rational approximation
    # Abramowitz and Stegun formula 26.2.23
    p = 1.0 - alpha / 2.0
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308
    z = t - ((c2 * t + c1) * t + c0) / (((d3 * t + d2) * t + d1) * t + 1.0)
    return z

def wilson_score_ci(k, n, confidence=0.95):
    """
    Wilson Score Interval for binomial proportions.
    Preferred in machine learning & medical benchmarks, especially for
    extreme proportions (near 0% or 100%) and small-to-moderate sample sizes.
    """
    if n <= 0:
        return (0.0, 0.0)
    z = get_z(confidence)
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    margin = (z * math.sqrt(p * (1.0 - p) / n + (z**2) / (4.0 * n**2))) / denom
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return lower, upper

def agresti_coull_ci(k, n, confidence=0.95):
    """
    Agresti-Coull interval (adjusted Wald / 'add-4' method).
    """
    if n <= 0:
        return (0.0, 0.0)
    z = get_z(confidence)
    n_tilde = n + z**2
    p_tilde = (k + (z**2) / 2.0) / n_tilde
    se = math.sqrt(p_tilde * (1.0 - p_tilde) / n_tilde)
    lower = max(0.0, p_tilde - z * se)
    upper = min(1.0, p_tilde + z * se)
    return lower, upper

def wald_ci(k, n, confidence=0.95):
    """
    Standard Wald normal approximation interval: p +/- z * sqrt(p(1-p)/n).
    Note: Degenerates to [1.0, 1.0] when p=1.0 or [0.0, 0.0] when p=0.0.
    """
    if n <= 0:
        return (0.0, 0.0)
    z = get_z(confidence)
    p = k / n
    se = math.sqrt(p * (1.0 - p) / n)
    lower = max(0.0, p - z * se)
    upper = min(1.0, p + z * se)
    return lower, upper

def mean_confidence_interval(data, confidence=0.95):
    """
    Computes Confidence Interval for the mean of continuous data.
    """
    n = len(data)
    if n < 2:
        return (data[0], data[0]) if n == 1 else (0.0, 0.0)
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / (n - 1)
    std_err = math.sqrt(variance / n)
    z = get_z(confidence)
    return lower_bound(mean - z * std_err, mean + z * std_err, mean, std_err)

def lower_bound(low, high, mean, std_err):
    return {
        "mean": mean,
        "std_err": std_err,
        "ci_lower": low,
        "ci_upper": high,
        "margin_of_error": high - mean
    }

def print_project_model_ci(confidence=0.95):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "models_comparison.json")
    
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    models = data.get("models", {})
    dataset_summary = data.get("dataset_summary", {})
    val_size = dataset_summary.get("val_size")
    classes = data.get("classes", [])
    if not val_size or not classes:
        raise ValueError("Current evaluation must include validation size and class labels.")
    conf_pct = int(confidence * 100)

    print("=" * 86)
    print(f"       AGROVISION MODELS {conf_pct}% STATISTICAL CONFIDENCE INTERVAL BENCHMARK")
    print(f"       Validation Split Size: N = {val_size} stratified photographic samples")
    print("=" * 86)

    print(f"\n1. OVERALL ACCURACY ({conf_pct}% CI):")
    print("-" * 86)
    print(f"{'Model Name':<26} | {'Correct':<8} | {'Acc (%)':<8} | {'Wilson Score CI':<20} | {'Agresti-Coull CI':<18}")
    print("-" * 86)

    for key, info in models.items():
        name = info.get("name", key)
        cm = info.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]])
        correct = sum(cm[i][i] for i in range(len(cm)))
        acc = (correct / val_size) * 100

        w_low, w_high = wilson_score_ci(correct, val_size, confidence)
        ac_low, ac_high = agresti_coull_ci(correct, val_size, confidence)

        w_str = f"[{w_low*100:.2f}%, {w_high*100:.2f}%]"
        ac_str = f"[{ac_low*100:.2f}%, {ac_high*100:.2f}%]"
        print(f"{name:<26} | {correct:<3}/{val_size:<4} | {acc:>6.2f}% | {w_str:<20} | {ac_str:<18}")

    print("-" * 86)

    print(f"\n2. PER-CLASS RECALL / ACCURACY ({conf_pct}% Wilson Score CI):")
    print("-" * 86)
    print(f"{'Model':<24} | {'Class':<12} | {'Correct/Total':<13} | {'Recall':<8} | {f'{conf_pct}% Wilson CI':<20}")
    print("-" * 86)

    for key, info in models.items():
        name = info.get("name", key)
        cm = info.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]])
        for idx, cls_name in enumerate(classes):
            cls_total = sum(cm[idx])
            cls_correct = cm[idx][idx]
            rec = (cls_correct / cls_total) * 100 if cls_total > 0 else 0
            w_l, w_u = wilson_score_ci(cls_correct, cls_total, confidence)
            w_str = f"[{w_l*100:.2f}%, {w_u*100:.2f}%]"
            print(f"{name:<24} | {cls_name:<12} | {cls_correct:>3}/{cls_total:<9} | {rec:>6.1f}% | {w_str:<20}")
        print("-" * 86)

    print("\nStatistical Note:")
    print("  - Wilson Score Interval is mathematically robust for proportions near 100%,")
    print("    avoiding the degenerate zero-width error of the standard Wald normal approximation.")
    print("=" * 86)

def cm_to_arrays(cm):
    y_true, y_pred = [], []
    for i in range(len(cm)):
        for j in range(len(cm[i])):
            count = cm[i][j]
            y_true.extend([i] * count)
            y_pred.extend([j] * count)
    return y_true, y_pred

def bootstrap_f1_ci(y_true, y_pred, num_classes=3, confidence=0.95, n_bootstraps=10000, seed=42):
    """
    Computes non-parametric empirical bootstrap confidence intervals (default 95%)
    for Macro F1, Weighted F1, and per-class F1-scores.
    """
    try:
        import numpy as np
    except ImportError:
        return None

    np.random.seed(seed)
    yt = np.array(y_true)
    yp = np.array(y_pred)
    n = len(yt)
    if n == 0:
        return None

    indices = np.random.randint(0, n, size=(n_bootstraps, n))
    yt_b = yt[indices]
    yp_b = yp[indices]

    class_f1s = np.zeros((num_classes, n_bootstraps))
    for c in range(num_classes):
        tp = np.sum((yt_b == c) & (yp_b == c), axis=1)
        fp = np.sum((yt_b != c) & (yp_b == c), axis=1)
        fn = np.sum((yt_b == c) & (yp_b != c), axis=1)
        denom = 2 * tp + fp + fn
        class_f1s[c] = np.where(denom > 0, 2.0 * tp / denom, 0.0)

    macro_f1s = np.mean(class_f1s, axis=0)

    supports = np.array([np.sum(yt_b == c, axis=1) for c in range(num_classes)])
    total_supp = np.sum(supports, axis=0)
    weighted_f1s = np.sum(class_f1s * supports, axis=0) / total_supp

    alpha = (1.0 - confidence) / 2.0
    low_pct = alpha * 100.0
    high_pct = (1.0 - alpha) * 100.0

    return {
        "macro_mean": float(np.mean(macro_f1s)),
        "macro_ci": (float(np.percentile(macro_f1s, low_pct)), float(np.percentile(macro_f1s, high_pct))),
        "weighted_mean": float(np.mean(weighted_f1s)),
        "weighted_ci": (float(np.percentile(weighted_f1s, low_pct)), float(np.percentile(weighted_f1s, high_pct))),
        "classes": {
            c: {
                "mean": float(np.mean(class_f1s[c])),
                "ci": (float(np.percentile(class_f1s[c], low_pct)), float(np.percentile(class_f1s[c], high_pct)))
            } for c in range(num_classes)
        }
    }

def binary_f1_ci(tp, fp, fn, confidence=0.95, n_bootstraps=10000, seed=42):
    """
    Computes 95% Bootstrap CI for binary classification F1 given TP, FP, FN.
    """
    try:
        import numpy as np
    except ImportError:
        # Fallback simple harmonic mean
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        return f1, (f1, f1)

    np.random.seed(seed)
    y_true = np.array([1] * tp + [0] * fp + [1] * fn)
    y_pred = np.array([1] * tp + [1] * fp + [0] * fn)
    n = len(y_true)
    actual_f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    if n == 0:
        return 0.0, (0.0, 0.0)

    indices = np.random.randint(0, n, size=(n_bootstraps, n))
    yt_b = y_true[indices]
    yp_b = y_pred[indices]

    tp_b = np.sum((yt_b == 1) & (yp_b == 1), axis=1)
    fp_b = np.sum((yt_b == 0) & (yp_b == 1), axis=1)
    fn_b = np.sum((yt_b == 1) & (yp_b == 0), axis=1)
    denom = 2 * tp_b + fp_b + fn_b
    f1s = np.where(denom > 0, 2.0 * tp_b / denom, 0.0)

    alpha = (1.0 - confidence) / 2.0
    low = np.percentile(f1s, alpha * 100.0)
    high = np.percentile(f1s, (1.0 - alpha) * 100.0)
    return actual_f1, (float(low), float(high))

def print_project_f1_ci(confidence=0.95):
    """Prints 95% F1-score Confidence Intervals for both Validation split and K-Fold CV."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "models_comparison.json")
    kfold_path = os.path.join(base_dir, "kfold_cross_validation_results.json")
    conf_pct = int(confidence * 100)

    print("=" * 88)
    print(f"       AGROVISION MODELS {conf_pct}% F1-SCORE STATISTICAL CONFIDENCE INTERVALS")
    print(f"       Methodology: Empirical Non-Parametric Bootstrap (B=10,000 resamples)")
    print("=" * 88)

    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        models = data.get("models", {})
        dataset_summary = data.get("dataset_summary", {})
        val_size = dataset_summary.get("val_size")
        classes = data.get("classes", [])
        if not val_size or not classes:
            raise ValueError("Current evaluation must include validation size and class labels.")

        print(f"\n1. VALIDATION SPLIT (N = {val_size}) OVERALL F1-SCORE ({conf_pct}% BOOTSTRAP CI):")
        print("-" * 88)
        print(f"{'Model Name':<25} | {'Macro F1':<10} | {f'{conf_pct}% Macro F1 CI':<22} | {'Weighted F1':<11} | {f'{conf_pct}% Weighted CI'}")
        print("-" * 88)

        for key, info in models.items():
            name = info.get("name", key)
            cm = info.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]])
            yt, yp = cm_to_arrays(cm)
            b_res = bootstrap_f1_ci(yt, yp, num_classes=len(classes), confidence=confidence)
            if b_res:
                m_f1 = b_res["macro_mean"]
                m_ci = f"[{b_res['macro_ci'][0]:.4f}, {b_res['macro_ci'][1]:.4f}]"
                w_f1 = b_res["weighted_mean"]
                w_ci = f"[{b_res['weighted_ci'][0]:.4f}, {b_res['weighted_ci'][1]:.4f}]"
                print(f"{name:<25} | {m_f1:>8.4f}   | {m_ci:<22} | {w_f1:>9.4f}   | {w_ci}")
        print("-" * 88)

        print(f"\n2. VALIDATION SPLIT (N = {val_size}) PER-CLASS F1-SCORE ({conf_pct}% BOOTSTRAP CI):")
        print("-" * 88)
        print(f"{'Model':<24} | {'Class':<12} | {'F1-Score':<10} | {f'{conf_pct}% Bootstrap F1 CI':<25}")
        print("-" * 88)

        for key, info in models.items():
            name = info.get("name", key)
            cm = info.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]])
            yt, yp = cm_to_arrays(cm)
            b_res = bootstrap_f1_ci(yt, yp, num_classes=len(classes), confidence=confidence)
            if b_res:
                for idx, cls_name in enumerate(classes):
                    c_f1 = b_res["classes"][idx]["mean"]
                    c_ci = f"[{b_res['classes'][idx]['ci'][0]:.4f}, {b_res['classes'][idx]['ci'][1]:.4f}]"
                    print(f"{name:<24} | {cls_name:<12} | {c_f1:>8.4f}   | {c_ci:<25}")
                print("-" * 88)

    # Do not reuse cross-validation results from a different dataset or label set.
    if os.path.exists(kfold_path):
        with open(kfold_path, 'r', encoding='utf-8') as f:
            kdata = json.load(f)

        if (
            kdata.get("classes") == classes
            and kdata.get("total_dataset_size") == dataset_summary.get("total_images")
        ):
            print(f"\n3. STRATIFIED {kdata.get('k_folds')} FOLD CROSS-VALIDATION F1 STABILITY ({conf_pct}% STUDENT'S t CI):")
            print("-" * 88)
            print(f"{'Model Name':<25} | {'Mean Macro F1':<13} | {'Std Dev':<10} | {'Std Error':<10} | {f'{conf_pct}% Student CI'}")
            print("-" * 88)

            eval_models = kdata.get("eval_models", {})
            for key, m_info in eval_models.items():
                name = m_info.get("model_name", key)
                stats = m_info.get("statistics", {}).get("macro_f1", {})
                mean_f1 = stats.get("mean", 0.0)
                std_f1 = stats.get("std", 0.0)
                se_f1 = stats.get("std_error", 0.0)
                ci_str = f"[{stats.get('ci_lower', 0.0):.4f}, {stats.get('ci_upper', 0.0):.4f}]"
                print(f"{name:<25} | {mean_f1:>11.4f}   | +/-{std_f1:<7.4f} | +/-{se_f1:<7.4f} | {ci_str}")
            print("-" * 88)
        else:
            print("\nCross-validation results are omitted because they do not match the current dataset and labels.")

    print("\nStatistical Methodology:")
    print("  - Macro/Weighted F1 Confidence Intervals are computed via non-parametric empirical")
    print("    bootstrap (B = 10,000 resamples), the gold standard in statistical machine learning.")
    print("  - K-fold Cross Validation intervals use Student's t-distribution with df = K - 1 (K = 5).")
    print("=" * 88)
    export_results_to_json(confidence)

def export_results_to_json(confidence=0.95):
    """Exports structured confidence interval benchmark results to confidence_intervals_results.json."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "models_comparison.json")
    kfold_path = os.path.join(base_dir, "kfold_cross_validation_results.json")
    
    if not os.path.exists(json_path):
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    models = data.get("models", {})
    dataset_summary = data.get("dataset_summary", {})
    val_size = dataset_summary.get("val_size")
    classes = data.get("classes", [])
    if not val_size or not classes:
        raise ValueError("Current evaluation must include validation size and class labels.")
    conf_pct = int(confidence * 100)

    val_results = {}
    for key, info in models.items():
        name = info.get("name", key)
        cm = info.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]])
        correct = sum(cm[i][i] for i in range(len(cm)))
        acc = (correct / val_size) * 100
        w_low, w_high = wilson_score_ci(correct, val_size, confidence)
        ac_low, ac_high = agresti_coull_ci(correct, val_size, confidence)
        wald_low, wald_high = wald_ci(correct, val_size, confidence)

        yt, yp = cm_to_arrays(cm)
        b_res = bootstrap_f1_ci(yt, yp, num_classes=len(classes), confidence=confidence)

        per_class_export = {}
        for idx, cls_name in enumerate(classes):
            cls_total = sum(cm[idx])
            cls_correct = cm[idx][idx]
            rec = cls_correct / cls_total if cls_total > 0 else 0.0
            rw_l, rw_u = wilson_score_ci(cls_correct, cls_total, confidence)
            per_class_export[cls_name] = {
                "f1": round(b_res["classes"][idx]["mean"], 4) if b_res else 0.0,
                "bootstrap_ci": [round(b_res["classes"][idx]["ci"][0], 4), round(b_res["classes"][idx]["ci"][1], 4)] if b_res else [0.0, 0.0],
                "recall": round(rec, 4),
                "wilson_recall_ci": [round(rw_l, 4), round(rw_u, 4)]
            }

        val_results[key] = {
            "name": name,
            "accuracy": {
                "correct": correct,
                "total": val_size,
                "accuracy_pct": round(acc, 2),
                "wilson_ci": [round(w_low, 4), round(w_high, 4)],
                "wilson_ci_pct": [f"{w_low*100:.2f}%", f"{w_high*100:.2f}%"],
                "agresti_coull_ci": [round(ac_low, 4), round(ac_high, 4)],
                "wald_ci": [round(wald_low, 4), round(wald_high, 4)]
            },
            "f1_scores": {
                "macro_f1": round(b_res["macro_mean"], 4) if b_res else 0.0,
                "macro_f1_bootstrap_ci": [round(b_res["macro_ci"][0], 4), round(b_res["macro_ci"][1], 4)] if b_res else [0.0, 0.0],
                "weighted_f1": round(b_res["weighted_mean"], 4) if b_res else 0.0,
                "weighted_f1_bootstrap_ci": [round(b_res["weighted_ci"][0], 4), round(b_res["weighted_ci"][1], 4)] if b_res else [0.0, 0.0],
                "per_class": per_class_export
            }
        }

    kfold_export = {}
    if os.path.exists(kfold_path):
        with open(kfold_path, 'r', encoding='utf-8') as f:
            kdata = json.load(f)
        if (
            kdata.get("classes") == classes
            and kdata.get("total_dataset_size") == dataset_summary.get("total_images")
        ):
            eval_models = kdata.get("eval_models", {})
            for key, m_info in eval_models.items():
                name = m_info.get("model_name", key)
                stats = m_info.get("statistics", {}).get("macro_f1", {})
                kfold_export[key] = {
                    "name": name,
                    "macro_f1_mean": stats.get("mean", 0.0),
                    "std_dev": stats.get("std", 0.0),
                    "std_error": stats.get("std_error", 0.0),
                    "student_t_95_ci": [stats.get("ci_lower", 0.0), stats.get("ci_upper", 0.0)],
                    "coefficient_of_variation_pct": stats.get("cv_pct", 0.0)
                }

    output_payload = {
        "title": "AgroVision Statistical Confidence Intervals Benchmark",
        "confidence_level": confidence,
        "confidence_percentage": f"{conf_pct}%",
        "dataset_summary": {
            "validation_split_n": val_size,
            "total_dataset_n": dataset_summary.get("total_images"),
            "classes": classes
        },
        "validation_split_results": val_results,
        "kfold_stability_results": kfold_export
    }

    root_dir = os.path.dirname(os.path.dirname(base_dir))
    targets = [
        os.path.join(base_dir, "confidence_intervals_results.json"),
        os.path.join(root_dir, "confidence_intervals_results.json")
    ]
    for target in targets:
        try:
            with open(target, 'w', encoding='utf-8') as f:
                json.dump(output_payload, f, indent=2)
            print(f"[Results Exported]: {target}")
        except Exception as e:
            pass

def main():
    parser = argparse.ArgumentParser(description="Calculate Statistical Confidence Intervals.")
    parser.add_argument("--k", type=int, help="Number of successes / correct predictions")
    parser.add_argument("--n", type=int, help="Total sample count")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence level (e.g. 0.95 for 95%%, 0.99 for 99%%)")
    parser.add_argument("--data", type=str, help="Comma-separated continuous numbers to compute mean CI")
    parser.add_argument("--f1", action="store_true", help="Calculate 95%% Confidence Intervals for F1-scores")
    parser.add_argument("--tp", type=int, help="True Positives for custom binary F1 CI")
    parser.add_argument("--fp", type=int, help="False Positives for custom binary F1 CI")
    parser.add_argument("--fn", type=int, help="False Negatives for custom binary F1 CI")
    
    args = parser.parse_args()

    if args.f1:
        print_project_f1_ci(args.confidence)
    elif args.tp is not None and args.fp is not None and args.fn is not None:
        actual_f1, (ci_low, ci_high) = binary_f1_ci(args.tp, args.fp, args.fn, args.confidence)
        conf_pct = args.confidence * 100
        precision = args.tp / (args.tp + args.fp) if (args.tp + args.fp) > 0 else 0.0
        recall = args.tp / (args.tp + args.fn) if (args.tp + args.fn) > 0 else 0.0
        print("=" * 65)
        print(f" Binary F1 Confidence Interval (TP={args.tp}, FP={args.fp}, FN={args.fn}, Conf={conf_pct:.1f}%)")
        print("=" * 65)
        print(f"Precision                 : {precision:.4f} ({precision*100:.2f}%)")
        print(f"Recall (Sensitivity)      : {recall:.4f} ({recall*100:.2f}%)")
        print(f"Point-Estimate F1-Score   : {actual_f1:.4f}")
        print(f"{conf_pct:.1f}% Bootstrap F1 CI   : [{ci_low:.4f}, {ci_high:.4f}]")
        print("=" * 65)
    elif args.k is not None and args.n is not None:
        k = args.k
        n = args.n
        conf = args.confidence
        p = k / n
        w_low, w_high = wilson_score_ci(k, n, conf)
        ac_low, ac_high = agresti_coull_ci(k, n, conf)
        wald_low, wald_high = wald_ci(k, n, conf)
        print("=" * 65)
        print(f" Confidence Interval Calculation (k={k}, n={n}, Confidence={conf*100:.1f}%)")
        print("=" * 65)
        print(f"Sample Proportion (p-hat) : {k}/{n} = {p:.4f} ({p*100:.2f}%)")
        print(f"Wilson Score Interval     : [{w_low*100:.2f}%, {w_high*100:.2f}%]  (Recommended)")
        print(f"Agresti-Coull Interval    : [{ac_low*100:.2f}%, {ac_high*100:.2f}%]")
        print(f"Wald (Normal Approx)      : [{wald_low*100:.2f}%, {wald_high*100:.2f}%]")
        print("=" * 65)
    elif args.data:
        vals = [float(x.strip()) for x in args.data.split(",") if x.strip()]
        res = mean_confidence_interval(vals, args.confidence)
        print("=" * 65)
        print(f" Mean Confidence Interval (N={len(vals)}, Confidence={args.confidence*100:.1f}%)")
        print("=" * 65)
        print(f"Sample Mean               : {res['mean']:.4f}")
        print(f"Standard Error (SE)       : {res['std_err']:.4f}")
        print(f"Margin of Error (+/-)     : {res['margin_of_error']:.4f}")
        print(f"Confidence Interval       : [{res['ci_lower']:.4f}, {res['ci_upper']:.4f}]")
        print("=" * 65)
    else:
        # Run project models comparison by default
        print_project_model_ci(args.confidence)

if __name__ == "__main__":
    main()
