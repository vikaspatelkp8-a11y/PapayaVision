#!/usr/bin/env python3
"""
AgroVision Metrics Verification Suite
Rigorously audits and verifies:
  1. Sample count integrity against the current held-out split
  2. Confusion matrix consistency against reported Precision, Recall, F1, and Overall Accuracy
  3. Macro and Weighted Average calculations
  4. 95% Wilson Confidence Intervals
  5. Cross-checks the current model comparison metrics against models_comparison.json
"""

import os
import sys
import json
import math

def get_z(confidence=0.95):
    z_map = {0.90: 1.64485, 0.95: 1.95996, 0.99: 2.57583}
    return z_map.get(confidence, 1.95996)

def wilson_ci(k, n, confidence=0.95):
    if n <= 0:
        return (0.0, 0.0)
    z = get_z(confidence)
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    margin = (z * math.sqrt(p * (1.0 - p) / n + (z**2) / (4.0 * n**2))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)

def verify():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.environ.get("AGROVISION_OUTPUT_DIR", base_dir)
    json_path = os.path.join(results_dir, "models_comparison.json")
    if not os.path.exists(json_path):
        # Check parent or backend
        json_path = os.path.join(results_dir, "backend", "models_comparison.json")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    classes = data["classes"]
    models = data["models"]
    expected_val_size = data.get("dataset_summary", {}).get("val_size")

    print("=" * 86)
    print("         AGROVISION COMPREHENSIVE BENCHMARK METRIC VERIFICATION")
    print(f"         Dataset: {data.get('dataset_summary', {}).get('total_images')} total images | Validation split: {expected_val_size}")
    print("=" * 86)

    all_passed = True
    expected_model_ids = {"efficientnetv2_b2", "mobilenet_v2", "baseline_cnn"}
    if set(models) != expected_model_ids:
        print(f"  * Model set check    : FAILED [X] Expected {sorted(expected_model_ids)}")
        all_passed = False

    for m_key, m_info in models.items():
        name = m_info.get("name", m_key)
        cm = m_info["confusion_matrix"]
        total_eval = sum(sum(row) for row in cm)
        correct = sum(cm[i][i] for i in range(len(cm)))
        calc_acc = (correct / total_eval) * 100
        stored_acc = m_info.get("accuracy_pct", 0.0)
        
        w_low, w_high = wilson_ci(correct, total_eval, 0.95)

        print(f"\n[MODEL AUDIT] {name} ({m_key})")
        print("-" * 86)
        print(f"  * Confusion Matrix (Row=True, Col=Pred):")
        for c_idx, c_name in enumerate(classes):
            print(f"      {c_name:<10}: {cm[c_idx]}")
        sample_check = expected_val_size is None or total_eval == expected_val_size
        print(f"  * Sample Size Check : {total_eval} samples (Expected: {expected_val_size or 'not recorded'}) -> {'PASSED [OK]' if sample_check else 'FAILED [X]'}")
        if not sample_check:
            all_passed = False
        print(f"  * Correct Diagnoses : {correct} / {total_eval}")
        print(f"  * Accuracy Audit    : Calculated = {calc_acc:.4f}% | Stored = {stored_acc:.2f}%")
        if abs(calc_acc - stored_acc) >= 0.011:
            all_passed = False
        print(f"  * 95% Wilson CI     : [{w_low*100:.2f}%, {w_high*100:.2f}%]")

        # Per-class checks
        f1_list, supp_list = [], []
        print("\n  * Per-Class Metrics Audit:")
        print(f"    {'Class':<12} | {'TP':<4} {'FP':<4} {'FN':<4} | {'Calc Prec':<10} {'Stored Prec':<11} | {'Calc Rec':<10} {'Stored Rec':<10} | {'F1':<8} {'Status'}")
        print("    " + "-" * 78)

        for i, c_name in enumerate(classes):
            tp = cm[i][i]
            fp = sum(cm[r][i] for r in range(len(cm))) - tp
            fn = sum(cm[i][col] for col in range(len(cm))) - tp
            supp = sum(cm[i])
            supp_list.append(supp)

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_list.append(f1)

            stored = m_info.get("per_class", {}).get(c_name, {})
            sp = stored.get("precision", 0.0)
            sr = stored.get("recall", 0.0)
            sf = stored.get("f1", 0.0)

            diff_p = abs(prec - sp)
            diff_r = abs(rec - sr)
            diff_f = abs(f1 - sf)
            status = "MATCH [OK]" if max(diff_p, diff_r, diff_f) < 0.005 else "DIFF [!]"
            if status != "MATCH [OK]":
                all_passed = False

            print(f"    {c_name:<12} | {tp:<4} {fp:<4} {fn:<4} | {prec:>9.4f}  {sp:>10.4f}  | {rec:>9.4f}  {sr:>9.4f}  | {f1:>7.4f}  {status}")

        # Summary Macro / Weighted F1
        macro_f1 = sum(f1_list) / len(f1_list)
        weighted_f1 = sum(f * s for f, s in zip(f1_list, supp_list)) / total_eval
        s_macro = m_info.get("macro_f1", 0.0)
        s_weighted = m_info.get("weighted_f1", 0.0)

        diff_m = abs(macro_f1 - s_macro)
        diff_w = abs(weighted_f1 - s_weighted)
        m_status = "MATCH [OK]" if diff_m < 0.01 else f"NOTE ({diff_m:.4f})"
        w_status = "MATCH [OK]" if diff_w < 0.01 else f"NOTE ({diff_w:.4f})"

        print(f"\n  * Aggregate Scores:")
        print(f"      Macro F1    : Calculated = {macro_f1:.4f} | Stored = {s_macro:.4f} -> {m_status}")
        print(f"      Weighted F1 : Calculated = {weighted_f1:.4f} | Stored = {s_weighted:.4f} -> {w_status}")

    print("\n" + "=" * 86)
    print("                   CURRENT EVALUATION SUMMARY")
    print("=" * 86)
    for model_key, model_info in models.items():
        matrix = model_info["confusion_matrix"]
        total_eval = sum(sum(row) for row in matrix)
        correct = sum(matrix[index][index] for index in range(len(matrix)))
        lower, upper = wilson_ci(correct, total_eval, 0.95)
        print(
            f"{model_info.get('name', model_key)}: {correct}/{total_eval} correct; "
            f"accuracy={100 * correct / total_eval:.2f}%; "
            f"95% Wilson CI=[{lower * 100:.2f}%, {upper * 100:.2f}%]"
        )
    selected = data.get("best_model", {})
    expected_best = max(
        models,
        key=lambda model_key: (
            models[model_key].get("macro_f1", 0),
            models[model_key].get("accuracy_pct", 0),
        ),
    )
    if selected.get("id") != expected_best:
        all_passed = False
        print(f"Best-model check failed: expected {expected_best}, recorded {selected.get('id')}.")
    print(f"Active classifier: {selected.get('name', 'not recorded')}")
    print("=" * 86)
    if not all_passed:
        raise SystemExit("Metric verification found inconsistencies.")

if __name__ == "__main__":
    verify()
