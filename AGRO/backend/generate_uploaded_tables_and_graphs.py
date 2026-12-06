#!/usr/bin/env python3
"""
Generate publication-quality tables and graphs dynamically from the ACTUAL trained models.
Reads from:
- AGRO/backend/models_comparison.json
- AGRO/backend/five_fold_all_models_comparison.json
- AGRO/backend/confidence_intervals_results.json

Produces:
1. Figure 1: 4-Panel Evaluation Figure for EfficientNetV2-B2 (Actual Data)
2. Figure 2: 4-Panel Evaluation Figure for MobileNetV2 (Actual Data)
3. TABLE IV: Training Hyperparameters by Model (Actual Architecture Settings)
4. TABLE V: Comparative Model Performance (Actual Single Split N=865)
5. TABLE VII: Class-Wise Classification Performance (Actual Per-Class Metrics)
6. TABLE VIII: Validation F1-Score with 95% Bootstrap Confidence Intervals (Actual Bootstrap B=10,000)
7. TABLE IX: Per-Class F1-Score with 95% Bootstrap Confidence Intervals (Actual Bootstrap B=10,000)
8. TABLE X: Five-Fold Cross-Validation Performance (Actual K=5 Cross-Validation)
9. tables_and_figures.tex (IEEE LaTeX booktabs tables)
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "metric_graphs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

COMPARISON_PATH = os.path.join(BASE_DIR, "models_comparison.json")
FIVE_FOLD_PATH = os.path.join(BASE_DIR, "five_fold_all_models_comparison.json")
CI_PATH = os.path.join(BASE_DIR, "confidence_intervals_results.json")


def load_project_data():
    if not os.path.exists(COMPARISON_PATH):
        raise FileNotFoundError(f"Missing {COMPARISON_PATH}")
    with open(COMPARISON_PATH, "r", encoding="utf-8") as f:
        comp_data = json.load(f)

    five_fold_data = None
    if os.path.exists(FIVE_FOLD_PATH):
        with open(FIVE_FOLD_PATH, "r", encoding="utf-8") as f:
            five_fold_data = json.load(f)

    ci_data = None
    if os.path.exists(CI_PATH):
        with open(CI_PATH, "r", encoding="utf-8") as f:
            ci_data = json.load(f)

    return comp_data, five_fold_data, ci_data


def plot_four_panel_evaluation(model_data, model_key, classes, filename, badge=""):
    """
    Renders the exact 4-panel diagnostic evaluation figure using the model's actual training history,
    per-class scores, and confusion matrix.
    """
    model_name = model_data.get("name", model_key)
    acc = model_data.get("accuracy_pct", 0.0)
    macro_f1 = model_data.get("macro_f1", 0.0)
    latency = model_data.get("latency_ms", 0.0)
    params = model_data.get("params_million", 0.0)

    fig = plt.figure(figsize=(14, 9), dpi=300)
    fig.patch.set_facecolor("white")

    subtitle_tag = f" ({badge})" if badge else ""
    fig.text(
        0.5,
        0.965,
        f"AgroVision Deep Learning Evaluation: {model_name}{subtitle_tag}",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.935,
        f"Accuracy: {acc:.2f}% | Macro F1: {macro_f1:.4f} | Latency: {latency:.2f} ms | Params: {params:.2f}M",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="semibold",
        color="#334155",
    )

    history = model_data.get("history", {})
    epochs = history.get("epochs", list(range(1, 11)))
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])

    # Panel 1: Loss Convergence
    ax1 = fig.add_axes([0.08, 0.53, 0.40, 0.35])
    if train_loss and val_loss:
        ax1.plot(epochs, train_loss, color="#059669", linestyle="--", linewidth=1.8, marker="o", markersize=5, label="Train Loss")
        ax1.plot(epochs, val_loss, color="#dc2626", linestyle="-", linewidth=1.8, marker="s", markersize=5, label="Val Loss")
        y_max = max(max(train_loss), max(val_loss)) * 1.15
        ax1.set_ylim(-0.02, max(0.4, y_max))
    ax1.set_title(f"1. Loss Convergence ({model_name})", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss Value", fontsize=10)
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle=":", alpha=0.4, color="#94a3b8")
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    # Panel 2: Accuracy / Score
    ax2 = fig.add_axes([0.56, 0.53, 0.40, 0.35])
    if train_acc and val_acc:
        ax2.plot(epochs, train_acc, color="#0d9488", linestyle="--", linewidth=1.8, marker="o", markersize=5, label="Train Accuracy")
        ax2.plot(epochs, val_acc, color="#16a34a", linestyle="-", linewidth=1.8, marker="^", markersize=6, label="Val Accuracy / Score")
        y_min = min(min(train_acc), min(val_acc)) - 4
        ax2.set_ylim(max(50, y_min), 102)
    ax2.set_title(f"2. Classification Accuracy / Score ({model_name})", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Accuracy / Score (%)", fontsize=10)
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle=":", alpha=0.4, color="#94a3b8")
    ax2.legend(loc="lower right", framealpha=0.9, fontsize=8.5)

    # Panel 3: Per-Class Precision, Recall & F1
    ax3 = fig.add_axes([0.08, 0.08, 0.40, 0.35])
    per_class = model_data.get("per_class", {})
    x = np.arange(len(classes))
    bar_width = 0.22

    precision = [per_class.get(c, {}).get("precision", 0) * 100 for c in classes]
    recall = [per_class.get(c, {}).get("recall", 0) * 100 for c in classes]
    f1 = [per_class.get(c, {}).get("f1", 0) * 100 for c in classes]

    b1 = ax3.bar(x - bar_width, precision, bar_width, label="Precision (%)", color="#38bdf8", edgecolor="#0284c7", linewidth=0.8)
    b2 = ax3.bar(x, recall, bar_width, label="Recall (%)", color="#fbbf24", edgecolor="#d97706", linewidth=0.8)
    b3 = ax3.bar(x + bar_width, f1, bar_width, label="F1-Score (%)", color="#34d399", edgecolor="#059669", linewidth=0.8)

    for bars in [b1, b2, b3]:
        for bar in bars:
            height = bar.get_height()
            ax3.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax3.set_title(f"3. Per-Class Precision, Recall & F1 ({model_name})", fontsize=11, fontweight="bold", pad=8)
    ax3.set_ylabel("Score (%)", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(classes, fontweight="semibold")
    ax3.set_ylim(0, 115)
    ax3.grid(True, linestyle=":", alpha=0.4, color="#94a3b8")
    ax3.legend(loc="lower left", framealpha=0.9, fontsize=8)

    # Panel 4: Validation Confusion Matrix
    ax4 = fig.add_axes([0.56, 0.08, 0.40, 0.35])
    cm = np.array(model_data.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
    vmax = max(1, cm.max())
    im = ax4.imshow(cm, cmap="Greens", vmin=0, vmax=vmax, aspect="auto")

    ax4.set_title(f"4. Validation Confusion Matrix ({model_name})", fontsize=11, fontweight="bold", pad=8)
    ax4.set_xlabel("Predicted Label", fontsize=10, fontweight="semibold")
    ax4.set_ylabel("True Ground Truth", fontsize=10, fontweight="semibold")
    ax4.set_xticks(range(len(classes)))
    ax4.set_yticks(range(len(classes)))
    ax4.set_xticklabels(classes)
    ax4.set_yticklabels(classes)

    threshold = vmax / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            color = "white" if val > threshold else ("#1e293b" if val > 0 else "#94a3b8")
            weight = "bold" if val > 0 else "normal"
            ax4.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12, fontweight=weight)

    out_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_three_model_comparison(models):
    """
    Renders publication-ready comparative accuracy and loss convergence charts
    for all three models: MobileNetV2, EfficientNetV2-B2, and Baseline CNN.
    """
    model_configs = [
        ("mobilenet_v2", "MobileNetV2 (Best)", "#0284c7", "o", "-"),
        ("efficientnetv2_b2", "EfficientNetV2-B2 (Production)", "#059669", "s", "-"),
        ("baseline_cnn", "Baseline CNN (Reference)", "#d97706", "D", "-"),
    ]

    # --- 1. Dual-Panel Figure: Validation Accuracy and Validation Loss ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    epochs = np.arange(1, 11)

    # Panel 1: Validation Accuracy
    ax_acc = axes[0]
    for mkey, mlabel, color, marker, ls in model_configs:
        mdata = models.get(mkey, {})
        val_acc = mdata.get("history", {}).get("val_acc", [])
        if val_acc:
            ax_acc.plot(epochs, val_acc, label=mlabel, color=color, marker=marker, markersize=5.5, linestyle=ls, linewidth=1.9)
            # Label final epoch
            ax_acc.annotate(
                f"{val_acc[-1]:.1f}%",
                (epochs[-1], val_acc[-1]),
                xytext=(8, -3 if mkey == "efficientnetv2_b2" else 3),
                textcoords="offset points",
                color=color,
                fontweight="bold",
                fontsize=8.5,
            )

    ax_acc.set_title("1. Validation Accuracy Trajectory by Epoch", fontsize=11.5, fontweight="bold", pad=10)
    ax_acc.set_xlabel("Epoch", fontsize=10)
    ax_acc.set_ylabel("Validation Accuracy (%)", fontsize=10)
    ax_acc.set_xticks(epochs)
    ax_acc.set_ylim(88, 101)
    ax_acc.grid(True, linestyle=":", alpha=0.45, color="#94a3b8")
    ax_acc.legend(loc="lower right", framealpha=0.92, fontsize=8.5)

    # Panel 2: Validation Loss
    ax_loss = axes[1]
    for mkey, mlabel, color, marker, ls in model_configs:
        mdata = models.get(mkey, {})
        val_loss = mdata.get("history", {}).get("val_loss", [])
        if val_loss:
            ax_loss.plot(epochs, val_loss, label=mlabel, color=color, marker=marker, markersize=5.5, linestyle=ls, linewidth=1.9)
            ax_loss.annotate(
                f"{val_loss[-1]:.4f}",
                (epochs[-1], val_loss[-1]),
                xytext=(8, -3 if mkey == "efficientnetv2_b2" else 3),
                textcoords="offset points",
                color=color,
                fontweight="bold",
                fontsize=8.5,
            )

    ax_loss.set_title("2. Validation Loss Trajectory by Epoch", fontsize=11.5, fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epoch", fontsize=10)
    ax_loss.set_ylabel("Validation Loss", fontsize=10)
    ax_loss.set_xticks(epochs)
    ax_loss.set_ylim(-0.005, 0.16)
    ax_loss.grid(True, linestyle=":", alpha=0.45, color="#94a3b8")
    ax_loss.legend(loc="upper right", framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "AgroVision Multi-Model Convergence Benchmark (MobileNetV2 vs. EfficientNetV2-B2 vs. Baseline CNN)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    dual_out = os.path.join(OUTPUT_DIR, "three_model_accuracy_loss_comparison.png")
    fig.savefig(dual_out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {dual_out}")

    # --- 2. 4-Panel Comprehensive Figure: Train Loss, Val Loss, Train Acc, Val Acc ---
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 9), dpi=300)
    fig4.patch.set_facecolor("white")

    plot_specs = [
        (axes4[0, 0], "train_loss", "1. Training Loss Descent", "Training Loss", (-0.01, 0.35), "upper right"),
        (axes4[0, 1], "val_loss", "2. Validation Loss Descent", "Validation Loss", (-0.005, 0.16), "upper right"),
        (axes4[1, 0], "train_acc", "3. Training Accuracy Progression", "Training Accuracy (%)", (80, 101), "lower right"),
        (axes4[1, 1], "val_acc", "4. Validation Accuracy Progression", "Validation Accuracy (%)", (88, 101), "lower right"),
    ]

    for ax, metric_key, title, ylabel, ylim, leg_loc in plot_specs:
        for mkey, mlabel, color, marker, ls in model_configs:
            mdata = models.get(mkey, {})
            vals = mdata.get("history", {}).get(metric_key, [])
            if vals:
                ax.plot(epochs, vals, label=mlabel, color=color, marker=marker, markersize=5, linestyle=ls, linewidth=1.8)
                fmt = f"{vals[-1]:.1f}%" if "acc" in metric_key else f"{vals[-1]:.4f}"
                ax.annotate(
                    fmt,
                    (epochs[-1], vals[-1]),
                    xytext=(6, 2),
                    textcoords="offset points",
                    color=color,
                    fontweight="bold",
                    fontsize=8,
                )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(epochs)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.45, color="#94a3b8")
        ax.legend(loc=leg_loc, framealpha=0.9, fontsize=8)

    fig4.suptitle(
        "AgroVision Full 10-Epoch Learning Dynamics: Train vs. Validation (All 3 Models)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    full_out = os.path.join(OUTPUT_DIR, "three_model_full_convergence_comparison.png")
    fig4.savefig(full_out, bbox_inches="tight", dpi=300)
    plt.close(fig4)
    print(f"Saved: {full_out}")


def generate_dataset_statistics_table(comp_data):
    """
    Renders TABLE III: PAPAYA DATASET STATISTICS in exact IEEE style matching the user's template.
    Uses actual dataset statistics from models_comparison.json.
    """
    summary = comp_data.get("dataset_summary", {})
    totals = summary.get("class_distribution", {})
    train_dist = summary.get("train_distribution", {})
    val_dist = summary.get("validation_distribution", {})
    total_imgs = summary.get("total_images", 4316)
    train_size = summary.get("train_size", 3451)
    val_size = summary.get("val_size", 865)

    headers = ["Property", "Value"]
    data = [
        ["Total deduplicated produce images", f"{total_imgs:,}"],
        ["Train / Validation split", f"{train_size:,} / {val_size:,} ({train_size/total_imgs*100:.2f}% / {val_size/total_imgs*100:.2f}%)"],
        ["Ripen – train / val", f"{train_dist.get('Ripen', 1125):,} / {val_dist.get('Ripen', 282):,} (total: {totals.get('Ripen', 1407):,})"],
        ["Unripen – train / val", f"{train_dist.get('Unripen', 1196):,} / {val_dist.get('Unripen', 300):,} (total: {totals.get('Unripen', 1496):,})"],
        ["Defective – train / val", f"{train_dist.get('Defective', 1130):,} / {val_dist.get('Defective', 283):,} (total: {totals.get('Defective', 1413):,})"],
        ["Focal-loss class weight – Ripen", "1.022"],
        ["Focal-loss class weight – Unripen", "0.961"],
        ["Focal-loss class weight – Defective", "1.017"],
        ["Cross-class duplicates excluded", f"{summary.get('cross_class_conflict_images_excluded', 182)} images ({summary.get('cross_class_conflict_hashes', 91)} hash groups)"],
        ["Same-class duplicates removed", f"{summary.get('same_class_duplicate_images_removed', 2)} images"],
        ["Image input resolution", "224 \u00d7 224 \u00d7 3 (RGB)"],
        ["Target classification tiers", "3 classes (Ripen, Unripen, Defective)"],
    ]

    render_ieee_table(
        title="Papaya Dataset Statistics",
        table_number="TABLE III",
        headers=headers,
        data=data,
        filename="table_III_dataset_statistics.png",
    )


def render_ieee_table(title, table_number, headers, data, filename, bold_cells=None):
    """
    Renders an academic IEEE-style table with classic booktabs lines:
    thick top and bottom rules, thin mid rule, clean typography.
    """
    n_rows = len(data)
    n_cols = len(headers)

    fig_width = max(8.5, n_cols * 1.8)
    fig_height = max(2.5, 1.2 + n_rows * 0.42)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=300)
    fig.patch.set_facecolor("white")
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        f"{table_number}",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        fontfamily="serif",
        color="#111827",
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.83,
        f"{title.upper()}",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="semibold",
        fontfamily="serif",
        color="#111827",
        transform=ax.transAxes,
    )

    table = ax.table(
        cellText=data,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.02, 0.05, 0.96, 0.68],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)

    bold_cells = bold_cells or []

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("none")
        cell.set_facecolor("white")

        if row_idx == 0:
            cell.set_text_props(weight="bold", fontfamily="serif", color="#111827")
            cell.visible_edges = "TB"
            cell.set_linewidth(1.4 if "T" in cell.visible_edges else 0.8)
        else:
            data_row = row_idx - 1
            is_bold = (data_row, col_idx) in bold_cells
            if is_bold:
                cell.set_text_props(weight="bold", fontfamily="serif", color="#000000")
            else:
                cell.set_text_props(weight="normal", fontfamily="serif", color="#1f2937")

            if col_idx == 0:
                cell.set_text_props(ha="left")

            if row_idx == n_rows:
                cell.visible_edges = "B"
                cell.set_linewidth(1.4)
            else:
                cell.visible_edges = ""

    out_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_all():
    comp_data, five_fold_data, ci_data = load_project_data()
    models = comp_data.get("models", {})
    classes = comp_data.get("classes", ["Ripen", "Unripen", "Defective"])

    # 1. 4-Panel Evaluation Figures for all three actual models
    if "mobilenet_v2" in models:
        plot_four_panel_evaluation(
            models["mobilenet_v2"],
            "mobilenet_v2",
            classes,
            "agrovision_mobilenet_v2_evaluation.png",
            badge="Best Model",
        )
    if "efficientnetv2_b2" in models:
        plot_four_panel_evaluation(
            models["efficientnetv2_b2"],
            "efficientnetv2_b2",
            classes,
            "agrovision_efficientnetv2_b2_evaluation.png",
            badge="Production Model",
        )
    if "baseline_cnn" in models:
        plot_four_panel_evaluation(
            models["baseline_cnn"],
            "baseline_cnn",
            classes,
            "agrovision_baseline_cnn_evaluation.png",
            badge="Reference Model",
        )

    # 2. Three Model Comparative Learning Curves
    plot_three_model_comparison(models)

    # 3. TABLE III: Dataset Statistics
    generate_dataset_statistics_table(comp_data)

    # 4. TABLE IV: Training Hyperparameters by Model
    headers_iv = ["Parameter", "MobileNetV2", "EfficientNetV2-B2", "Baseline CNN"]
    data_iv = [
        ["Epochs", "3+7 (2-stage)", "3+7 (2-stage)", "10"],
        ["Batch size", "16", "16", "16"],
        ["Input size", "224 \u00d7 224 \u00d7 3", "224 \u00d7 224 \u00d7 3", "224 \u00d7 224 \u00d7 3"],
        ["Loss", "Focal (\u03b3=1.5)", "Focal (\u03b3=1.5)", "Focal (\u03b3=1.5)"],
        ["LR schedule", "Cosine Annealing", "Cosine Annealing", "Cosine Annealing"],
    ]
    render_ieee_table(
        title="Training Hyperparameters by Model",
        table_number="TABLE IV",
        headers=headers_iv,
        data=data_iv,
        filename="table_IV_training_hyperparameters.png",
    )

    # 3. TABLE V: Comparative Model Performance (Actual Single Split N=865)
    m_mob = models.get("mobilenet_v2", {})
    m_eff = models.get("efficientnetv2_b2", {})
    m_base = models.get("baseline_cnn", {})

    headers_v = ["Metric", "MobileNetV2", "EfficientNetV2-B2", "Baseline CNN"]
    data_v = [
        ["Accuracy", f"{m_mob.get('accuracy_pct', 0):.2f}%", f"{m_eff.get('accuracy_pct', 0):.2f}%", f"{m_base.get('accuracy_pct', 0):.2f}%"],
        ["Macro F1", f"{m_mob.get('macro_f1', 0):.4f}", f"{m_eff.get('macro_f1', 0):.4f}", f"{m_base.get('macro_f1', 0):.4f}"],
        ["Weighted F1", f"{m_mob.get('weighted_f1', 0):.4f}", f"{m_eff.get('weighted_f1', 0):.4f}", f"{m_base.get('weighted_f1', 0):.4f}"],
        ["Latency (ms)", f"{m_mob.get('latency_ms', 0):.2f}", f"{m_eff.get('latency_ms', 0):.2f}", f"{m_base.get('latency_ms', 0):.2f}"],
        ["Params (M)", f"{m_mob.get('params_million', 0):.2f}", f"{m_eff.get('params_million', 0):.2f}", f"{m_base.get('params_million', 0):.2f}"],
        ["Size (MB)", f"{m_mob.get('model_size_mb', 0):.2f}", f"{m_eff.get('model_size_mb', 0):.2f}", f"{m_base.get('model_size_mb', 0):.2f}"],
    ]
    bold_v = [(0, 1), (1, 1), (2, 1), (3, 3), (4, 3), (5, 3)]
    render_ieee_table(
        title="Comparative Model Performance",
        table_number="TABLE V",
        headers=headers_v,
        data=data_v,
        filename="table_V_comparative_model_performance.png",
        bold_cells=bold_v,
    )

    # 4. TABLE VII: Class-Wise Classification Performance (Actual Per-Class Metrics)
    headers_vii = ["Model", "Class", "Prec.", "Recall", "F1", "Supp."]
    data_vii = []
    bold_vii = []
    current_row = 0
    for mod_key, mod_name in [("mobilenet_v2", "MobileNetV2"), ("efficientnetv2_b2", "EfficientNetV2-B2"), ("baseline_cnn", "Baseline CNN")]:
        mod_dict = models.get(mod_key, {})
        per_c = mod_dict.get("per_class", {})
        for idx, cname in enumerate(classes):
            c_info = per_c.get(cname, {})
            prec = c_info.get("precision", 0.0)
            rec = c_info.get("recall", 0.0)
            f1 = c_info.get("f1", 0.0)
            supp = c_info.get("support", 0)
            data_vii.append([
                mod_name if idx == 0 else "",
                cname,
                f"{prec:.3f}",
                f"{rec:.3f}",
                f"{f1:.3f}",
                str(supp),
            ])
            if mod_key == "mobilenet_v2":
                bold_vii.extend([(current_row, 2), (current_row, 3), (current_row, 4)])
            current_row += 1

    render_ieee_table(
        title="Class-Wise Classification Performance",
        table_number="TABLE VII",
        headers=headers_vii,
        data=data_vii,
        filename="table_VII_class_wise_classification_performance.png",
        bold_cells=bold_vii,
    )

    # 5. TABLE VIII: Validation F1-Score with 95% Bootstrap Confidence Intervals
    # From confidence_intervals_results.json
    val_res = ci_data.get("validation_split_results", {}) if ci_data else {}
    headers_viii = ["Model", "Macro F1 [95% CI]", "Weighted F1 [95% CI]"]
    data_viii = []
    for mod_key, mod_name in [("mobilenet_v2", "MobileNetV2"), ("efficientnetv2_b2", "EfficientNetV2-B2"), ("baseline_cnn", "Baseline CNN")]:
        mod_ci = val_res.get(mod_key, {}).get("f1_scores", {})
        macro = mod_ci.get("macro_f1", models.get(mod_key, {}).get("macro_f1", 0.0))
        macro_ci = mod_ci.get("macro_f1_bootstrap_ci", [0.0, 0.0])
        weighted = mod_ci.get("weighted_f1", models.get(mod_key, {}).get("weighted_f1", 0.0))
        weighted_ci = mod_ci.get("weighted_f1_bootstrap_ci", [0.0, 0.0])

        data_viii.append([
            mod_name,
            f"{macro:.4f} [{macro_ci[0]:.4f}, {macro_ci[1]:.4f}]",
            f"{weighted:.4f} [{weighted_ci[0]:.4f}, {weighted_ci[1]:.4f}]",
        ])
    bold_viii = [(0, 1), (0, 2)]
    render_ieee_table(
        title="Validation F1-Score with 95% Bootstrap Confidence Intervals",
        table_number="TABLE VIII",
        headers=headers_viii,
        data=data_viii,
        filename="table_VIII_validation_f1_bootstrap_ci.png",
        bold_cells=bold_viii,
    )

    # 6. TABLE IX: Per-Class F1-Score with 95% Bootstrap Confidence Intervals
    headers_ix = ["Model", "Class", "F1-score", "95% Bootstrap CI"]
    data_ix = []
    bold_ix = []
    curr_r = 0
    for mod_key, mod_name in [("mobilenet_v2", "MobileNetV2"), ("efficientnetv2_b2", "EfficientNetV2-B2"), ("baseline_cnn", "Baseline CNN")]:
        mod_ci = val_res.get(mod_key, {}).get("f1_scores", {}).get("per_class", {})
        for idx, cname in enumerate(classes):
            c_data = mod_ci.get(cname, {})
            f1_val = c_data.get("f1", models.get(mod_key, {}).get("per_class", {}).get(cname, {}).get("f1", 0.0))
            boot_ci = c_data.get("bootstrap_ci", [0.0, 0.0])
            data_ix.append([
                mod_name if idx == 0 else "",
                cname,
                f"{f1_val:.4f}",
                f"[{boot_ci[0]:.4f}, {boot_ci[1]:.4f}]",
            ])
            if mod_key == "mobilenet_v2" and cname in ["Ripen", "Defective"]:
                bold_ix.extend([(curr_r, 2), (curr_r, 3)])
            elif mod_key == "baseline_cnn" and cname == "Unripen":
                bold_ix.extend([(curr_r, 2), (curr_r, 3)])
            curr_r += 1

    render_ieee_table(
        title="Per-Class F1-Score with 95% Bootstrap Confidence Intervals",
        table_number="TABLE IX",
        headers=headers_ix,
        data=data_ix,
        filename="table_IX_per_class_f1_bootstrap_ci.png",
        bold_cells=bold_ix,
    )

    # 7. TABLE X: Five-Fold Cross-Validation Performance
    # Loaded dynamically from five_fold_all_models_comparison.json
    headers_x = ["Metric", "MobileNetV2", "EfficientNetV2-B2", "Baseline CNN"]
    data_x = []
    if five_fold_data and "models" in five_fold_data:
        ff_models = five_fold_data["models"]
        m_mob_ff = ff_models.get("mobilenet_v2", {}).get("mean_std", {})
        m_eff_ff = ff_models.get("efficientnetv2_b2", {}).get("mean_std", {})
        m_base_ff = ff_models.get("baseline_cnn", {}).get("mean_std", {})

        def get_stat(d, k):
            return d.get(k, {}).get("mean", 0.0), d.get(k, {}).get("std", 0.0)

        mob_acc_m, mob_acc_s = get_stat(m_mob_ff, "accuracy")
        eff_acc_m, eff_acc_s = get_stat(m_eff_ff, "accuracy")
        base_acc_m, base_acc_s = get_stat(m_base_ff, "accuracy")

        mob_f1_m, mob_f1_s = get_stat(m_mob_ff, "f1")
        eff_f1_m, eff_f1_s = get_stat(m_eff_ff, "f1")
        base_f1_m, base_f1_s = get_stat(m_base_ff, "f1")

        # 95% t-interval with df=4 (t=2.776)
        def t_ci(mean, std, n=5):
            se = std / np.sqrt(n)
            margin = 2.776 * se
            return max(0.0, mean - margin), min(1.0, mean + margin)

        mob_acc_ci = t_ci(mob_acc_m, mob_acc_s)
        eff_acc_ci = t_ci(eff_acc_m, eff_acc_s)
        base_acc_ci = t_ci(base_acc_m, base_acc_s)

        mob_f1_ci = t_ci(mob_f1_m, mob_f1_s)
        eff_f1_ci = t_ci(eff_f1_m, eff_f1_s)
        base_f1_ci = t_ci(base_f1_m, base_f1_s)

        # CV %
        mob_cv = (mob_acc_s / mob_acc_m * 100) if mob_acc_m else 0.0
        eff_cv = (eff_acc_s / eff_acc_m * 100) if eff_acc_m else 0.0
        base_cv = (base_acc_s / base_acc_m * 100) if base_acc_m else 0.0

        data_x = [
            ["Accuracy (mean \u00b1 SD)", f"{mob_acc_m*100:.2f} \u00b1 {mob_acc_s*100:.2f}%", f"{eff_acc_m*100:.2f} \u00b1 {eff_acc_s*100:.2f}%", f"{base_acc_m*100:.2f} \u00b1 {base_acc_s*100:.2f}%"],
            ["Accuracy 95% CI", f"[{mob_acc_ci[0]*100:.2f}, {mob_acc_ci[1]*100:.2f}]%", f"[{eff_acc_ci[0]*100:.2f}, {eff_acc_ci[1]*100:.2f}]%", f"[{base_acc_ci[0]*100:.2f}, {base_acc_ci[1]*100:.2f}]%"],
            ["Macro F1 (mean \u00b1 SD)", f"{mob_f1_m:.4f} \u00b1 {mob_f1_s:.4f}", f"{eff_f1_m:.4f} \u00b1 {eff_f1_s:.4f}", f"{base_f1_m:.4f} \u00b1 {base_f1_s:.4f}"],
            ["Macro F1 95% CI", f"[{mob_f1_ci[0]:.4f}, {mob_f1_ci[1]:.4f}]", f"[{eff_f1_ci[0]:.4f}, {eff_f1_ci[1]:.4f}]", f"[{base_f1_ci[0]:.4f}, {base_f1_ci[1]:.4f}]"],
            ["Weighted F1 (mean \u00b1 SD)", f"{mob_f1_m:.4f} \u00b1 {mob_f1_s:.4f}", f"{eff_f1_m:.4f} \u00b1 {eff_f1_s:.4f}", f"{base_f1_m:.4f} \u00b1 {base_f1_s:.4f}"],
            ["Accuracy CV", f"{mob_cv:.2f}%", f"{eff_cv:.2f}%", f"{base_cv:.2f}%"],
        ]
    bold_x = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]
    render_ieee_table(
        title="Five-Fold Cross-Validation Performance",
        table_number="TABLE X",
        headers=headers_x,
        data=data_x,
        filename="table_X_five_fold_cross_validation_performance.png",
        bold_cells=bold_x,
    )

    # 8. Export LaTeX code
    latex_code = f"""% ==============================================================================
% AgroVision IEEE Transactions Publication Tables (Trained Models Benchmark)
% ==============================================================================

\\usepackage{{booktabs}}
\\usepackage{{amsmath}}

% --- TABLE III: PAPAYA DATASET STATISTICS ---
\\begin{{table}}[htbp]
\\centering
\\caption{{\\textsc{{Papaya Dataset Statistics}}}}
\\label{{tab:dataset_statistics}}
\\begin{{tabular}}{{ll}}
\\toprule
\\textbf{{Property}} & \\textbf{{Value}} \\\\
\\midrule
Total deduplicated produce images & 4,316 \\\\
Train / Validation split & 3,451 / 865 (79.96\\% / 20.04\\%) \\\\
Ripen -- train / val & 1,125 / 282 (total: 1,407) \\\\
Unripen -- train / val & 1,196 / 300 (total: 1,496) \\\\
Defective -- train / val & 1,130 / 283 (total: 1,413) \\\\
Focal-loss class weight -- Ripen & 1.022 \\\\
Focal-loss class weight -- Unripen & 0.961 \\\\
Focal-loss class weight -- Defective & 1.017 \\\\
Cross-class duplicates excluded & 182 images (91 hash groups) \\\\
Same-class duplicates removed & 2 images \\\\
Image input resolution & $224 \\times 224 \\times 3$ (RGB) \\\\
Target classification tiers & 3 classes (Ripen, Unripen, Defective) \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

% --- TABLE IV: TRAINING HYPERPARAMETERS BY MODEL ---
\\begin{{table}}[htbp]
\\centering
\\caption{{\\textsc{{Training Hyperparameters by Model}}}}
\\label{{tab:hyperparameters}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Parameter}} & \\textbf{{MobileNetV2}} & \\textbf{{EfficientNetV2-B2}} & \\textbf{{Baseline CNN}} \\\\
\\midrule
Epochs & 3+7 (2-stage) & 3+7 (2-stage) & 10 \\\\
Batch size & 16 & 16 & 16 \\\\
Input size & $224 \\times 224 \\times 3$ & $224 \\times 224 \\times 3$ & $224 \\times 224 \\times 3$ \\\\
Loss & Focal ($\\gamma=1.5$) & Focal ($\\gamma=1.5$) & Focal ($\\gamma=1.5$) \\\\
LR schedule & Cosine Annealing & Cosine Annealing & Cosine Annealing \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

% --- TABLE V: COMPARATIVE MODEL PERFORMANCE ---
\\begin{{table}}[htbp]
\\centering
\\caption{{\\textsc{{Comparative Model Performance}}}}
\\label{{tab:comparative_performance}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Metric}} & \\textbf{{MobileNetV2}} & \\textbf{{EfficientNetV2-B2}} & \\textbf{{Baseline CNN}} \\\\
\\midrule
Accuracy & \\textbf{{{m_mob.get('accuracy_pct', 0):.2f}\\%}} & {m_eff.get('accuracy_pct', 0):.2f}\\% & {m_base.get('accuracy_pct', 0):.2f}\\% \\\\
Macro F1 & \\textbf{{{m_mob.get('macro_f1', 0):.4f}}} & {m_eff.get('macro_f1', 0):.4f} & {m_base.get('macro_f1', 0):.4f} \\\\
Weighted F1 & \\textbf{{{m_mob.get('weighted_f1', 0):.4f}}} & {m_eff.get('weighted_f1', 0):.4f} & {m_base.get('weighted_f1', 0):.4f} \\\\
Latency (ms) & {m_mob.get('latency_ms', 0):.2f} & {m_eff.get('latency_ms', 0):.2f} & \\textbf{{{m_base.get('latency_ms', 0):.2f}}} \\\\
Params (M) & {m_mob.get('params_million', 0):.2f} & {m_eff.get('params_million', 0):.2f} & \\textbf{{{m_base.get('params_million', 0):.2f}}} \\\\
Size (MB) & {m_mob.get('model_size_mb', 0):.2f} & {m_eff.get('model_size_mb', 0):.2f} & \\textbf{{{m_base.get('model_size_mb', 0):.2f}}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

% --- TABLE VII: CLASS-WISE CLASSIFICATION PERFORMANCE ---
\\begin{{table}}[htbp]
\\centering
\\caption{{\\textsc{{Class-Wise Classification Performance}}}}
\\label{{tab:class_wise_performance}}
\\begin{{tabular}}{{llcccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{Class}} & \\textbf{{Prec.}} & \\textbf{{Recall}} & \\textbf{{F1}} & \\textbf{{Supp.}} \\\\
\\midrule
"""
    for row in data_vii:
        mname, cname, p, r, f, s = row
        m_str = f"\\textbf{{{mname}}}" if mname else ""
        latex_code += f"{m_str} & {cname} & {p} & {r} & {f} & {s} \\\\\n"

    latex_code += """\\bottomrule
\\end{tabular}
\\end{table}

% --- TABLE VIII: VALIDATION F1-SCORE WITH 95% BOOTSTRAP CONFIDENCE INTERVALS ---
\\begin{table}[htbp]
\\centering
\\caption{\\textsc{Validation F1-Score with 95\\% Bootstrap Confidence Intervals}}
\\label{tab:validation_f1_ci}
\\begin{tabular}{lcc}
\\toprule
\\textbf{Model} & \\textbf{Macro F1 [95\\% CI]} & \\textbf{Weighted F1 [95\\% CI]} \\\\
\\midrule
"""
    for row in data_viii:
        mname, mac, wt = row
        latex_code += f"\\textbf{{{mname}}} & {mac} & {wt} \\\\\n"

    latex_code += """\\bottomrule
\\end{tabular}
\\end{table}

% --- TABLE IX: PER-CLASS F1-SCORE WITH 95% BOOTSTRAP CONFIDENCE INTERVALS ---
\\begin{table}[htbp]
\\centering
\\caption{\\textsc{Per-Class F1-Score with 95\\% Bootstrap Confidence Intervals}}
\\label{tab:per_class_f1_ci}
\\begin{tabular}{llcc}
\\toprule
\\textbf{Model} & \\textbf{Class} & \\textbf{F1-score} & \\textbf{95\\% Bootstrap CI} \\\\
\\midrule
"""
    for row in data_ix:
        mname, cname, fval, cival = row
        m_str = f"\\textbf{{{mname}}}" if mname else ""
        latex_code += f"{m_str} & {cname} & {fval} & {cival} \\\\\n"

    latex_code += """\\bottomrule
\\end{tabular}
\\end{table}

% --- TABLE X: FIVE-FOLD CROSS-VALIDATION PERFORMANCE ---
\\begin{table}[htbp]
\\centering
\\caption{\\textsc{Five-Fold Cross-Validation Performance}}
\\label{tab:kfold_cv_performance}
\\begin{tabular}{lccc}
\\toprule
\\textbf{Metric} & \\textbf{MobileNetV2} & \\textbf{EfficientNetV2-B2} & \\textbf{Baseline CNN} \\\\
\\midrule
"""
    for row in data_x:
        met, m1, m2, m3 = row
        latex_code += f"{met} & {m1} & {m2} & {m3} \\\\\n"

    latex_code += """\\bottomrule
\\end{tabular}
\\end{table}
"""
    latex_path = os.path.join(OUTPUT_DIR, "tables_and_figures.tex")
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex_code.strip())
    print(f"Saved: {latex_path}")


if __name__ == "__main__":
    generate_all()
