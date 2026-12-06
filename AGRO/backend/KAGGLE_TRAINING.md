# Training on Kaggle

The training pipeline compares EfficientNetV2-B2, MobileNetV2, and a baseline CNN on the same stratified 80/20 split. It selects the best model using held-out macro F1, with accuracy as a tie-breaker. It does not force EfficientNet to win.

## Kaggle setup

1. Upload `agrovision_kaggle_training.zip` as a Kaggle Dataset and attach it to a new notebook.
2. Attach the image dataset separately. Its root must contain exactly these class folders: `Ripen`, `Unripen`, and `Defective`.
3. In notebook settings, select a **GPU** accelerator (not TPU) and enable Internet so the two ImageNet-pretrained models can download their weights.
4. Run the following cells, replacing `DATASET_ROOT` with the mounted directory containing those three class folders.

```python
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile

import torch

assert torch.cuda.is_available(), "Select a GPU accelerator in Kaggle notebook settings."

%pip install -q timm scikit-learn matplotlib python-docx reportlab

zip_candidates = list(Path("/kaggle/input").rglob("agrovision_kaggle_training.zip"))
assert len(zip_candidates) == 1, (
    "Attach the code dataset containing agrovision_kaggle_training.zip."
)

CODE_DIR = Path("/kaggle/working/agrovision_code")
OUTPUT_DIR = Path("/kaggle/working/agrovision_results")
DATASET_ROOT = Path("/kaggle/input/your-dataset-name/your-dataset-folder")

for class_name in ("Ripen", "Unripen", "Defective"):
    assert (DATASET_ROOT / class_name).is_dir(), (
        f"Missing {class_name} folder under {DATASET_ROOT}"
    )

CODE_DIR.mkdir(parents=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_candidates[0]) as archive:
    root = CODE_DIR.resolve()
    for member in archive.infolist():
        target = (root / member.filename).resolve()
        assert target == root or root in target.parents, "Unexpected path in code ZIP."
    archive.extractall(CODE_DIR)

env = os.environ.copy()
env["AGROVISION_OUTPUT_DIR"] = str(OUTPUT_DIR)
env["AGROVISION_NUM_WORKERS"] = "4"

subprocess.run(
    [
        sys.executable, str(CODE_DIR / "train.py"),
        "--dataset-root", str(DATASET_ROOT),
        "--output-dir", str(OUTPUT_DIR),
        "--batch-size", "16",
        "--epochs-warmup", "3",
        "--epochs-finetune", "7",
        "--num-workers", "4",
    ],
    cwd=CODE_DIR,
    env=env,
    check=True,
)

for script in (
    "verify_metrics.py",
    "generate_metric_graphs.py",
    "generate_paper_tables.py",
    "generate_evaluation_docx.py",
):
    subprocess.run(
        [sys.executable, str(CODE_DIR / script)],
        cwd=CODE_DIR,
        env=env,
        check=True,
    )

archive_path = shutil.make_archive(
    "/kaggle/working/agrovision_results",
    "zip",
    root_dir=OUTPUT_DIR,
)
print("Download the generated checkpoints, metrics, graphs, and reports:", archive_path)
```

The default batch size is conservative. If GPU memory runs out, lower it to `8`; if the selected GPU has enough memory, try `32`. Keep the same split, class folders, and training settings for all three models. Kaggle latency values describe the GPU used in that run, so compare latency only across models evaluated on the same accelerator. Accuracy and F1 are measured on the shared held-out split.

If Kaggle Internet is disabled, pretrained EfficientNet and MobileNet weights may not be available. Do not silently substitute random initialization; enable Internet or provide the required pretrained weights.

The ZIP contains the training, metric verification, graph, table, and report scripts. It does not contain the image dataset or generated checkpoints.

## Five-fold cross-validation

The existing evaluation uses one shared 80/20 split; it does not contain five-fold results. Five-fold cross-validation must train new model instances on five different splits and can take substantially longer than the standard run. Do not estimate fold scores from the existing checkpoint metrics.

To run it after the code ZIP and image dataset are attached and extracted as above, use the same `CODE_DIR`, `DATASET_ROOT`, `OUTPUT_DIR`, and `env` variables:

```python
subprocess.run(
    [
        sys.executable, str(CODE_DIR / "five_fold_cross_validation.py"),
        "--dataset-root", str(DATASET_ROOT),
        "--batch-size", "16",
        "--epochs-warmup", "3",
        "--epochs-finetune", "7",
        "--num-workers", "4",
        "--bootstrap-samples", "10000",
        "--models", "efficientnetv2_b2", "mobilenet_v2",
    ],
    cwd=CODE_DIR,
    env=env,
    check=True,
)
```

The example trains EfficientNetV2-B2 and MobileNetV2 independently on each of five stratified folds, matching the two models run on Kaggle. Use `--models baseline_cnn` to evaluate only the baseline, or omit `--models` to train all three. Cross-validation trains for the configured fixed epoch count and evaluates the final-epoch checkpoint, rather than selecting a checkpoint using the same fold used for evaluation. The runner saves `five_fold_cv_performance.png` (fold mean ± standard deviation), pooled out-of-fold metric, per-class, confusion-matrix, and bootstrap confidence-interval tables in `OUTPUT_DIR/metric_graphs`, plus `five_fold_cv_results.json` and CSV tables for fold metrics, summary metrics, per-class metrics, and confusion matrices in `OUTPUT_DIR`. The pooled out-of-fold scores and confidence intervals use predictions from all five validation folds; no score is inferred from the existing checkpoint metrics.
