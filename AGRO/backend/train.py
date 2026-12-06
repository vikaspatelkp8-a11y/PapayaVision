import os
import json
import time
import random
import hashlib
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from model_architectures import (
    build_baseline_cnn as create_baseline_cnn,
    build_efficientnetv2_b2 as create_efficientnetv2_b2,
    build_mobilenet_v2 as create_mobilenet_v2,
)

# ==========================================
# 1. DETERMINISM SEEDING
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ==========================================
# 2. CONFIG & PATHS
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EFFICIENTNET_SAVE_PATH = os.path.join(BASE_DIR, "agrovision_efficientnetv2_b2.pt")
MOBILENET_SAVE_PATH = os.path.join(BASE_DIR, "agrovision_model.pt")
BASELINE_CNN_SAVE_PATH = os.path.join(BASE_DIR, "agrovision_baseline_cnn.pt")
META_SAVE_PATH = os.path.join(BASE_DIR, "model_meta.json")
COMPARISON_SAVE_PATH = os.path.join(BASE_DIR, "models_comparison.json")

BATCH_SIZE = int(os.environ.get("AGROVISION_BATCH_SIZE", "16"))
LEARNING_RATE = 0.0003
EPOCHS_WARMUP = int(os.environ.get("AGROVISION_EPOCHS_WARMUP", "3"))
EPOCHS_FINETUNE = int(os.environ.get("AGROVISION_EPOCHS_FINETUNE", "7"))
TOTAL_EPOCHS = EPOCHS_WARMUP + EPOCHS_FINETUNE
NUM_WORKERS = max(
    0,
    min(int(os.environ.get("AGROVISION_NUM_WORKERS", "4")), os.cpu_count() or 1),
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(min(4, os.cpu_count() or 1))
print(f"Training on device: {device}")
print(f"PyTorch threads: {torch.get_num_threads()} | DataLoader workers: {NUM_WORKERS}")

CANONICAL_CLASSES = ["Ripen", "Unripen", "Defective"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CLASSES)}

# ==========================================
# 3. ROBUST DATA AUGMENTATION
# ==========================================
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=25),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ProduceDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        from PIL import Image
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, target

def initialize_data_worker(_worker_id):
    torch.set_num_threads(1)

def load_combined_data(dataset_root):
    """Load and stratify the supplied image-folder dataset."""
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    all_samples = []
    class_counts = {c: 0 for c in CANONICAL_CLASSES}
    image_hashes = {}

    print(f"Loading images from: {dataset_root}")
    for class_name in CANONICAL_CLASSES:
        class_dir = os.path.join(dataset_root, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Missing class directory '{class_name}' under {dataset_root}"
            )
        for fname in sorted(os.listdir(class_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
                continue
            fpath = os.path.join(class_dir, fname)
            digest = hashlib.sha256()
            with open(fpath, "rb") as image_file:
                for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            key = digest.digest()
            image_hashes.setdefault(key, []).append((class_name, fpath))

    conflict_hashes = {
        digest
        for digest, entries in image_hashes.items()
        if len({class_name for class_name, _ in entries}) > 1
    }
    cross_class_conflict_images = sum(
        len(image_hashes[digest]) for digest in conflict_hashes
    )
    same_class_duplicate_images = sum(
        len(entries) - 1
        for digest, entries in image_hashes.items()
        if digest not in conflict_hashes
    )

    for digest, entries in image_hashes.items():
        if digest in conflict_hashes:
            continue
        class_name, fpath = entries[0]
        all_samples.append((fpath, CLASS_TO_IDX[class_name]))
        class_counts[class_name] += 1

    print(f"Total deduplicated samples: {len(all_samples)}")
    print(f"Class distributions: {class_counts}")
    print(
        f"Excluded {cross_class_conflict_images} files with "
        f"{len(conflict_hashes)} cross-class duplicate hashes; "
        f"removed {same_class_duplicate_images} same-class duplicate files."
    )
    if not all_samples or any(count == 0 for count in class_counts.values()):
        raise ValueError(f"Each class must contain at least one valid image: {class_counts}")

    # Stratified Train/Val Split (80% train, 20% validation)
    random.seed(42)
    by_class = {c: [] for c in CANONICAL_CLASSES}
    for item in all_samples:
        for c, idx in CLASS_TO_IDX.items():
            if item[1] == idx:
                by_class[c].append(item)
                break

    train_data, val_data = [], []
    for c, items in by_class.items():
        random.shuffle(items)
        split_idx = int(0.8 * len(items))
        train_data.extend(items[:split_idx])
        val_data.extend(items[split_idx:])

    random.shuffle(train_data)
    random.shuffle(val_data)

    print(f"Train split size: {len(train_data)} | Validation split size: {len(val_data)}")

    train_dataset = ProduceDataset(train_data, transform=train_transforms)
    val_dataset = ProduceDataset(val_data, transform=val_transforms)

    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
        "persistent_workers": NUM_WORKERS > 0,
        "worker_init_fn": initialize_data_worker,
    }
    if NUM_WORKERS > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    # Class weights for Focal Loss
    targets = [s[1] for s in train_data]
    bincounts = np.bincount(targets, minlength=len(CANONICAL_CLASSES))
    weights = 1.0 / (bincounts.astype(np.float32) + 1e-5)
    weights = weights / weights.sum() * len(CANONICAL_CLASSES)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    dataset_summary = {
        "dataset_name": os.path.basename(os.path.normpath(dataset_root)),
        "total_images": len(all_samples),
        "train_size": len(train_data),
        "val_size": len(val_data),
        "class_distribution": class_counts,
        "cross_class_conflict_hashes": len(conflict_hashes),
        "cross_class_conflict_images_excluded": cross_class_conflict_images,
        "same_class_duplicate_images_removed": same_class_duplicate_images,
        "train_distribution": {
            c: sum(1 for _, target in train_data if target == CLASS_TO_IDX[c])
            for c in CANONICAL_CLASSES
        },
        "validation_distribution": {
            c: sum(1 for _, target in val_data if target == CLASS_TO_IDX[c])
            for c in CANONICAL_CLASSES
        }
    }

    return train_loader, val_loader, class_weights, val_data, dataset_summary

# ==========================================
# 4. FOCAL LOSS
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()

# ==========================================
# 5. MODEL FACTORIES
# ==========================================
def build_efficientnetv2_b2():
    model = create_efficientnetv2_b2(
        num_classes=len(CANONICAL_CLASSES),
        pretrained=True,
    )
    return model.to(device)


def build_baseline_cnn():
    return create_baseline_cnn(num_classes=len(CANONICAL_CLASSES)).to(device)


def build_mobilenet_v2():
    return create_mobilenet_v2(
        num_classes=len(CANONICAL_CLASSES),
        pretrained=True,
    ).to(device)


MODEL_CONFIGS = {
    "efficientnetv2_b2": {
        "name": "EfficientNetV2-B2",
        "builder": build_efficientnetv2_b2,
        "save_path": EFFICIENTNET_SAVE_PATH,
        "freeze_backbone": True,
        "badge": "EfficientNet Classifier",
        "description": "ImageNet-pretrained EfficientNetV2-B2 fine-tuned for papaya ripeness and defect classification.",
        "specs": {
            "architecture": "EfficientNetV2-B2",
            "backbone": "Fused-MBConv and MBConv stages with squeeze-and-excitation",
            "input_resolution": "224 x 224 px",
            "attention": "Squeeze-and-excitation",
            "deployment_target": "Server-side and workstation image classification",
            "latency_tier": "Inference latency measured on the current training device",
            "memory_tier": "Checkpoint size reported in the current evaluation",
        },
    },
    "mobilenet_v2": {
        "name": "MobileNetV2",
        "builder": build_mobilenet_v2,
        "save_path": MOBILENET_SAVE_PATH,
        "freeze_backbone": True,
        "badge": "MobileNet Classifier",
        "description": "ImageNet-pretrained MobileNetV2 fine-tuned for papaya ripeness and defect classification.",
        "specs": {
            "architecture": "MobileNetV2",
            "backbone": "Inverted residual bottleneck blocks",
            "input_resolution": "224 x 224 px",
            "attention": "No explicit attention; uses depthwise convolutions",
            "deployment_target": "Lightweight image classification and edge deployment",
            "latency_tier": "Inference latency measured on the current training device",
            "memory_tier": "Checkpoint size reported in the current evaluation",
        },
    },
    "baseline_cnn": {
        "name": "Baseline CNN",
        "builder": build_baseline_cnn,
        "save_path": BASELINE_CNN_SAVE_PATH,
        "freeze_backbone": False,
        "badge": "Baseline Classifier",
        "description": "Small four-stage convolutional network trained from scratch as a baseline.",
        "specs": {
            "architecture": "Four-stage convolutional neural network",
            "backbone": "32/64/128/256-channel convolutional feature stages",
            "input_resolution": "224 x 224 px",
            "attention": "None",
            "deployment_target": "Baseline comparison and lightweight image classification",
            "latency_tier": "Inference latency measured on the current training device",
            "memory_tier": "Checkpoint size reported in the current evaluation",
        },
    },
}

# ==========================================
# 6. TRAINING WITH EPOCH METRICS TRACKING
# ==========================================
def train_single_model(
    model,
    model_id,
    model_name,
    save_path,
    train_loader,
    val_loader,
    class_weights,
    freeze_backbone,
    select_best_checkpoint=True,
):
    print(f"\n========================================================")
    print(f"  TRAINING & BENCHMARKING: {model_name} ({model_id})")
    print(f"========================================================")
    staging_save_path = f"{save_path}.training"

    criterion = FocalLoss(weight=class_weights, gamma=1.5)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS)

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    def run_epoch(loader, is_train=True):
        if is_train:
            model.train()
            if freeze_backbone:
                if hasattr(model, "conv_stem") and hasattr(model, "blocks"):
                    if all(not parameter.requires_grad for parameter in model.conv_stem.parameters()):
                        model.conv_stem.eval()
                        model.blocks.eval()
                elif hasattr(model, "features"):
                    if all(not parameter.requires_grad for parameter in model.features.parameters()):
                        model.features.eval()
        else:
            model.eval()

        total_loss, correct, total = 0.0, 0, 0
        epoch_preds, epoch_targets = [], []
        with torch.set_grad_enabled(is_train):
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                if is_train:
                    optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                if is_train:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
                epoch_preds.extend(preds.detach().cpu().tolist())
                epoch_targets.extend(targets.cpu().tolist())

        macro_f1 = f1_score(
            epoch_targets, epoch_preds, labels=range(len(CANONICAL_CLASSES)),
            average="macro", zero_division=0
        )
        return total_loss / total, correct / total, float(macro_f1)

    # PHASE 1: Classifier Warming or Full Baseline Training
    phase_one_label = "Classifier Head Warming" if freeze_backbone else "Full Baseline Training"
    print(f"--- PHASE 1: {phase_one_label} ({EPOCHS_WARMUP} Epochs) ---")
    if freeze_backbone:
        if hasattr(model, 'conv_stem') and hasattr(model, 'blocks'):
            for p in model.conv_stem.parameters():
                p.requires_grad = False
            for p in model.blocks.parameters():
                p.requires_grad = False
        elif hasattr(model, 'features') and hasattr(model, 'classifier'):
            for p in model.features.parameters():
                p.requires_grad = False
        else:
            raise ValueError(f"Model {model_id} does not expose a supported pretrained backbone.")

    best_val_score = (-1.0, -1.0)

    for epoch in range(EPOCHS_WARMUP):
        ep_num = epoch + 1
        tr_loss, tr_acc, _ = run_epoch(train_loader, is_train=True)
        va_loss, va_acc, va_macro_f1 = run_epoch(val_loader, is_train=False)

        history["epochs"].append(ep_num)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc * 100, 1))
        history["val_acc"].append(round(va_acc * 100, 1))
        history["val_macro_f1"].append(round(va_macro_f1, 4))

        print(f"Warmup  - Epoch {ep_num:02d}/{TOTAL_EPOCHS} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.1f}% | Val Loss: {va_loss:.4f} Acc: {va_acc*100:.1f}% Macro F1: {va_macro_f1:.4f}")
        scheduler.step()
        is_best = (va_macro_f1, va_acc) > best_val_score
        if is_best:
            best_val_score = (va_macro_f1, va_acc)
        if is_best or not select_best_checkpoint:
            torch.save(
                {"model_id": model_id, "state_dict": model.state_dict()},
                staging_save_path,
            )

    # PHASE 2: Full Fine-Tuning
    print(f"\n--- PHASE 2: Full Network Fine-Tuning ({EPOCHS_FINETUNE} Epochs) ---")
    for p in model.parameters():
        p.requires_grad = True

    for epoch in range(EPOCHS_FINETUNE):
        ep_num = EPOCHS_WARMUP + epoch + 1
        tr_loss, tr_acc, _ = run_epoch(train_loader, is_train=True)
        va_loss, va_acc, va_macro_f1 = run_epoch(val_loader, is_train=False)
        scheduler.step()

        history["epochs"].append(ep_num)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc * 100, 1))
        history["val_acc"].append(round(va_acc * 100, 1))
        history["val_macro_f1"].append(round(va_macro_f1, 4))

        print(f"Tune    - Epoch {ep_num:02d}/{TOTAL_EPOCHS} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.1f}% | Val Loss: {va_loss:.4f} Acc: {va_acc*100:.1f}% Macro F1: {va_macro_f1:.4f}")
        is_best = (va_macro_f1, va_acc) > best_val_score
        if is_best:
            best_val_score = (va_macro_f1, va_acc)
        if is_best or not select_best_checkpoint or not os.path.exists(staging_save_path):
            torch.save(
                {"model_id": model_id, "state_dict": model.state_dict()},
                staging_save_path,
            )

    checkpoint_label = "Best" if select_best_checkpoint else "Final"
    print(f"\n{checkpoint_label} checkpoint staged at: {staging_save_path}")
    print(f"Best monitored validation macro F1: {best_val_score[0]:.4f} | Accuracy: {best_val_score[1]*100:.2f}%")

    # Final rigorous evaluation
    checkpoint = torch.load(staging_save_path, map_location=device, weights_only=True)
    if checkpoint.get("model_id") != model_id:
        raise ValueError(f"Staged checkpoint does not match model ID {model_id}.")
    model.load_state_dict(checkpoint["state_dict"])
    eval_model = model
    eval_model.eval()

    all_preds, all_targets = [], []
    latencies = []

    # Warmup
    dummy = torch.randn(1, 3, 224, 224).to(device)
    for _ in range(5):
        with torch.no_grad():
            _ = eval_model(dummy)

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_start = time.perf_counter()
            outputs = eval_model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_end = time.perf_counter()
            latencies.append((t_end - t_start) * 1000 / inputs.size(0))

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.numpy().tolist())

    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2]).tolist()
    macro_f1 = float(f1_score(all_targets, all_preds, average='macro'))
    weighted_f1 = float(f1_score(all_targets, all_preds, average='weighted'))
    val_acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))

    precision, recall, f1, support = precision_recall_fscore_support(
        all_targets, all_preds, labels=[0, 1, 2], zero_division=0
    )

    per_class = {}
    for i, c in enumerate(CANONICAL_CLASSES):
        per_class[c] = {
            "precision": round(float(precision[i]), 3),
            "recall": round(float(recall[i]), 3),
            "f1": round(float(f1[i]), 3),
            "support": int(support[i])
        }

    total_params = sum(p.numel() for p in eval_model.parameters())
    model_size_mb = os.path.getsize(staging_save_path) / (1024 * 1024)
    avg_latency_ms = round(float(np.mean(latencies)), 2)

    print(f"Confusion Matrix:\n{cm}")
    print(f"Accuracy: {val_acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Avg Latency: {avg_latency_ms} ms")
    return {
        "id": model_id,
        "name": model_name,
        "best_val_acc": round(val_acc, 4),
        "accuracy_pct": round(val_acc * 100, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "latency_ms": avg_latency_ms,
        "latency_device": device.type,
        "total_params": total_params,
        "params_million": round(total_params / 1e6, 2),
        "model_size_mb": round(model_size_mb, 2),
        "confusion_matrix": cm,
        "per_class": per_class,
        "history": history
    }

# ==========================================
# 7. MODEL TRAINING ORCHESTRATOR
# ==========================================
def train_and_compare_all(dataset_root):
    if BATCH_SIZE < 1:
        raise ValueError("Batch size must be at least 1.")
    if EPOCHS_WARMUP < 0 or EPOCHS_FINETUNE < 1:
        raise ValueError("Warmup epochs must be non-negative and fine-tuning epochs at least 1.")
    if TOTAL_EPOCHS < 1:
        raise ValueError("At least one training epoch is required.")

    train_loader, val_loader, class_weights, val_data, dataset_summary = load_combined_data(dataset_root)
    model_stats = {}

    for model_id, config in MODEL_CONFIGS.items():
        set_seed(42)
        model = config["builder"]()
        stats = train_single_model(
            model=model,
            model_id=model_id,
            model_name=config["name"],
            save_path=config["save_path"],
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            freeze_backbone=config["freeze_backbone"],
        )
        stats["badge"] = config["badge"]
        stats["description"] = config["description"]
        stats["specs"] = config["specs"]
        model_stats[model_id] = stats

    best_model_id = max(
        model_stats,
        key=lambda model_id: (
            model_stats[model_id]["macro_f1"],
            model_stats[model_id]["accuracy_pct"],
        ),
    )
    best_stats = model_stats[best_model_id]
    best_stats["badge"] = "Best Held-Out Classifier"
    best_model_name = best_stats["name"]

    comparison_data = {
        "models": {
            model_id: model_stats[model_id] for model_id in MODEL_CONFIGS
        },
        "best_model": {
            "id": best_model_id,
            "name": best_model_name,
            "badge": "Best Held-Out Model",
            "accuracy_pct": best_stats["accuracy_pct"],
            "macro_f1": best_stats["macro_f1"],
            "latency_ms": best_stats["latency_ms"],
            "reason": (
                f"{best_model_name} achieved the highest held-out macro F1 "
                "on the shared validation split."
            )
        },
        "classes": CANONICAL_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "dataset_summary": dataset_summary,
        "last_trained_at": datetime.datetime.now().isoformat()
    }

    # Keep production checkpoints intact unless all selected training runs succeed.
    for model_id, config in MODEL_CONFIGS.items():
        os.replace(f"{config['save_path']}.training", config["save_path"])

    comparison_staging_path = f"{COMPARISON_SAVE_PATH}.training"
    with open(comparison_staging_path, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)
    os.replace(comparison_staging_path, COMPARISON_SAVE_PATH)
    print(f"\nModel evaluation metrics and epoch histories saved to {COMPARISON_SAVE_PATH}")

    meta = {
        "classes": CANONICAL_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "best_model": best_model_id,
        "best_val_acc": float(best_stats["best_val_acc"]),
        "macro_f1": float(best_stats["macro_f1"])
    }
    meta_staging_path = f"{META_SAVE_PATH}.training"
    with open(meta_staging_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_staging_path, META_SAVE_PATH)
    print(f"Meta saved to {META_SAVE_PATH}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and compare EfficientNetV2-B2, MobileNetV2, and a baseline CNN."
    )
    parser.add_argument(
        "--dataset-root",
        default=os.environ.get("AGROVISION_DATASET_ROOT"),
        help="Folder containing Ripen, Unripen, and Defective subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("AGROVISION_OUTPUT_DIR", BASE_DIR),
        help="Directory for checkpoints and evaluation JSON files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Training and validation batch size.",
    )
    parser.add_argument(
        "--epochs-warmup",
        type=int,
        default=EPOCHS_WARMUP,
        help="Head-warmup epochs for pretrained models.",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=EPOCHS_FINETUNE,
        help="Full fine-tuning epochs; also used for the baseline model.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="DataLoader worker processes.",
    )
    args = parser.parse_args()
    if not args.dataset_root:
        parser.error("Pass --dataset-root or set AGROVISION_DATASET_ROOT.")

    if args.batch_size < 1 or args.epochs_warmup < 0 or args.epochs_finetune < 1:
        parser.error("Batch size must be positive, warmup epochs non-negative, and fine-tune epochs positive.")
    if args.num_workers < 0:
        parser.error("DataLoader worker count cannot be negative.")
    os.makedirs(args.output_dir, exist_ok=True)
    BATCH_SIZE = args.batch_size
    EPOCHS_WARMUP = args.epochs_warmup
    EPOCHS_FINETUNE = args.epochs_finetune
    TOTAL_EPOCHS = EPOCHS_WARMUP + EPOCHS_FINETUNE
    NUM_WORKERS = args.num_workers
    EFFICIENTNET_SAVE_PATH = os.path.join(args.output_dir, "agrovision_efficientnetv2_b2.pt")
    MOBILENET_SAVE_PATH = os.path.join(args.output_dir, "agrovision_model.pt")
    BASELINE_CNN_SAVE_PATH = os.path.join(args.output_dir, "agrovision_baseline_cnn.pt")
    META_SAVE_PATH = os.path.join(args.output_dir, "model_meta.json")
    COMPARISON_SAVE_PATH = os.path.join(args.output_dir, "models_comparison.json")
    MODEL_CONFIGS["efficientnetv2_b2"]["save_path"] = EFFICIENTNET_SAVE_PATH
    MODEL_CONFIGS["mobilenet_v2"]["save_path"] = MOBILENET_SAVE_PATH
    MODEL_CONFIGS["baseline_cnn"]["save_path"] = BASELINE_CNN_SAVE_PATH
    train_and_compare_all(args.dataset_root)
