import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from mobilenet_model import get_mobilenet_model, CLASSES, CLASS_TO_IDX

# MobileNetV2 Standard ImageNet Preprocessing
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)


class TrashNetDataset(Dataset):
    """Loads images from paths specified in splits.json."""
    def __init__(self, file_paths: List[str], labels: List[int], transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.file_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_mobilenet_transforms():
    """Returns train (with data augmentation) and validation/test transforms at 224x224."""
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    return train_transform, eval_transform


def load_splits(manifest_path: str = "ml/data/splits/splits.json"):
    """Loads exact filepaths and labels from the established splits manifest."""
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    full = manifest.get("full", manifest)
    return full["train"], full["val"], full["test"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, (correct / total) * 100.0


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, (correct / total) * 100.0


def run_mobilenet_training(
    head_epochs: int = 4,
    fine_tune_epochs: int = 3,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    splits_path: str = "ml/data/splits/splits.json",
    save_path: str = "ml/artifacts/mobilenet_best.pth",
    history_path: str = "ml/reports/mobilenet_history.json",
    metadata_path: str = "ml/artifacts/mobilenet_metadata.json",
    seed: int = 42,
):
    start_time = time.time()
    set_seed(seed)
    device = get_device()
    print(f"\n=======================================================")
    print(f"Starting MobileNetV2 Transfer Learning Pipeline")
    print(f"Device: {device}")
    print(f"Head Epochs: {head_epochs} (lr={lr_head}) | Fine-tune Epochs: {fine_tune_epochs} (lr={lr_finetune})")
    print(f"Batch Size: {batch_size} | Image Resolution: 224x224")
    print(f"=======================================================\n")

    # Load splits
    train_split, val_split, _ = load_splits(splits_path)
    train_tf, eval_tf = get_mobilenet_transforms()

    train_files = train_split.get("files") or train_split.get("filepaths")
    val_files = val_split.get("files") or val_split.get("filepaths")
    train_ds = TrashNetDataset(train_files, train_split["labels"], transform=train_tf)
    val_ds = TrashNetDataset(val_files, val_split["labels"], transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"Train Dataset: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"Val Dataset:   {len(val_ds)} samples ({len(val_loader)} batches)")

    # Instantiate model with pretrained weights and frozen backbone
    model = get_mobilenet_model(num_classes=len(CLASSES), pretrained=True, freeze_features=True).to(device)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "phase": [],
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # PHASE 1: Train Classifier Head (Feature Extractor Frozen)
    # -------------------------------------------------------------
    print("\n--- PHASE 1: Training Classifier Head (Backbone Frozen) ---")
    optimizer_head = torch.optim.Adam(model.classifier.parameters(), lr=lr_head, weight_decay=1e-4)

    for epoch in range(1, head_epochs + 1):
        ep_start = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer_head, device)
        v_loss, v_acc = validate(model, val_loader, criterion, device)
        duration = time.time() - ep_start

        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_loss"].append(round(v_loss, 4))
        history["val_acc"].append(round(v_acc, 2))
        history["phase"].append("head")

        print(f"Epoch {epoch:02d}/{head_epochs:02d} [Head] ({duration:.1f}s) - "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | "
              f"Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_epoch = epoch
            torch.save({
                "model_name": "MobileNetV2",
                "epoch": best_epoch,
                "phase": "head",
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "val_acc": best_val_acc,
                "classes": CLASSES,
                "class_to_idx": CLASS_TO_IDX,
                "input_size": [224, 224],
            }, save_path)
            print(f"  --> Checkpoint saved (New best val acc: {best_val_acc:.2f}%)")

    # -------------------------------------------------------------
    # PHASE 2: Unfreeze Top Inverted Residual Blocks (Fine-tuning)
    # -------------------------------------------------------------
    if fine_tune_epochs > 0:
        print("\n--- PHASE 2: Fine-Tuning Top Backbone Blocks ---")
        model.unfreeze_top_blocks(num_blocks=3)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters after unfreezing top blocks: {trainable_params:,}")

        optimizer_ft = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_finetune,
            weight_decay=1e-4,
        )

        for epoch in range(head_epochs + 1, head_epochs + fine_tune_epochs + 1):
            ep_start = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer_ft, device)
            v_loss, v_acc = validate(model, val_loader, criterion, device)
            duration = time.time() - ep_start

            history["train_loss"].append(round(tr_loss, 4))
            history["train_acc"].append(round(tr_acc, 2))
            history["val_loss"].append(round(v_loss, 4))
            history["val_acc"].append(round(v_acc, 2))
            history["phase"].append("finetune")

            print(f"Epoch {epoch:02d}/{head_epochs + fine_tune_epochs:02d} [Fine-tune] ({duration:.1f}s) - "
                  f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | "
                  f"Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%")

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_val_loss = v_loss
                best_epoch = epoch
                torch.save({
                    "model_name": "MobileNetV2",
                    "epoch": best_epoch,
                    "phase": "finetune",
                    "model_state_dict": model.state_dict(),
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                    "classes": CLASSES,
                    "class_to_idx": CLASS_TO_IDX,
                    "input_size": [224, 224],
                }, save_path)
                print(f"  --> Checkpoint saved (New best val acc: {best_val_acc:.2f}%)")

    total_duration = time.time() - start_time
    print(f"\n=======================================================")
    print(f"MobileNetV2 Training Completed in {total_duration:.1f} seconds")
    print(f"Best Epoch: {best_epoch} | Best Val Acc: {best_val_acc:.2f}% | Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Model Checkpoint: {save_path}")
    print(f"=======================================================\n")

    # Save history
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Save metadata
    metadata = {
        "model_name": "MobileNetV2",
        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT (ImageNet-1K)",
        "checkpoint_path": save_path,
        "input_resolution": [224, 224],
        "normalization": {"mean": NORMALIZE_MEAN, "std": NORMALIZE_STD},
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss,
        "training_time_seconds": round(total_duration, 2),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_size_mb": round(os.path.getsize(save_path) / (1024 * 1024), 2),
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_mobilenet_training(
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )
