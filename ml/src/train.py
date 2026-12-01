import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from dataset import get_dataloaders, CLASSES, CLASS_TO_IDX
from model import get_model


def set_seed(seed: int = 42) -> None:
    """Sets deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(requested_device: str = "auto") -> torch.device:
    """Selects best available compute device (MPS -> CUDA -> CPU)."""
    if requested_device != "auto":
        return torch.device(requested_device)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"[Device Selection] Utilizing Apple Silicon GPU via Metal Performance Shaders (MPS): {device}")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device Selection] Utilizing NVIDIA CUDA GPU: {device}")
    else:
        device = torch.device("cpu")
        print(f"[Device Selection] No hardware accelerator found. Utilizing CPU: {device}")
    return device


def train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Runs a single training epoch across all training batches."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # 1. Zero gradients from previous iteration
        optimizer.zero_grad()

        # 2. Forward pass: compute class logits
        outputs = model(images)

        # 3. Compute loss: CrossEntropyLoss applies LogSoftmax + NLLLoss
        loss = criterion(outputs, labels)

        # 4. Backward pass: compute dLoss/dWeight for all parameters
        loss.backward()

        # 5. Optimizer step: update weights using Adam formula
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def validate_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Runs validation evaluation with gradient computation disabled."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def run_training(
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 0.001,
    use_subset: bool = True,
    patience: int = 3,
    seed: int = 42,
    device_name: str = "auto",
    save_path: str = "ml/artifacts/best_model.pth",
    history_path: str = "ml/reports/training_history.json",
) -> Dict:
    """Executes the full training loop with early stopping and checkpointing."""
    set_seed(seed)
    device = get_device(device_name)

    print(f"\n--- Initializing Training Pipeline ---")
    print(f"Mode: {'Quick Experiment (Subset ~800 images)' if use_subset else 'Full Dataset (2527 images)'}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | Learning Rate: {lr} | Patience: {patience}")
    print(f"Random Seed: {seed}")

    # Prepare directories
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size, use_subset=use_subset
    )
    print(f"Train Batches: {len(train_loader)} | Val Batches: {len(val_loader)}")

    # 2. Instantiate Model
    model = get_model(num_classes=len(CLASSES)).to(device)

    # 3. Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # 4. Training Loop State
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    history = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_times_sec": [],
    }

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        history["epochs"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["epoch_times_sec"].append(round(epoch_time, 2))

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({epoch_time:.1f}s) - "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%",
            end="",
        )

        # Checkpoint Saving: Save best model on validation loss improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "classes": CLASSES,
                "class_to_idx": CLASS_TO_IDX,
                "model_config": model.get_config(),
                "training_config": {
                    "seed": seed,
                    "batch_size": batch_size,
                    "lr": lr,
                    "optimizer": "Adam",
                    "loss_function": "CrossEntropyLoss",
                    "image_size": [128, 128],
                    "device": str(device),
                    "used_subset": use_subset,
                },
            }
            torch.save(checkpoint, save_path)
            print(" -> [Saved Best Checkpoint]")
        else:
            patience_counter += 1
            print(f" -> [Patience: {patience_counter}/{patience}]")

        # Early Stopping Check
        if patience_counter >= patience:
            print(f"\n[Early Stopping] No validation loss improvement for {patience} epochs. Stopping early.")
            break

    total_training_time = time.time() - start_time
    print(f"\n--- Training Complete in {total_training_time:.1f}s ---")
    print(f"Best Validation Loss: {best_val_loss:.4f} (Accuracy: {best_val_acc:.2f}%) at Epoch {best_epoch}")
    print(f"Model Checkpoint saved to: {save_path}")

    # Save history report
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_time_seconds": total_training_time,
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WasteVision AI Training Pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--full", action="store_true", help="Use full dataset instead of subset")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto, mps, cpu, cuda")
    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_subset=not args.full,
        patience=args.patience,
        device_name=args.device,
    )
