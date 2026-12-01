import argparse
import json
import os
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from mobilenet_model import get_mobilenet_model, CLASSES, CLASS_TO_IDX

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]


class TrashNetDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img = Image.open(self.file_paths[idx]).convert("RGB")
        lbl = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, lbl


def evaluate_mobilenet(
    checkpoint_path: str = "ml/artifacts/mobilenet_best.pth",
    splits_path: str = "ml/data/splits/splits.json",
    metrics_out: str = "ml/reports/mobilenet_metrics.json",
    cm_out: str = "ml/reports/mobilenet_confusion_matrix.png",
    device_name: str = "auto",
) -> Dict:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    # Device
    if device_name != "auto":
        device = torch.device(device_name)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\n--- Evaluating MobileNetV2 on Held-Out Test Set ---")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_mobilenet_model(num_classes=len(CLASSES), pretrained=False, freeze_features=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Test transforms
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    with open(splits_path, "r") as f:
        manifest = json.load(f)
    full = manifest.get("full", manifest.get("splits", manifest))
    test_split = full["test"]
    test_files = test_split.get("files") or test_split.get("filepaths")

    test_ds = TrashNetDataset(test_files, test_split["labels"], transform=eval_transform)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    test_acc = accuracy_score(y_true, y_pred) * 100.0
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    clf_report = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )

    pred_counts = {CLASSES[i]: int(np.sum(y_pred == i)) for i in range(len(CLASSES))}

    metrics = {
        "model_name": "MobileNetV2",
        "best_epoch": checkpoint.get("epoch"),
        "best_val_acc": checkpoint.get("val_acc"),
        "best_val_loss": checkpoint.get("val_loss"),
        "test_metrics": {
            "test_sample_count": len(y_true),
            "test_accuracy": round(test_acc, 2),
            "macro_precision": round(macro_p * 100.0, 2),
            "macro_recall": round(macro_r * 100.0, 2),
            "macro_f1": round(macro_f1 * 100.0, 2),
            "weighted_precision": round(weighted_p * 100.0, 2),
            "weighted_recall": round(weighted_r * 100.0, 2),
            "weighted_f1": round(weighted_f1 * 100.0, 2),
        },
        "per_class_metrics": {
            c: {
                "precision": round(clf_report[c]["precision"] * 100.0, 2),
                "recall": round(clf_report[c]["recall"] * 100.0, 2),
                "f1_score": round(clf_report[c]["f1-score"] * 100.0, 2),
                "support": int(clf_report[c]["support"]),
                "predicted_count": pred_counts[c],
            }
            for c in CLASSES
        },
        "confusion_matrix": cm.tolist(),
    }

    # Save metrics JSON
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        title=f"MobileNetV2 Test Confusion Matrix (Acc: {test_acc:.2f}%)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    plt.savefig(cm_out, dpi=150)
    plt.close()

    print(f"\n--- Evaluation Completed ---")
    print(f"Test Accuracy:   {test_acc:.2f}%")
    print(f"Macro Precision: {macro_p * 100.0:.2f}%")
    print(f"Macro Recall:    {macro_r * 100.0:.2f}%")
    print(f"Macro F1-Score:  {macro_f1 * 100.0:.2f}%")
    print(f"Metrics saved to: {metrics_out}")
    print(f"Confusion Matrix saved to: {cm_out}\n")

    return metrics


if __name__ == "__main__":
    evaluate_mobilenet()
