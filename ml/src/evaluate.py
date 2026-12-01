import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plotting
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

from dataset import get_dataloaders, CLASSES, CLASS_TO_IDX
from model import WasteCNN


def evaluate_model(
    checkpoint_path: str = "ml/artifacts/best_model.pth",
    splits_manifest: str = "ml/data/splits/splits.json",
    metrics_out: str = "ml/reports/metrics.json",
    cm_out: str = "ml/reports/confusion_matrix.png",
    device_name: str = "auto",
) -> Dict:
    """Evaluates the best checkpoint on the held-out test split."""
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    # Device selection
    if device_name != "auto":
        device = torch.device(device_name)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\n--- Loading Checkpoint for Test Evaluation ---")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_cfg = checkpoint.get("model_config", {})
    num_classes = model_cfg.get("num_classes", len(CLASSES))

    # Initialize model and load weights
    model = WasteCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load Test DataLoader (always full held-out test set: 380 images)
    _, _, test_loader = get_dataloaders(
        manifest_path=splits_manifest,
        batch_size=16,
        use_subset=False,
    )

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # 1. Test Accuracy
    test_acc = accuracy_score(y_true, y_pred) * 100.0

    # 2. Precision, Recall, F1 (Macro & Weighted)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # 3. Baseline Comparison: Majority Class Predictor
    classes_counts = np.bincount(y_true, minlength=len(CLASSES))
    majority_class_idx = int(np.argmax(classes_counts))
    majority_class_name = CLASSES[majority_class_idx]
    baseline_acc = (classes_counts[majority_class_idx] / len(y_true)) * 100.0

    # 4. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

    # 5. Per-class report
    clf_report = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )

    # Prediction count per class
    pred_counts_by_class = {
        CLASSES[i]: int(np.sum(y_pred == i)) for i in range(len(CLASSES))
    }
    actual_counts_by_class = {
        CLASSES[i]: int(np.sum(y_true == i)) for i in range(len(CLASSES))
    }

    metrics = {
        "model_name": model_cfg.get("model_name", "WasteCNN"),
        "best_epoch": checkpoint.get("epoch"),
        "best_val_loss": checkpoint.get("val_loss"),
        "best_val_acc": checkpoint.get("val_acc"),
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
        "baseline_comparison": {
            "majority_class": majority_class_name,
            "majority_class_sample_count": int(classes_counts[majority_class_idx]),
            "naive_baseline_accuracy": round(baseline_acc, 2),
            "model_lift_over_baseline": round(test_acc - baseline_acc, 2),
        },
        "per_class_metrics": {
            c: {
                "precision": round(clf_report[c]["precision"] * 100.0, 2),
                "recall": round(clf_report[c]["recall"] * 100.0, 2),
                "f1_score": round(clf_report[c]["f1-score"] * 100.0, 2),
                "support": int(clf_report[c]["support"]),
                "predicted_count": pred_counts_by_class[c],
            }
            for c in CLASSES
        },
        "confusion_matrix": cm.tolist(),
    }

    # Save metrics JSON
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[Saved Metrics] Saved evaluation metrics to: {metrics_out}")

    # Plot & Save Confusion Matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    plt.title("WasteVision AI - Test Set Confusion Matrix", fontsize=14, pad=15)
    plt.colorbar()
    tick_marks = np.arange(len(CLASSES))
    plt.xticks(tick_marks, CLASSES, rotation=45, ha="right", fontsize=11)
    plt.yticks(tick_marks, CLASSES, fontsize=11)

    # Annotate numbers in confusion matrix squares
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{cm[i, j]}",
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    plt.ylabel("Actual True Category", fontsize=12)
    plt.xlabel("Predicted Category", fontsize=12)
    plt.tight_layout()
    plt.savefig(cm_out, dpi=200)
    plt.close()
    print(f"[Saved Plot] Saved confusion matrix visualization to: {cm_out}")

    print("\n================== Evaluation Results ==================")
    print(f"Test Accuracy:           {test_acc:.2f}%")
    print(f"Macro F1-Score:          {macro_f1 * 100.0:.2f}%")
    print(f"Weighted F1-Score:       {weighted_f1 * 100.0:.2f}%")
    print(f"Naive Baseline Acc:      {baseline_acc:.2f}% (Majority class: {majority_class_name})")
    print(f"Model Lift Over Baseline: +{test_acc - baseline_acc:.2f}%")
    print("---------------------------------------------------------")
    print(f"{'Class':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
    for c in CLASSES:
        p = metrics["per_class_metrics"][c]["precision"]
        r = metrics["per_class_metrics"][c]["recall"]
        f1 = metrics["per_class_metrics"][c]["f1_score"]
        sup = metrics["per_class_metrics"][c]["support"]
        print(f"{c:<12} {p:>8.2f}% {r:>8.2f}% {f1:>8.2f}% {sup:>8d}")
    print("=========================================================\n")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate WasteCNN on Test Split")
    parser.add_argument("--checkpoint", type=str, default="ml/artifacts/best_model.pth")
    parser.add_argument("--manifest", type=str, default="ml/data/splits/splits.json")
    parser.add_argument("--metrics_out", type=str, default="ml/reports/metrics.json")
    parser.add_argument("--cm_out", type=str, default="ml/reports/confusion_matrix.png")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        splits_manifest=args.manifest,
        metrics_out=args.metrics_out,
        cm_out=args.cm_out,
        device_name=args.device,
    )
