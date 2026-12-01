import json
import os
import sys
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import WasteCNN
from mobilenet_model import get_mobilenet_model, CLASSES

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]


def load_custom_cnn(checkpoint_path="ml/artifacts/best_model.pth", device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = WasteCNN(num_classes=6).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])
    return model, transform


def load_mobilenet(checkpoint_path="ml/artifacts/mobilenet_best.pth", device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_mobilenet_model(num_classes=6, pretrained=False, freeze_features=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])
    return model, transform


def predict_sample(model, transform, img_path, device="cpu"):
    image = Image.open(img_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=0)

    pred_class = CLASSES[pred_idx.item()]
    conf_pct = conf.item() * 100.0
    all_probs = {CLASSES[i]: round(probs[i].item() * 100.0, 2) for i in range(len(CLASSES))}
    return pred_class, conf_pct, all_probs


def run_benchmark():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    cnn_model, cnn_tf = load_custom_cnn(device=device)
    mbn_model, mbn_tf = load_mobilenet(device=device)

    samples = [
        {
            "name": "User Transparent Water Bottle (on white)",
            "path": "ml/data/test_samples/transparent_bottle_crop.jpg",
            "actual": "plastic",
            "type": "OOD Transparent Plastic on White Canvas"
        },
        {
            "name": "Clear Plastic Bottle (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/plastic/plastic441.jpg",
            "actual": "plastic",
            "type": "Clear Plastic Bottle"
        },
        {
            "name": "Colored Plastic Container (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/plastic/plastic123.jpg",
            "actual": "plastic",
            "type": "Colored Plastic Bottle/Tub"
        },
        {
            "name": "Crumpled Plastic Item (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/plastic/plastic316.jpg",
            "actual": "plastic",
            "type": "Crumpled Plastic"
        },
        {
            "name": "Glass Bottle (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/glass/glass183.jpg",
            "actual": "glass",
            "type": "Clear/Green Glass Bottle"
        },
        {
            "name": "Cardboard Box (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/cardboard/cardboard24.jpg",
            "actual": "cardboard",
            "type": "Brown Corrugated Cardboard"
        },
        {
            "name": "Paper Document (TrashNet Test)",
            "path": "ml/data/raw/dataset-resized/paper/paper570.jpg",
            "actual": "paper",
            "type": "Printed White Paper"
        },
    ]

    results = []
    print("\n" + "="*85)
    print(f"{'Sample Description':<32} | {'Actual':<9} | {'Custom CNN':<17} | {'MobileNetV2':<17}")
    print("="*85)

    for s in samples:
        if not os.path.exists(s["path"]):
            print(f"File not found: {s['path']}")
            continue

        cnn_pred, cnn_conf, cnn_probs = predict_sample(cnn_model, cnn_tf, s["path"], device)
        mbn_pred, mbn_conf, mbn_probs = predict_sample(mbn_model, mbn_tf, s["path"], device)

        cnn_ok = "PASS" if cnn_pred == s["actual"] else "FAIL"
        mbn_ok = "PASS" if mbn_pred == s["actual"] else "FAIL"

        cnn_str = f"{cnn_pred} ({cnn_conf:.1f}%) [{cnn_ok}]"
        mbn_str = f"{mbn_pred} ({mbn_conf:.1f}%) [{mbn_ok}]"

        print(f"{s['name'][:32]:<32} | {s['actual']:<9} | {cnn_str:<17} | {mbn_str:<17}")

        results.append({
            "sample_name": s["name"],
            "sample_path": s["path"],
            "sample_type": s["type"],
            "actual_label": s["actual"],
            "custom_cnn": {
                "predicted_class": cnn_pred,
                "confidence": round(cnn_conf, 2),
                "is_correct": cnn_pred == s["actual"],
                "probabilities": cnn_probs,
            },
            "mobilenet_v2": {
                "predicted_class": mbn_pred,
                "confidence": round(mbn_conf, 2),
                "is_correct": mbn_pred == s["actual"],
                "probabilities": mbn_probs,
            }
        })

    print("="*85 + "\n")

    out_path = "ml/reports/difficult_samples_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Detailed benchmark results saved to: {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
