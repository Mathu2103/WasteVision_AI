import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# 6 Target Waste Categories
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}

# Normalization constants (standard ImageNet RGB mean & std)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]


def compute_file_sha256(filepath: Path) -> str:
    """Calculates SHA256 checksum to detect exact duplicate files."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_transforms(image_size: Tuple[int, int] = (128, 128)):
    """
    Returns train and eval transforms.
    Data augmentation applied ONLY to training split to prevent test leakage.
    """
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    return train_transform, eval_transform


class WasteDataset(Dataset):
    """PyTorch Dataset for TrashNet waste classification."""

    def __init__(self, file_paths: List[str], labels: List[int], transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def prepare_dataset_splits(
    raw_data_dir: str = "ml/data/raw/dataset-resized",
    output_dir: str = "ml/data/splits",
    seed: int = 42,
    subset_size: int = 800,
) -> Dict:
    """
    Inspects, validates, hashes, and stratifies TrashNet into 70% train / 15% val / 15% test.
    Also creates a stratified subset (~800 images) for rapid experimentation.
    """
    raw_path = Path(raw_data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    valid_images: List[str] = []
    labels: List[int] = []
    seen_hashes: Dict[str, str] = {}
    duplicates: List[Tuple[str, str]] = []
    per_class_counts: Dict[str, int] = {c: 0 for c in CLASSES}

    print(f"Scanning raw images in: {raw_path}")
    for class_name in CLASSES:
        class_folder = raw_path / class_name
        if not class_folder.exists():
            raise FileNotFoundError(f"Missing category folder: {class_folder}")

        files = sorted(os.listdir(class_folder))
        for filename in files:
            if filename.startswith(".") or not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            filepath = class_folder / filename
            try:
                # Integrity check using PIL
                with Image.open(filepath) as img:
                    img.verify()

                # Re-open after verify() to compute checksum
                file_hash = compute_file_sha256(filepath)
                if file_hash in seen_hashes:
                    duplicates.append((str(filepath), seen_hashes[file_hash]))
                else:
                    seen_hashes[file_hash] = str(filepath)

                valid_images.append(str(filepath))
                labels.append(CLASS_TO_IDX[class_name])
                per_class_counts[class_name] += 1
            except Exception as e:
                print(f"Skipping corrupted or invalid image {filepath}: {e}")

    total_valid = len(valid_images)
    print(f"Total verified valid images: {total_valid}")
    print(f"Exact duplicates detected: {len(duplicates)}")
    print(f"Class distribution: {per_class_counts}")

    # Stratified Split: 70% Train, 15% Val, 15% Test
    # Step 1: 70% train, 30% temp (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        valid_images, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    # Step 2: Split temp equally (50% each of 30% = 15% val, 15% test)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    # Quick Experiment Stratified Subset (~800 samples)
    subset_ratio = min(1.0, subset_size / total_valid)
    X_sub_train, _, y_sub_train, _ = train_test_split(
        X_train, y_train, train_size=subset_ratio, random_state=seed, stratify=y_train
    )
    X_sub_val, _, y_sub_val, _ = train_test_split(
        X_val, y_val, train_size=subset_ratio, random_state=seed, stratify=y_val
    )
    X_sub_test, _, y_sub_test, _ = train_test_split(
        X_test, y_test, train_size=subset_ratio, random_state=seed, stratify=y_test
    )

    def count_by_class(y_list):
        return {CLASSES[i]: int(np.sum(np.array(y_list) == i)) for i in range(len(CLASSES))}

    metadata = {
        "dataset_name": "TrashNet",
        "random_seed": seed,
        "total_valid_images": total_valid,
        "duplicates_detected": len(duplicates),
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "total_distribution": per_class_counts,
        "full_splits": {
            "train": {"total": len(X_train), "by_class": count_by_class(y_train)},
            "val": {"total": len(X_val), "by_class": count_by_class(y_val)},
            "test": {"total": len(X_test), "by_class": count_by_class(y_test)},
        },
        "subset_splits": {
            "train": {"total": len(X_sub_train), "by_class": count_by_class(y_sub_train)},
            "val": {"total": len(X_sub_val), "by_class": count_by_class(y_sub_val)},
            "test": {"total": len(X_sub_test), "by_class": count_by_class(y_sub_test)},
        },
    }

    # Save manifest files
    manifest = {
        "metadata": metadata,
        "full": {
            "train": {"files": X_train, "labels": y_train},
            "val": {"files": X_val, "labels": y_val},
            "test": {"files": X_test, "labels": y_test},
        },
        "subset": {
            "train": {"files": X_sub_train, "labels": y_sub_train},
            "val": {"files": X_sub_val, "labels": y_sub_val},
            "test": {"files": X_sub_test, "labels": y_sub_test},
        },
    }

    manifest_path = out_path / "splits.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    metadata_path = out_path / "split_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Splits saved successfully to {manifest_path} and {metadata_path}")
    return metadata


def get_dataloaders(
    manifest_path: str = "ml/data/splits/splits.json",
    batch_size: int = 16,
    use_subset: bool = True,
    image_size: Tuple[int, int] = (128, 128),
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Loads datasets and returns (train_loader, val_loader, test_loader)."""
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    split_key = "subset" if use_subset else "full"
    data = manifest[split_key]

    train_tf, eval_tf = get_transforms(image_size)

    train_ds = WasteDataset(data["train"]["files"], data["train"]["labels"], transform=train_tf)
    val_ds = WasteDataset(data["val"]["files"], data["val"]["labels"], transform=eval_tf)
    test_ds = WasteDataset(data["test"]["files"], data["test"]["labels"], transform=eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    prepare_dataset_splits()
