# WasteVision AI – Machine Learning Subsystem (Phase 2)

Intelligent waste classification pipeline utilizing a custom PyTorch Convolutional Neural Network (CNN) trained on the **TrashNet** dataset with hardware acceleration on Apple Silicon MPS (Metal Performance Shaders).

---

## 1. Dataset Source & Attribution

- **Dataset**: [TrashNet (Gary Thung & Mindy Yang)](https://github.com/garythung/trashnet)
- **Origin**: Stanford University CS229 (Machine Learning) final project.
- **Classes**: 6 categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).
- **Total Valid Images**: 2,527 verified RGB images (all checked for PIL integrity and SHA256 duplicate detection; 3 duplicate images detected).
- **Format & Resolution**: Resized to $128 \times 128$ for custom CNN feature extraction.

### Actual Class Distribution
| Category | Total Count | Percentage |
| :--- | :--- | :--- |
| **Paper** | 594 | 23.51% |
| **Glass** | 501 | 19.83% |
| **Plastic** | 482 | 19.07% |
| **Metal** | 410 | 16.22% |
| **Cardboard** | 403 | 15.95% |
| **Trash** | 137 | 5.42% |
| **Total** | **2,527** | **100.0%** |

---

## 2. Dataset Splitting & Augmentation

Deterministic stratified splitting was implemented using random seed `42`:
- **Training Split (70%)**: 1,768 images
- **Validation Split (15%)**: 379 images
- **Held-out Test Split (15%)**: 380 images

*Note: A stratified quick experiment subset (~800 samples) was also created and benchmarked.*

### Augmentation Strategy
To prevent data leakage, augmentations are applied **only to the training split**:
- Random horizontal flip ($p=0.5$)
- Random rotation ($\pm 15^\circ$)
- Color jitter (brightness $\pm 0.1$, contrast $\pm 0.1$)
- Normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$)

---

## 3. Custom Model Architecture (`WasteCNN`)

`WasteCNN` is a modular, lightweight 3-block convolutional neural network engineered for edge and cloud deployment:

```
Input: Tensor (B, 3, 128, 128)
 │
 ├── [Block 1]: Conv2d(3 -> 32, k=3, p=1) + BatchNorm2d(32) + ReLU + MaxPool2d(2) -> (B, 32, 64, 64)
 ├── [Block 2]: Conv2d(32 -> 64, k=3, p=1) + BatchNorm2d(64) + ReLU + MaxPool2d(2) -> (B, 64, 32, 32)
 ├── [Block 3]: Conv2d(64 -> 128, k=3, p=1) + BatchNorm2d(128) + ReLU + MaxPool2d(2) -> (B, 128, 16, 16)
 │
 ├── [Pooling]: AdaptiveAvgPool2d((4, 4)) -> (B, 128, 4, 4)
 │
 └── [Classifier Head]:
       ├── Flatten -> 2,048 features
       ├── Linear(2,048 -> 128) + ReLU
       ├── Dropout(p=0.4)
       └── Linear(128 -> 6) -> Output: 6 Class Logits
```

- **Total Parameters**: 356,742 (100% trainable, ~1.4 MB in FP32)
- **Loss Function**: `torch.nn.CrossEntropyLoss()`
- **Optimizer**: `torch.optim.Adam(lr=0.001, weight_decay=1e-4)`

---

## 4. Training Execution & Results

- **Hardware**: Apple M2 GPU via Metal Performance Shaders (`mps`).
- **Batch Size**: 16
- **Epoch Time**: ~7.8s per epoch on full dataset.
- **Early Stopping**: Patience = 3 epochs without validation loss improvement.

### Epoch History (Full Dataset)
| Epoch | Time | Train Loss | Train Acc | Val Loss | Val Acc | Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 14.9s | 1.4841 | 40.10% | 1.2262 | 57.26% | Saved Best |
| 2 | 8.6s | 1.3273 | 48.64% | 1.1655 | 52.77% | Saved Best |
| 3 | 8.2s | 1.2156 | 54.02% | 1.0779 | 61.74% | Saved Best |
| 4 | 7.6s | 1.1552 | 56.28% | 1.0730 | 62.01% | Saved Best |
| 5 | 7.5s | 1.0981 | 58.03% | 1.2593 | 52.24% | (Patience 1/3) |
| 6 | 7.5s | 1.0544 | 60.69% | 0.9878 | 64.91% | Saved Best |
| 7 | 7.6s | 1.0237 | 61.88% | 0.9693 | 60.95% | Saved Best |
| 8 | 7.6s | 1.0008 | 63.91% | 1.0968 | 63.06% | (Patience 1/3) |
| 9 | 8.1s | 0.9798 | 62.78% | **0.9414** | **64.38%** | **Saved Best** |
| 10 | 8.0s | 0.9484 | 63.91% | 1.0357 | 62.01% | (Patience 1/3) |

---

## 5. Test Set Evaluation & Metrics

Evaluated on the independent **held-out test split (380 images)**:

- **Test Accuracy**: **60.53%**
- **Macro F1-Score**: **56.19%**
- **Weighted F1-Score**: **58.12%**
- **Naive Majority Baseline**: **23.42%** (Always predicting `paper`)
- **Performance Lift**: **+37.11%** over random/naive guessing.

### Per-Class Detailed Performance
| Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| **Cardboard** | 71.21% | 78.33% | **74.60%** | 60 |
| **Paper** | 54.49% | 95.51% | **69.39%** | 89 |
| **Plastic** | 65.45% | 49.32% | **56.25%** | 73 |
| **Glass** | 54.17% | 51.32% | **52.70%** | 76 |
| **Trash** | 63.64% | 35.00% | **45.16%** | 20 |
| **Metal** | 80.00% | 25.81% | **39.02%** | 62 |

---

## 6. How to Rerun Pipeline

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Prepare splits and verify dataset
python ml/src/dataset.py

# 3. Train on full dataset (MPS GPU auto-detected)
PYTHONPATH=ml/src python ml/src/train.py --full --epochs 10 --batch_size 16

# 4. Evaluate checkpoint on test set
PYTHONPATH=ml/src python ml/src/evaluate.py
```

---

## 7. Known Limitations & Phase 3 Roadmap

1. **Inter-class Visual Ambiguity**: Glass, plastic bottles, and metal cans share transparency and metallic reflections that cause confusion under single white-background photography.
2. **Class Imbalance in 'Trash'**: The `trash` category has only 137 samples vs 594 in `paper`. In Phase 3, focal loss or class weighting will improve minority recall.
3. **Next Step (Phase 3)**: Expose `POST /api/classify` in FastAPI, loading `ml/artifacts/best_model.pth` for live browser inference.
