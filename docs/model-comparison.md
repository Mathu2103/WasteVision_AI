# WasteVision AI: Model Architecture & Transfer Learning Benchmark

This document provides a technical comparison between the original **WasteCNN** (custom 3-block convolutional neural network trained from scratch) and **MobileNetV2** (transfer learning backbone pretrained on ImageNet-1K).

---

## 1. Why the Original Custom CNN Made Mistakes

When testing the deployed application, a transparent plastic water bottle on a pure white background was misclassified as **Paper (61.9%)** and **Cardboard (16.8%)**, while **Plastic** received only **13.1%**.

The custom CNN struggled for three core reasons:
1. **The Transparency Dilemma:** A transparent bottle does not have its own solid surface color. Against a white background, over 85% of the bottle interior consists of pure white pixels (`#FFFFFF` to `#F5F5F5`).
2. **Feature Extractor Simplicity:** A 3-layer CNN trained from scratch on fewer than 1,800 images learns simple edges, color histograms, and coarse textures. Because white printing paper, napkins, and cardboard are abundant in TrashNet, the model strongly associates flat white/off-white pixel regions with the `paper` category.
3. **Class Dominance & Imbalance:** In TrashNet, `paper` is the largest class (594 images), whereas `plastic` (482 images) has high internal variance (bottles, bags, yogurt cups, colored caps). On the held-out test split, the custom CNN predicted `paper` 156 times out of 380 samples (41% of all test predictions!), resulting in a low paper precision of **54.49%** and a plastic recall of only **49.32%**.

---

## 2. What "Domain Shift" Means

**Domain Shift** (also called *Covariate Shift* or *Out-of-Distribution Data*) occurs when the statistical distribution of images fed to a model in production differs from the images used during training:

| Dimension | TrashNet Training Dataset | User Production Upload |
| :--- | :--- | :--- |
| **Object State** | Crushed/crumpled water bottles, detergent jugs, colored caps | Uncrumpled, pristine PET water bottle |
| **Labels & Branding** | Branded paper wrappers, printed plastic labels | No label, crystal-clear plastic body |
| **Lighting & Background** | Natural room lighting on posterboard with shadows | Digital white backdrop with zero drop shadow |

Because the custom CNN only memorized patterns from the specific visual environment of TrashNet, it failed to generalize to studio-isolated transparent bottles.

---

## 3. What Transfer Learning Means

In traditional machine learning, a model starts with completely randomized weights and learns everything from scratch on your dataset.

**Transfer Learning** is the process of taking a neural network that has already been trained on a massive, diverse dataset (such as ImageNet with 1.4 million images across 1,000 categories) and repurposing its learned visual representations for a new, specialized task (such as classifying 6 waste categories).

Instead of forcing our model to re-learn what an edge, curve, contour, or bottle neck looks like from scratch, we leverage a pre-trained feature extractor.

---

## 4. Why MobileNetV2 is Useful

**MobileNetV2** was developed by Google specifically for high-efficiency computer vision on mobile and edge devices:
- **Inverted Residuals & Linear Bottlenecks:** Uses depthwise separable convolutions that reduce computational cost (FLOPs) and parameter count by ~85% compared to standard convolutions with minimal loss in accuracy.
- **Low Memory & Fast Latency:** At only ~2.23 million parameters and ~8.7 MB checkpoint size, it executes in ~9.26 ms on an Apple Silicon M2 GPU, making it suitable for real-time web applications.

---

## 5. How Pretrained Weights Work

When we specify `weights=MobileNet_V2_Weights.DEFAULT`, PyTorch downloads weights optimized over millions of iterations on ImageNet:
- **Early layers (Layers 0–6):** Detect generic primitives (Gabor-like edge filters, corners, color gradients, texture patches).
- **Middle layers (Layers 7–14):** Combine edges into geometric shapes (cylinders, circles, grids, mesh, ribbed surfaces).
- **Late layers (Layers 15–18):** Assemble parts into object components (bottle necks, caps, handles, rims).

Because ImageNet contains categories such as `water bottle`, `beer bottle`, `wine bottle`, `carton`, and `plate`, the network already understands the geometry of beverage containers.

---

## 6. What "Freezing Layers" Means

During **Phase 1** of transfer learning, we set:
```python
for param in model.features.parameters():
    param.requires_grad = False
```
- **Why freeze?** If we initialized a new classification head with random weights and immediately backpropagated gradients through the entire network, the large initial error gradients would corrupt the pre-trained weights.
- **Benefit:** Only the final linear layer (7,686 parameters) is updated. This quickly aligns the output classes while preserving the pre-trained feature extraction backbone.

---

## 7. What "Fine-Tuning" Means

During **Phase 2**, we unfreeze the topmost convolutional blocks:
```python
model.unfreeze_top_blocks(num_blocks=3)
```
- We train with a much smaller learning rate ($1 \times 10^{-4}$ or $1 \times 10^{-5}$) using `AdamW`.
- This gently adapts the high-level semantic filters to TrashNet's specific lighting and waste textures without destroying the general visual knowledge stored in earlier layers.

---

## 8. Quantitative Benchmark: Custom CNN vs. MobileNetV2

Both models were trained and evaluated on **identical stratified data splits** (70% train / 15% validation / 15% test; 380 held-out test images) with a fixed seed of 42.

| Metric | Custom CNN (`WasteCNN`) | MobileNetV2 (Transfer Learning) | Improvement / Delta |
| :--- | :---: | :---: | :---: |
| **Architecture** | Custom 3-Block CNN | MobileNetV2 (Inverted Residuals) | Industry Standard |
| **Total Parameters** | 356,742 (0.36M) | 2,231,558 (2.23M) | $+1.87\text{M}$ |
| **Input Resolution** | $128 \times 128$ | $224 \times 224$ | $+75\%$ spatial detail |
| **Checkpoint Size** | 4.1 MB | 8.7 MB | $+4.6\text{ MB}$ |
| **Training Time** | ~180 s (15 epochs) | 118.2 s (7 epochs) | **34% faster training** |
| **Mean Inference Latency (M2 MPS)** | 0.62 ms | 9.26 ms | Both $< 10\text{ ms}$ (Real-time) |
| **Best Validation Accuracy** | 64.38% | **83.91%** | **$+19.53\%$** |
| **Held-Out Test Accuracy** | 60.53% | **85.00%** | **$+24.47\%$** |
| **Test Macro Precision** | 64.83% | **85.58%** | **$+20.75\%$** |
| **Test Macro Recall** | 55.88% | **83.53%** | **$+27.65\%$** |
| **Test Macro F1-Score** | 56.19% | **84.11%** | **$+27.92\%$** |

---

## 9. Per-Class Test Performance Comparison

### Test Recall by Category (Ability to Find Items)
| Category | Support | Custom CNN Recall | MobileNetV2 Recall | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Cardboard** | 60 | 78.33% | **80.00%** | $+1.67\%$ |
| **Glass** | 76 | 51.32% | **76.32%** | **$+25.00\%$** |
| **Metal** | 62 | 25.81% | **93.55%** | **$+67.74\%$** |
| **Paper** | 89 | 95.51% | **95.51%** | Maintained |
| **Plastic** | 73 | 49.32% | **80.82%** | **$+31.50\%$** |
| **Trash** | 20 | 35.00% | **75.00%** | **$+40.00\%$** |

### Test Precision by Category (Reliability of Predictions)
| Category | Support | Custom CNN Precision | MobileNetV2 Precision | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Cardboard** | 60 | 71.21% | **97.96%** | $+26.75\%$ |
| **Glass** | 76 | 54.17% | **86.57%** | $+32.40\%$ |
| **Metal** | 62 | 80.00% | **76.32%** | $-3.68\%$ |
| **Paper** | 89 | 54.49% | **85.00%** | **$+30.51\%$** |
| **Plastic** | 73 | 65.45% | **84.29%** | $+18.84\%$ |
| **Trash** | 20 | 63.64% | **83.33%** | $+19.69\%$ |

---

## 10. Diagnostic Sample Benchmark

We tested both models on a dedicated diagnostic suite containing edge cases and representative samples:

| Test Sample | True Category | Custom CNN Result | MobileNetV2 Result | Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **User Transparent Water Bottle (on white)** | `plastic` | ❌ **Paper (61.9%)** | ✅ **Plastic (86.3%)** | MobileNetV2 correctly uses bottle neck/cap geometry; false paper probability dropped from 61.9% to 0.22%. |
| **Clear Plastic Bottle (TrashNet Test)** | `plastic` | ✅ Plastic (39.9%) | ⚠️ Glass (49.2%) | Borderline edge case: both models split probability between clear glass and clear plastic. |
| **Colored Plastic Container (TrashNet Test)** | `plastic` | ✅ Plastic (43.2%) | ✅ **Plastic (92.4%)** | MobileNetV2 shows high confidence on solid plastic. |
| **Crumpled Plastic Item (TrashNet Test)** | `plastic` | ✅ Plastic (89.7%) | ✅ **Plastic (95.5%)** | High confidence across both models. |
| **Glass Bottle (TrashNet Test)** | `glass` | ❌ Paper (50.5%) | ✅ **Glass (68.4%)** | Custom CNN misclassified as paper; MobileNetV2 correctly identified glass. |
| **Cardboard Box (TrashNet Test)** | `cardboard` | ✅ Cardboard (59.4%) | ✅ **Cardboard (89.3%)** | High confidence cardboard detection. |
| **Paper Document (TrashNet Test)** | `paper` | ✅ Paper (51.2%) | ✅ **Paper (92.9%)** | High confidence paper detection. |

---

## 11. What Improved & Remaining Limitations

### What Improved:
1. **Resolution of the Transparent Bottle Bug:** MobileNetV2 classified the user's transparent water bottle on white background as **Plastic with 86.3% confidence**, eliminating the false paper prediction.
2. **Substantial Generalization Lift:** Test accuracy rose from **60.53% to 85.00%**, and macro F1 rose from **56.19% to 84.11%**.
3. **Elimination of the "Paper Sponge" Bias:** Paper precision jumped from 54.49% to 85.00%, preventing ambiguous items from defaulting to paper.

### Remaining Limitations:
1. **Clear Plastic vs. Clear Glass Ambiguity:** Highly transparent uncolored bottles can still exhibit confusion between `glass` and `plastic` because both materials share refractive and transparent optical properties.
2. **Dataset Size Constraints:** TrashNet contains only 2,527 images. While transfer learning mitigates small sample size, real-world deployment would benefit from larger modern recycling datasets (e.g. TACO dataset or WasteNet).
