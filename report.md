# Assignment 1: Leaf Image Classification with MLP

**Course:** STA326 — Statistics and Data Science, SUSTech  
**Date:** April 7, 2026

## 1. Task Overview

This assignment implements a Multi-Layer Perceptron (MLP) for leaf image classification on the LeavesDataset (18,353 images, 176 classes). The dataset is split 80/20 into train/validation sets from `train.csv`; a separate `test.csv` is used for final inference.

**Input:** 224×224 RGB images flattened to 150,528-dim vectors  
**Output:** 176-class softmax prediction  
**Metric:** Top-1 accuracy. The dataset is approximately class-balanced (~104 images/class), so accuracy is an appropriate and interpretable metric. Macro-F1 would give similar rankings given the balanced distribution.


## 2. Implementation

### Dataset & Preprocessing

`LeavesDataset` loads images from `train.csv` and splits by index (first 80% train, last 20% valid). Transforms:

- **Train:** Resize→256, RandomCrop→224, RandomHorizontalFlip, ColorJitter, Normalize (ImageNet stats)
- **Val/Test:** Resize→224, Normalize

DataLoader: `batch_size=128`, `num_workers=4`, `pin_memory=True`.

### Model Architecture

```
MLP(input_dim=150528, hidden_dim=H, num_layers=L, use_bn, dropout)
  Linear(150528→H) → [BN] → ReLU → [Dropout]  ×L
  Linear(H→176)
```

### Training Setup

- **Loss:** CrossEntropyLoss  
- **Optimizer:** Adam (lr=1e-3, weight_decay varies)  
- **Scheduler:** CosineAnnealingLR(T_max=epochs)  
- **Seed:** 42 for reproducibility


## 3. Hyperparameter Analysis

All experiments use Adam, lr=1e-3 unless noted. Best validation accuracy reported.

| Exp | Dim | L | BN | Drop | WD | Ep | Sched | Val Acc |
|---|---|---|---|---|---|---|---|---|
| E01 | 512 | 3 | No | 0 | 0 | 20 | — | 2.70% |
| E02 | 512 | 3 | No | 0.3 | 0 | 20 | — | 2.70% |
| E03 | 512 | 3 | No | 0.5 | 0 | 20 | — | 2.70% |
| E04 | 512 | 3 | No | 0 | 1e-4 | 20 | — | 2.70% |
| E05 | 512 | 3 | Yes | 0 | 0 | 20 | — | 39.36% |
| E06 | 512 | 3 | Yes | 0.3 | 0 | 20 | — | 30.43% |
| E07 | 512 | 3 | Yes | 0 | 1e-4 | 20 | — | 27.20% |
| E08 | 512 | 3 | Yes | 0 | 0 | 50 | — | 45.52% |
| E09 | 512 | 5 | Yes | 0 | 0 | 20 | — | 48.92% |
| E10 | 1024 | 3 | Yes | 0 | 0 | 20 | — | 50.59% |
| E11 | 1024 | 5 | Yes | 0 | 0 | 20 | — | 55.76% |
| E12 | 1024 | 5 | Yes | 0 | 0 | 100 | Cosine | **67.72%** |
| E13 | 1024 | 6 | Yes | 0 | 0 | 100 | Cosine | 67.39% |
| E14 | 2048 | 5 | Yes | 0 | 0 | 100 | Cosine | 67.61% |
| E15 | 1024 | 5 | Yes | 0.2 | 1e-4 | 100 | Cosine | 66.71% |

**Key findings:**

- **BN is essential.** Without BN all models stagnate at ~2.7% (near random chance for 176 classes). BN stabilizes gradient flow through the deep flattened-input network; adding it alone jumps accuracy to 39.4%.
- **Depth and width are complementary.** Layers 3→5 (+9.6%) and dim 512→1024 (+11.2%) each help independently; combining both gives 55.8%.
- **Cosine annealing + more epochs is the biggest single jump** (55.8%→67.7%). The scheduler prevents the optimizer from getting stuck in sharp minima late in training.
- **Regularization hurts here.** Dropout and weight decay both reduce accuracy. The model is already overfitting (train ~99% vs val ~67%), but the gap is driven by the MLP's lack of spatial invariance rather than parameter count — regularization cannot fix this structural limitation.


## 4. Learning Curves

![bn_baseline (20 epochs): train acc ~71%, val acc ~39%](experiments/bn_baseline_20260407_174221.png)

*Figure 1: bn_baseline — 3-layer MLP with BN, 20 epochs. Validation loss is noisy and diverges from training loss, indicating overfitting begins early.*

![bn_dim1024_l5_cos_e100 (100 epochs): train acc ~99%, val acc ~67.7%](experiments/bn_dim1024_l5_cos_e100_20260407_185843.png)

*Figure 2: Best model — 5-layer MLP, hidden=1024, BN, cosine annealing, 100 epochs. Training accuracy reaches ~99% while validation plateaus at ~67%, showing a significant train-val gap. The cosine schedule produces smooth convergence without late-stage spikes.*

The train-val gap (~30%) is a structural limitation of the MLP: flattening 224×224 images discards all spatial structure, making the model sensitive to pose, lighting, and background variation. This cannot be resolved by regularization alone — a CNN would exploit local spatial features to close this gap.


## 5. Evaluation & Error Analysis

**Best result:** 67.72% validation accuracy (`bn_dim1024_l5_cos_e100`).

**Error analysis:** The primary failure mode is inter-class confusion among visually similar leaf species. MLP operates on raw pixel vectors without translation invariance, so the same leaf photographed at different positions or scales produces very different input representations. Within the MLP constraint, the architecture is near-optimal: scaling to 6 layers or 2048 dims yields <0.3% improvement, confirming diminishing returns from further capacity increases.
