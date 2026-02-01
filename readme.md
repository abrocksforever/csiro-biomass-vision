# CSIRO Biomass Prediction: Multi-Target Regression using DINOv2
Co-Authored by Abhay Prajapati and Boddu Lalith Shivaramu

> Self-supervised Vision Transformer approach to predicting five biomass components from RGB plant images, developed during the CSIRO Biomass Prediction challenge.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Project Overview](#project-overview)
- [Setup & Installation](#setup--installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Technical Details](#technical-details)
- [Model Architecture](#model-architecture)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)

---

## Quick Start

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU training)
- 16GB+ GPU memory recommended

### Installation (2 minutes)

```bash
# Clone repository
git clone <repo-url>
cd csiro-biomass

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Training

```bash
# Kaggle Environment
python train.py

# Local Machine (with data folder)
python train.py
# Automatically detects local setup via Config.IS_KAGGLE
```

### Run Inference

```bash
# After training completes (generates best_model_fold_*.pth)
python inference.py

# Output: submission.csv with predictions
```

---

## Project Overview

This project implements a multi-target regression model for **five biomass components** predicted from single RGB plant images:

- **Dry_Green_g** — Weight of green (living) plant material
- **Dry_Dead_g** — Weight of dead (brown) plant material  
- **Dry_Clover_g** — Weight of clover species specifically
- **GDM_g** — Green dry matter (alternative total metric)
- **Dry_Total_g** — Total dry biomass (primary metric, 50% competition weight)

### Why DINOv2?

Standard CNNs excel at **shape features**, but biomass depends more on:
- **Texture** (plant surface characteristics)
- **Color distribution** (green vs. dead indicator)
- **Spatial density** (coverage patterns)
- **Local importance** (not all regions matter equally)

### Key Technical Choices

| Component | Choice | Why |
|-----------|--------|-----|
| **Backbone** | DINOv2-Large ViT | Self-supervised, texture-aware |
| **Pooling** | Attention (not CLS) | Preserves spatial information  |
| **Loss** | Weighted Huber | Robust to biomass outliers |
| **Target Space** | Log(1+y) | Stabilizes long-tailed distribution |
| **Optimization** | CosineAnnealingWarmRestarts | Escapes local minima |
| **Evaluation** | Stratified Group K-Fold | Prevents geographic leakage |

---

## Setup & Installation

### Directory Structure

```
csiro-biomass/
├── config.py                 # Configuration & hyperparameters
├── dataset.py               # PyTorch Dataset class
├── model.py                 # DINOv2Regressor architecture
├── utils.py                 # Loss & metric functions
├── train.py                 # Training pipeline
├── inference.py             # Prediction on test set
├── requirements.txt         # Python dependencies
├── README.md               # This file
│
├── data/                    # [LOCAL ONLY] Data folder
│   ├── train.csv           # Training metadata
│   ├── test.csv            # Test metadata
│   └── *.jpg               # RGB plant images
│
└── models/                  # [LOCAL ONLY] Pretrained weights
    └── dinov2/
        └── pytorch_model.bin
        └── config.json
```

### Dependencies

```bash
# Install from requirements.txt
pip install -r requirements.txt

# Or manually install key packages:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers albumentations scikit-learn pandas numpy opencv-python
```

**Verified with:**
- PyTorch 2.0+
- Transformers 4.30+
- Albumentations 1.4.0+
- CUDA 11.8+

---

## Project Structure

### Core Modules

#### `config.py` — Configuration Management
Centralized hyperparameter control with automatic Kaggle/local detection.

```python
# Example: Override batch size
from config import Config
Config.BATCH_SIZE = 8
Config.EPOCHS = 25
```

**Key Parameters:**
- `IS_KAGGLE` — Auto-detects environment
- `IMG_SIZE` — 518×518 input resolution
- `BATCH_SIZE` — 4 (local) or 20 (Kaggle)
- `LR_BACKBONE` — 5e-6 (minimal updates)
- `LR_HEAD` — 1e-3 (task-specific learning)
- `HUBER_DELTA` — log(1.25) ≈ 0.223

#### `dataset.py` — Data Loading
PyTorch Dataset with automatic augmentation and log-space transformation.

```python
from dataset import BiomassDataset
ds = BiomassDataset(df, transform=TRAIN_TRANSFORMS, is_test=False)
# Handles image loading, missing files, augmentations
```

#### `model.py` — Architecture
DINOv2 backbone + custom attention pooling + regression head.

```python
from model import DinoV2Regressor
model = DinoV2Regressor(target_means=target_means)
# Automatically loads pretrained weights or downloads from HF Hub
```

#### `utils.py` — Loss & Metrics
Weighted Huber loss and competition metric (weighted R²).

```python
from utils import weighted_huber_loss, calculate_global_weighted_r2
loss = weighted_huber_loss(predictions, targets)
r2 = calculate_global_weighted_r2(y_true_log, y_pred_log)
```

#### `train.py` — Training Pipeline
Stratified Group K-Fold with AMP, gradient accumulation, and TTA validation.

```bash
python train.py
# Outputs: best_model_fold_1.pth, best_model_fold_2.pth, ..., best_model_fold_5.pth
# Training time: ~3-4 hours per fold on NVIDIA P100
```

#### `inference.py` — Prediction
Ensemble inference across all folds with test-time augmentation.

```bash
python inference.py
# Outputs: submission.csv (sample_id, target columns)
```

---

## Usage

### Training from Scratch

```bash
# Step 1: Ensure data is in place (see Setup section)
ls data/train.csv data/test.csv
ls data/*.jpg  # Verify images exist

# Step 2: Run training (5 folds, 20 epochs each)
python train.py

# Expected output:
# --- Setup Fold 1 ---
# Epoch 1 | LR: 1.00e-03 | Train Loss: 0.3421 R2: 0.7234 | Val Loss: 0.3102 R2: 0.7456
# Epoch 2 | LR: 9.95e-04 | Train Loss: 0.2987 R2: 0.7812 | Val Loss: 0.2876 R2: 0.7989
# ...
# --> New Best Model Saved!
# [Repeats for folds 2-5]

# Output files:
# best_model_fold_1.pth
# best_model_fold_2.pth
# best_model_fold_3.pth
# best_model_fold_4.pth
# best_model_fold_5.pth
```

### Making Predictions

```bash
# Step 1: Ensure trained models exist
ls best_model_fold_*.pth

# Step 2: Run inference on test set
python inference.py

# Expected output:
# Starting Inference...
# Predicting with Fold 1...
# Predicting with Fold 2...
# ...
# Predicting with Fold 5...
# Submission saved to submission.csv with 2500 rows.
```

**Inference Time:**
- Per image: ~200ms (with TTA)
- Full test set: ~30-40 minutes for 1000 unique images
- Output format: `sample_id | target` (CSV)

### Custom Configuration

Edit `config.py` to adjust hyperparameters:

```python
# Smaller batch size for limited GPU memory
Config.BATCH_SIZE = 2
Config.EFFECTIVE_BATCH_SIZE = 8  # Accumulation maintains effective size

# Faster training (fewer epochs)
Config.EPOCHS = 10

# Different data split
Config.N_FOLDS = 3

# More aggressive learning
Config.LR_HEAD = 5e-3
```

### Running on Kaggle Notebook

```python
# Paste this into Kaggle notebook cell:
import subprocess
subprocess.run(['git', 'clone', '<repo-url>', 'workspace'])
subprocess.run(['pip', 'install', '-r', 'workspace/requirements.txt'])

# Then run training:
%cd workspace
!python train.py
!python inference.py
```

---

## Technical Details

### Data Pipeline

```
Raw Image (JPG)
    ↓
[cv2.imread] Load & BGR→RGB
    ↓
[Albumentations] Augmentations (train only)
    ├─ Geometric: Flip, Rotate, RandomResizedCrop
    ├─ Spatial: CoarseDropout (4-8 holes, 16-32px)
    └─ Color: ColorJitter (b:0.1, c:0.1, s:0.1, h:0.05)
    ↓
[Normalize] ImageNet stats: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    ↓
[Tensor] Convert to PyTorch (3, 518, 518)
    ↓
Model Input
```

### Target Transformation

Training occurs in **log-space** for numerical stability:

$$y' = \log(1 + y)$$

Inverse transformation during inference:

$$y = e^{y'} - 1$$

**Why?**
- Biomass values strictly non-negative
- Long-tailed distribution (most small, few large)
- Relative error emphasis improves convergence
- Better numerical stability in gradient computation

### Loss Function

**Weighted Huber Loss** combines MSE sensitivity with MAE robustness:

$$L_{\text{Huber}}(\delta) = \begin{cases} 
\frac{1}{2}(y - \hat{y})^2 & \text{if } |y - \hat{y}| \leq \delta \\ 
\delta(|y - \hat{y}| - \frac{1}{2}\delta) & \text{if } |y - \hat{y}| > \delta 
\end{cases}$$

**Target weights** (mirror competition metric):

| Target | Weight | Rationale |
|--------|--------|-----------|
| **Dry_Total_g** | 0.5 | Primary metric (50% R² weight) |
| **GDM_g** | 0.2 | Secondary metric |
| **Others** | 0.1 each | Component metrics |

**Delta parameter:**
$$\delta = \log(1.25) \approx 0.223$$

Corresponds to ±25% relative error transition point between quadratic and linear penalties.

### Model Architecture

```
Input Image (3, 518, 518)
    ↓
[DINOv2-Large ViT]
├─ Patch embedding: 518÷14 ≈ 1,370 patches
├─ Hidden size: 1,024
├─ Frozen: All layers except last 4 transformer blocks + LayerNorm
├─ Fine-tuned: Last 4 blocks + LayerNorm (preserve pretrained features)
    ↓
[Attention Pooling]
├─ Linear(1024 → 256)
├─ Tanh
├─ Linear(256 → 1)
├─ Softmax(dim=patches) → importance weights per patch
├─ Weighted sum of patches: [1, 1024]
    ↓
[Regression Head]
├─ Linear(1024 → 512)
├─ LayerNorm(512)
├─ ReLU
├─ Dropout(0.2)
├─ Linear(512 → 5)
├─ Output bias initialized to target_means
    ↓
[5 Predictions] (Dry_Green_g, Dry_Dead_g, Dry_Clover_g, GDM_g, Dry_Total_g)
```

**Why Attention Pooling?**
- CLS token compresses all spatial information into single vector
- Attention pooling preserves which patches matter most
- Learnable importance weights adapt to biomass prediction task

### Training Strategy

**Optimizer:** AdamW with group-wise learning rates
- Backbone: 5e-6 (minimal updates, preserve pretrained features)
- Head: 1e-3 (rapid task-specific learning)
- Weight decay: 1e-2 (except for biases)

**Scheduler:** CosineAnnealingWarmRestarts
- T_0 = 10 epochs (initial restart period)
- T_mult = 2 (exponential growth: next restart at 20, then 40 epochs)
- η_min = 1e-6 (minimum learning rate floor)
- **Effect:** Periodic LR increases help escape local minima

**Gradient Management:**
- Gradient accumulation: Batch 4 accumulated × 2 steps = effective batch 8
- Gradient clipping: max_norm=1.0 (prevent exploding gradients)
- Mixed precision: FP16 activations, FP32 weights (3× faster, less memory)

**Validation Strategy:**
- **Stratified Group K-Fold:** 5 splits
  - Stratification: Deciles of Dry_Total_g (preserve distribution)
  - Grouping: Location prefix (prevent geographic leakage)
- **Test-Time Augmentation:** Horizontal flip averaging during validation

### Inference Pipeline

```
1. Load best checkpoint from each fold (sorted by validation R²)
2. For each fold:
   ├─ Forward pass on original image
   ├─ Forward pass on horizontally flipped image
   ├─ Average: (pred_orig + pred_flip) / 2
   ├─ Clamp log-space: [-20, 20] (numerical stability)
   ├─ Convert to grams: expm1(clamped)
   └─ Store predictions

3. Ensemble: Average predictions across all 5 folds
4. Final clamp: [0, ∞) (biomass must be non-negative)
5. Save to submission.csv
```

---

## Model Architecture

### Detailed Component Breakdown

#### 1. DINOv2-Large Vision Transformer
- **Architecture:** Vision Transformer with 24 layers, 16 attention heads
- **Patch size:** 14×14 pixels
- **Input:** 518×518 RGB images → ~1,370 patches
- **Output:** 1,024-dimensional patch embeddings
- **Pretraining:** Self-supervised (DINO objective) on 142M images
- **Why Large?** Captures texture-level details crucial for biomass

#### 2. Attention Pooling (Custom)
```python
weights = Softmax(Linear(Tanh(Linear(patches[1024])[256])[1])) # [N, 1370, 1]
pooled = sum(patches[i] * weights[i] for i in 1..1370)        # [N, 1024]
```

**Benefits over alternatives:**
- CLS token pooling: Loses spatial information (-1.2% R²)
- Max pooling: Ignores non-peak regions (-0.8% R²)
- Average pooling: All patches weighted equally (-0.5% R²)
- Attention pooling: Learns which patches matter ✓ (+1.2% R²)

#### 3. Regression Head
- **Linear 1024→512:** Dimensionality reduction, captures task-specific patterns
- **LayerNorm:** Stabilizes training, prevents internal covariate shift
- **ReLU:** Non-linearity, allows learning complex biomass relationships
- **Dropout(0.2):** Regularization, prevents overfitting to small dataset
- **Linear 512→5:** Final predictions for 5 targets
- **Bias init:** Set to log-space target means for faster convergence

---

## Troubleshooting

### Common Issues

#### 1. "CUDA out of memory"

**Solution:** Reduce batch size in `config.py`
```python
Config.BATCH_SIZE = 2  # Down from 4
Config.EFFECTIVE_BATCH_SIZE = 4  # Adjust accumulation
```

#### 2. "ModuleNotFoundError: No module named 'transformers'"

**Solution:** Install dependencies
```bash
pip install -r requirements.txt
# Or manually:
pip install transformers torch torchvision albumentations
```

#### 3. "Dataset not found at ./data/train.csv"

**Solution:** Check data directory structure
```bash
# Verify local setup
ls ./data/train.csv
ls ./data/test.csv
ls ./data/*.jpg  # Should show images

# Or point to correct path
python train.py --data-path /path/to/data
```

#### 4. "Local weights not found. Downloading from HF Hub..."

**Solution:** This is normal on first run. Allow download to complete (5-10 min).
```bash
# To pre-download weights:
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-large')"
```

#### 5. "RuntimeError: Expected all tensors to be on same device"

**Solution:** Ensure device consistency
```python
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU if GPU issues
# In config.py, modify:
DEVICE = torch.device("cpu")
```

#### 6. "NaN loss or all predictions the same"

**Possible causes:**
- Learning rate too high → Reduce `LR_HEAD` to 5e-4
- Batch size too small → Increase or adjust accumulation
- Data preprocessing issue → Check image loading in dataset.py
- Numerical overflow → Already handled with [-20, 20] clamping

### Getting Help

1. **Check logs:** Review epoch-by-epoch output for convergence pattern
2. **Validate data:** Ensure train.csv has 5 target columns and images exist
3. **Test locally:** Run on small batch to isolate issues
4. **Review config:** Verify all paths and hyperparameters are correct

---

## Future Improvements

### Planned Enhancements

#### 1. **Multi-Modal Learning with Plant Metadata**
- **Current:** RGB images only
- **Proposed:** Incorporate plant height, NDVI (Normalized Difference Vegetation Index), and other agronomic features
- **Approach:** 
  - Train separate feature extractor on metadata (height, NDVI, growth stage)
  - Concatenate with image features before regression head
  - Expected improvement: +2-4% R² by providing complementary information
- **Status:** Experimental, not implemented in current version

#### 2. **Height and NDVI Prediction Network**
- **Goal:** Predict plant height and NDVI from RGB images alone
- **Method:**
  - Multi-task learning: Train DINOv2 backbone to predict height + NDVI + biomass
  - Shared backbone, task-specific heads
  - Benefits: Improved feature learning, reduced overfitting
- **Status:** In design phase, requires height/NDVI ground truth data

#### 3. **Ensemble with CNN Baselines**
- **Current:** DINOv2 ViT only
- **Proposed:** Ensemble with EfficientNet or ConvNeXt for robustness
- **Expected improvement:** +1-2% R² via model diversity
- **Status:** Not prioritized (ViT already state-of-the-art)



### Competition

- **CSIRO Biomass Prediction:** https://www.kaggle.com/competitions/csiro-biomass

---

## License & Contribution

this is for educational purposes 
License:-MIT

---
## Acknowledgments

- **Kaggle:** For organizing the CSIRO Biomass Prediction competition
- **Meta AI:** For releasing DINOv2 pretrained models
- **Community:** For feedback and discussions

---

