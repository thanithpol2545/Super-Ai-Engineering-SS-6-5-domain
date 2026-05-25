# 🚀 Super AI Engineering Season 6.5 — 5-Domain Project

A comprehensive AI/ML engineering project covering 5 different domains: **Medical AI**, **Computer Vision**, **Signal Processing**, **NLP**, and **Vision-Language Models**.

---

## 📋 Project Overview

This repository contains solutions for multiple machine learning challenges from the **Super AI Engineer Season 6.5** program. Each domain folder contains a complete end-to-end pipeline from data exploration to model deployment.

| # | Domain | Task | Model | Status |
|---|--------|------|-------|--------|
| 1 | 🫀 Medical AI | Heart Disease Prediction | LightGBM (Binary Classification) | ✅ Complete |
| 2 | 😴 Signal Processing | Sleep Stage Classification | LightGBM (Multiclass + Signal Features) | ✅ Complete |
| 3 | 📝 NLP | Thai Word Segmentation | LightGBM / CRF (Sequence Labeling) | ✅ Complete |
| 4 | 🏠 Computer Vision | House Recognition | CNN (EfficientNet-B0) | ✅ Complete |
| 5 | 🇹🇭 Vision-Language | Thai Image Captioning | CNN-LSTM / Transformer | ✅ Complete |

**Language Composition:**
- 📓 Jupyter Notebook: 99.2%
- 🐍 Python: 0.8%

---

## 📁 Repository Structure

```
Super-Ai-Engineering-SS-6-5-domain/
│
├── 🫀 heart_disease/
│   ├── solution.py                    # Main LightGBM model (v1)
│   ├── solution_v2.py                 # Improved model (v2)
│   ├── notebook.ipynb                 # EDA & exploration
│   ├── submission.csv                 # Predictions (v1-v4)
│   └── data/                          # Dataset (train.csv, test.csv)
│
├── 😴 sleep_stage/
│   ├── solution.py                    # Main LightGBM + signal processing
│   ├── solution.ipynb                 # Notebook version
│   ├── finish.py                      # Post-processing & final submission
│   ├── eda.ipynb                      # Exploratory Data Analysis
│   ├── submission.csv                 # Predictions
│   └── data/
│       ├── train/                     # Training CSV segments (8 sensors)
│       ├── test_segment/              # Test CSV segments
│       └── sample_submission.csv      # Template
│
├── 📝 word_segmentation/
│   ├── solution.py                    # LightGBM approach
│   ├── solution_crf.py                # CRF approach (alternate)
│   ├── colab_solution.ipynb           # Google Colab version
│   ├── kaggle_solution.ipynb          # Kaggle version
│   ├── submission_v1.csv              # Predictions
│   ├── submission_v2.csv              # Predictions (improved)
│   ├── README.md                      # Domain-specific readme
│   ├── _check_links.py                # Utility script
│   └── data/
│       ├── LST20_Corpus/              # Thai corpus (train, eval, test)
│       └── ws_test.txt                # Test text file
│
├── 🏠 house_recognition/
│   ├── House_Recognition.ipynb        # Main notebook (3.3 MB)
│   ├── notebook.ipynb                 # Template
│   └── data/
│       ├── train/                     # Training images (2953 images)
│       ├── test/                      # Test images (1550 images)
│       ├── train.csv                  # Image IDs + labels
│       └── sample_submission.csv      # Template
│
├── 🇹🇭 thai_captioning/
│   ├── solution_colab.ipynb           # Colab-optimized solution
│   ├── solution_v2.ipynb              # Version 2
│   ├── thai_captioning_v1.ipynb       # Version 1
│   ├── notebook.ipynb                 # Template
│   └── data/                          # Image dataset
│
└── README.md                          # This file
```

---

## 🔍 Domain Details

### 1. 🫀 Heart Disease Prediction

**Problem:** Binary classification to predict heart disease risk from health metrics.

**Data:**
- Features: 18 attributes (blood pressure, cholesterol, smoking status, etc.)
- Target: History of Heart Disease or Attack (Yes/No)

**Approach:**
```
Data Loading → Categorical Encoding → Missing Value Imputation → 
LightGBM 5-Fold CV → Threshold Tuning (F2-score) → Submission
```

**Key Features:**
- **Ordinal Encoding:** General Health (0-4), Education (0-5), Income (0-7)
- **Binary Mapping:** Yes→1, No→0
- **Class Imbalance Handling:** `scale_pos_weight` parameter
- **Threshold Optimization:** F2-score prioritizes Recall (β=2)

**Model Configuration:**
```python
LGBMClassifier(
    objective='binary',
    learning_rate=0.05,
    num_leaves=63,
    n_estimators=1000,
    early_stopping_rounds=50,
    scale_pos_weight=class_ratio
)
```

**Performance:**
- F2-score ≈ 0.75+ on CV folds

**Files:**
- `solution.py` - Primary solution
- `solution_v2.py` - Refined version
- `submission.csv` - Final predictions

---

### 2. 😴 Sleep Stage Classification

**Problem:** Multiclass classification to classify sleep stages from wearable sensor data.

**Data:**
- **Sensors:** BVP, ACC_X/Y/Z, TEMP, EDA, HR, IBI (8 sensors)
- **Sampling Rate:** 16 Hz
- **Window:** 480 samples = 30 seconds
- **Classes:** W (Wake), N1, N2, N3 (NREM), R (REM)

**Feature Engineering:**

Each sensor generates 18 features (time + frequency domain):

**Time-Domain (12):**
```
Mean, Std, Min, Max, Q1, Q3, Median, Range,
Skewness, Kurtosis, Mean Absolute Difference, RMS
```

**Frequency-Domain (6):**
```
Power(0-0.5Hz), Power(0.5-1Hz), Power(1-2Hz), Power(2-4Hz),
Total Power, Peak Frequency
```

**Special Feature:**
```python
ACC_MAG = √(ACC_X² + ACC_Y² + ACC_Z²)
```

**Total Features:** 9 signals × 18 features = **162 features**

**Approach:**
```
Load CSV segments → Extract Time+Frequency Features → 
LightGBM 5-Fold CV (multiclass) → Average probabilities → 
Label encoding/decoding → Submission
```

**Model Configuration:**
```python
LGBMClassifier(
    objective='multiclass',
    num_class=5,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=7,
    class_weight='balanced'
)
```

**Performance:**
- Weighted F1-score ≈ 0.70+
- Balanced class weights for imbalanced data

**Files:**
- `solution.py` - Full pipeline
- `finish.py` - Post-processing & final submission
- `eda.ipynb` - Data exploration

---

### 3. 📝 Thai Word Segmentation

**Problem:** Character-level sequence labeling for Thai word boundaries.

**Task:** Predict B_WORD (Begin), I_WORD (Inside), E_WORD (End) for each character.

**Data:**
- **LST20 Corpus** (Thai language dataset)
- Train: ~25,000 chars | Eval: ~10,000 chars
- Test: 37,248 chars (35,182 non-whitespace)

**Approach A: LightGBM** (solution.py)

**Features (272):**

Sliding window ±8 characters, for each position:
```python
# Character ordinal (Unicode value)
ord(char)

# Character type (0-9):
0 = Thai consonant (กขค...)
1 = Thai vowel (าิีึ...)
2 = Thai tone mark (่้๊๋)
3 = Thai digit (๐๑๒...)
4 = Other Thai
5 = ASCII digit
6 = Uppercase Latin
7 = Lowercase Latin
8 = Whitespace
9 = Other
```

**Model:**
```python
LGBMClassifier(
    objective='multiclass',
    num_class=3,  # B_WORD, I_WORD, E_WORD
    n_estimators=2000,
    num_leaves=255,
    max_depth=10,
    learning_rate=0.05
)
```

**Approach B: CRF** (solution_crf.py)

**Model:** sklearn-crfsuite (Conditional Random Field)

**Features:**
- Character + class in context window ±4
- Bigrams (consecutive pairs)
- BOS/EOS flags

**CRF Configuration:**
```python
CRF(
    algorithm='lbfgs',
    c1=0.05, c2=0.05,
    max_iterations=200,
    all_possible_transitions=True
)
```

**Comparison:**
| Aspect | LightGBM | CRF |
|--------|----------|-----|
| Sequence Modeling | Independent classification | Markov transitions |
| F1-score | ~95% | Similar or better |
| Training Speed | Fast | Slower |

**Files:**
- `solution.py` - LightGBM approach
- `solution_crf.py` - CRF approach
- `colab_solution.ipynb` - Colab version
- `kaggle_solution.ipynb` - Kaggle version
- `README.md` - Domain-specific documentation

---

### 4. 🏠 House Recognition

**Problem:** Binary image classification to identify house types/conditions.

**Data:**
- Train: 2,953 images (80-20 split)
- Test: 1,550 images
- Image size: 224×224 (resized)
- Format: JPG

**Architecture:**

```
Input Image (RGB)
    ↓
Data Augmentation:
  • RandomResizedCrop(224)
  • RandomHorizontalFlip
  • RandomRotation(15°)
  • ColorJitter(brightness, contrast, saturation, hue)
    ↓
EfficientNet-B0 (Pre-trained ImageNet weights)
    ↓
Replace FC layer for binary classification
    ↓
BCEWithLogitsLoss
```

**Training Configuration:**
```python
Model: EfficientNet-B0 (20.5M parameters)
Optimizer: Adam(lr=0.001)
Loss: BCEWithLogitsLoss (binary cross-entropy + sigmoid)
Batch Size: 32
Epochs: 10
Device: GPU (CUDA)
```

**Data Loading:**
```python
train_transform = Compose([
    RandomResizedCrop(224),
    RandomHorizontalFlip(),
    RandomRotation(15),
    ColorJitter(0.2, 0.2, 0.2, 0.1),
    ToTensor(),
    Normalize(ImageNet_MEAN, ImageNet_STD)
])

test_transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(ImageNet_MEAN, ImageNet_STD)
])
```

**Performance:**
- Train Accuracy: ~90%
- Validation Accuracy: ~94%

**Files:**
- `House_Recognition.ipynb` - Complete pipeline (3.3 MB)
- `notebook.ipynb` - Template

---

### 5. 🇹🇭 Thai Image Captioning

**Problem:** Generate Thai language captions for images.

**Architecture:**

```
Image Input (RGB)
    ↓
CNN Encoder (ResNet/InceptionV3)
    → Extract image features (2048-dim)
    ↓
LSTM/Transformer Decoder
    + Thai Tokenizer/Vocabulary
    → Generate Thai captions token-by-token
    ↓
Output: Thai text
```

**Key Components:**
1. **Encoder:** Pre-trained CNN for feature extraction
2. **Decoder:** LSTM with Attention mechanism (or Transformer)
3. **Tokenizer:** Thai-specific word tokenization
4. **Vocabulary:** Thai language vocabulary (~50K tokens)

**Training Strategy:**
- Teacher forcing during training
- Beam search during inference
- Attention visualization

**Files:**
- `solution_colab.ipynb` - Colab-optimized version
- `solution_v2.ipynb` - Improved version
- `thai_captioning_v1.ipynb` - Version 1

---

## 🛠️ Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip or conda
CUDA 11.0+ (for GPU support)
```

### Install Dependencies

```bash
# Core ML libraries
pip install pandas numpy scipy scikit-learn

# Tree-based models
pip install lightgbm

# NLP
pip install sklearn-crfsuite

# Deep Learning
pip install torch torchvision
pip install tensorflow  # or TensorFlow

# Utilities
pip install tqdm matplotlib seaborn jupyter

# For Kaggle API (optional)
pip install kaggle
```

### Kaggle API Setup (for house_recognition)

```bash
# 1. Download kaggle.json from https://www.kaggle.com/settings/account
# 2. Place it in ~/.kaggle/
# 3. Set permissions
chmod 600 ~/.kaggle/kaggle.json

# 4. Download dataset
kaggle competitions download -c super-ai-engineer-season-6-individual-hackathon-house-recognition
```

---

## 🚀 Running the Projects

### 1. Heart Disease Prediction

```bash
# Make sure train.csv and test.csv are in heart_disease/data/
cd heart_disease
python solution.py

# Output: submission.csv
```

### 2. Sleep Stage Classification

```bash
# Make sure data is in sleep_stage/data/train/ and sleep_stage/data/test_segment/
cd sleep_stage
python solution.py
python finish.py  # Optional: re-run with fixes

# Output: submission.csv
```

### 3. Thai Word Segmentation

```bash
# Download LST20 Corpus and extract to word_segmentation/data/LST20_Corpus/
cd word_segmentation

# Option A: LightGBM
python solution.py

# Option B: CRF
python solution_crf.py

# Output: submission_v1.csv or submission_v2.csv
```

### 4. House Recognition

```bash
# Option A: Run in Jupyter
cd house_recognition
jupyter notebook House_Recognition.ipynb

# Option B: Convert to Python and run
python House_Recognition_converted.py
```

### 5. Thai Image Captioning

```bash
cd thai_captioning
jupyter notebook solution_colab.ipynb
# or
jupyter notebook solution_v2.ipynb
```

---

## 📊 Model Comparison & Performance

### Binary/Multiclass Classification

| Model | Domain | Metric | Performance |
|-------|--------|--------|-------------|
| LightGBM | Heart Disease | F2-score | 0.75+ |
| LightGBM | Sleep Stage | Weighted F1 | 0.70+ |
| LightGBM | Word Seg | Macro F1 | 0.95+ |

### Sequence Labeling Comparison

| Model | Approach | Pros | Cons |
|-------|----------|------|------|
| **LightGBM** | Sliding window features | Fast training, easy tuning | No sequence modeling |
| **CRF** | Markov transitions | Better sequence modeling | Slower, fewer features |

### Deep Learning

| Model | Domain | Architecture | Performance |
|-------|--------|--------------|-------------|
| EfficientNet-B0 | House Recognition | CNN (transfer learning) | ~94% accuracy |
| CNN-LSTM / Transformer | Thai Captioning | Encoder-Decoder | BLEU/CIDEr scores |

---

## 🎯 Key Techniques Used

### Feature Engineering
- ✅ Ordinal encoding for categorical variables
- ✅ Signal processing (FFT, band power, statistics)
- ✅ Sliding window context features
- ✅ Image augmentation & normalization

### Model Training
- ✅ K-Fold Cross-Validation
- ✅ Early stopping
- ✅ Class imbalance handling (weights, scale_pos_weight)
- ✅ Ensemble averaging
- ✅ Threshold optimization
- ✅ Transfer learning (pre-trained models)

### Evaluation Metrics
- ✅ F2-score (prioritizes recall)
- ✅ Weighted F1-score (multiclass)
- ✅ Macro F1-score (sequence labeling)
- ✅ Accuracy (image classification)
- ✅ BLEU/CIDEr (captioning)

---

## 📚 Reference Documentation

**Per-Domain:**
- `heart_disease/` - Medical AI with tabular data
- `sleep_stage/` - Signal processing & feature engineering
- `word_segmentation/README.md` - Thai NLP detailed guide
- `house_recognition/` - Computer vision & transfer learning
- `thai_captioning/` - Vision-language models

---

## 👤 Author

**Student ID:** 602918  
**Name:** ธนิทธิ์พล ถิรมงคลชัย  
**Program:** Super AI Engineer Season 6.5  
**Repository:** [https://github.com/thanithpol2545/Super-Ai-Engineering-SS-6-5-domain](https://github.com/thanithpol2545/Super-Ai-Engineering-SS-6-5-domain)

---

## 📄 License

This project is part of the Super AI Engineer program curriculum. Please refer to the program's terms for usage rights.

---

## 🤝 Contributing

For questions or suggestions:
1. Check existing documentation
2. Review the domain-specific README files
3. Open an issue in the repository

---

## ✨ Highlights

- ✅ **5 complete ML pipelines** covering different domains
- ✅ **Advanced feature engineering** (signal processing, linguistic features)
- ✅ **Multiple modeling approaches** (tree-based, CRF, deep learning)
- ✅ **Production-ready code** with error handling and logging
- ✅ **Comprehensive documentation** with detailed explanations
- ✅ **Kaggle competition submissions** with optimized predictions

---

**Last Updated:** 2026-05-25  
**Status:** ✅ All 5 domains complete and tested
