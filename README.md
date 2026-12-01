# Industrial Anomaly Detection using PatchCore

A deep learning-based industrial visual inspection system for detecting defects and abnormal patterns in manufactured products using a PatchCore-style anomaly detection approach. The project uses the **MVTec Anomaly Detection (MVTec AD) dataset — Bottle category** to learn normal appearance patterns and identify anomalies in unseen images.

The system uses pretrained CNN feature extraction, patch-level representations, a memory bank of normal features, nearest-neighbor distance-based anomaly scoring, and anomaly heatmap visualization.

---

## 1. Project Overview

Industrial quality inspection requires identifying defects such as cracks, contamination, broken parts, surface damage, and structural irregularities.

Traditional supervised defect detection requires a large number of labeled defective samples. However, in real industrial scenarios, defect samples are often rare or difficult to collect.

This project implements a **PatchCore-style anomaly detection pipeline** that learns from normal product images and identifies abnormal regions during inference.

### Key Objectives

- Train an anomaly detection model using normal images.
- Extract visual features using a pretrained CNN backbone.
- Represent images as local patch-level feature embeddings.
- Construct a memory bank of normal feature representations.
- Identify anomalous regions using nearest-neighbor distance.
- Generate image-level anomaly scores.
- Generate pixel-level anomaly maps for defect localization.
- Evaluate the system using image-level and pixel-level metrics.

---

## 2. Project Information

| Attribute | Details |
||---|
| Project Type | Industrial Anomaly Detection |
| Dataset | MVTec AD |
| Category | Bottle |
| Model | PatchCore-style |
| Feature Extractor | Pretrained CNN |
| Learning Type | Normal-only training |
| Feature Representation | Patch-level embeddings |
| Anomaly Method | Nearest-neighbor distance |
| Output | Anomaly score and heatmap |
| Framework | PyTorch |
| Language | Python |

---

## 3. Dataset

This project uses the Bottle category of the MVTec Anomaly Detection dataset.

The dataset contains normal training images and test images with normal and defective samples.

### Dataset Structure

```text
mvtec_anomaly_detection/
└── bottle/
    ├── train/
    │   └── good/
    ├── test/
    │   ├── good/
    │   ├── broken_large/
    │   ├── broken_small/
    │   └── contamination/
    └── ground_truth/
        ├── broken_large/
        ├── broken_small/
        └── contamination/
```

### Dataset Distribution

| Dataset Split | Image Count |
|---|---:|
| Training – Good | 209 |
| Testing – Good | 20 |
| Testing – Broken Large | 20 |
| Testing – Broken Small | 22 |
| Testing – Contamination | 21 |
| Total Test Images | 83 |
| Total Images | 292 |

Only normal images are used for model training. Defective test images are used for evaluation.

---

## 4. Methodology

The anomaly detection pipeline consists of the following stages:

### Step 1 — Image Preprocessing

Input images are loaded and processed to match the model input requirements.

Preprocessing includes:

- Image loading
- Resizing
- Tensor conversion
- Normalization
- Feature extraction preparation

### Step 2 — Feature Extraction

A pretrained convolutional neural network extracts visual representations from input images.

Instead of directly classifying images, the network extracts feature maps containing information about:

- Texture
- Shape
- Edges
- Surface patterns
- Structural appearance

### Step 3 — Patch-Level Feature Embeddings

Feature maps are converted into local patch-level representations.

Each patch represents a local region of the image, enabling the system to identify anomalies in specific regions rather than treating the image as a single classification unit.

### Step 4 — Memory Bank Construction

Feature embeddings extracted from normal training images are stored in a memory bank.

The memory bank represents the distribution of normal product appearance learned from the training samples.

To reduce computational and memory requirements, the implementation uses a subset of feature embeddings.

### Step 5 — Nearest-Neighbor Anomaly Scoring

During inference, test-image features are compared against the stored normal feature representations using nearest-neighbor distance.

- Smaller distances indicate features similar to normal patterns.
- Larger distances indicate potentially abnormal patterns.

The distances are used to calculate anomaly scores.

### Step 6 — Anomaly Map Generation

Patch-level anomaly scores are spatially mapped to the image and used to generate an anomaly heatmap.

The heatmap highlights regions that differ from the learned normal appearance.

### Step 7 — Evaluation

The model is evaluated using image-level and pixel-level metrics to assess its ability to identify abnormal samples and localize anomalous regions.

---

## 5. Pipeline Architecture

```text
             NORMAL TRAINING IMAGES
                     |
                     v
             Image Preprocessing
                     |
                     v
          Pretrained CNN Feature Extractor
                     |
                     v
            Patch-Level Embeddings
                     |
                     v
          Memory Bank Construction
                     |
                     v
           Normal Feature Memory Bank


              TEST / INPUT IMAGE
                     |
                     v
             Image Preprocessing
                     |
                     v
          CNN Feature Extraction
                     |
                     v
            Patch-Level Embeddings
                     |
                     v
       Nearest-Neighbor Distance Comparison
                     |
                     v
               Anomaly Scores
                     |
          +----------+-----------+
          |                      |
          v                      v
    Image-Level Score      Pixel-Level Map
          |                      |
          v                      v
 Normal / Anomalous       Anomaly Heatmap
```

---

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | CNN feature extraction and pretrained models |
| NumPy | Numerical computation |
| OpenCV | Image processing and visualization |
| Matplotlib | Heatmap and result visualization |
| Scikit-learn | Evaluation metrics |
| CUDA | GPU acceleration |

---

## 7. Training Configuration

| Parameter | Value |
|---|---|
| Dataset Category | Bottle |
| Training Images | 209 normal images |
| Input Image Size | 256 × 256 |
| Feature Embeddings | 214,016 before subsampling |
| Memory Bank Size | 10,000 embeddings |
| Training Mode | Normal-only feature modeling |
| Hardware Acceleration | CUDA GPU |

The model does not learn defect classes through conventional supervised classification. Instead, it models normal feature patterns and measures deviations from them.

---

## 8. Evaluation Metrics

The model is evaluated using the following metrics:

### Image-Level AUROC

Measures the ability of the model to rank anomalous images higher than normal images across different thresholds.

### Pixel-Level AUROC

Evaluates anomaly localization by comparing pixel-level anomaly scores with ground-truth defect masks.

### Pixel Accuracy

Measures the percentage of correctly classified pixels. Since normal/background pixels dominate industrial images, pixel accuracy may be high even when defect localization is poor.

### Precision, Recall, F1, Dice and IoU

These metrics evaluate binary anomaly localization after anomaly scores are converted into binary masks using a selected threshold.

---

## 9. Results

### Model Evaluation Results

| Metric | Result |
|---|---:|
| Image AUROC | 1.0000 |
| Pixel AUROC | 0.9862 |
| Pixel Accuracy | 0.9422 |
| Pixel Precision | 0.0000 |
| Pixel Recall | 0.0000 |
| Pixel F1 | 0.0000 |
| Pixel Dice | 0.0000 |
| Pixel IoU | 0.0000 |

### Results Interpretation

The model achieved an image-level AUROC of 1.00 and a pixel-level AUROC of approximately 0.9862, indicating strong ranking performance in distinguishing normal and anomalous samples and pixels on this test set.

However, binary pixel-level precision, recall, F1, Dice, and IoU were zero at the selected anomaly threshold of 1.0.

This indicates that the model's anomaly scores were not properly calibrated for binary mask generation at that threshold. The system was able to produce useful anomaly score rankings, but its binary defect localization performance at the chosen threshold was inadequate.

**Important:** AUROC and threshold-based segmentation metrics measure different aspects of performance. High AUROC does not guarantee good binary segmentation at a fixed threshold.

---

## 10. Visual Outputs

The project generates visual results such as:

- Original test images
- Anomaly score visualization
- Anomaly heatmaps
- Ground-truth defect masks
- Binary anomaly predictions
- Evaluation reports

Example output format:

```text
results/
├── evaluation/
│   ├── metrics.json
│   └── evaluation_summary.png
├── predictions/
│   ├── good/
│   ├── broken_large/
│   ├── broken_small/
│   └── contamination/
└── heatmaps/
```

---

## 11. Installation

### Clone the repository

```bash
git clone https://github.com/manjeet7381/PatchCore-Anomaly-Detection-MVTec.git
cd PatchCore-Anomaly-Detection-MVTec
```

### Create a virtual environment

```bash
python -m venv patchcore_env
```

### Activate the environment on Windows

```bash
patchcore_env\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Verify GPU availability

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

---

## 12. Usage

Run the project scripts from the repository root directory.

### Dataset preparation / inspection

```bash
python check.py
```

### Training

```bash
python train_patchcore.py
```

### Evaluation

```bash
python evaluate.py
```

### Prediction

```bash
python predict.py
```

Scripts and configuration may require updating dataset paths according to your local environment.

---

## 13. Limitations

- The experiment focuses on a single MVTec AD product category.
- The normal training dataset is relatively small.
- The memory bank can increase computational and storage requirements.
- Nearest-neighbor comparison may become expensive as the feature bank grows.
- Anomaly detection performance depends on training data quality and feature representation.
- Binary defect localization depends heavily on anomaly threshold calibration.
- A high AUROC does not necessarily guarantee good pixel-level F1, Dice, or IoU.
- Performance on unseen manufacturing environments has not been validated.

---

## 14. Future Improvements

- Optimize the anomaly threshold using validation data.
- Improve binary defect localization and recall.
- Evaluate threshold selection using F1, Dice, or IoU.
- Experiment with different feature extraction layers.
- Investigate memory bank reduction strategies.
- Improve anomaly map smoothing and upsampling.
- Evaluate additional MVTec AD categories.
- Investigate alternative anomaly detection architectures.
- Optimize inference speed and memory usage.
- Test under real industrial lighting, scale, and background variations.

---

## 15. Industrial Applications

PatchCore-style anomaly detection can be applied to:

- Surface defect inspection
- Bottle and packaging inspection
- Product contamination detection
- Manufacturing quality control
- Missing component detection
- Texture anomaly detection
- Automated visual inspection
- Production-line defect screening

---

## 16. References

- **MVTec Anomaly Detection Dataset:** https://www.mvtec.com/company/research/datasets/mvtec-ad
- **PatchCore Paper:** https://arxiv.org/abs/2106.08265
- **PyTorch:** https://pytorch.org/
- **Torchvision:** https://pytorch.org/vision/

---

## Author

**Manjeet Sahu**

Computer Vision | Machine Learning | Deep Learning | Industrial AI

GitHub: https://github.com/manjeet7381

---

*This project was developed for educational, experimental, and portfolio purposes to explore deep learning-based industrial anomaly detection and visual inspection.*
