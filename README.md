# Breast Cancer Histopathology Image Classification using Deep Learning

A PyTorch deep learning pipeline that classifies breast tissue histopathology images as **benign** or **malignant**, built on the BreaKHis dataset using transfer learning with ResNet50, and interpreted using Grad-CAM.

---

## Overview

This project fine-tunes a pretrained ResNet50 model to classify breast tissue microscopy images, addressing two challenges common in medical imaging tasks: a **limited dataset size** and **significant class imbalance**. Model predictions are made interpretable using Grad-CAM, which highlights the tissue regions the model relies on most for its decisions.

## Dataset

- **Source:** [BreaKHis](https://www.kaggle.com/datasets/ambarish/breakhis) — Breast Cancer Histopathological Image Classification dataset
- **Size:** 7,909 microscopic images
- **Classes:** Benign (2,480 images) and Malignant (5,429 images) — roughly a 2.2:1 imbalance
- **Magnifications:** Images captured at 40X, 100X, 200X, and 400X were combined into a single dataset
- **Split strategy:** Patient-wise (grouped) split into train (70%) / validation (15%) / test (15%), ensuring no images from the same patient appear across multiple splits — preventing data leakage that would otherwise inflate validation performance

## Methodology

### Data Preprocessing & Augmentation
- Resize to 224×224 (ResNet50 input size)
- Random horizontal and vertical flips (tissue images have no fixed orientation)
- Random rotation (±20°)
- Color jitter (brightness/contrast) to account for staining variation
- Normalization using ImageNet mean/std statistics

### Model
- **Backbone:** ResNet50, pretrained on ImageNet
- **Transfer learning strategy:** Two-phase fine-tuning
  1. Initial training with the backbone frozen, training only the final classification layer
  2. Fine-tuning with `layer4` (the final residual block) and the classifier unfrozen, using a reduced learning rate (1e-4) to adapt deeper features to histopathological textures without destroying pretrained representations

### Handling Class Imbalance
- Class weights computed from the training set and applied via a weighted `CrossEntropyLoss`, penalizing misclassification of the minority (benign) class more heavily

### Training
- Optimizer: Adam
- Loss: Weighted Cross-Entropy
- Epochs: 10 (per phase)
- Batch size: 32

## Results

Fine-tuning the deeper layers produced a substantial improvement over the frozen-backbone baseline:

| Metric | Frozen Backbone | Fine-tuned (layer4 unfrozen) |
|---|---|---|
| Overall Accuracy | 78% | **88%** |
| Benign Precision | 0.33 | **0.60** |
| Benign Recall | 0.36 | **0.64** |
| Malignant Precision | 0.88 | **0.93** |
| Malignant Recall | 0.86 | **0.92** |

**Final classification report (test set, n=1,213):**

```
              precision    recall  f1-score   support

      benign       0.60      0.64      0.62       190
   malignant       0.93      0.92      0.93      1023

    accuracy                           0.88      1213
   macro avg       0.77      0.78      0.77      1213
weighted avg       0.88      0.88      0.88      1213
```

**Confusion Matrix:**

|              | Predicted Benign | Predicted Malignant |
|---|---|---|
| **Actual Benign**    | 122 | 68 |
| **Actual Malignant** | 80  | 943 |

### Key takeaway
Unfreezing the backbone's final convolutional block roughly **doubled benign-class recall and precision**, confirming that a frozen, ImageNet-only feature extractor is insufficient for domain-specific medical imaging — the model needed to adapt its deeper features to histopathological textures rather than relying on generic natural-image features. Benign remains the harder class to classify, consistent with it being the minority class with less training data (1,969 training images vs. 3,532 malignant).

## Model Interpretability — Grad-CAM

Grad-CAM was applied to the final convolutional block (`layer4`) to visualize which regions of each image most influenced the model's prediction. Across sampled test images, the highlighted (high-attention) regions consistently corresponded to actual glandular structures and clusters of cell nuclei, rather than background or artifacts — supporting the conclusion that the model is learning clinically relevant tissue patterns rather than spurious shortcuts.

## Tech Stack

- **Language:** Python
- **Framework:** PyTorch, torchvision
- **Model:** ResNet50 (transfer learning)
- **Interpretability:** pytorch-grad-cam
- **Evaluation:** scikit-learn (classification_report, confusion_matrix)
- **Environment:** Google Colab (T4 GPU)

## Project Structure / Pipeline

1. Data acquisition (Kaggle API)
2. Exploratory data analysis (class distribution, magnification distribution)
3. Patient-wise train/validation/test split
4. Custom PyTorch `Dataset` and augmentation pipeline
5. Transfer learning with ResNet50 (two-phase: frozen → fine-tuned)
6. Class-weighted loss to address imbalance
7. Evaluation: precision, recall, F1-score, confusion matrix
8. Grad-CAM visualization for interpretability

## Limitations & Future Work

- Benign classification performance, while improved, remains weaker than malignant due to class imbalance and smaller sample size — oversampling, SMOTE-based augmentation, or focal loss could be explored to close this gap further
- A held-out, truly external test set (different scanner/lab) would better validate generalization
- Comparing against other architectures (e.g., DenseNet121, EfficientNet), which are also commonly used in histopathology literature, could establish a stronger baseline
- ROC-AUC and precision-recall curves would add additional evaluation depth, particularly useful given the class imbalance

## Disclaimer

This project is intended for educational and research purposes only. It is not validated for clinical use and should not be used to inform real medical diagnoses or treatment decisions.
