# Brain Tumour MRI Classification with Partial Fine-Tuning of ResNet-50

Classifies brain MRI slices into four classes (glioma, meningioma, no tumour, pituitary tumour) by fine-tuning an ImageNet-pretrained ResNet-50. Only the last residual block and a new classification head are trained. The rest of the network stays frozen.

The project was built for the Signal & Systems course, Computer Systems Engineering Department, Sukkur IBA University. It runs as a single Kaggle notebook on a GPU.

> **For research and education only. Not for clinical use.**

---

## Results

Held-out test set: **991 images**. The model is the checkpoint with the lowest validation loss (epoch 13 of 15). Single training run, fixed seed 42.

| Metric | Value |
|---|---|
| Accuracy | **98.79%** |
| Macro F1 | 98.76% |
| Balanced accuracy | 98.76% |
| Macro ROC-AUC (one-vs-rest) | 0.9991 |
| Cohen's κ | 0.9838 |
| Matthews correlation coefficient | 0.9838 |
| Test loss (weighted cross-entropy) | 0.0527 |
| Misclassified images | 12 of 991 |

Per-class results:

| Class | Support | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Glioma | 243 | 98.37% | 99.18% | 99.47% | 98.77% | 0.9994 |
| Meningioma | 230 | 97.82% | 97.39% | 99.34% | 97.60% | 0.9981 |
| No tumour | 256 | 99.22% | 99.61% | 99.73% | 99.42% | 0.9999 |
| Pituitary tumour | 262 | 99.62% | 98.85% | 99.86% | 99.23% | 0.9989 |

Confusion matrix (rows = true class, columns = predicted class):

| True \ Predicted | Glioma | Meningioma | No tumour | Pituitary |
|---|---|---|---|---|
| Glioma | **241** | 2 | 0 | 0 |
| Meningioma | 3 | **224** | 2 | 1 |
| No tumour | 0 | 1 | **255** | 0 |
| Pituitary | 1 | 2 | 0 | **259** |

Key observations:

- 11 of the 12 errors involve meningioma. Meningioma is the weakest class on every metric.
- Four errors were made with confidence of 0.99 or higher, so the predicted probability alone does not catch every mistake.
- The split is random per image, and the dataset has no patient IDs. Slices from one patient may therefore appear in both training and test sets, which would make these numbers optimistic (see [Limitations](#limitations)).

Figures are in [`results/figures/`](results/figures/):

- `fig_training_curves.png`: loss, accuracy and learning rate per epoch
- `fig_confusion_matrix.png`: counts and row-normalised matrix
- `fig_per_class_metrics.png`: precision, recall, specificity and F1 per class
- `fig_sample_predictions.png`: correct and misclassified examples with confidence

Full report: [`report/Brain_Tumour_MRI_Report.docx`](report/Brain_Tumour_MRI_Report.docx)

---

## Dataset

**Brain Tumor MRI Dataset**: 7,153 brain MRI images in four classes, compiled from three public datasets. The dataset is **not included** in this repository.

| Class | Folder | Images |
|---|---|---|
| Glioma | `glioma/` | 1,621 |
| Meningioma | `meningioma/` | 1,775 |
| No tumour | `notumor/` | 2,000 |
| Pituitary tumour | `pituitary/` | 1,757 |

There is no predefined train/test split. The notebook creates one.

**Sources and licences.** Each image keeps the licence of its original source. Credit and cite the original authors:

- Jun Cheng, figshare, CC BY 4.0. https://doi.org/10.6084/m9.figshare.1512427. Cheng J. et al. (2015), *PLoS ONE* 10(10): e0140381.
- Sartaj Bhuvaji et al., *Brain Tumor Classification (MRI)*, Kaggle, MIT. https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
- Ahmed Hamada, *Br35H :: Brain Tumor Detection 2020*, Kaggle. No explicit licence; rights remain with the original authors. https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection

The Br35H images have no explicit licence. If you need a uniform licence, use only the figshare and SARTAJ images.

The experiment was run on the Kaggle copy `tombackert/brain-tumor-mri-data`. The notebook finds the class folders automatically, so any copy with the same four folders works.

---

## Method

**1. Preprocessing** (per image)

1. Decode the full file. Truncated or damaged files are rejected.
2. Convert to grayscale. High bit-depth images are converted to float first.
3. Resize to 224 × 224 pixels with Lanczos resampling.
4. Reject blank or near-constant images (pixel standard deviation below 5).
5. Stretch intensities linearly to 0–255 per image, to remove scanner brightness and contrast differences.
6. Remove exact duplicates. Remove every copy of an image that carries two different labels.

**2. Split and augmentation**

- Stratified split, seed 42: 70% train, 15% validation, 15% test.
- Training images only: random horizontal flip, rotation up to ±10°, translation up to 5%, scale 0.95–1.05.
- The grayscale channel is repeated to three channels and normalised with ImageNet statistics.

**3. Model**

- ResNet-50 with ImageNet weights (`IMAGENET1K_V2`).
- The original 1000-class classifier is replaced by `Dropout(0.4) → Linear(2048, 512) → ReLU → Dropout(0.2) → Linear(512, 4)`.

**4. Two-phase partial fine-tuning**

| Phase | Epochs | Trainable layers | Learning rate |
|---|---|---|---|
| 1 | 1–3 | Head only | 1 × 10⁻³ (head) |
| 2 | 4–15 | `layer4` and head | 1 × 10⁻⁴ (`layer4`), 5 × 10⁻⁴ (head) |

`conv1` through `layer3` stay frozen in both phases. Batch-norm layers inside frozen blocks stay in evaluation mode.

**5. Training**

- AdamW, weight decay 1 × 10⁻⁴, cosine learning rate schedule within each phase.
- Class-weighted cross-entropy (inverse class frequency), batch size 32.
- Mixed precision (float16) on the GPU.
- Checkpoint with the lowest validation loss is kept. Early-stopping patience 5 was set, but all 15 epochs ran.

---

## Repository structure

```
brain-tumor-mri-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── brain_tumor_mri_finetune.ipynb   full pipeline, sections 1-13
├── results/
│   ├── test_metrics.csv                 overall test metrics
│   ├── per_class_metrics.csv            TP, FP, FN, TN, precision, recall, specificity, F1, AUC
│   ├── classification_report.csv        precision, recall, F1 and support per class
│   ├── config.csv                       every setting used in the run
│   ├── test_predictions.csv             path, true and predicted class, confidence, probabilities (991 rows)
│   └── figures/                         the four figures listed above
└── report/
    └── Brain_Tumour_MRI_Report.docx     full project report
```

---

## How to run

### On Kaggle (recommended)

1. Create a new notebook, or **File → Import Notebook** and upload `notebooks/brain_tumor_mri_finetune.ipynb`.
2. **Settings → Accelerator → GPU.**
3. **Settings → Internet → On.** Needed only to download the ImageNet weights. Without it the model trains from random initialisation.
4. **+ Add Input** and add a copy of the Brain Tumor MRI dataset.
5. **Run All.**

Outputs are written to `/kaggle/working/results/`. The notebook also creates `brain_tumor_mri_results.zip` for download, from the Output tab or the link printed at the end.

### Locally

Requires a CUDA GPU for reasonable speed.

```bash
pip install -r requirements.txt
export BT_INPUT=/path/to/folder/that/contains/glioma_meningioma_notumor_pituitary
jupyter notebook notebooks/brain_tumor_mri_finetune.ipynb
```

`BT_INPUT` is only needed when the dataset is not under `/kaggle/input`. The `BT_OUT` variable changes the output folder (default `/kaggle/working/results`).

---

## Limitations

- **Split level.** The split is per image, and the dataset has no patient IDs. Slices from one patient may be in both training and test sets, so the test accuracy may be optimistic. A patient-level split is the next thing to evaluate.
- **Single run.** Results come from one training run with one seed and one split. No confidence intervals were computed.
- **Mixed sources.** The images come from several sources with different resolution, contrast and views (axial, sagittal and coronal). The effect of each source was not measured.
- **Labels.** Labels come from the original sources and were not re-verified by a clinician.
- **Single slices.** Each input is one 2D slice. Clinical reading uses full volumes, several sequences and clinical history.
- **No external validation.** The model was not tested on data from another hospital or scanner.
- **Calibration.** Probabilities are not calibrated. Four errors were made with confidence of 0.99 or higher.

---

## Future work

- Patient-level split, if patient identifiers can be obtained.
- External validation on another dataset.
- Ablation of the preprocessing steps and of the number of unfrozen layers.
- Expert review of the 12 misclassified images, especially the meningioma errors.
- Probability calibration and a reject option for uncertain cases.
- Grad-CAM or a similar method to show which regions drive each prediction.

---

## Author

Muhammad Faizan Anjum Shah
Sukkur IBA University, Computer Systems Engineering Department
Course: Signal & Systems. Instructor: Junaid Ahmed.
