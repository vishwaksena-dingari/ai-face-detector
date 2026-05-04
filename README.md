# AI-Generated Image Detector

**MSML640 - Computer Vision, Spring 2026 | University of Maryland**
**Author:** Vishwaksena Dingari

![Demo](slides/demo.gif)

---

## Overview

Three-class face image classifier: real photographs, GAN-generated faces, and diffusion-generated faces.

| Label | Class | Source |
|-------|-------|--------|
| 0 | real | FFHQ - Flickr Faces HQ |
| 1 | gan | StyleGAN2 (ThisPersonDoesNotExist.com) |
| 2 | diffusion | SFHQ - Synthetic Faces HQ (Stable Diffusion) |

The best configuration (Config 4, augmentation + synthesized data) reached 94.51% test accuracy, macro ROC AUC 0.990, and macro F1 0.947.

For the full technical report with embedded figures, training curve analysis, confusion matrix discussion, error analysis, and robustness breakdown, see [REPORT.md](REPORT.md).

---

## Table of contents

1. [Motivation](#1-motivation)
2. [Dataset](#2-dataset)
3. [Model architecture](#3-model-architecture)
4. [Four training configurations](#4-four-training-configurations)
5. [Training details](#5-training-details)
6. [Results](#6-results)
7. [Robustness testing](#7-robustness-testing)
8. [Key findings](#8-key-findings)
9. [Setup and running](#9-setup-and-running)
10. [Repository structure](#10-repository-structure)

---

## 1. Motivation

Real and synthetic face images have become difficult to tell apart. Platforms like Instagram, news sites, and messaging apps see synthetically generated faces shared as if they were real photographs, with no easy way for someone to verify which is which. The specific research question this project addresses: can training on more synthetic images produce a better detector of synthetic images? It sounds circular, but it's a genuine open question. If a GAN-generated face has texture artifacts that betray its origin, then training on more GAN images should teach the model to recognize those artifacts more reliably. The project tests this directly across four training configurations.

The work also extends earlier transfer learning research (Meetei-Mayek OCR, ICSTE-23, 2023) to the harder problem of detecting artifacts in realistic face images.

---

## 2. Dataset

### 2.1 Sources and justification

| Class | Count | Source | Notes |
|-------|-------|--------|-------|
| Real | 225 | bitmind/FFHQ on HuggingFace | High resolution (256x256+), diverse faces, one image per person. CelebA was considered but has 178x218px resolution and multiple images per celebrity, which creates identity leakage risk. |
| GAN | 218 | ThisPersonDoesNotExist.com (StyleGAN2) | Clean 1024x1024 outputs, no watermarks. StyleGAN2 was trained on FFHQ, so comparing against FFHQ real images is the cleanest experimental setup. |
| Diffusion | 162 | SFHQ via Kaggle (selfishgene/synthetic-faces-high-quality) | Research-curated, no watermarks, pure portrait faces. Bing-scraped alternatives were rejected because they contained watermarks, collages, and off-topic content. |
| Total | 605 | | |

**A note on terminology:** Both GAN and diffusion images in this project are AI-generated — they are all "synthetic" in that sense. The term "synthesized data" in Configs 3 and 4 refers specifically to a separate set of 106 extra AI-generated images (69 GAN + 37 diffusion) downloaded to supplement training. These are entirely distinct from the 218 GAN and 162 diffusion images in the main dataset. They are added to the training set only and never appear in validation or test sets.

### 2.2 Preprocessing

SFHQ contains full-body shots rather than face-centered portraits, so all diffusion images were face-cropped using an OpenCV Haar cascade (`scripts/crop_diffusion.py`) before use. All images across every class went through MD5 exact-duplicate detection and perceptual hash near-duplicate removal (pHash, threshold 8), with cross-folder checks before any merge. Images follow a `{class}_{NNNN}.jpg` naming convention using zero-padded four-digit indices.

### 2.3 Train/val/test splits

Stratified 70/15/15 split by class. No image appears in more than one split.

| Split | Count | Percent |
|-------|-------|---------|
| Train | 426 | 70.2% |
| Val | 88 | 14.5% |
| Test | 91 | 15.0% |
| Total | 605 | |

Split files: `splits/train.csv`, `splits/val.csv`, `splits/test.csv` (columns: `path`, `label`).

Class imbalance is handled with dynamic weights computed from the actual training CSV at runtime: `weight[i] = total / (num_classes * count[i])`. This gives diffusion images, which are fewest in the dataset, about 37% more weight in Configs 1 and 2. The weights are recomputed from scratch each training run, so Configs 3 and 4 automatically get the right weights for the expanded training set. Source: `src/train.py` lines 194-203.

---

## 3. Model architecture

### 3.1 Backbone: ResNet-50

ResNet-50 pretrained on ImageNet-1K, 25.6M parameters total. ResNet architectures are good at detecting local texture patterns, which is where GAN and diffusion artifacts tend to show up: unnatural skin texture, frequency-domain inconsistencies in backgrounds, subtle color distributions. The transfer learning behavior is predictable: frozen early layers are stable feature extractors that do not need to change, and fine-tuning the later layers adapts them to face-artifact discrimination without catastrophic forgetting. On a 605-image dataset it also sits in a useful size range, large enough to learn the decision boundaries but not so large that it needs thousands of images just to not overfit.

### 3.2 Fine-tuning strategy

```
ResNet-50 (ImageNet pretrained)
|-- conv1, bn1, relu, maxpool  -- frozen  (low-level edges, reused from ImageNet)
|-- layer1, layer2             -- frozen  (mid-level textures, reused from ImageNet)
|-- layer3                     -- trained, lr = 1e-6
|-- layer4                     -- trained, lr = 1e-5
+-- custom head                -- trained, lr = 1e-4
    Flatten -> Dropout(p) -> Linear(2048->512) -> ReLU -> Dropout(p) -> Linear(512->3)
```

Layers 1 and 2 detect edges, corners, and low-level textures that transfer directly from ImageNet without needing to change. Layers 3 and 4 encode higher-level structure and get fine-tuned at very small learning rates. The custom head is trained from scratch.

There are two dropout layers in the head: one before the 2048-to-512 projection and one before the final classifier. Dropout is 0.4 for configs without augmentation, which need more explicit regularization, and 0.3 for augmented configs, where augmentation already acts as a regularizer. See `src/model.py`.

---

## 4. Four training configurations

| Config | Augmentation | Synthesized data | Purpose |
|--------|-------------|-----------------|---------|
| 1 - Baseline | no | no | Performance floor, no enhancements |
| 2 - Augmentation | yes | no | Does augmentation improve generalization? |
| 3 - Synthesized | no | yes | Does extra synthetic training data improve fake detection? |
| 4 - Both | yes | yes | Combined effect |

In Configs 3 and 4, the 106 synthesized images are appended to `train.csv` before training begins and then used like any other training sample. They never appear in val or test sets. This is a direct way to measure whether training on more fake images produces a better fake detector.

Config files: `configs/config_1_baseline.yaml` through `configs/config_4_both.yaml`

---

## 5. Training details

| Hyperparameter | Value | Notes |
|----------------|-------|-------|
| Optimizer | AdamW | Three param groups with different learning rates |
| LR (head) | 1e-4 | |
| LR (layer4) | 1e-5 | |
| LR (layer3) | 1e-6 | |
| Weight decay | 1e-4 | |
| Loss | CrossEntropyLoss | label_smoothing=0.1 |
| Scheduler | CosineAnnealingLR | T_max = patience + 10, eta_min = 1e-7 |
| Gradient clipping | max_norm=1.0 | |
| Dropout | 0.4 (Configs 1/3) or 0.3 (Configs 2/4) | |
| Batch size | 32 | drop_last=True for train |
| Image size | 224x224 | |
| Max epochs | 40 | |
| Early stopping patience | 10 (Configs 1/3) or 15 (Configs 2/4) | Resets on val_acc or val_loss improvement |
| Seed | 42 | Fixed across Python, NumPy, and PyTorch |

### 5.1 Augmentation pipeline (Configs 2 and 4)

Augmentation runs on-the-fly per batch during training. Nothing is written to disk. Source: `src/augment.py`.

| Transform | Parameters | Probability |
|-----------|-----------|-------------|
| Resize | 246x246 (10% padding) | always |
| RandomCrop | 224x224 | always |
| HorizontalFlip | | 0.5 |
| ColorJitter | brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1 | 0.5 |
| Rotate | +/- 15 degrees | 0.5 |
| GaussianBlur | kernel 3-7 | 0.2 |
| ImageCompression | quality 65-95 | 0.25 |
| GaussNoise | std 0.02-0.06 | 0.2 |
| Normalize | ImageNet mean/std | always |

ColorJitter is kept at p=0.5 rather than a higher value because color distribution is itself a discriminative signal between GAN and diffusion images; suppressing it too aggressively would remove information the model needs. JPEG compression and Gaussian noise are kept at moderate probabilities so the model still sees clean images most of the time.

Val and test use resize to 224x224, normalize, and ToTensorV2 only.

---

## 6. Results

All numbers come from `outputs/<config>/test_metrics.json` and `outputs/<config>/metrics.json`, produced by `src/evaluate.py` and `src/train.py`.

### 6.1 Training summary

| Config | Best val acc | Best epoch | Epochs trained | Final train acc |
|--------|-------------|-----------|----------------|-----------------|
| 1 - Baseline | 93.18% | 11 | 21 | 100.00% |
| 2 - Augmented | 93.18% | 11 | 40 (cap) | 93.99% |
| 3 - Synthesized | 94.32% | 13 | 27 | 99.61% |
| 4 - Both | 93.18% | 11 | 33 | 94.53% |

Config 1 hits 100% training accuracy by epoch 21 while validation stays at 93.18%, a 6.8pp overfit gap. Config 2, with augmentation, converges to 93.99% training accuracy and the same 93.18% validation, so the overfit gap nearly disappears. Config 1 and 3 both memorize the training set (100% and 99.6% final train accuracy); augmentation is the main thing stopping that from happening.

Training curves per config: `outputs/<config>/training_curves.png`. All four together: `outputs/comparative_training_curves.png`.

### 6.2 Test set results

| Config | Test acc | Real P/R/F1 | GAN P/R/F1 | Diffusion P/R/F1 | Macro F1 |
|--------|----------|-------------|------------|-------------|----------|
| 1 - Baseline | 87.91% | 0.780/0.970/0.865 | 1.000/0.688/0.815 | 0.929/1.000/0.963 | 0.881 |
| 2 - Augmented | 91.21% | 0.903/0.848/0.875 | 0.879/0.906/0.892 | 0.963/1.000/0.981 | 0.916 |
| 3 - Synthesized | 90.11% | 0.805/1.000/0.892 | 1.000/0.719/0.836 | 0.963/1.000/0.981 | 0.903 |
| 4 - Both | 94.51% | 0.912/0.939/0.925 | 0.967/0.906/0.935 | 0.963/1.000/0.981 | 0.947 |

Confusion matrices: `outputs/confusion_matrix_config1.png` through `confusion_matrix_config4.png`, and `outputs/all_confusion_matrices.png`. Side-by-side baseline vs best: `outputs/baseline_vs_best_confusion.png`.

### 6.3 Config 4 advanced metrics

| Metric | Real | GAN | Diffusion | Macro |
|--------|------|-----|-----------|-------|
| Sensitivity (recall) | 0.939 | 0.906 | 1.000 | |
| Specificity | 0.948 | 0.983 | 0.985 | |
| ROC AUC | 0.983 | 0.989 | 0.998 | 0.990 |
| Average precision | 0.975 | 0.981 | 0.996 | 0.984 |


Plots: `outputs/roc_curves.png`, `outputs/precision_recall_curves.png`, `outputs/sensitivity_specificity.png`.

---

## 7. Robustness testing

The held-out test set was evaluated under five fixed perturbations using `src/evaluate.py`. The perturbation parameters are more aggressive than anything used during training to stress-test the models:

- Gaussian noise: std uniformly sampled from (0.05, 0.15), applied to every image
- Gaussian blur: kernel 9-15, applied to every image
- JPEG compression: quality 20-40, applied to every image
- Brightness shift: brightness factor 0.5, applied to every image
- Clean: no perturbation (sanity check)

### 7.1 Overall accuracy under perturbation

| Perturbation | Config 1 | Config 2 | Config 3 | Config 4 |
|-------------|----------|----------|----------|----------|
| Clean | 87.91% | 91.21% | 90.11% | 94.51% |
| Gaussian noise | 53.85% | 81.32% | 58.24% | 85.71% |
| Gaussian blur | 75.82% | 82.42% | 71.43% | 84.62% |
| JPEG compression | 62.64% | 84.62% | 63.74% | 79.12% |
| Brightness shift | 84.62% | 93.41% | 81.32% | 93.41% |

Config 4 leads on every perturbation except JPEG compression, where Config 2 (84.62%) outperforms it (79.12%). This is the one result where adding synthesized data hurts rather than helps. The findings section covers why.

### 7.2 Per-class robustness - Config 4

| Perturbation | Real | GAN | Diffusion |
|-------------|------|-----|-----------|
| Clean | 0.939 | 0.906 | 1.000 |
| Gaussian noise | 0.970 | 0.688 | 0.923 |
| Gaussian blur | 0.939 | 0.656 | 0.962 |
| JPEG compression | 0.970 | 0.531 | 0.885 |
| Brightness shift | 0.909 | 0.906 | 1.000 |

Under JPEG compression, GAN recall drops from 0.906 to 0.531 while real stays at 0.970 and diffusion drops only to 0.885. GAN detection relies on high-frequency texture artifacts that JPEG compression is specifically designed to discard.

Plots: `outputs/robustness_analysis.png`, and per-config `outputs/<config>/robustness.png`.

---

## 8. Key findings

### GAN is always the hardest class

StyleGAN2 was trained on FFHQ, the same dataset used for the real images in this project. The model cannot rely on structural differences between real and GAN faces; it has to detect subtle texture artifacts that are not visible to humans. Every misclassification across all four configs involves GAN: either a GAN image classified as real, or a real image classified as GAN. No diffusion image was ever misclassified in any configuration across any of the three training runs.

### Diffusion is easy

All four configs reach 100% diffusion recall, and the baseline with no augmentation and no extra data still gets every diffusion image right. The artifacts in stable diffusion images (a certain color uniformity and texture smoothness) are distinctive enough that the model picks them up from very few examples. Diffusion detection is not a performance bottleneck in this problem.

### JPEG compression is the main practical weakness

Without any compression training, Config 1 drops 26 percentage points under JPEG (87.9% to 62.6%). Social media platforms re-compress images on upload, so this is not an academic concern. Under severe JPEG compression, GAN recall specifically falls from 0.906 to 0.531, meaning more than a third of GAN images are missed. The texture artifacts the model uses to identify GAN images are frequency-domain features that JPEG is designed to discard.

### Noise augmentation is the most impactful single change

Config 1 with no noise training gets 53.85% accuracy on noisy images. Config 4 with GaussNoise augmentation during training gets 85.71%. That is a 32-point improvement from adding one augmentation type. Among all the changes across three training runs, this was the single most effective.

### Augmentation eliminates overfitting; synthesized data adds clean accuracy

Config 1 reaches 100% training accuracy while validation sits at 93.18%, a 6.8pp overfit gap that is expected for a 426-image dataset with no regularization. Config 2, with augmentation, converges to 93.99% training accuracy and the same 93.18% validation. Augmentation is the main regularizer here, not dropout alone.

Config 4 (augmentation plus synthesized data) reaches 94.51% test accuracy, 3.3pp above Config 2. The extra fake training images genuinely improve clean accuracy. They do not, however, improve JPEG robustness. Config 2 is the better model under compression despite its lower clean accuracy. Adding synthesized data probably adds distribution complexity that costs compression generalization.

### The real class defines what "real" means

A photograph taken with a webcam was classified as diffusion-generated by the best model. The real class consists entirely of FFHQ portraits under controlled lighting. A webcam photo under ambient room lighting, with auto white balance and JPEG compression, is texturally closer to SFHQ diffusion images than to any FFHQ portrait. The model learned the FFHQ distribution, not the abstract concept of "real photograph." Any production deployment needs a real class that reflects how images are actually captured — webcams, smartphones, variable lighting — not a curated research portrait dataset.

Error analysis: `outputs/error_analysis.png`. Full metrics: `outputs/analysis_report.txt`.

---

## 9. Setup and running

### Requirements

Python 3.11, macOS or Linux. No GPU required (MPS on Apple Silicon is auto-detected).

```bash
cd msml640-final-project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Full pipeline

Run from a system terminal, not VS Code's integrated terminal. VS Code kills background processes when it closes.

```bash
mkdir -p outputs && nohup ./run_all.sh > outputs/run_all.log 2>&1 &
tail -f outputs/run_all.log
```

The pipeline runs eight steps:

1. Verify `splits/synthesized.csv` exists
2. Generate dataset visualizations
3-6. Train configs 1 through 4 (skips any config with an existing checkpoint)
7. Evaluate all four configs, generate the Config 1 vs Config 4 side-by-side comparison, and run robustness evaluation on all four
8. Execute `notebooks/analysis.ipynb` and export `outputs/analysis_report.html` and `outputs/analysis_report.pdf`

To check whether the pipeline is still running:

```bash
pgrep -fl "run_all|train.py|evaluate|nbconvert"
```

### Individual commands

```bash
# Train a single config
python src/train.py --config configs/config_1_baseline.yaml

# Evaluate on the test set
python src/evaluate.py --config configs/config_4_both.yaml

# Side-by-side confusion matrix comparison
python src/evaluate.py --config configs/config_1_baseline.yaml \
                       --compare configs/config_4_both.yaml

# Robustness evaluation
python src/evaluate.py --config configs/config_4_both.yaml --robustness

# TensorBoard
tensorboard --logdir outputs/
```

### Interactive demo

```bash
python app_gradio.py
# Opens at http://127.0.0.1:7861
```

The demo lets you select any of the four trained models, browse test-set examples per class, or upload your own face image and get a prediction with probability bars for all three classes.

**Key finding from informal testing:** A photograph taken with a webcam under normal room lighting was consistently classified as Diffusion-Generated by the best model. The real class in training is entirely FFHQ images; the model learned what "real" means from those specific images. A webcam photo is texturally closer to SFHQ diffusion faces than to an FFHQ portrait, so the model assigns it to the wrong class. The misclassification reveals a hard constraint on deployment: the real training distribution must reflect how images are actually captured, not just one curated research dataset.

### Running from scratch

```bash
mv outputs/ outputs_runN/
mkdir -p outputs && nohup ./run_all.sh > outputs/run_all.log 2>&1 &
```

Do not delete `dataset/real/`, `dataset/gan/`, `dataset/diffusion/`, `dataset/synthesized/`, or `splits/*.csv`. The `outputs/` directory is the only thing safe to move or wipe between runs.

---

## 10. Repository structure

```
msml640-final-project/
|-- app_gradio.py                   # Gradio demo UI — run: python app_gradio.py -> http://127.0.0.1:7861
|-- REPORT.md                       # Full technical report with embedded figures
|-- run_all.sh                      # Full 8-step pipeline
|-- requirements.txt
|
|-- configs/
|   |-- config_1_baseline.yaml      # aug=false, synth=false, dropout=0.4, patience=10
|   |-- config_2_augmented.yaml     # aug=true,  synth=false, dropout=0.3, patience=15
|   |-- config_3_synthesized.yaml   # aug=false, synth=true,  dropout=0.4, patience=10
|   +-- config_4_both.yaml          # aug=true,  synth=true,  dropout=0.3, patience=15
|
|-- dataset/
|   |-- real/                       # 225 FFHQ images
|   |-- gan/                        # 218 StyleGAN2 images
|   |-- diffusion/                  # 162 SFHQ face-cropped images
|   +-- synthesized/                # 106 images (69 GAN + 37 diffusion), training only
|
|-- splits/
|   |-- train.csv                   # 426 rows (path, label)
|   |-- val.csv                     # 88 rows
|   |-- test.csv                    # 91 rows
|   +-- synthesized.csv             # 106 rows, appended to train for Configs 3 and 4
|
|-- src/
|   |-- dataset.py                  # FaceDataset, make_loader
|   |-- model.py                    # AIImageDetector (ResNet-50 + custom head), load_checkpoint
|   |-- train.py                    # Training loop: AdamW, CosineAnnealingLR, early stopping
|   |-- evaluate.py                 # Confusion matrix, classification report, robustness testing
|   |-- augment.py                  # Albumentations pipelines (train, eval, TTA)
|   |-- synthesize.py               # Download synthesized training images, --rebuild-csv flag
|   +-- visualize.py                # Sample grid, augmentation examples, class distribution
|
|-- scripts/
|   |-- prepare_splits.py           # Stratified 70/15/15 split
|   |-- deduplicate.py              # MD5 + pHash dedup, --synth flag for synthesized set
|   |-- crop_diffusion.py           # Face-crop SFHQ images with OpenCV Haar cascade
|   +-- add_staged_to_dataset.py    # Merge staged images into main dataset
|
|-- notebooks/
|   +-- analysis.ipynb              # Comparative analysis: training curves, ROC/PR curves,
|                                   # lift/gain, error analysis, robustness; auto-run by run_all.sh
|
|-- figures/                        # Static copies of plots (committed, for REPORT.md on GitHub)
|-- outputs/                        # Generated files (not committed)
|   |-- config_1_baseline/          # best.pt, training_curves.png, confusion_matrix.png,
|   |-- config_2_augmented/         # test_metrics.json, robustness.json,
|   |-- config_3_synthesized/       # robustness_per_class.json
|   |-- config_4_both/              #
|   |-- comparative_training_curves.png
|   |-- all_confusion_matrices.png
|   |-- baseline_vs_best_confusion.png
|   |-- training_loss_curves.png
|   |-- training_accuracy_curves.png
|   |-- roc_curves.png
|   |-- precision_recall_curves.png
|   |-- error_analysis.png
|   |-- robustness_analysis.png
|   |-- analysis_report.txt
|   |-- analysis_report.html
|   +-- analysis_report.pdf
|
|-- slides/
|   |-- presentation_final.pptx     # Final slide deck (7 slides)
|   |-- presentation_final.mp4      # 6-minute video walkthrough
|   +-- demo.mov                    # App demo recording
|
+-- proposal/
    |-- proposal_MSML640_final.pdf
    +-- proposal_MSML640_final.docx
```

---

## AI Usage Disclosure

AI assistance was used for the following tasks:

| Component | Details |
|-----------|---------|
| `app_gradio.py` (UI) | Full UI generation. Original prompt: *"Can you create a Gradio app for this project? Go through all the src code, outputs/, scripts and use the following for inspiration: [provided sample Gradio snippet]"* with follow-up refinements for layout. |
| `scripts/` (data utilities) | Auxiliary download, deduplication, and face-crop scripts. Pipeline logic and filtering decisions are my own. |
| `run_all.sh` | Shell pipeline to execute all 8 steps with one command for reproducibility. |

---

## Acknowledgements

- FFHQ dataset via bitmind/FFHQ on HuggingFace
- StyleGAN2 images from ThisPersonDoesNotExist.com
- SFHQ dataset from Kaggle (selfishgene/synthetic-faces-high-quality)
- ResNet-50 backbone from torchvision, pretrained on ImageNet-1K
