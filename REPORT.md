# Project Report: AI-Generated Image Detector

**MSML640 - Computer Vision, Spring 2026 | University of Maryland**
**Author:** Vishwaksena Dingari

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Model architecture and justification](#3-model-architecture-and-justification)
4. [Four training configurations](#4-four-training-configurations)
5. [Training dynamics](#5-training-dynamics)
6. [Test set results and confusion matrices](#6-test-set-results-and-confusion-matrices)
7. [Comparative analysis: baseline vs best](#7-comparative-analysis-baseline-vs-best)
8. [Error analysis](#8-error-analysis)
   - [8.1 In-distribution errors](#81-in-distribution-errors)
   - [8.2 Distribution shift: out-of-distribution real photographs](#82-distribution-shift-out-of-distribution-real-photographs)
9. [Robustness testing](#9-robustness-testing)
10. [Advanced metrics](#10-advanced-metrics)
11. [Conclusions](#11-conclusions)

---

## 1. Project overview

Social media platforms, news sites, and messaging apps now routinely carry face images that were never photographed; they were generated entirely by machine. Some of these are GAN-generated faces (produced by a Generative Adversarial Network), others are diffusion-generated (produced by models like Stable Diffusion). Both are indistinguishable to the human eye in many cases.

This project builds a three-class image classifier that tells apart:

- **Real** photographs (sourced from the FFHQ dataset)
- **GAN-generated** faces (from ThisPersonDoesNotExist.com, StyleGAN2)
- **Diffusion-generated** faces (from the SFHQ dataset, Stable Diffusion)

The central research question: does training on more synthetic images make a model better at detecting synthetic images? The project tests this across four training configurations, systematically measuring the effect of data augmentation and synthesized training data on generalization and robustness.

---

## 2. Dataset

### 2.1 What the data looks like

![Dataset samples - 6 images per class from the test set](figures/dataset_samples.png)

Each row above shows six randomly sampled test images from one class. Real photographs (top row) come from FFHQ and are standard portrait-style face photos. GAN images (middle row) are produced by StyleGAN2 and are often photorealistic to the point where they are hard to distinguish from real faces by eye. Diffusion images (bottom row) are noticeably different: they tend to have smoother textures, slightly stylized color palettes, and backgrounds that look painted rather than photographed. This visual difference explains why diffusion turns out to be the easy class.

### 2.2 Sources and justification

| Class | Count | Source | Why |
|-------|-------|--------|-----|
| Real | 225 | FFHQ via bitmind/FFHQ on HuggingFace | High resolution (256x256+), one image per person, no identity leakage. CelebA was considered but has low resolution (178x218px) and multiple images per celebrity. |
| GAN | 218 | ThisPersonDoesNotExist.com (StyleGAN2) | Clean 1024x1024 outputs with no watermarks. StyleGAN2 was trained on FFHQ, making the comparison fair. |
| Diffusion | 162 | SFHQ via Kaggle (selfishgene/synthetic-faces-high-quality) | Research-curated, clean portraits, no watermarks. Bing-scraped alternatives were rejected due to watermarks, collages, and non-face content. |

The class imbalance (diffusion has fewer images) is handled at training time with inverse-frequency class weights: `weight[i] = total / (num_classes * count[i])`. This gives diffusion images about 37% more weight per gradient step in Configs 1 and 2.

**A note on terminology:** Every GAN and diffusion image in this project is AI-generated — they are all "synthetic" in the broad sense. The term "synthesized data" used for Configs 3 and 4 refers to a specific supplementary set of 106 extra AI-generated images (69 GAN + 37 diffusion) downloaded separately from the main dataset. These 106 images are on top of the 218 GAN and 162 diffusion images already in the main dataset. They are added to the training set only and never appear in validation or test sets. The experiment asks: does giving the model more fake training examples make it better at detecting fakes?

### 2.3 Class distribution

![Class distribution across train, val, and test splits](figures/dataset_stats.png)

The bar chart above shows the per-class image counts across each split. Splits are stratified: each class appears in roughly the same proportions across train, val, and test. No image appears in more than one split.

| Split | Count | Percent |
|-------|-------|---------|
| Train | 426 | 70.2% |
| Val | 88 | 14.5% |
| Test | 91 | 15.0% |
| Total | 605 | |

Split files are in `splits/train.csv`, `splits/val.csv`, `splits/test.csv`. Each row contains a file path and label (0=real, 1=gan, 2=diffusion).

### 2.4 Preprocessing

SFHQ contains full-body shots rather than face-centered portraits. All diffusion images were face-cropped using an OpenCV Haar cascade detector (`scripts/crop_diffusion.py`) before any split was made. All images across all classes went through MD5 exact-duplicate detection and perceptual hash near-duplicate removal (pHash threshold 8), with cross-folder checks to ensure no image from the synthesized set appeared in the main dataset.

---

## 3. Model architecture and justification

### 3.1 Why ResNet-50

The backbone is ResNet-50 pretrained on ImageNet-1K (1.28 million images, 1000 classes, 25.6 million parameters). Three considerations drove this choice.

First, ResNet architectures are strong at detecting local texture patterns. GAN and diffusion artifacts live primarily in texture: skin smoothness that is too uniform, high-frequency patterns in hair or backgrounds that do not look like natural noise, color consistency that is slightly off. ResNet-50's residual connections and pooling structure are well-suited to capturing these spatial artifacts.

Second, the transfer learning behavior is predictable and well-documented. The early layers (1 and 2) detect edges, corners, and low-level textures that are directly reusable from ImageNet. The later layers (3 and 4) encode higher-level structure that needs to adapt to face-artifact discrimination. This two-tier rate structure avoids catastrophic forgetting while still adapting layers 3 and 4 to face-artifact discrimination.

Third, on a 605-image dataset, model size matters. ResNet-50 is large enough to learn complex decision boundaries between real and synthetic faces but not so large that it needs tens of thousands of images to avoid overfitting. A larger model like ResNet-101 would overfit badly at this dataset size. A smaller model like MobileNetV2 might not have enough capacity to detect the subtle high-frequency artifacts that separate GAN faces from real ones.

### 3.2 Fine-tuning strategy

```
ResNet-50 (ImageNet pretrained)
|-- conv1, bn1, relu, maxpool  -- frozen  (low-level edge detection, ImageNet features reused)
|-- layer1, layer2             -- frozen  (mid-level textures, ImageNet features reused)
|-- layer3                     -- trained, lr = 1e-6  (high-level semantics, slow adaptation)
|-- layer4                     -- trained, lr = 1e-5  (task-specific features, moderate rate)
+-- custom classification head -- trained, lr = 1e-4  (trained from scratch)
    Flatten -> Dropout(p) -> Linear(2048->512) -> ReLU -> Dropout(p) -> Linear(512->3)
```

Layers 1 and 2 are frozen because their weights already extract the low-level and mid-level features needed here: edges, color blobs, texture patches. Fine-tuning them at this dataset size would only introduce noise and risk forgetting useful ImageNet representations.

Layer 3 is trained at a very low learning rate (1e-6) to allow slow, conservative adaptation. Layer 4 is trained at 1e-5 to allow meaningful adaptation to the task. The custom head is trained from scratch at 1e-4.

The head has two dropout layers, one before and one after the 2048-to-512 projection, to regularize the high-dimensional bottleneck. Dropout probability is 0.4 for configs without augmentation (where explicit regularization is more critical) and 0.3 for augmented configs (where augmentation already provides regularization).

Three separate AdamW parameter groups, one per learning rate tier, are created so each part of the network can learn at the appropriate speed. Source: `src/model.py`.

---

## 4. Four training configurations

The four configurations test the research question systematically:

| Config | Augmentation | Synthesized data | Training images |
|--------|-------------|-----------------|-----------------|
| 1 - Baseline | no | no | 426 |
| 2 - Augmentation | yes | no | 426 (augmented on-the-fly) |
| 3 - Synthesized | no | yes | 532 (426 + 106 extra) |
| 4 - Both | yes | yes | 532 (augmented on-the-fly) |

**Augmentation** (Configs 2 and 4) is applied on-the-fly per batch during training. No augmented image is saved to disk. The pipeline includes random crop, horizontal flip, color jitter, rotation, Gaussian blur, JPEG compression simulation (quality 65-95), and Gaussian noise. See `src/augment.py`.

![Augmentation examples - original vs augmented versions for each class](figures/augmentation_examples.png)

The figure above shows what augmentation actually looks like applied to training images. Each row is one class; the leftmost image is the original, the remaining five are independently augmented variants of it. The augmentations are moderate enough that the face remains recognizable, but varied enough that the model cannot memorize exact pixel patterns.

**Synthesized data** (Configs 3 and 4) adds 106 pre-downloaded fake images to the training CSV. These are images the model has never seen in validation or testing, so any improvement they produce reflects genuine generalization rather than label leakage.

---

## 5. Training dynamics

### 5.1 Loss and accuracy curves

![Training and validation loss and accuracy curves for all four configurations](figures/comparative_training_curves.png)

The figure shows training loss (left) and training accuracy (right) for all four configs, with the solid line representing training and the dashed line representing validation. What each curve is doing tells the core story of the project.

### 5.2 Config 1 - Baseline: clean overfitting

Config 1 starts at 47.1% training accuracy and 62.5% validation accuracy at epoch 1. By epoch 8 (fewer than a fifth of the way through training), training accuracy has already surpassed 99%. Validation accuracy catches up to around 86-89% by epoch 10 but then plateaus. Training loss continues falling from 0.34 at epoch 10 to 0.32 at epoch 21 while validation loss stays flat around 0.50. The two curves diverge and stay diverged.

This is a textbook overfitting pattern. The model memorizes the 426 training images but cannot transfer that memorization to new images. The 6.8 percentage point gap between training accuracy (100%) and best validation accuracy (93.18%) is the cost of having no augmentation or extra data to force the model to generalize.

### 5.3 Config 2 - Augmentation: the gap disappears

Config 2 starts similarly (47.8% train, 60.2% val at epoch 1) but the training curve behaves entirely differently afterward. Because augmentation randomly transforms every image on every epoch, the model never sees the same image twice in the same form. It is forced to learn features that hold across flips, crops, color changes, and noise rather than memorizing specific pixels.

The result: by epoch 15, training accuracy is 94.5% and validation accuracy is 93.2%, a gap of only 1.3 percentage points. By epoch 40 (the cap), training accuracy is 93.99% and validation is still 93.18%, nearly identical. Training loss and validation loss converge and track each other to the end. The model learns features that actually generalize.

### 5.4 Config 3 - Synthesized: faster start, same overfitting problem

Config 3 shows an interesting pattern at epoch 1: validation accuracy starts at 75%, compared to 62.5% for Config 1. The extra 106 synthesized images in training apparently give the model a better initial representation of what fake faces look like. The model starts with more signal.

But Config 3 still overfits. Training accuracy hits 99%+ by epoch 9 and stays there. Validation accuracy peaks at 94.32% at epoch 13 and then drifts slightly. Without augmentation, memorization wins. The synthesized data helps generalization compared to Config 1 (90.11% vs 87.91% test accuracy) but cannot substitute for augmentation as a regularizer.

### 5.5 Config 4 - Both: consistent, close-tracking curves

Config 4 is the most stable. From epoch 5 onward, training and validation accuracy stay within 2-3 percentage points of each other all the way to epoch 33. At epoch 15, training accuracy is 93.2% and validation accuracy is 93.2%, essentially identical. The augmentation prevents memorization; the synthesized data provides richer training signal. The two effects combine well.

Training loss and validation loss in Config 4 converge to around 0.44-0.45 and stay there. Neither is diverging. The model is learning something stable.

---

## 6. Test set results and confusion matrices

All results below are from the held-out test set of 91 images. No test image was seen during training or used for any hyperparameter decision.

### 6.1 All four configs

![Confusion matrices for all four training configurations](figures/all_confusion_matrices.png)

A confusion matrix shows what the model predicted (columns) against what the true label was (rows). A perfect classifier would have all weight on the diagonal. Off-diagonal cells are errors.

**Config 1 - Baseline**

| | Predicted real | Predicted GAN | Predicted diffusion |
|--|--|--|--|
| True real (33) | 32 correct | 1 wrong | 0 |
| True GAN (32) | 10 wrong | 22 correct | 0 |
| True diffusion (26) | 0 | 0 | 26 correct |

10 out of 32 GAN images were classified as real, a 31% miss rate on the class the model should be most worried about. Every single diffusion image was correct. Real images were almost perfect (1 error).

**Config 2 - Augmentation**

| | Predicted real | Predicted GAN | Predicted diffusion |
|--|--|--|--|
| True real (33) | 28 correct | 3 wrong | 2 wrong |
| True GAN (32) | 3 wrong | 29 correct | 0 |
| True diffusion (26) | 0 | 0 | 26 correct |

GAN errors drop from 10 to 3. The model is now confident enough to call GAN images as GAN. The cost is that 5 real images are now misclassified (3 as GAN, 2 as diffusion), where Config 1 only had 1. Augmentation trades some real-image confidence for much better GAN recall.

**Config 3 - Synthesized**

| | Predicted real | Predicted GAN | Predicted diffusion |
|--|--|--|--|
| True real (33) | 33 correct | 0 wrong | 0 |
| True GAN (32) | 9 wrong | 23 correct | 0 |
| True diffusion (26) | 0 | 0 | 26 correct |

Config 3 achieves perfect real recall: not a single real image is misclassified. But GAN remains hard: 9 errors, almost as bad as Config 1's 10. Without augmentation, the synthesized GAN images help the model recognize real faces more confidently, but the GAN detector is still unreliable.

**Config 4 - Both**

| | Predicted real | Predicted GAN | Predicted diffusion |
|--|--|--|--|
| True real (33) | 31 correct | 2 wrong | 0 |
| True GAN (32) | 3 wrong | 29 correct | 0 |
| True diffusion (26) | 0 | 0 | 26 correct |

Only 5 total errors on 91 images. GAN errors are down to 3 (same as Config 2). Real errors are down to 2 (better than Config 2's 5). Zero diffusion errors. This is the best balanced performance across all three classes.

### 6.2 Summary table

| Config | Test acc | Real recall | GAN recall | Diffusion recall | Macro F1 |
|--------|----------|------------|------------|-----------------|----------|
| 1 - Baseline | 87.91% | 0.970 | 0.688 | 1.000 | 0.881 |
| 2 - Augmented | 91.21% | 0.848 | 0.906 | 1.000 | 0.916 |
| 3 - Synthesized | 90.11% | 1.000 | 0.719 | 1.000 | 0.903 |
| 4 - Both | 94.51% | 0.939 | 0.906 | 1.000 | 0.947 |

GAN recall is the most informative single number here. It measures what fraction of GAN images the model correctly identifies as GAN. Config 1 misses 31% of GAN images. Config 4 misses only 9%.

---

## 7. Comparative analysis: baseline vs best

![Side-by-side confusion matrices: Config 1 (baseline) vs Config 4 (best)](figures/baseline_vs_best_confusion.png)

This side-by-side comparison isolates the gain from four training improvements: augmentation, synthesized data, dropout tuning, and cosine LR scheduling. The most important difference is in the GAN row. Config 1's GAN row is heavily skewed toward "predicted real," showing the model defaults to calling uncertain faces real. Config 4's GAN row is mostly diagonal, showing the model has learned to recognize GAN artifacts with much more confidence.

The real row shifts slightly: Config 4 gets 2 real errors where Config 1 had 1. This is an acceptable trade-off. The model is more willing to call something GAN, which means it occasionally misclassifies a real face, but catches far more actual GAN faces. In a deployment context (social media moderation, news verification), missing a GAN image is more costly than a rare false alarm.

Diffusion remains unchanged: 100% accuracy in both configs. The visual characteristics of diffusion-generated faces are sufficiently distinctive that even the weakest model configuration detects them perfectly.

**The core result:** going from Config 1 to Config 4 adds 8 correctly classified GAN images (22 to 29 out of 32), reduces real errors by effectively 1 (same ballpark), and keeps diffusion perfect, for a net gain of 6.6 percentage points in test accuracy.

---

## 8. Error analysis

### 8.1 In-distribution errors

![Misclassified images across configurations with confidence bars](figures/error_analysis.png)

The error analysis figure shows images that were misclassified along with the model's confidence score (the predicted class probability). Each row is one misclassified image; the confidence bar shows how certain the model was.

The pattern is consistent across all configs: almost every error is a GAN image misclassified as real. This is not random confusion. StyleGAN2 was trained on FFHQ, the same distribution as the real class. The GAN faces that fool the model are the ones StyleGAN2 generated most cleanly: frontal, well-lit, natural skin tone, neutral expression, images that happen not to have the high-frequency texture artifacts the model learned to look for.

The errors are not high-confidence wrong predictions. They cluster around 0.55-0.70 confidence, meaning the model is genuinely uncertain rather than confidently wrong. When the model has strong GAN signal (unusual hair texture, ear inconsistencies, slightly over-smooth skin), it gets the prediction right. When that signal is absent, it defaults to real.

Diffusion produces zero errors in every configuration. The painterly quality of diffusion faces is distinctive enough that the classifier picks it up even in the baseline config with no augmentation and no extra data.

The two real images misclassified in Config 4 are likely close-up, clean-lit portraits that the model flagged as synthetic from the GAN signal it learned. It is getting false positives on the most "perfect-looking" real faces, the ones closest to what a GAN would produce.

### 8.2 Distribution shift: out-of-distribution real photographs

An unexpected failure mode emerged during informal testing: a photograph taken with a webcam was consistently classified as diffusion-generated, not real.

The real class consists entirely of FFHQ images: high-resolution portraits collected from Flickr under controlled or near-professional lighting conditions. The model never saw a casual webcam photograph during training. When it encounters one, it has to assign it to whichever of its three training distributions the image most resembles texturally. It picks diffusion, and the reason is not arbitrary.

A webcam photo shares characteristics with diffusion-generated images that FFHQ does not have:

- Ambient room lighting produces softer, less directional illumination than the controlled lighting in FFHQ portraits, closer to the flat lighting typical of SFHQ diffusion images
- Auto white balance and auto exposure on the webcam create a color palette that differs from FFHQ's color grading but resembles the color consistency of diffusion outputs
- The webcam output is a compressed JPEG; FFHQ thumbnails are clean downscales from high-resolution originals with far less compression artifact
- The casual framing and natural background of a webcam photo do not match the tight, controlled framing of FFHQ portraits

The model correctly identified that a webcam photo under ambient room lighting is texturally closer to a diffusion-generated image than to an FFHQ portrait. The real class in the training data defines what "real" means to the model. Any out-of-distribution photograph (webcam, scanned print, variable lighting) gets assigned to whichever training class it most resembles in texture.

For deployment, this means a production detector needs training data representing the actual distribution of images users share, not a curated research dataset of studio portraits. The FFHQ-only real class is the binding constraint on generalization to everyday photography.

---

## 9. Robustness testing

Real-world deployment of a face authenticity detector faces conditions the model was not trained on. Images get shared on social media (JPEG compressed), screenshots are taken (blurred), and lighting conditions vary (brightness shifted). This section evaluates the best model (Config 4) and all other configs under five fixed perturbations applied to the full test set.

The perturbation parameters are more aggressive than anything used during training, to stress-test rather than just verify training-distribution robustness:

| Perturbation | What it simulates | Parameters |
|-------------|------------------|------------|
| Gaussian noise | Sensor noise, low-light photography | std in (0.05, 0.15), applied to all images |
| Gaussian blur | Screenshot compression, camera shake | kernel 9-15, applied to all images |
| JPEG compression | Social media re-encoding | quality 20-40, applied to all images |
| Brightness shift | Overexposure, dark conditions | brightness factor 0.5, applied to all images |
| Clean | No perturbation (baseline check) | none |

### 9.1 Overall accuracy under perturbation

![Robustness analysis across all four configurations and perturbations](figures/robustness_analysis.png)

| Perturbation | Config 1 | Config 2 | Config 3 | Config 4 |
|-------------|----------|----------|----------|----------|
| Clean | 87.91% | 91.21% | 90.11% | 94.51% |
| Gaussian noise | 53.85% | 81.32% | 58.24% | 85.71% |
| Gaussian blur | 75.82% | 82.42% | 71.43% | 84.62% |
| JPEG compression | 62.64% | 84.62% | 63.74% | 79.12% |
| Brightness shift | 84.62% | 93.41% | 81.32% | 93.41% |

The baseline (Config 1) collapses under noise: 87.91% clean accuracy drops to 53.85%, barely above random on a three-class problem. Without any noise training augmentation, the model's GAN detection signal (which relies on high-frequency texture artifacts) is completely destroyed by Gaussian noise. The noise swamps the signal.

Configs 2 and 4, which were trained with GaussNoise augmentation (std 0.02-0.06, p=0.2), maintain 81-86% accuracy under noise despite being evaluated with a harder noise distribution (std 0.05-0.15). The model has learned to detect GAN artifacts even when the image is noisy, because it has seen noisy training images. This is a 32 percentage point improvement on Config 1 from a single augmentation type.

The one result where Config 4 does not lead: JPEG compression. Config 2 (84.62%) outperforms Config 4 (79.12%) on JPEG. Adding synthesized data to Config 4 appears to hurt JPEG robustness slightly, possibly because the synthesized images add distribution complexity that competes with the JPEG robustness signal. This is worth investigating in future work.

### 9.2 Per-class breakdown - Config 4

| Perturbation | Real accuracy | GAN accuracy | Diffusion accuracy |
|-------------|--------------|-------------|-------------------|
| Clean | 93.9% | 90.6% | 100.0% |
| Gaussian noise | 97.0% | 68.8% | 92.3% |
| Gaussian blur | 93.9% | 65.6% | 96.2% |
| JPEG compression | 97.0% | 53.1% | 88.5% |
| Brightness shift | 90.9% | 90.6% | 100.0% |

The per-class breakdown reveals that robustness failures are almost entirely concentrated in GAN. Real and diffusion are robust to all perturbations: their accuracy does not drop more than 10 percentage points under anything. GAN, by contrast, drops from 90.6% clean to 53.1% under JPEG compression, a 37.5 percentage point fall.

The reason is architectural: the model detects GAN faces by identifying high-frequency texture artifacts (unusually smooth skin, regular patterns in hair). JPEG compression specifically discards high-frequency information to achieve compression. The artifacts the model uses to identify GAN images are exactly what JPEG destroys. Under JPEG compression, GAN images look smoother and more like real photographs, and the model's GAN signal disappears.

Any system using this detector on images shared through social media will see GAN detection accuracy fall significantly, even if clean-image accuracy is high. Social media platforms re-compress every image on upload, so the signal the model relies on is routinely destroyed before the detector even runs.

---

## 10. Advanced metrics

These metrics are computed on Config 4 (the best model) on the test set. Source: `notebooks/analysis.ipynb`.

### 10.1 ROC curves and sensitivity/specificity

![ROC curves per class - Config 4](figures/roc_curves.png)

ROC curves plot the trade-off between true positive rate (sensitivity) and false positive rate (1 - specificity) at every possible classification threshold. A curve close to the top-left corner indicates a strong classifier that catches most positives while generating few false alarms.

| Class | Sensitivity | Specificity | ROC AUC |
|-------|------------|------------|---------|
| Real | 0.939 | 0.948 | 0.983 |
| GAN | 0.906 | 0.983 | 0.989 |
| Diffusion | 1.000 | 0.985 | 0.998 |
| Macro average | | | 0.990 |

All three classes have ROC AUC above 0.98, and the macro average of 0.990 indicates near-perfect discrimination across the full range of classification thresholds. The GAN class, despite having the lowest recall at the default threshold (0.906), actually has the second-highest ROC AUC (0.989), meaning the model does assign higher scores to GAN images; it is just conservative about calling them GAN at the default 50% threshold.

### 10.2 Precision-recall curves

![Precision-recall curves per class - Config 4](figures/precision_recall_curves.png)

| Class | Average Precision |
|-------|------------------|
| Real | 0.975 |
| GAN | 0.981 |
| Diffusion | 0.996 |
| Macro average | 0.984 |

Precision-recall curves are more informative than ROC curves when classes are imbalanced. Average Precision (AP) summarizes the curve as a single number. All three classes are above 0.97, indicating strong precision at high recall thresholds.

---

## 11. Conclusions

### What worked

Augmentation is the single most important intervention. Without it (Config 1), the model memorizes the training set within 8 epochs and never learns generalizable features. With it (Config 2), training and validation accuracy track each other all the way to epoch 40. The most concrete example: Config 1 drops to 53.85% under Gaussian noise; Config 2 holds at 81.32%.

Adding synthesized training data (Config 4 over Config 2) adds 3.3 percentage points of test accuracy and achieves the best balanced performance across all three classes. GAN recall stays at 0.906 — the same as Config 2 — because augmentation is what drives that gain, not synthesized data. Config 3 (synthesized only, no augmentation) only reaches GAN recall 0.719. The synthesized images improve overall accuracy, not GAN recall specifically.

### What failed

GAN detection is still the weak point, and it fails in a specific and predictable way. Under JPEG compression, GAN recall falls from 0.906 to 0.531. The model has learned to detect GAN artifacts using high-frequency texture signals that JPEG discards. Any production deployment on social media images needs to address this directly, either with heavier JPEG augmentation during training or with a separate preprocessing step.

### What this means for real-world use

The model performs well under clean conditions (94.5% accuracy) and handles Gaussian noise reasonably (85.7% accuracy). The gap is JPEG compression, which is the normal state of images shared online. For a moderation tool on a platform like Twitter, Instagram, or WhatsApp, this is the most important failure mode to solve before deployment.

The webcam photo finding (Section 8.2) reveals a second deployment constraint: the model learned to recognize FFHQ as "real," not photographs in general. A detector deployed on user-uploaded content needs a real class that reflects how users actually take photos (with webcams, smartphones, under variable lighting), not a research dataset of studio portraits. Without that, an ordinary webcam photo gets classified as diffusion because it shares more textural characteristics with SFHQ than with FFHQ.

The findings also confirm that diffusion-generated faces are currently easy to detect, even without any augmentation or extra data. If diffusion models improve to the point where their artifacts are less visible, the problem will get harder. GAN images from a future, better model trained on a different distribution might not be detected by this classifier at all. Those artifacts are specific to StyleGAN2 trained on FFHQ. A different GAN architecture or training distribution may produce entirely different texture signatures that this model would miss entirely.

### All code

All plots and analyses in this report are produced by code committed to this repository:

- Training curves: `src/train.py` (generated during training)
- Confusion matrices, robustness charts, classification reports: `src/evaluate.py`
- Dataset samples, augmentation examples, class distribution: `src/visualize.py`
- ROC curves, PR curves, error analysis, lift/gain charts: `notebooks/analysis.ipynb`
- Full pipeline: `run_all.sh`

To reproduce all figures: follow the setup instructions in `README.md` and run `./run_all.sh`.

---

*MSML640 Final Project | Spring 2026 | University of Maryland*
