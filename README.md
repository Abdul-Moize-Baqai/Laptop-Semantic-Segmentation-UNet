# Laptop Semantic Segmentation with U-Net | PyTorch

A custom U-Net for binary semantic segmentation of laptops, implemented from scratch in PyTorch. The project investigates the effects of learning rate and network depth, and extends the original experiments with a larger polygon-labelled dataset and foreground-aware training.

## Project overview

The objective is to classify every image pixel as either laptop or background. Unlike bounding-box object detection, semantic segmentation estimates the object's pixel-level shape and boundary.

The workflow consists of COCO polygon annotations, binary mask generation, dataset verification, U-Net training, validation-based checkpoint selection and evaluation on held-out images.

## Dataset

The original dataset contains 92 unique labelled images after duplicate removal. An additional COCO export contains 33 labelled images, of which one duplicates an existing validation image. Removing this duplicate gives 124 unique image–mask pairs.

| Split | Original dataset | Expanded dataset |
| --- | ---: | ---: |
| Training | 64 | 96 |
| Validation | 14 | 14 |
| Test | 14 | 14 |
| Total | 92 | 124 |

The additional 32 unique images are assigned exclusively to training. The original validation and test sets are preserved to support comparisons between experiments. Polygon annotations are converted to binary PNG masks: white represents laptop pixels and black represents background. Images are resized using bilinear interpolation, and masks use nearest-neighbour interpolation to preserve class labels.

![Examples of annotated laptop images](data_expanded/new_mask_audit.jpg)

## U-Net architecture

The model uses two or three encoder–decoder stages, double 3 × 3 convolutions, ReLU activations, max pooling, a bottleneck, upsampling and skip connections. A final 1 × 1 convolution produces one output logit per pixel. Sigmoid converts logits into foreground probabilities during evaluation and inference. No pretrained weights are used.

| Architecture | Encoder stages | Decoder stages | Initial channels | Bottleneck channels |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2 | 2 | 32 | 128 |
| Deeper | 3 | 3 | 32 | 256 |

The optimized architectures include Group Normalization to support training with small batches.

## Experimental design

| Experiment | Architecture | Initial learning rate |
| --- | --- | ---: |
| baseline_lr_1e-4 | Baseline | 0.0001 |
| baseline_lr_1e-3 | Baseline | 0.001 |
| baseline_lr_1e-2 | Baseline | 0.01 |
| deeper_lr_1e-3 | Deeper | 0.001 |

The first three experiments compare learning rates while keeping the architecture fixed. The second and fourth compare architecture depth at the same initial learning rate.

## Optimized training methodology

| Setting | Value |
| --- | --- |
| Input resolution | 128 × 128 RGB |
| Batch size | 8 |
| Maximum epochs | 100 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Loss | 0.5 BCE with logits + 0.5 soft Dice loss |
| Normalization | GroupNorm |
| Learning rate scheduler | ReduceLROnPlateau |
| Scheduler factor / patience | 0.5 / 6 epochs |
| Early stopping patience | 18 epochs |
| Gradient clipping | Maximum norm 5 |
| Random seed | 42 |

Training-only augmentation includes random horizontal flipping, rotation (±15°), scaling (0.85–1.15), translation (up to 5% per axis), brightness and contrast adjustment. Geometric transformations are synchronized between each image and its mask.

Binary cross-entropy encourages correct pixel classification, while soft Dice loss encourages foreground overlap. The checkpoint is selected using validation IoU at threshold 0.5. A final probability threshold is chosen on validation data from 0.25, 0.35, 0.45, 0.50, 0.55, 0.65 and 0.75, then fixed for test evaluation. The test set is not used to select the threshold or checkpoint.

## Historical experimental results

These measured values are taken from the archived `results/metrics.csv` and `results_highres/metrics.csv`. Both experiments used the original dataset, with 64 training images, BCE loss and fixed learning rates.

| Architecture | LR | 64 × 64 test IoU (20 epochs) | 128 × 128 test IoU (50 epochs) | 128 × 128 test Dice |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.0001 | 0.00% | 47.82% | 64.70% |
| Baseline | 0.001 | 52.81% | 50.82% | 67.39% |
| Baseline | 0.01 | 37.06% | 0.00% | 0.00% |
| Deeper | 0.001 | 53.51% | **53.74%** | **69.91%** |

The deeper U-Net with a learning rate of 0.001 achieved the highest test IoU in the archived high-resolution experiment. The baseline with a learning rate of 0.01 failed to identify foreground pixels at the selected checkpoint despite approximately 72.81% pixel accuracy, demonstrating why pixel accuracy alone is insufficient for segmentation.

### Learning curves

![Historical high-resolution validation loss and IoU](results_highres/comparison.png)

### Example predictions

![Historical deeper U-Net predictions](results_highres/deeper_lr_1e-3_predictions.png)

The historical predictions reveal over-segmentation, missed foreground regions and inaccurate object boundaries. These limitations motivate the expanded dataset and revised training strategy.

## Optimized experiment results

The expanded dataset and optimized pipeline are implemented. Full optimized training results were not supplied when this README was prepared; no performance improvement is claimed yet. A reduced CPU smoke test of the pipeline was previously completed to verify its functionality, not to benchmark accuracy.

After running the optimized experiments, see `results_optimized/metrics.csv` for accuracy, IoU, Dice, precision and recall. The validation-selected model is recorded in `selected_model.json`. The comparison plot, per-epoch histories, threshold evaluations, per-image metrics and prediction error maps are also generated in that directory.

### Evaluation metrics

- Pixel accuracy: proportion of all correctly classified pixels.
- IoU: TP / (TP + FP + FN).
- Dice: 2TP / (2TP + FP + FN).
- Precision: TP / (TP + FP).
- Recall: TP / (TP + FN).

TP represents correctly identified laptop pixels, FP incorrectly identified foreground pixels and FN missed laptop pixels. The reported aggregate metrics pool pixel counts across the evaluation set. Prediction error maps use green for TP, red for FP and blue for FN.

## Installation and training

Open the repository directory containing `train.py` in a terminal. A CUDA-enabled PyTorch installation is required for GPU training.

```bash
python -m pip install -r requirements.txt
python verify_dataset.py
python -c "import torch; print(torch.cuda.is_available())"
python train.py --device cuda
```

The dataset verification should report 96 training, 14 validation and 14 test images. Use `--device auto` for automatic GPU/CPU selection. The default output is `results_optimized/`. If that directory already contains results, select a new output directory rather than overwriting them.

To train only the deeper configuration:

```bash
python train.py --device cuda --experiment deeper_lr_1e-3 --output results_deeper
```

To reproduce the historical high-resolution training procedure:

```bash
python train_legacy.py --data data --size 128 --base 32 --epochs 50 --device cuda --output results_legacy_repeat
```

## Inference

After training, use a saved checkpoint to segment a new image. The following is an example using the deeper configuration; choose the checkpoint identified by validation performance for your completed run.

```bash
python predict.py data_expanded/images/set2_008.jpg --checkpoint results_optimized/deeper_lr_1e-3.pt --output prediction.png
```

The output is a binary mask resized to the original image dimensions. The probability threshold is loaded from the checkpoint.

## Repository structure

```text
laptop-unet-segmentation/
├── README.md
├── requirements.txt
├── .gitignore
├── model.py
├── train.py
├── train_legacy.py
├── predict.py
├── verify_dataset.py
├── prepare_dataset.py
├── extend_dataset.py
├── data/                  # Original prepared dataset
├── data_expanded/         # Expanded dataset and annotations
├── raw_set4/              # Optional raw fourth annotation set
├── results/               # Historical 64 × 64 experiment
├── results_highres/       # Historical 128 × 128 experiment and reference splits
└── results_optimized/     # Generated by optimized training
```

The file `results_highres/splits.json` is required by the default optimized training and verification commands. Prepared datasets are ready for use; the preparation and expansion scripts are retained for reproducibility. Dataset files and visualizations should only be distributed where the corresponding image rights permit publication.

## Limitations and future work

The small dataset, potential annotation inconsistencies, square image resizing and single random seed limit the conclusions. The same held-out test set has already been examined during development, so a fresh independent test set is needed for an unbiased final performance estimate. Multiple changes were introduced in the optimized pipeline together; additional controlled ablation experiments are required to isolate their effects.

Future work includes collecting more diverse images, auditing all visible laptop regions, preserving image aspect ratio and evaluating robustness across multiple random seeds.
