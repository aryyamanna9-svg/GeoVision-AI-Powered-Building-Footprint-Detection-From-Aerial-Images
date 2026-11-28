# GeoVision: AI-Powered Building Footprint Detection From Aerial Images

Building footprint detection with a **U-Net** semantic segmentation model, written from scratch in PyTorch and trained on the **Inria Aerial Image Labeling Dataset**.

Final-year B.Tech project, Department of Computer Science & Engineering (AI), Brainware University (academic year 2026–2027).

**Team:** Aryya Manna, Saptyadeep Som, Ayan Mondal, Amalesh Dhara
**Guide:** Subhajeet Das

---

## Table of contents

- [Results at a glance](#results-at-a-glance)
    - [Training progress](#training-progress)
    - [Sample predictions](#sample-predictions)
    - [What the model does well and where it fails](#what-the-model-does-well-and-where-it-fails)
- [Workflow](#workflow)
    - [1. End-to-end pipeline](#1-end-to-end-pipeline)
    - [2. Image preprocessing (what happens to every patch)](#2-image-preprocessing-what-happens-to-every-patch)
    - [3. U-Net architecture](#3-u-net-architecture)
    - [4. Prediction on a new image](#4-prediction-on-a-new-image)
    - [Example data](#example-data)
- [Result images (reference)](#result-images-reference)
- [Method details](#method-details)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
    - [Local setup](#local-setup)
- [Trained model weights](#trained-model-weights)
    - [Load the model](#load-the-model)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

---

## Results at a glance

Evaluated on 25 validation images (1,666 patches) never used for training. Best checkpoint: epoch 29 of 30.

| Metric | Value |
|---|---|
| **IoU** | **0.7511** |
| **Dice** | **0.8578** |
| Precision | 0.8513 |
| Recall | 0.8644 |
| F1 | 0.8578 |
| Parameters | 31.0 M |
| Training time | about 19 min per epoch on a Tesla T4 (about 9.4 h for 30 epochs) |

Dice and F1 are identical for binary masks (same formula).

> **Note:** these are validation results. The validation images come from the same five cities as the training images (split by whole image), so performance on a completely new city may be lower. The official Inria test set has no public masks, so it was not used.

### Training progress

| Epoch | Train loss | Val loss | Val IoU | Val Dice |
|---|---|---|---|---|
| 1 | 0.8406 | 0.6285 | 0.6043 | 0.7533 |
| 5 | 0.5084 | 0.4806 | 0.6799 | 0.8094 |
| 10 | 0.4462 | 0.4293 | 0.7057 | 0.8274 |
| 15 | 0.4162 | 0.4120 | 0.7157 | 0.8343 |
| 20 | 0.3904 | 0.3922 | 0.7285 | 0.8429 |
| 25 | 0.3633 | 0.3778 | 0.7376 | 0.8490 |
| **29 (best)** | 0.3415 | 0.3553 | **0.7511** | **0.8578** |
| 30 | 0.3384 | 0.3566 | 0.7488 | 0.8564 |

Training and validation loss fall together and stay close, so the model is not overfitting. IoU was still rising slowly at epoch 30.

![Training curves](assets/training_curves.png.png)

*Left: training and validation loss. Right: validation IoU and Dice per epoch.*

### Sample predictions

Each row: original patch, ground-truth mask, U-Net prediction (validation patches, threshold 0.5).

![Predictions](assets/predictions.png.png)

More samples, including a forest patch, a river patch and a dense urban block:

![Predictions, 8 samples](assets/predictions_8_samples.png)

### What the model does well and where it fails

Observed on the 8 validation samples above:

- Separated houses and empty areas (forest, water) are predicted well.
- Predicted outlines are rounded; sharp rectangular corners are lost.
- Small buildings under trees are sometimes merged, shrunk or missed.
- Large buildings with courtyards are only partly right inside the courtyard.

---

## Workflow

### 1. End-to-end pipeline

```mermaid
flowchart TD
    A["Inria aerial images and masks<br/>5000 x 5000 px, 180 labelled images"] --> B["Split by whole image<br/>155 train, 25 validation"]
    B --> C["Cut 512 x 512 patches<br/>same coordinates for image and mask"]
    C --> D["Masks to 0 and 1<br/>keep all building patches and 20% of empty ones"]
    D --> E["Dataset and DataLoader<br/>augmentation, normalisation, tensors"]
    E --> F["U-Net forward pass<br/>output: logits"]
    F --> G["Loss: BCE + Dice"]
    G --> H["Backpropagation<br/>Adam optimiser, mixed precision"]
    H --> I["Validate every epoch<br/>IoU, Dice"]
    I --> J{"Best validation IoU so far?"}
    J -- yes --> K["Save unet_best.pth"]
    J -- no --> L["Next epoch"]
    K --> L
    L --> E
    L -- "after epoch 30" --> M["Final evaluation with unet_best.pth<br/>IoU, Dice, Precision, Recall, F1"]
```

### 2. Image preprocessing (what happens to every patch)

```mermaid
flowchart TD
    A["Raw RGB patch<br/>values 0 to 255"] --> B["Random augmentation<br/>training only: flips, 90 degree rotation, brightness and contrast"]
    B --> C["Scale to 0 to 1<br/>divide by 255"]
    C --> D["Normalise each channel<br/>x = (x - mean) / std, ImageNet mean and std"]
    D --> E["Convert to tensor<br/>3 x 512 x 512"]
```

The mask receives the same flips and rotations, so image and mask always stay aligned. Brightness and contrast change only the image.

### 3. U-Net architecture

```mermaid
flowchart TD
    I["Input 3 x 512 x 512"] --> E1["Encoder 1: 64 channels"]
    E1 --> E2["Encoder 2: 128 channels"]
    E2 --> E3["Encoder 3: 256 channels"]
    E3 --> E4["Encoder 4: 512 channels"]
    E4 --> BN["Bottleneck: 1024 channels"]
    BN --> D4["Decoder 4: 512 channels"]
    D4 --> D3["Decoder 3: 256 channels"]
    D3 --> D2["Decoder 2: 128 channels"]
    D2 --> D1["Decoder 1: 64 channels"]
    D1 --> O["1 x 1 convolution<br/>output 1 x 512 x 512 logits"]
    E4 -.-> D4
    E3 -.-> D3
    E2 -.-> D2
    E1 -.-> D1
```

Dotted arrows are skip connections (feature maps copied from the encoder to the decoder level of the same size). Each block is Conv, BatchNorm, ReLU, applied twice. Encoder levels are followed by 2 x 2 max pooling; decoder levels start with a transposed convolution and concatenate the matching skip connection.

### 4. Prediction on a new image

```mermaid
flowchart TD
    A["New aerial image"] --> B["Tile into 512 x 512 patches"]
    B --> C["Same normalisation as training"]
    C --> D["Trained U-Net"]
    D --> E["Sigmoid: probability map"]
    E --> F["Threshold at 0.5"]
    F --> G["Binary building mask"]
    G --> H["Stitch patches back together"]
```

### Example data

Aerial image and its ground-truth mask (crop of an Austin image):

![Image and mask](assets/sample_image_and_mask.png.png)

One training batch after patching and augmentation (top: images, bottom: masks). Image and mask line up, which is what this check confirms:

![Training batch](assets/training_batch_check.png.png)

---

## Result images (reference)

All images are stored in the [`assets/`](assets/) folder.

| File | What it shows |
|---|---|
| [`training_curves.png.png`](assets/training_curves.png.png) | Training and validation loss, and validation IoU and Dice, over 30 epochs |
| [`predictions.png.png`](assets/predictions.png.png) | Original patch, ground truth and U-Net prediction (3 validation samples) |
| [`predictions_8_samples.png`](assets/predictions_8_samples.png) | Same comparison for 8 validation samples, including forest, river and dense urban patches |
| [`sample_image_and_mask.png.png`](assets/sample_image_and_mask.png.png) | An Inria aerial image next to its ground-truth building mask |
| [`training_batch_check.png.png`](assets/training_batch_check.png.png) | One training batch after patching and augmentation (images above, masks below) |

## Method details

| Step | Details |
|---|---|
| Split | By whole image, before patching (no leakage). Images 1 to 5 of each city go to validation (25 images); the other 155 go to training. |
| Patching | 512 x 512, stride 512 (no overlap). Result: 10,897 train and 1,666 validation patches. |
| Augmentation (train only) | Horizontal and vertical flip, random 90 degree rotation, brightness and contrast (Albumentations). |
| Model | U-Net from scratch: 4 encoder levels (64 to 512 channels), 1024-channel bottleneck, 4 decoder levels with skip connections. |
| Loss | BCE with logits + Dice loss (buildings are a minority of pixels). |
| Optimiser | Adam, learning rate 3e-4, halved when validation IoU stalls for 3 epochs (`ReduceLROnPlateau`). |
| Training | 30 epochs, batch size 8, mixed precision. The checkpoint with the best validation IoU is saved. |
| Metrics | IoU, Dice, Precision, Recall, F1 at threshold 0.5. |

## Dataset

[Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/): 180 labelled aerial images (5000 x 5000 px, 30 cm per pixel) from 5 cities: Austin, Chicago, Kitsap, Tyrol (West) and Vienna, 36 images per city. The dataset is **not** included in this repository.

> Maggiori, E., Tarabalka, Y., Charpiat, G., Alliez, P. *Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark.* IEEE IGARSS, 2017.

## Repository structure

```
.
├── GeoVision_UNet_Kaggle.ipynb   # full pipeline: data, patching, U-Net, training, evaluation
├── weights/
│   └── unet_best.pth             # trained model (stored with Git LFS, see below)
├── assets/                       # result images used in this README
│   ├── training_curves.png.png
│   ├── predictions.png.png
│   ├── predictions_8_samples.png
│   ├── sample_image_and_mask.png.png
│   └── training_batch_check.png.png
├── requirements.txt
└── README.md
```

Update this tree to match the files in your repository (use your notebook's real file name).

## How to run

The notebook was developed and run on **Kaggle** (GPU: Tesla T4).

1. Create a new Kaggle notebook and import the `.ipynb` file.
2. Click **+ Add Input**, search for the Inria Aerial Image Labeling dataset and add it.
3. Set **Accelerator** to a GPU in the notebook settings.
4. Run the cells from top to bottom. The notebook finds the `images` and `gt` folders automatically.
5. For the full 30-epoch run use **Save Version, then Save & Run All (Commit)**. Training resumes automatically from `unet_last.pth` if that file is present in `/kaggle/working`.

Output files in `/kaggle/working`: `unet_best.pth`, `unet_last.pth`, `history.json`, `training_curves.png`, `predictions.png`, `unet_final_metrics.json`.

### Local setup

```bash
pip install -r requirements.txt
```

Change the dataset paths in the notebook to your local copy of the dataset.

## Trained model weights

`weights/unet_best.pth` is the best checkpoint (epoch 29, validation IoU 0.7511). It is about 124 MB, above GitHub's normal 100 MB file limit, so it must be added with **Git LFS**:

```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
git add weights/unet_best.pth
git commit -m "Add trained U-Net weights"
git push
```

If you prefer not to use Git LFS, attach `unet_best.pth` to a GitHub Release (up to 2 GB per file) and link it here: **TODO: add link**.

### Load the model

```python
import torch

model = UNet()                                   # the UNet class defined in the notebook
model.load_state_dict(torch.load("weights/unet_best.pth", map_location="cpu"))
model.eval()

with torch.no_grad():
    logits = model(image_tensor)                 # image_tensor: [1, 3, 512, 512], ImageNet-normalised
    mask = torch.sigmoid(logits) > 0.5           # binary building mask
```

## Limitations

- Trained and validated only on the Inria dataset (5 cities); results may not carry over to other regions, sensors or resolutions.
- Predictions are made on 512 x 512 patches; large images must be tiled and stitched.
- The model has not been evaluated on the Inria hidden test set.

## References

1. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.
2. E. Maggiori, Y. Tarabalka, G. Charpiat, P. Alliez. *Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark.* IEEE IGARSS, 2017.

## License

TODO: choose a license (for example MIT) and add a `LICENSE` file. The Inria dataset has its own terms of use; check them before redistributing any data.
