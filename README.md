# GeoVision: Building Footprint Detection

U-Net semantic segmentation pipeline for detecting building footprints in aerial imagery. The Kaggle notebook covers dataset preparation, patching, model training, and evaluation.

## Project structure

```text
GeoVision_UNet_Kaggle.ipynb
weights/
└── unet_best.pth
assets/
├── training_curves.png
├── predictions.png
├── sample_image_and_mask.png
└── training_batch_check.png
unet_final_metrics.json
requirements.txt
```

The notebook uses the [Inria Aerial Image Labeling Dataset](https://www.kaggle.com/datasets/sagar100rathod/inria-aerial-image-labeling-dataset). In Kaggle, attach the dataset so it is available under `/kaggle/input/datasets/sagar100rathod/inria-aerial-image-labeling-dataset/`. Follow the dataset's terms when downloading or redistributing it.

## Setup and run

Use Python 3.10 or later and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Open `GeoVision_UNet_Kaggle.ipynb` in Kaggle or Jupyter and run the notebook cells. Training may require a CUDA-capable GPU and substantial disk space for the high-resolution imagery and generated patches.

## Results

The notebook generates the best model checkpoint, learning curves, sample predictions, and final evaluation metrics:

- **Checkpoint:** `weights/unet_best.pth`
- **Metrics:** `unet_final_metrics.json`
- **Training curves:** `assets/training_curves.png`
- **Predictions:** `assets/predictions.png`
- **Data checks:** `assets/sample_image_and_mask.png`, `assets/training_batch_check.png`

The checkpoint is a large binary file. To store it with Git LFS:

```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes weights/unet_best.pth
```

Commit `.gitattributes` along with the checkpoint so Git LFS can manage it correctly.
