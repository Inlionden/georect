# WHU Building Dataset

This project utilizes the **WHU Building Dataset (Satellite II)**, which is widely recognized in the field of remote sensing for building extraction tasks.

## Dataset Overview

- [Source](https://www.kaggle.com/datasets/sengulgs/whu-building-dataset)
- **Resolution**: 0.3m (Ground Sample Distance)
- **Image Size**: 512x512 pixels (Resized/Patched for this project)
- **Classes**: Building, Non-building (Binary Segmentation)

![WHU Dataset Sample](assets/whu_dataset_sample.png)

## Download Instructions

1. Download the dataset from the official source or Kaggle: [WHU Building Dataset on Kaggle](https://www.kaggle.com/datasets/sengulgs/whu-building-dataset).
2. Extract the files into a directory named `WHU/`.

## Directory Structure

The project expects the dataset to be structured as follows:

```text
WHU/
├── train/
│   ├── Image/      # .tif/.png images
│   └── Mask/       # Binary masks
├── val/
│   ├── Image/
│   └── Mask/
└── test/
    ├── Image/
    └── Mask/
```

## Data Preparation

In this project, we utilize an **ablation-ready subset**:
- **Labeled Fraction**: 10% (by default) is used for training to demonstrate the efficiency of the Multi-Layer ViT Encoder.
- **Native Resolution**: Unlike many ViT-based models that downsample to 224x224, GeoRectNet processes 512x512 images natively to preserve structural details.



# auto-commit
