# GeoRectNet: Edge-Guided UNet with Multi-Layer ViT Encoder

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Vision Transformer](https://img.shields.io/badge/Architecture-ViT--Base-blue)](https://github.com/google-research/vision_transformer)

**GeoRectNet** is a state-of-the-art building extraction model designed for high-resolution satellite imagery. It combines the global context-gathering power of **Vision Transformers (ViT)** with a specialized CNN-based **Edge-Guided Decoder** to achieve precise, geometrically accurate building footprints.

![Architecture](assets/architecture.png)

## 🌟 Key Features

- **Native 512x512 Processing**: Unlike standard ViT models that downsample to 224x224, GeoRectNet processes high-resolution satellite imagery natively, preserving sharp building edges.
- **Multi-Layer ViT Encoder**: Extracts hierarchical features from intermediate Transformer layers (Taps: 3, 6, 9, 12) for robust representation.
- **Edge-Guided Decoding**: A dedicated edge detection branch guides the upsampling path, ensuring crisp boundaries and rectangular building shapes.
- **Triple Loss Supervision**: Combines Tversky Loss, **Octave Structural Loss (OSL)**, and **Global Appearance Loss (GAL)** for optimized segmentation performance even with sparse labels.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/georectnet.git
cd georectnet

# Install dependencies
pip install -r requirements.txt
```

### Training & Ablation Study

Run the full ablation study (A0 to A3) with 10% labeled data:

```bash
python main.py --data-root /path/to/WHU --epochs 50 --batch-size 4 --labeled-fraction 0.10
```

## 📊 Results

GeoRectNet demonstrates significant improvements over baseline models in building boundary preservation.

| Model | mIoU | Dice | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **GeoRectNet (Full)** | **0.8421** | **0.9142** | **0.9231** | **0.9056** |

### Qualitative Performance

![Qualitative Results](assets/fig3.png)
*Figure: Comparison between Ground Truth and GeoRectNet predictions.*

### Ablation Study Visualization

![Ablation Study](assets/fig4.png)
*Figure: Impact of individual components (Edge Branch, OSL, GAL) on building footprint accuracy.*

## 📂 Project Structure

```text
.
├── assets/             # Images, Figures, and Publication PDF
├── src/                # Modular Python source code
│   ├── dataset.py      # Data loading logic
│   ├── models.py       # GeoRectNet architecture
│   ├── losses.py       # OSL, GAL, and Tversky losses
│   ├── metrics.py      # IoU, MCC, and F1 metrics
│   └── utils.py        # Visualization utilities
├── main.py             # CLI entry point
├── dataset.md          # Dataset details & preparation
├── requirements.txt    # Python dependencies
└── LICENSE             # MIT License
```

## 📖 Citation

If you find this work useful in your research, please cite our paper:

```text
[IEEE Citation for GeoRectNet - Pending Publication]
```

---
*Developed for advanced Remote Sensing and Computer Vision research.*

# auto-commit
