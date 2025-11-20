# AMID: Audio-Visual Deepfake Detection via Adaptive Multi-dimensional Interaction Modeling


---

<a name="english"></a>

Official PyTorch implementation of **AMID** (Adaptive Multi-dimensional Interaction Detection), a novel framework for audio-visual deepfake detection through explicit multi-dimensional interaction modeling and disentangled representation learning.

### 📋 Overview

AMID addresses two critical challenges in audio-visual deepfake detection:
- **Multi-dimensional Interaction Modeling**: Explicitly models temporal synchronization, spatial correspondence, and semantic consistency between audio and video modalities
- **Single-Modality Manipulation Detection**: Effectively identifies forgeries when only audio or video is manipulated

### Key Features

- **Interaction-Aware Adaptive LoRA**: Multi-head low-rank adaptation with dynamic routing for dimension-specific pattern capture
- **Disentangled Representation Learning**: Separates features into orthogonal temporal, spatial, and semantic subspaces
- **Complementary Masked Cross-Modal Reconstruction**: Establishes deep audio-visual correspondences through masked prediction tasks
- **Hierarchical Detection Strategy**: Achieves fine-grained 4-class manipulation identification from binary classification training

### 🎯 Performance

Achieves state-of-the-art performance on the FakeAVCeleb dataset with 5-fold cross-validation, significantly outperforming existing methods. See paper for details.

## 🛠️ Installation

### Requirements

- Python 3.8+
- PyTorch 1.13.1
- CUDA 11.7+ (for GPU training)
- See `requirements.txt` for full dependencies

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/AMID.git
cd AMID

# Create virtual environment (recommended)
conda create -n amid python=3.8
conda activate amid

# Install dependencies
pip install -r requirements.txt
```

## 📁 Dataset Preparation

### FakeAVCeleb Dataset

1. Download the [FakeAVCeleb dataset](https://github.com/DASH-Lab/FakeAVCeleb)
2. Extract and organize the dataset:
```
FakeAVCeleb_v1.2/
├── RealVideo-RealAudio/
├── FakeVideo-RealAudio/
├── RealVideo-FakeAudio/
└── FakeVideo-FakeAudio/
```

3. Update the `data_root` path in training scripts

### Pretrained Models

Download the pretrained AV-HuBERT checkpoint:
- [AV-HuBERT (LRS3)](https://github.com/facebookresearch/av_hubert) - base_lrs3_iter5.pt

Place it in the `pretrained/` directory.

## 🚀 Training

### Basic Training

```bash
python train.py \
    --dataset fakeavceleb \
    --model_type MRDF_Interpretable \
    --data_root /path/to/FakeAVCeleb_v1.2 \
    --pretrained_hubert pretrained/base_lrs3_iter5.pt \
    --batch_size 64 \
    --max_epochs 50 \
    --learning_rate 5e-4 \
    --gpus 1
```

### Key Training Arguments

- `--model_type`: Model architecture (default: `MRDF_Interpretable`)
- `--data_root`: Path to FakeAVCeleb dataset
- `--pretrained_hubert`: Path to pretrained AV-HuBERT checkpoint
- `--batch_size`: Batch size (default: 64)
- `--learning_rate`: Initial learning rate (default: 5e-4)
- `--max_epochs`: Maximum training epochs (default: 50)
- `--patience`: Early stopping patience (default: 8)

### Model-Specific Parameters

```bash
# AMID with custom hyperparameters
python train.py \
    --model_type MRDF_Interpretable \
    --lora_rank 16 \
    --lora_alpha 24.0 \
    --disentangle_dim 256 \
    --ortho_weight 0.03 \
    --recon_weight 0.15
```

## 🧪 Evaluation

```bash
python test.py \
    --model_type MRDF_Interpretable \
    --data_root /path/to/FakeAVCeleb_v1.2 \
    --checkpoint /path/to/checkpoint.ckpt \
    --train_fold train_1.txt \
    --batch_size 64 \
    --gpus 1
```

## 📊 Model Architecture

```
Input: Audio-Visual Pair (V, A)
    ↓
[AV-HuBERT Feature Extraction]
    ↓
[Unified Projection]
    ↓
[Complementary Masked Cross-Modal Reconstruction]
    ├─ Audio → Video Reconstruction
    └─ Video → Audio Reconstruction
    ↓
[Disentangled Representation Learning]
    ├─ Temporal Encoder (lip-sync)
    ├─ Spatial Encoder (sound localization)
    └─ Semantic Encoder (emotional consistency)
    ↓
[Interaction-Aware Adaptive LoRA]
    ├─ Multi-head LoRA (3 heads)
    └─ Dynamic Routing
    ↓
[Hierarchical Classification]
    ├─ Multi-modal Classifier (binary)
    ├─ Video Classifier (single-modal)
    └─ Audio Classifier (single-modal)
    ↓
Output: 4-class Prediction
```

## 📂 Project Structure

```
AMID/
├── dataset/                    # Dataset loaders
│   ├── fakeavceleb.py         # FakeAVCeleb datamodule
│   └── __init__.py
├── model/                      # Model implementations
│   ├── mrdf_interpretable.py  # AMID main model
│   ├── interaction_aware_lora.py
│   ├── disentangled_encoder.py
│   ├── cross_modal_reconstruction.py
│   └── avhubert/              # AV-HuBERT backbone
├── src/                        # Utilities
│   ├── loss.py                # Loss functions
│   ├── utils.py               # Helper functions
│   └── figure.py              # Visualization tools
├── experiments/                # Ablation studies
├── pretrained/                 # Pretrained checkpoints
├── train.py                    # Training script
├── test.py                     # Evaluation script
└── requirements.txt            # Dependencies
```

## 🔬 Ablation Studies

Run ablation experiments to analyze component contributions:

```bash
# Without cross-modal reconstruction
python experiments/ablation_study.py --disable_reconstruction

# Without disentangled encoder
python experiments/ablation_study.py --disable_disentangle

# Without interaction-aware LoRA
python experiments/ablation_study.py --disable_lora
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [AV-HuBERT](https://github.com/facebookresearch/av_hubert) for the pretrained audio-visual encoder
- [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) for the benchmark dataset
- [PyTorch Lightning](https://lightning.ai/) for the training framework




