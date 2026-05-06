# Generative AI Project

A comprehensive university project implementing three fundamental generative AI architectures: **Diffusion Models**, **Generative Adversarial Networks (GANs)**, and **Variational Autoencoders (VAEs)**.

## 📋 Project Overview

This project explores and implements three state-of-the-art generative models used in modern deep learning. Each model is designed to learn the underlying distribution of data and generate new, realistic samples.

## 📁 Project Structure

```
Generative-AI/
├── DIFFUSION/          # Diffusion model implementation
├── GAN/               # Generative Adversarial Network
├── VAE/               # Variational Autoencoder
└── README.md          # This file
```

---

## 🧠 Models Included

### 1. Diffusion Models (`DIFFUSION/`)

Diffusion models represent a new frontier in generative modeling. They work by gradually adding noise to data and learning to reverse the process.

**Key Files:**
- `model.py` - Core diffusion model architecture with Spatial Attention Module (SAM) and Channel Attention Module (CAM)
- `train_cfgd.py` - Training script with Classifier-Free Guidance (CFG)
- `inference.ipynb` - Jupyter notebook for inference and sample generation
- `utils.py` - Utility functions for training and data processing
- `SAMPLES/` - Generated sample outputs

**Features:**
- **Spatial Attention Module (SAM)**: Identifies the most relevant pixels in feature maps
- **Channel Attention Module (CAM)**: Finds and emphasizes relevant channels
- **Classifier-Free Guidance (CFG)**: Enables conditional generation without requiring a separate classifier
- **Time Embedding**: 256-dimensional embeddings for temporal information in the denoising process

**Configuration:**
- Time steps: 1000
- Embedding dimension: 256
- Beta strategy: Linear noise scheduling

---

### 2. Generative Adversarial Networks (`GAN/`)

GANs consist of a Generator and Discriminator that compete in a zero-sum game, leading to the generation of realistic synthetic data.

**Key Files:**
- `GAN_model.py` - Generator and Discriminator architecture definitions
- `GAN_training.py` - Complete training pipeline
- `GAN_generation.ipynb` - Jupyter notebook for generating new images

**Features:**
- **Generator**: Creates synthetic images from random noise
- **Discriminator**: Distinguishes between real and generated images
- **Conditional GAN**: Supports attribute-based conditional generation
- **CelebA Dataset Integration**: Works with facial attribute datasets

**Supported Attributes:**
- Eyeglasses (index 15)
- Male (index 20)
- No beard (index 24)

---

### 3. Variational Autoencoders (`VAE/`)

VAEs combine autoencoders with probabilistic modeling, enabling both reconstruction and generation of new samples.

**Key Files:**
- `VAE_model.py` - VAE architecture with encoder-decoder structure
- `vae_train.py` - Training script with KL divergence and reconstruction loss
- `fine_tune.py` - Fine-tuning utilities for pre-trained models
- `VAE_inference.ipynb` - Jupyter notebook for inference and exploration
- `VAE_utils.py` - Utility functions including checkpoint loading/saving
- `RESULTS/` - Training results and generated samples

**Features:**
- **Variational Latent Space**: Probabilistic latent representation
- **Reconstruction Loss**: MSE-based reconstruction objective
- **KL Divergence**: Ensures latent space follows a standard normal distribution
- **Configurable Architecture**: Deep convolutional encoder-decoder
- **Learning Rate Scheduler**: ReduceLROnPlateau for adaptive learning rate adjustment

**Hyperparameters:**
- Beta (KL weight): 1.0
- Learning rate: 1e-4
- Max epochs: 2000
- Batch size: Configurable
- Device: GPU (CUDA) with CPU fallback

---

## 🚀 Getting Started

### Prerequisites

```bash
python >= 3.8
torch >= 1.9.0
torchvision >= 0.10.0
jupyter
matplotlib
numpy
tqdm
```

### Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install torch torchvision jupyter matplotlib numpy tqdm
```

### Running the Models

#### Diffusion Model
```bash
# Training
python DIFFUSION/train_cfgd.py

# Inference
# Open and run DIFFUSION/inference.ipynb in Jupyter
```

#### GAN
```bash
# Training
python GAN/GAN_training.py

# Generation
# Open and run GAN/GAN_generation.ipynb in Jupyter
```

#### VAE
```bash
# Training
python VAE/vae_train.py

# Inference & Fine-tuning
python VAE/fine_tune.py

# Interactive exploration
# Open and run VAE/VAE_inference.ipynb in Jupyter
```

---

## 📊 Key Concepts

### Attention Mechanisms (Diffusion)
- **Spatial Attention**: Re-weights spatial locations based on feature importance
- **Channel Attention**: Re-weights feature channels based on relevance

### Classifier-Free Guidance (Diffusion)
Enables conditional generation without requiring a separate classifier network, improving both speed and quality.

### Conditional Generation (GAN)
Generate images with specific attributes by conditioning the generator on attribute vectors.

### Variational Inference (VAE)
Learns a structured latent space where nearby points generate similar outputs, enabling smooth interpolation.

---

## 📈 Training & Results

Each model includes mechanisms for:
- **Checkpointing**: Save and load model states
- **Loss Tracking**: Monitor training progress
- **Sample Generation**: Periodically generate samples during training
- **Learning Rate Scheduling**: Adaptive learning rate adjustment

Generated samples are saved in respective `SAMPLES/` or `RESULTS/` directories.

## Authors
*   [Charlotte Boucherie-Lemarinier](https://github.com/charlotte-bl)
*   [Massimiliano Ranauro](https://github.com/mranauro2)
*   [Antonio Sessa](https://github.com/Antuke)