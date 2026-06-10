# Project 2: Neural Network and Deep Learning

## CIFAR-10 Classification with VGG and Batch Normalization

### Directory Structure

```
codes/VGG_BatchNorm/
├── data/
│   ├── loaders.py          # CIFAR-10 data loader (fixed)
│   ├── cifar-10-batches-py/ # Extracted CIFAR-10 dataset
│   └── cifar-10-python.tar.gz
├── models/
│   ├── vgg.py              # VGG-A, VGG-A+BatchNorm, VGG-A+Dropout, VGG-A+Light
│   └── __init__.py
├── utils/
│   ├── nn.py               # Weight initialization
│   └── __init__.py
├── reports/
│   ├── figures/            # Generated plots
│   └── models/             # Saved model checkpoints
├── VGG_Loss_Landscape.py   # Main training & evaluation script
└── README.md
```

### Quick Start

```bash
cd codes/VGG_BatchNorm

# Quick test (few epochs, small data)
python VGG_Loss_Landscape.py --epochs 5 --model all

# Train only VGG-A (no BN)
python VGG_Loss_Landscape.py --epochs 20 --model vgg

# Train only VGG-A + BatchNorm
python VGG_Loss_Landscape.py --epochs 20 --model vgg_bn

# Full comparison (VGG vs VGG+BN, all learning rates)
python VGG_Loss_Landscape.py --epochs 20 --model all

# Train with Dropout
python VGG_Loss_Landscape.py --epochs 20 --model dropout
```

### Models

| Model | Parameters | Description |
|-------|-----------|-------------|
| `VGG_A` | 9,750,922 | Baseline VGG-A architecture |
| `VGG_A_BatchNorm` | 9,756,426 | VGG-A with BatchNorm after every Conv2d |
| `VGG_A_Dropout` | 9,750,922 | VGG-A with Dropout in classifier |
| `VGG_A_Light` | 285,162 | Smaller VGG with fewer filters |

### Assignment Coverage

#### Task 1: Train a Network on CIFAR-10 (60%)
- ✅ FC layer, Conv2d, Pool2d, Activations
- ✅ BatchNorm (`VGG_A_BatchNorm`), Dropout (`VGG_A_Dropout`)
- ✅ Different filter sizes (`VGG_A_Light`)
- ✅ Adam optimizer (torch.optim)
- ✅ Loss landscape visualization, training curves

#### Task 2: Batch Normalization (30%)
- ✅ VGG_A with and without BN comparison
- ✅ Loss landscape: multiple learning rates, min/max curves, fill_between
- ✅ Performance comparison plots

### Key Files Modified/Created

1. **`data/loaders.py`** — Fixed `PartialDataset.__getitem__` index parameter, fixed data root path
2. **`models/vgg.py`** — Fixed import path, added `VGG_A_BatchNorm` class
3. **`VGG_Loss_Landscape.py`** — Completed all TODO sections:
   - `get_accuracy()` — Classification accuracy calculation
   - `train()` — Full training loop with loss/gradient recording
   - `plot_loss_landscape()` — Min/max/mean loss with fill_between
   - Multi-learning-rate experiment runner
   - VGG vs VGG+BN comparison pipeline

### Notes for Training

- **GPU Recommended**: Training VGG on full CIFAR-10 requires a GPU. On CPU, each epoch takes ~5 minutes.
- **Google Colab**: Upload the `codes/VGG_BatchNorm` folder and run with free GPU.
- **Dataset**: Already downloaded and extracted to `data/cifar-10-batches-py/`.
- **Model weights**: Saved to `reports/models/` during training.

### Required Deliverables

1. PDF report (upload to elearning by June 14, 2026)
2. GitHub link to codes
3. Link to trained model weights (Google Drive / Netdisk)
4. Name and Student ID in the paper
