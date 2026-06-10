"""
Supplementary experiments for assignment requirements:
  Experiment A: Compare activations (ReLU vs LeakyReLU vs GELU)
  Experiment B: Compare optimizers (Adam vs SGD)
  Experiment C: Compare loss with/without L2 regularization (weight_decay)
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import random
from torch import nn
from tqdm import tqdm as tqdm

from models.vgg import VGG_A, VGG_A_LeakyReLU, VGG_A_GELU, get_number_of_parameters
from data.loaders import get_cifar_loader

# Setup
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('reports/models', exist_ok=True)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

batch_size = 128
num_workers = 4
epochs_n = 15  # enough for comparison

train_loader = get_cifar_loader(train=True, batch_size=batch_size, num_workers=num_workers)
val_loader = get_cifar_loader(train=False, batch_size=batch_size, num_workers=num_workers)
print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")


def set_random_seeds(seed_value=2020, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return 100.0 * correct / total


def train_one(model, optimizer, criterion, epochs_n, device, label=""):
    """Train one model and return val_acc history + loss history."""
    model.to(device)
    val_acc_history = []
    loss_history = []
    best_val_acc = 0

    for epoch in tqdm(range(epochs_n), unit='epoch', desc=label):
        model.train()
        epoch_loss = 0.0
        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        val_acc = get_accuracy(model, val_loader, device)
        val_acc_history.append(val_acc)
        loss_history.append(epoch_loss / len(train_loader))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        print(f"  {label} Epoch {epoch+1}/{epochs_n}: Loss={loss_history[-1]:.4f}, Val Acc={val_acc:.2f}%")

    print(f"  [{label}] Best Val Acc: {best_val_acc:.2f}%")
    return val_acc_history, loss_history, best_val_acc


def plot_comparison(results, title, ylabel, save_path, metric_idx=0):
    """Plot comparison of multiple runs. results = [(label, val_hist, loss_hist, best), ...]"""
    plt.figure(figsize=(10, 6))
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']
    markers = ['o', 's', '^', 'D', 'v']
    epochs = range(1, len(results[0][1]) + 1)

    for i, (label, val_hist, loss_hist, best) in enumerate(results):
        data = val_hist if metric_idx == 0 else loss_hist
        plt.plot(epochs, data, color=colors[i % len(colors)],
                 marker=markers[i % len(markers)], markevery=2,
                 linewidth=2, markersize=5, label=f'{label} (best={best:.2f}%)')

    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel(ylabel, fontsize=13)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ================================================================
# Experiment A: Activation Functions (ReLU vs LeakyReLU vs GELU)
# ================================================================
print("\n" + "="*60)
print("EXPERIMENT A: Activation Functions Comparison")
print("="*60)

lr = 0.001
models_act = [
    (VGG_A, "ReLU"),
    (VGG_A_LeakyReLU, "LeakyReLU"),
    (VGG_A_GELU, "GELU"),
]
results_act = []

for model_cls, name in models_act:
    print(f"\n--- Training {name} ---")
    set_random_seeds(2020, device.type)
    model = model_cls()
    print(f"  Params: {get_number_of_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    val_hist, loss_hist, best = train_one(model, optimizer, criterion, epochs_n, device, label=name)
    results_act.append((name, val_hist, loss_hist, best))

plot_comparison(results_act, "Activation Functions: Validation Accuracy",
                "Validation Accuracy (%)",
                "reports/figures/expA_activations.png", metric_idx=0)

# ================================================================
# Experiment B: Optimizers (Adam vs SGD)
# ================================================================
print("\n" + "="*60)
print("EXPERIMENT B: Optimizer Comparison (Adam vs SGD)")
print("="*60)

results_opt = []
optimizer_configs = [
    ("Adam", lambda params: torch.optim.Adam(params, lr=0.001)),
    ("SGD+Momentum", lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9)),
    ("SGD (no momentum)", lambda params: torch.optim.SGD(params, lr=0.01)),
]

for opt_name, opt_fn in optimizer_configs:
    print(f"\n--- Training with {opt_name} ---")
    set_random_seeds(2020, device.type)
    model = VGG_A()
    optimizer = opt_fn(model.parameters())
    criterion = nn.CrossEntropyLoss()
    val_hist, loss_hist, best = train_one(model, optimizer, criterion, epochs_n, device, label=opt_name)
    results_opt.append((opt_name, val_hist, loss_hist, best))

plot_comparison(results_opt, "Optimizer Comparison: Adam vs SGD",
                "Validation Accuracy (%)",
                "reports/figures/expB_optimizers.png", metric_idx=0)

# ================================================================
# Experiment C: L2 Regularization (weight_decay)
# ================================================================
print("\n" + "="*60)
print("EXPERIMENT C: L2 Regularization (weight_decay)")
print("="*60)

results_l2 = []
wd_configs = [
    ("No L2 (wd=0)", 0),
    ("L2 λ=1e-4", 1e-4),
    ("L2 λ=5e-4", 5e-4),
    ("L2 λ=1e-3", 1e-3),
]

for wd_name, wd in wd_configs:
    print(f"\n--- Training with {wd_name} ---")
    set_random_seeds(2020, device.type)
    model = VGG_A()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    val_hist, loss_hist, best = train_one(model, optimizer, criterion, epochs_n, device, label=wd_name)
    results_l2.append((wd_name, val_hist, loss_hist, best))

plot_comparison(results_l2, "L2 Regularization (weight_decay): Validation Accuracy",
                "Validation Accuracy (%)",
                "reports/figures/expC_L2_regularization.png", metric_idx=0)

# ================================================================
# Summary
# ================================================================
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print("\nExperiment A - Activations:")
for name, _, _, best in results_act:
    print(f"  {name}: Best Val Acc = {best:.2f}%")
print("\nExperiment B - Optimizers:")
for name, _, _, best in results_opt:
    print(f"  {name}: Best Val Acc = {best:.2f}%")
print("\nExperiment C - L2 Regularization:")
for name, _, _, best in results_l2:
    print(f"  {name}: Best Val Acc = {best:.2f}%")

print("\nAll experiments complete! Figures saved in reports/figures/")
