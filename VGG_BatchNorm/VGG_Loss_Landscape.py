"""
Project 2: Neural Network and Deep Learning
- Task 1: Train a network on CIFAR-10
- Task 2: Batch Normalization - Loss Landscape analysis

This script:
  1. Trains VGG-A with and without BatchNorm on CIFAR-10
  2. Compares training with different learning rates
  3. Generates loss landscape visualizations
  4. Evaluates model performance
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import random
import argparse
from tqdm import tqdm as tqdm
from torch import nn

from models.vgg import VGG_A, VGG_A_BatchNorm, VGG_A_Light, VGG_A_Dropout, get_number_of_parameters
from data.loaders import get_cifar_loader

# ============================================================
# Constants (parameters) initialization
# ============================================================
device_id = [0, 1, 2, 3]
num_workers = 4
batch_size = 128

# Paths setup
module_path = os.path.dirname(os.path.abspath(__file__))
home_path = module_path
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')

# Create directories if they don't exist
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

# Device setup
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# Data Loader
# ============================================================
train_loader = get_cifar_loader(train=True, batch_size=batch_size, num_workers=num_workers)
val_loader = get_cifar_loader(train=False, batch_size=batch_size, num_workers=num_workers)

# Observe one sample from the data loader
for X, y in train_loader:
    ## -------------------------------------------------------
    # Visualize a sample batch to verify the data loader works
    ## -------------------------------------------------------
    print("Batch shape:", X.shape)          # Expected: (batch_size, 3, 32, 32)
    print("Labels shape:", y.shape)         # Expected: (batch_size,)
    print("First 10 labels:", y[:10])
    print("Pixel value range: [{:.3f}, {:.3f}]".format(X.min().item(), X.max().item()))

    # Save a sample image grid
    classes = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')
    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        if i < X.shape[0]:
            img = X[i].cpu().numpy().transpose(1, 2, 0)
            img = img * 0.5 + 0.5  # De-normalize
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            ax.set_title(classes[y[i].item()], fontsize=8)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'cifar10_samples.png'), dpi=150)
    plt.close()
    print("Sample images saved to:", os.path.join(figures_path, 'cifar10_samples.png'))
    break


# ============================================================
# Utility Functions
# ============================================================
def set_random_seeds(seed_value=0, device='cpu'):
    """Set random seeds to ensure reproducible results."""
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_accuracy(model, data_loader, device):
    """Calculate the classification accuracy of the model on the given data loader."""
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
    accuracy = 100.0 * correct / total
    return accuracy


# ============================================================
# Training Function
# ============================================================
def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None, device='cpu'):
    """
    Complete training process. Records loss values for each step
    to enable loss landscape visualization.

    Returns:
        losses_list: list of per-step losses for each epoch
        grads: list of gradient norms for each epoch
        train_acc_history: training accuracy per epoch
        val_acc_history: validation accuracy per epoch
    """
    model.to(device)

    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []   # Per-step loss values for each epoch
    grads = []         # Gradient norm for each epoch

    for epoch in tqdm(range(epochs_n), unit='epoch', desc='Training'):
        if scheduler is not None:
            scheduler.step()

        model.train()
        loss_list = []  # Record loss value of each step in this epoch
        grad_list = []  # Record gradient norm of each step in this epoch

        epoch_loss_sum = 0.0

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)

            # Record loss value before backward
            ## -------------------------------------------------------
            loss_list.append(loss.item())
            ## -------------------------------------------------------

            loss.backward()

            # Record gradient norm (use classifier's last layer weight)
            ## -------------------------------------------------------
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            grad_list.append(total_norm)
            ## -------------------------------------------------------

            optimizer.step()

            epoch_loss_sum += loss.item()

        losses_list.append(loss_list)
        grads.append(grad_list)

        learning_curve[epoch] = epoch_loss_sum / batches_n

        # Evaluate model after each epoch
        ## -------------------------------------------------------
        train_acc = get_accuracy(model, train_loader, device)
        val_acc = get_accuracy(model, val_loader, device)
        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc
        ## -------------------------------------------------------

        # Save best model
        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)

        # Print progress
        print(f"Epoch {epoch+1}/{epochs_n} | "
              f"Loss: {learning_curve[epoch]:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%")

    print(f"\nBest Val Acc: {max_val_accuracy:.2f}% at epoch {max_val_accuracy_epoch+1}")

    # Save training curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(learning_curve, label='Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss Curve')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(train_accuracy_curve, label='Train Accuracy')
    axes[1].plot(val_accuracy_curve, label='Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'training_curves.png'), dpi=150)
    plt.close()

    return losses_list, grads, train_accuracy_curve, val_accuracy_curve, learning_curve


# ============================================================
# Loss Landscape Visualization
# ============================================================
def plot_loss_landscape(all_loss_curves, lr_list, title, save_path):
    """
    Plot the loss landscape: for each epoch, show the min and max loss
    across models trained with different learning rates. Fill the area
    between min and max to visualize the loss landscape.

    Args:
        all_loss_curves: list of per-epoch loss curves (each is list of epoch losses)
        lr_list: list of learning rates corresponding to each curve
        title: plot title
        save_path: path to save the figure
    """
    ## -------------------------------------------------------
    # Plot min/max loss landscape with fill_between
    ## -------------------------------------------------------
    # Ensure all curves have the same length
    min_len = min(len(curve) for curve in all_loss_curves)
    curves = [curve[:min_len] for curve in all_loss_curves]

    curves_array = np.array(curves)  # Shape: (num_lrs, num_epochs)

    max_curve = np.max(curves_array, axis=0)
    min_curve = np.min(curves_array, axis=0)
    mean_curve = np.mean(curves_array, axis=0)

    epochs = np.arange(1, min_len + 1)

    plt.figure(figsize=(12, 6))

    # Fill between min and max curves
    plt.fill_between(epochs, min_curve, max_curve, alpha=0.3,
                     color='blue', label='Loss range (min-max)')

    # Plot individual curves
    for i, (curve, lr) in enumerate(zip(curves, lr_list)):
        plt.plot(epochs, curve, alpha=0.5, linewidth=0.8,
                 label=f'lr={lr}')

    # Plot mean curve
    plt.plot(epochs, mean_curve, 'r-', linewidth=2, label='Mean loss')

    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('Training Loss', fontsize=13)
    plt.title(title, fontsize=14)
    plt.legend(loc='upper right', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss landscape plot saved to: {save_path}")

    return max_curve, min_curve


# ============================================================
# Main: Train models with multiple learning rates
# ============================================================
def run_experiment(model_class, model_name, lr_list, epochs_n=20, seed=2020):
    """
    Train the same model architecture with different learning rates,
    and collect loss curves for loss landscape visualization.

    Args:
        model_class: the model class to instantiate
        model_name: string name for saving
        lr_list: list of learning rates to try
        epochs_n: number of training epochs
        seed: random seed

    Returns:
        all_loss_curves: list of per-epoch loss curves
    """
    all_loss_curves = []
    best_val_acc = 0
    best_lr = None

    for lr in lr_list:
        print(f"\n{'='*60}")
        print(f"Training {model_name} with lr={lr}")
        print(f"{'='*60}")

        set_random_seeds(seed_value=seed, device=device)
        model = model_class()
        print(f"Model parameters: {get_number_of_parameters(model):,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_model_path = os.path.join(models_path, f'{model_name}_lr{lr}_best.pth')
        losses_list, grads, train_acc, val_acc, learning_curve = train(
            model, optimizer, criterion, train_loader, val_loader,
            scheduler=None, epochs_n=epochs_n,
            best_model_path=best_model_path, device=device
        )

        # Save loss and gradient data
        np.savetxt(os.path.join(models_path, f'loss_{model_name}_lr{lr}.txt'),
                   learning_curve, fmt='%.6f')
        np.savetxt(os.path.join(models_path, f'valacc_{model_name}_lr{lr}.txt'),
                   val_acc, fmt='%.4f')

        all_loss_curves.append(learning_curve)

        # Track best
        max_val = max(v for v in val_acc if not np.isnan(v))
        if max_val > best_val_acc:
            best_val_acc = max_val
            best_lr = lr

    print(f"\n{model_name} - Best lr: {best_lr}, Best Val Acc: {best_val_acc:.2f}%")
    return all_loss_curves, best_val_acc, best_lr


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VGG CIFAR-10 Training & Loss Landscape')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--model', type=str, default='all',
                        choices=['vgg', 'vgg_bn', 'all', 'dropout', 'light'],
                        help='Which model to train')
    parser.add_argument('--seed', type=int, default=2020, help='Random seed')
    args = parser.parse_args()

    # Learning rates to try for loss landscape
    lr_list = [1e-4, 5e-4, 1e-3, 2e-3]

    # ============================================================
    # Experiment 1: VGG-A without BatchNorm
    # ============================================================
    if args.model in ['vgg', 'all']:
        print("\n" + "="*70)
        print("EXPERIMENT 1: VGG-A (without BatchNorm)")
        print("="*70)
        vgg_loss_curves, vgg_best_acc, vgg_best_lr = run_experiment(
            VGG_A, 'VGG_A', lr_list, epochs_n=args.epochs, seed=args.seed
        )

        max_curve_vgg, min_curve_vgg = plot_loss_landscape(
            vgg_loss_curves, lr_list,
            'VGG-A (without BN) Loss Landscape',
            os.path.join(figures_path, 'loss_landscape_VGG_A.png')
        )

    # ============================================================
    # Experiment 2: VGG-A with BatchNorm
    # ============================================================
    if args.model in ['vgg_bn', 'all']:
        print("\n" + "="*70)
        print("EXPERIMENT 2: VGG-A with BatchNorm")
        print("="*70)
        vgg_bn_loss_curves, vgg_bn_best_acc, vgg_bn_best_lr = run_experiment(
            VGG_A_BatchNorm, 'VGG_A_BatchNorm', lr_list, epochs_n=args.epochs, seed=args.seed
        )

        max_curve_bn, min_curve_bn = plot_loss_landscape(
            vgg_bn_loss_curves, lr_list,
            'VGG-A (with BN) Loss Landscape',
            os.path.join(figures_path, 'loss_landscape_VGG_A_BN.png')
        )

    # ============================================================
    # Experiment 3: Compare with and without BN on same plot
    # ============================================================
    if args.model == 'all':
        print("\n" + "="*70)
        print("EXPERIMENT 3: Comparison - VGG-A vs VGG-A + BatchNorm")
        print("="*70)

        # Train both models with the same learning rate for fair comparison
        compare_lr = 0.001
        epochs_compare = args.epochs

        # VGG-A without BN
        print(f"\nTraining VGG-A with lr={compare_lr}...")
        set_random_seeds(seed_value=args.seed, device=device)
        model_vgg = VGG_A()
        optimizer_vgg = torch.optim.Adam(model_vgg.parameters(), lr=compare_lr)
        criterion = nn.CrossEntropyLoss()
        _, _, _, vgg_val_acc, vgg_loss_curve = train(
            model_vgg, optimizer_vgg, criterion, train_loader, val_loader,
            epochs_n=epochs_compare,
            best_model_path=os.path.join(models_path, 'VGG_A_compare_best.pth'),
            device=device
        )

        # VGG-A with BN
        print(f"\nTraining VGG-A + BatchNorm with lr={compare_lr}...")
        set_random_seeds(seed_value=args.seed, device=device)
        model_bn = VGG_A_BatchNorm()
        optimizer_bn = torch.optim.Adam(model_bn.parameters(), lr=compare_lr)
        _, _, _, bn_val_acc, bn_loss_curve = train(
            model_bn, optimizer_bn, criterion, train_loader, val_loader,
            epochs_n=epochs_compare,
            best_model_path=os.path.join(models_path, 'VGG_A_BN_compare_best.pth'),
            device=device
        )

        # Plot comparison
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss comparison
        epochs_range = np.arange(1, epochs_compare + 1)
        axes[0].plot(epochs_range, vgg_loss_curve, 'b-', linewidth=2, label='VGG-A (without BN)')
        axes[0].plot(epochs_range, bn_loss_curve, 'r-', linewidth=2, label='VGG-A (with BN)')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Training Loss')
        axes[0].set_title('Training Loss: VGG-A vs VGG-A + BN')
        axes[0].legend()
        axes[0].grid(True)

        # Accuracy comparison
        axes[1].plot(epochs_range, vgg_val_acc, 'b-', linewidth=2, label='VGG-A (without BN)')
        axes[1].plot(epochs_range, bn_val_acc, 'r-', linewidth=2, label='VGG-A (with BN)')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Validation Accuracy (%)')
        axes[1].set_title('Val Accuracy: VGG-A vs VGG-A + BN')
        axes[1].legend()
        axes[1].grid(True)

        # Combined loss landscape (fill_between for both)
        # Get min/max across all learning rates for both models
        min_len = min(len(vgg_loss_curves[0]), len(vgg_bn_loss_curves[0]))
        vgg_curves = np.array([c[:min_len] for c in vgg_loss_curves])
        bn_curves = np.array([c[:min_len] for c in vgg_bn_loss_curves])

        vgg_max = np.max(vgg_curves, axis=0)
        vgg_min = np.min(vgg_curves, axis=0)
        bn_max = np.max(bn_curves, axis=0)
        bn_min = np.min(bn_curves, axis=0)

        ep = np.arange(1, min_len + 1)
        axes[2].fill_between(ep, vgg_min, vgg_max, alpha=0.3, color='blue', label='VGG-A (no BN)')
        axes[2].fill_between(ep, bn_min, bn_max, alpha=0.3, color='red', label='VGG-A (with BN)')
        axes[2].plot(ep, np.mean(vgg_curves, axis=0), 'b-', linewidth=1.5)
        axes[2].plot(ep, np.mean(bn_curves, axis=0), 'r-', linewidth=1.5)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Training Loss')
        axes[2].set_title('Loss Landscape Comparison')
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(figures_path, 'comparison_VGG_vs_VGG_BN.png'), dpi=150)
        plt.close()
        print(f"Comparison plot saved to: {os.path.join(figures_path, 'comparison_VGG_vs_VGG_BN.png')}")

        # Print summary
        vgg_best_val = max(v for v in vgg_val_acc if not np.isnan(v))
        bn_best_val = max(v for v in bn_val_acc if not np.isnan(v))
        print("\n" + "="*60)
        print("FINAL COMPARISON SUMMARY")
        print("="*60)
        print(f"VGG-A (without BN): Best Val Acc = {vgg_best_val:.2f}%")
        print(f"VGG-A (with BN):    Best Val Acc = {bn_best_val:.2f}%")
        print(f"Improvement:        {bn_best_val - vgg_best_val:.2f}%")
        print(f"VGG-A parameters:   {get_number_of_parameters(model_vgg):,}")
        print(f"VGG-A+BN parameters:{get_number_of_parameters(model_bn):,}")
        print("="*60)

    # ============================================================
    # Experiment 4 (Bonus): VGG-A with Dropout
    # ============================================================
    if args.model == 'dropout':
        print("\n" + "="*70)
        print("EXPERIMENT: VGG-A with Dropout")
        print("="*70)
        dropout_loss_curves, dropout_best_acc, dropout_best_lr = run_experiment(
            VGG_A_Dropout, 'VGG_A_Dropout', lr_list, epochs_n=args.epochs, seed=args.seed
        )
        plot_loss_landscape(
            dropout_loss_curves, lr_list,
            'VGG-A (with Dropout) Loss Landscape',
            os.path.join(figures_path, 'loss_landscape_VGG_A_Dropout.png')
        )

    # ============================================================
    # Experiment 5 (Bonus): VGG-A Light (fewer parameters)
    # ============================================================
    if args.model == 'light':
        print("\n" + "="*70)
        print("EXPERIMENT: VGG-A Light (fewer parameters)")
        print("="*70)
        light_loss_curves, light_best_acc, light_best_lr = run_experiment(
            VGG_A_Light, 'VGG_A_Light', lr_list, epochs_n=args.epochs, seed=args.seed
        )
        plot_loss_landscape(
            light_loss_curves, lr_list,
            'VGG-A Light Loss Landscape',
            os.path.join(figures_path, 'loss_landscape_VGG_A_Light.png')
        )

    print("\nAll experiments completed!")
    print(f"Figures saved to: {figures_path}")
    print(f"Models saved to: {models_path}")
