"""
Gradient Analysis: Gradient Predictiveness & Maximum Gradient Difference
- Compares VGG-A with and without BatchNorm
- Quantifies loss landscape smoothness per assignment Task 2 requirements
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import random
import tarfile
from torch import nn
from tqdm import tqdm

from models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters
from data.loaders import get_cifar_loader

# ============================================================
# Setup
# ============================================================
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('reports/models', exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

batch_size = 128
num_workers = 4
val_loader = get_cifar_loader(train=False, batch_size=batch_size, num_workers=num_workers)

# Also a small train subset for gradient analysis
train_subset_loader = get_cifar_loader(train=True, batch_size=batch_size,
                                        num_workers=num_workers, n_items=2000)


def set_random_seeds(seed_value=2020, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def extract_models_if_needed():
    """Extract model checkpoints from all_models.tar.gz if not already present."""
    tarball_paths = [
        'all_models.tar.gz',
        '../../all_models.tar.gz',
        '../../../all_models.tar.gz',
    ]
    for tb in tarball_paths:
        if os.path.exists(tb):
            print(f"Extracting models from {tb}...")
            with tarfile.open(tb, 'r:gz') as tar:
                tar.extractall('reports/models/')
            print("Models extracted.")
            break
    else:
        print("Note: all_models.tar.gz not found. Assuming models are already in reports/models/")


# ============================================================
# Gradient Predictiveness
# ============================================================
def compute_gradient_predictiveness(model, data_loader, device, lr=0.001, n_steps=200):
    """
    Measure how well the first-order Taylor expansion (gradient) predicts
    the actual loss change after a gradient step.

    For each step:
      predicted_change = -lr * ||grad||^2  (first-order Taylor)
      actual_change    = L(theta - lr*grad) - L(theta)
      error            = |actual_change / predicted_change - 1|

    Lower error  -> gradient is more predictive -> smoother landscape.

    Returns:
        errors: list of |actual/predicted - 1| values
        details: list of (predicted, actual, grad_norm) tuples
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    errors = []
    details = []

    data_iter = iter(data_loader)

    for step in range(n_steps):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)

        # Save original parameters
        orig_params = [p.clone().detach() for p in model.parameters()]

        # Step 1: Compute loss & gradient at current point
        model.zero_grad()
        loss_before = criterion(model(x), y)
        loss_before.backward()

        grad_norm_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                grad_norm_sq += p.grad.data.norm(2).item() ** 2

        # Step 2: Take one gradient step
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.data -= lr * p.grad.data

        # Step 3: Compute loss after step
        model.zero_grad()
        loss_after = criterion(model(x), y)

        # Step 4: Restore parameters
        with torch.no_grad():
            for p, orig in zip(model.parameters(), orig_params):
                p.data.copy_(orig)

        # Compute metrics
        predicted_change = -lr * grad_norm_sq
        actual_change = (loss_after - loss_before).item()

        if abs(predicted_change) > 1e-12:
            error = abs(actual_change / predicted_change - 1.0)
            errors.append(error)
            details.append((predicted_change, actual_change, grad_norm_sq ** 0.5))

    return errors, details


# ============================================================
# Maximum Gradient Difference over Distance
# ============================================================
def compute_max_gradient_diff(model, data_loader, device, n_steps=50,
                               epsilons=[0.001, 0.005, 0.01, 0.05, 0.1]):
    """
    Measure how much the gradient changes when parameters are perturbed.

    For perturbation delta with ||delta|| = eps:
      ratio = ||grad_L(theta + delta) - grad_L(theta)|| / ||delta||

    This approximates the local Lipschitz constant of the gradient.
    Lower ratio -> smoother landscape (gradient changes slowly).

    Returns:
        ratios_by_eps: {epsilon: [ratio_values]}
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    ratios_by_eps = {eps: [] for eps in epsilons}

    data_iter = iter(data_loader)

    for step in range(n_steps):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)

        # Save original parameters
        orig_params = [p.clone().detach() for p in model.parameters()]

        # Compute original gradient
        model.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        orig_grads = [p.grad.clone().detach() if p.grad is not None else None
                      for p in model.parameters()]

        # Test each perturbation scale
        for eps in epsilons:
            # Generate and add perturbation
            with torch.no_grad():
                for p, orig in zip(model.parameters(), orig_params):
                    # Scale noise relative to parameter norm
                    param_scale = orig.data.norm() / (orig.numel() ** 0.5 + 1e-8)
                    noise = torch.randn_like(orig) * eps * param_scale
                    p.data.copy_(orig + noise)

            # Compute gradient at perturbed point
            model.zero_grad()
            loss_pert = criterion(model(x), y)
            loss_pert.backward()

            # Measure gradient difference
            grad_diff_sq = 0.0
            noise_norm_sq = 0.0
            with torch.no_grad():
                for p, orig, og in zip(model.parameters(), orig_params, orig_grads):
                    if p.grad is not None and og is not None:
                        g_diff = p.grad.data - og
                        grad_diff_sq += g_diff.norm(2).item() ** 2
                        noise_norm_sq += (p.data - orig).norm(2).item() ** 2

            if noise_norm_sq > 1e-12:
                ratio = (grad_diff_sq / noise_norm_sq) ** 0.5
                ratios_by_eps[eps].append(ratio)

            # Restore parameters
            with torch.no_grad():
                for p, orig in zip(model.parameters(), orig_params):
                    p.data.copy_(orig)

    return ratios_by_eps


# ============================================================
# Plotting
# ============================================================
def plot_gradient_analysis(vgg_pred_errors, bn_pred_errors,
                           vgg_details, bn_details,
                           vgg_grad_diffs, bn_grad_diffs,
                           epsilons):
    """Create comprehensive gradient analysis visualization."""

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # ---- Row 1, Col 1: Predictiveness Error Distribution ----
    ax = axes[0, 0]
    bins = np.linspace(0, min(max(vgg_pred_errors + bn_pred_errors), 5), 50)
    ax.hist(vgg_pred_errors, bins=bins, alpha=0.6, color='#2196F3',
            label=f'VGG-A (no BN)\nmean={np.mean(vgg_pred_errors):.3f}\nmedian={np.median(vgg_pred_errors):.3f}',
            density=True, edgecolor='white')
    ax.hist(bn_pred_errors, bins=bins, alpha=0.6, color='#FF5722',
            label=f'VGG-A + BN\nmean={np.mean(bn_pred_errors):.3f}\nmedian={np.median(bn_pred_errors):.3f}',
            density=True, edgecolor='white')
    ax.set_xlabel('Predictiveness Error |actual/predicted - 1|')
    ax.set_ylabel('Density')
    ax.set_title('(a) Gradient Predictiveness Error Distribution')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Row 1, Col 2: Predictiveness over steps ----
    ax = axes[0, 1]
    # Compute running mean
    window = 10
    vgg_series = np.convolve(vgg_pred_errors, np.ones(window)/window, mode='valid')
    bn_series = np.convolve(bn_pred_errors, np.ones(window)/window, mode='valid')
    steps = np.arange(len(vgg_series))
    ax.plot(steps, vgg_series, color='#2196F3', linewidth=1.5, label='VGG-A (no BN)')
    ax.plot(steps, bn_series, color='#FF5722', linewidth=1.5, label='VGG-A + BN')
    ax.set_xlabel('Step')
    ax.set_ylabel(f'Predictiveness Error (running mean, w={window})')
    ax.set_title('(b) Predictiveness Error Over Steps')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Row 1, Col 3: Predicted vs Actual scatter ----
    ax = axes[0, 2]
    sample_n = min(80, len(vgg_details))
    rng = np.random.RandomState(42)
    vgg_samp = rng.choice(len(vgg_details), sample_n, replace=False)
    bn_samp = rng.choice(len(bn_details), sample_n, replace=False)

    vgg_pred_vals = [vgg_details[i][0] for i in vgg_samp]
    vgg_act_vals = [vgg_details[i][1] for i in vgg_samp]
    bn_pred_vals = [bn_details[i][0] for i in bn_samp]
    bn_act_vals = [bn_details[i][1] for i in bn_samp]

    all_vals = vgg_pred_vals + vgg_act_vals + bn_pred_vals + bn_act_vals
    lim = max(abs(np.min(all_vals)), abs(np.max(all_vals))) * 1.2

    ax.scatter(vgg_pred_vals, vgg_act_vals, alpha=0.5, s=12, color='#2196F3',
              label='VGG-A (no BN)')
    ax.scatter(bn_pred_vals, bn_act_vals, alpha=0.5, s=12, color='#FF5722',
              label='VGG-A + BN')
    ax.plot([-lim, lim], [-lim, lim], 'k--', linewidth=1, alpha=0.4, label='Perfect (1:1)')
    ax.set_xlabel('Predicted ΔL (-lr × ||g||²)')
    ax.set_ylabel('Actual ΔL')
    ax.set_title('(c) Predicted vs Actual Loss Change')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Row 2, Col 1: Gradient Difference vs Epsilon ----
    ax = axes[1, 0]
    vgg_d_means = [np.mean(vgg_grad_diffs[eps]) for eps in epsilons]
    vgg_d_stds = [np.std(vgg_grad_diffs[eps]) for eps in epsilons]
    bn_d_means = [np.mean(bn_grad_diffs[eps]) for eps in epsilons]
    bn_d_stds = [np.std(bn_grad_diffs[eps]) for eps in epsilons]

    ax.errorbar(range(len(epsilons)), vgg_d_means, yerr=vgg_d_stds,
                marker='o', color='#2196F3', linewidth=2, capsize=5, markersize=8,
                label='VGG-A (no BN)')
    ax.errorbar(range(len(epsilons)), bn_d_means, yerr=bn_d_stds,
                marker='s', color='#FF5722', linewidth=2, capsize=5, markersize=8,
                label='VGG-A + BN')
    ax.set_xticks(range(len(epsilons)))
    ax.set_xticklabels([str(e) for e in epsilons])
    ax.set_xlabel('Perturbation Scale ε')
    ax.set_ylabel('||∇L(θ+δ) - ∇L(θ)|| / ||δ||')
    ax.set_title('(d) Gradient Difference over Distance')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Row 2, Col 2: Per-epsilon bar comparison ----
    ax = axes[1, 1]
    x = np.arange(len(epsilons))
    width = 0.35
    bars1 = ax.bar(x - width/2, vgg_d_means, width, yerr=vgg_d_stds,
                   color='#2196F3', alpha=0.8, capsize=3, label='VGG-A (no BN)')
    bars2 = ax.bar(x + width/2, bn_d_means, width, yerr=bn_d_stds,
                   color='#FF5722', alpha=0.8, capsize=3, label='VGG-A + BN')
    # Annotate improvement
    for i, eps in enumerate(epsilons):
        if vgg_d_means[i] > 0:
            improvement = (vgg_d_means[i] - bn_d_means[i]) / vgg_d_means[i] * 100
            ax.annotate(f'{improvement:.0f}%', xy=(i, max(vgg_d_means[i], bn_d_means[i])),
                       ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'ε={e}' for e in epsilons])
    ax.set_ylabel('Gradient Difference Ratio')
    ax.set_title('(e) Gradient Smoothness: VGG vs VGG+BN')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # ---- Row 2, Col 3: Summary metrics ----
    ax = axes[1, 2]
    ax.axis('off')

    vgg_pred_mean = np.mean(vgg_pred_errors)
    bn_pred_mean = np.mean(bn_pred_errors)
    pred_improve = (vgg_pred_mean - bn_pred_mean) / vgg_pred_mean * 100 if vgg_pred_mean > 0 else 0

    vgg_grad_mean = np.mean(vgg_grad_diffs[0.01])
    bn_grad_mean = np.mean(bn_grad_diffs[0.01])
    grad_improve = (vgg_grad_mean - bn_grad_mean) / vgg_grad_mean * 100 if vgg_grad_mean > 0 else 0

    summary_text = f"""
Gradient Analysis Summary
==========================

1. GRADIENT PREDICTIVENESS
   (Lower = more predictive = smoother)

   VGG-A (no BN):  mean = {vgg_pred_mean:.4f}
   VGG-A + BN:     mean = {bn_pred_mean:.4f}
   Improvement:    {pred_improve:.1f}%

2. GRADIENT DIFFERENCE (eps=0.01)
   (Lower = smoother landscape)

   VGG-A (no BN):  ratio = {vgg_grad_mean:.1f}
   VGG-A + BN:     ratio = {bn_grad_mean:.1f}
   Improvement:    {grad_improve:.1f}%

3. INTERPRETATION
   BN makes the loss landscape
   significantly smoother, leading to
   more stable and efficient training.

   The first-order gradient is a better
   predictor of loss changes, and the
   gradient varies less over the parameter
   space.
"""
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.suptitle('Gradient Analysis: How Batch Normalization Helps Optimization',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('reports/figures/gradient_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: reports/figures/gradient_analysis.png")

    return pred_improve, grad_improve


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    set_random_seeds(2020, device.type)

    # Extract models from tarball if needed
    extract_models_if_needed()

    # Load best checkpoints
    vgg_ckpt_path = 'reports/models/VGG_A_lr0.0005_best.pth'
    bn_ckpt_path = 'reports/models/VGG_A_BatchNorm_lr0.001_best.pth'

    if not os.path.exists(vgg_ckpt_path) or not os.path.exists(bn_ckpt_path):
        print(f"ERROR: Model checkpoints not found!")
        print(f"  Looking for: {vgg_ckpt_path}")
        print(f"  Looking for: {bn_ckpt_path}")
        print(f"  Available files in reports/models/:")
        for f in os.listdir('reports/models/'):
            print(f"    {f}")
        exit(1)

    print("Loading VGG-A checkpoint (lr=0.0005, best)...")
    model_vgg = VGG_A()
    ckpt = torch.load(vgg_ckpt_path, map_location=device, weights_only=True)
    model_vgg.load_state_dict(ckpt)
    model_vgg.to(device)
    print(f"  Params: {get_number_of_parameters(model_vgg):,}")

    print("Loading VGG-A+BN checkpoint (lr=0.001, best)...")
    model_bn = VGG_A_BatchNorm()
    ckpt = torch.load(bn_ckpt_path, map_location=device, weights_only=True)
    model_bn.load_state_dict(ckpt)
    model_bn.to(device)
    print(f"  Params: {get_number_of_parameters(model_bn):,}")

    # ========================================================
    # Experiment 1: Gradient Predictiveness
    # ========================================================
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Gradient Predictiveness")
    print("=" * 60)
    n_steps = 200

    print("Computing VGG-A (no BN)...")
    vgg_pred_errors, vgg_details = compute_gradient_predictiveness(
        model_vgg, train_subset_loader, device, lr=0.001, n_steps=n_steps)
    print(f"  Mean error:  {np.mean(vgg_pred_errors):.4f}")
    print(f"  Median error: {np.median(vgg_pred_errors):.4f}")
    print(f"  Std error:    {np.std(vgg_pred_errors):.4f}")

    print("Computing VGG-A + BN...")
    bn_pred_errors, bn_details = compute_gradient_predictiveness(
        model_bn, train_subset_loader, device, lr=0.001, n_steps=n_steps)
    print(f"  Mean error:  {np.mean(bn_pred_errors):.4f}")
    print(f"  Median error: {np.median(bn_pred_errors):.4f}")
    print(f"  Std error:    {np.std(bn_pred_errors):.4f}")

    # ========================================================
    # Experiment 2: Maximum Gradient Difference
    # ========================================================
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Maximum Gradient Difference over Distance")
    print("=" * 60)
    epsilons = [0.001, 0.005, 0.01, 0.05, 0.1]

    print("Computing VGG-A (no BN)...")
    vgg_grad_diffs = compute_max_gradient_diff(
        model_vgg, train_subset_loader, device, n_steps=50, epsilons=epsilons)

    print("Computing VGG-A + BN...")
    bn_grad_diffs = compute_max_gradient_diff(
        model_bn, train_subset_loader, device, n_steps=50, epsilons=epsilons)

    print("\nGradient Difference Ratios:")
    print(f"{'Epsilon':<10} {'VGG-A':<15} {'VGG-A+BN':<15} {'Improvement':<15}")
    print("-" * 55)
    for eps in epsilons:
        vgg_mean = np.mean(vgg_grad_diffs[eps])
        bn_mean = np.mean(bn_grad_diffs[eps])
        imp = (vgg_mean - bn_mean) / vgg_mean * 100 if vgg_mean > 0 else 0
        print(f"{eps:<10} {vgg_mean:<15.2f} {bn_mean:<15.2f} {imp:<15.1f}%")

    # ========================================================
    # Plot results
    # ========================================================
    print("\nGenerating plots...")
    pred_imp, grad_imp = plot_gradient_analysis(
        vgg_pred_errors, bn_pred_errors,
        vgg_details, bn_details,
        vgg_grad_diffs, bn_grad_diffs,
        epsilons
    )

    # ========================================================
    # Final Summary
    # ========================================================
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"1. Gradient Predictiveness:")
    print(f"   VGG-A error:    {np.mean(vgg_pred_errors):.4f}")
    print(f"   VGG-A+BN error: {np.mean(bn_pred_errors):.4f}")
    print(f"   BN improvement: {pred_imp:.1f}%")
    print(f"2. Gradient Smoothness (epsilon=0.01):")
    print(f"   VGG-A ratio:    {np.mean(vgg_grad_diffs[0.01]):.2f}")
    print(f"   VGG-A+BN ratio: {np.mean(bn_grad_diffs[0.01]):.2f}")
    print(f"   BN improvement: {grad_imp:.1f}%")
    print(f"\n=> Batch Normalization significantly smooths the loss landscape,")
    print(f"   making gradients more predictive and reducing gradient variation.")
    print(f"\nAll done! Figures saved to reports/figures/gradient_analysis.png")
