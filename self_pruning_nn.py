"""
Self-Pruning Neural Network on CIFAR-10
========================================
Tredence AI Engineering Intern – Case Study Solution
Mohammed Eyad V  |  VIT Vellore  |  22MIS0287

Overview
--------
A feed-forward neural network augmented with learnable "gate" parameters.
Each weight has a corresponding gate (sigmoid-activated scalar) that multiplies
the weight's contribution.  An L1 sparsity penalty on the gates encourages
most of them to collapse to zero, effectively pruning the network during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np
import os

# ─────────────────────────────────────────────────────────────────────────────
# Part 1 : PrunableLinear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that associates a learnable gate scalar
    with every weight element.

    Forward pass:
        gates        = sigmoid(gate_scores)          ∈ (0, 1)
        pruned_w     = weight ⊙ gates                (element-wise product)
        output       = input @ pruned_w.T + bias

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations (sigmoid, element-wise multiply, linear) are
    differentiable and tracked by PyTorch's autograd engine.

    Sparsity is achieved by penalising the sum of gate values (L1 of
    positive quantities = their sum).  A gate → 0 ⟺ the corresponding
    weight has zero contribution → effective pruning.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and bias (same initialisation as nn.Linear)
        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        self.bias        = nn.Parameter(torch.zeros(out_features))

        # Gate scores – one per weight element, initialised to a small positive
        # value so that gates start near 0.5 (sigmoid(0) = 0.5) and can move
        # freely in either direction during training.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init for weights (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1 : map gate_scores → (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Step 2 : element-wise mask the weights
        pruned_weights = self.weight * gates

        # Step 3 : standard linear transformation
        return F.linear(x, pruned_weights, self.bias)

    def gate_l1(self) -> torch.Tensor:
        """Returns the L1 sparsity term for this layer: sum of all gate values."""
        return torch.sigmoid(self.gate_scores).sum()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below `threshold` (treated as pruned)."""
        gates = torch.sigmoid(self.gate_scores).detach()
        return (gates < threshold).float().mean().item()

    def all_gate_values(self) -> np.ndarray:
        """Returns flattened gate values as a numpy array (for plotting)."""
        return torch.sigmoid(self.gate_scores).detach().cpu().numpy().ravel()


# ─────────────────────────────────────────────────────────────────────────────
# Network definition
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A four-layer feed-forward network (MLP) for CIFAR-10.
    All linear layers are replaced with PrunableLinear so that gate sparsity
    can be measured and penalised end-to-end.

    Architecture:
        Input (3072)  →  FC1 (1024)  →  BN  →  ReLU
                      →  FC2 (512)   →  BN  →  ReLU
                      →  FC3 (256)   →  BN  →  ReLU
                      →  FC4 (10)
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3 * 32 * 32, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.fc4 = PrunableLinear(256, 10)

        self.prunable_layers = [self.fc1, self.fc2, self.fc3, self.fc4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)              # flatten image
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)

    # ── Sparsity helpers ────────────────────────────────────────────────────

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of ALL gate values across every prunable layer."""
        return sum(layer.gate_l1() for layer in self.prunable_layers)

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Percentage of weights effectively pruned (gate < threshold)
        averaged across all prunable layers.
        """
        total_w = 0
        pruned_w = 0
        for layer in self.prunable_layers:
            gates = torch.sigmoid(layer.gate_scores).detach()
            total_w  += gates.numel()
            pruned_w += (gates < threshold).sum().item()
        return 100.0 * pruned_w / total_w

    def all_gate_values(self) -> np.ndarray:
        """Concatenated gate values from every prunable layer."""
        return np.concatenate([l.all_gate_values() for l in self.prunable_layers])


# ─────────────────────────────────────────────────────────────────────────────
# Part 2 & 3 : Training loop + Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """Download CIFAR-10 and return train/test DataLoaders."""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    root = "./data"
    train_ds = datasets.CIFAR10(root, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def train_epoch(model, loader, optimizer, device, lam: float):
    """
    One training epoch.

    Total Loss = CrossEntropyLoss + λ × SparsityLoss

    The sparsity loss (L1 of all gate values) is added to the classification
    loss before the backward pass so that both `weight` and `gate_scores`
    parameters receive gradient updates in a single optimiser step.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits   = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        spar_loss = model.sparsity_loss()

        loss = cls_loss + lam * spar_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += images.size(0)

    return total_loss / n, 100.0 * correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    """Return test accuracy (%)."""
    model.eval()
    correct = 0
    n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        n       += images.size(0)
    return 100.0 * correct / n


def run_experiment(lam: float, train_loader, test_loader, device,
                   epochs: int = 20, lr: float = 1e-3):
    """
    Full training run for a given lambda.
    Returns (test_accuracy, sparsity_level, model).
    """
    print(f"\n{'='*60}")
    print(f"  Lambda = {lam}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, lam)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            sparsity = model.overall_sparsity()
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"Loss={train_loss:.4f}  TrainAcc={train_acc:.1f}%  "
                  f"Sparsity={sparsity:.1f}%")

    test_acc  = evaluate(model, test_loader, device)
    sparsity  = model.overall_sparsity()
    print(f"\n  >>> Test Accuracy : {test_acc:.2f}%  |  Sparsity : {sparsity:.1f}%")
    return test_acc, sparsity, model


def plot_gate_distribution(model, lam: float, save_path: str):
    """
    Histogram of final gate values.
    A well-pruned model shows a large spike near 0 and a secondary cluster
    of "active" gates away from 0.
    """
    gates = model.all_gate_values()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=100, color="#2E75B6", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lam})", fontsize=14)
    ax.axvline(0.01, color="red", linestyle="--", linewidth=1.2,
               label="Prune threshold (0.01)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved gate distribution plot → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    EPOCHS     = 20
    BATCH_SIZE = 128
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # low, medium, high

    train_loader, test_loader = get_cifar10_loaders(BATCH_SIZE)

    results   = {}   # lam -> (accuracy, sparsity)
    best_lam  = None
    best_acc  = -1.0
    best_model = None

    for lam in LAMBDAS:
        acc, spar, model = run_experiment(lam, train_loader, test_loader, device, EPOCHS)
        results[lam]     = (acc, spar)
        if acc > best_acc:
            best_acc   = acc
            best_lam   = lam
            best_model = model

    # ── Results table ────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"  {'Lambda':<12}  {'Test Acc (%)':<15}  {'Sparsity (%)'}")
    print("  " + "-"*51)
    for lam in LAMBDAS:
        acc, spar = results[lam]
        print(f"  {lam:<12}  {acc:<15.2f}  {spar:.1f}")
    print("="*55)
    print(f"\nBest model : λ = {best_lam}  (Test Acc = {best_acc:.2f}%)")

    # ── Gate distribution plot for best model ────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    plot_gate_distribution(best_model, best_lam, "outputs/gate_distribution.png")

    # ── Save best model weights ───────────────────────────────────────────────
    torch.save(best_model.state_dict(), "outputs/best_model.pt")
    print("Saved best model weights → outputs/best_model.pt")
