# =============================================================================
# generate_roc.py
# Standalone ROC curve generator — loads saved checkpoints and produces
# three figures (one per dataset), each with one curve per architecture.
#
# Usage:
#   python generate_roc.py
#   python generate_roc.py --datasets breast lung
#   python generate_roc.py --out-dir results/custom
# =============================================================================

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    DATASET_ROOTS, CHECKPOINT_DIR, RESULTS_DIR,
    ARCHITECTURES, ARCH_COLORS,
)
from data.dataset import build_dataloaders
from models.cnn_models import build_model

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.family":      "DejaVu Sans",
})


# =============================================================================
# Helpers
# =============================================================================

def _get_latest_run_dir() -> str:
    """Return the most recent numbered run folder, or RESULTS_DIR if none."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    existing = sorted([
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d.isdigit()
    ])
    if existing:
        return os.path.join(RESULTS_DIR, existing[-1])
    return RESULTS_DIR


def _collect_scores(model, test_loader, device):
    """Run inference and return (y_true, y_scores) as numpy arrays."""
    model.eval()
    all_labels, all_scores = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs  = imgs.to(device)
            probs = F.softmax(model(imgs), dim=1)
            all_labels.extend(labels.numpy())
            all_scores.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_scores)


# =============================================================================
# ROC plot — one figure per dataset
# =============================================================================

def plot_roc_for_dataset(ds_name, class_names, arch_data, out_dir, fig_num=8):
    """
    arch_data: {arch: (y_true, y_scores)}  — already collected
    Produces one figure with one ROC curve per architecture.
    """
    n_cls = len(class_names)
    fig, ax = plt.subplots(figsize=(8, 6))

    for arch, (y_true, y_scores) in arch_data.items():
        color = ARCH_COLORS.get(arch, "#999999")

        if n_cls == 2:
            fpr, tpr, _ = roc_curve(y_true, y_scores[:, 1])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{arch.upper()}  (AUC = {roc_auc:.4f})")
        else:
            # One-vs-Rest macro-average
            y_bin = label_binarize(y_true, classes=list(range(n_cls)))
            fprs, tprs = [], []
            for i in range(n_cls):
                if len(np.unique(y_bin[:, i])) < 2:
                    continue
                fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_scores[:, i])
                fprs.append(fpr_i)
                tprs.append(tpr_i)

            if not fprs:
                continue

            all_fpr = np.unique(np.concatenate(fprs))
            mean_tpr = np.zeros_like(all_fpr)
            for fpr_i, tpr_i in zip(fprs, tprs):
                mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            mean_tpr /= len(fprs)

            roc_auc = auc(all_fpr, mean_tpr)
            ax.plot(all_fpr, mean_tpr, color=color, linewidth=2,
                    label=f"{arch.upper()}  (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random  (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve — {ds_name.upper()}", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    fname = f"{fig_num:02d}_roc_curves_{ds_name}.png"
    path  = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] {path}")


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Generate ROC curves from saved checkpoints")
    parser.add_argument(
        "--datasets", nargs="+",
        default=list(DATASET_ROOTS.keys()),
        choices=list(DATASET_ROOTS.keys()),
        help="Datasets to include (default: all)",
    )
    parser.add_argument(
        "--archs", nargs="+",
        default=ARCHITECTURES,
        choices=ARCHITECTURES,
        help="Architectures to include (default: all)",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Output directory (default: latest numbered run folder in results/)",
    )
    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    out_dir = args.out_dir or _get_latest_run_dir()
    os.makedirs(out_dir, exist_ok=True)
    print(f"  Saving ROC figures to: {out_dir}\n")

    for fig_idx, ds_name in enumerate(args.datasets, start=8):
        root = DATASET_ROOTS[ds_name]
        if not os.path.exists(root):
            print(f"  [SKIP] Dataset root not found: {root}")
            continue

        print(f"  Loading data: {ds_name.upper()}")
        _, _, test_loader, class_names = build_dataloaders(ds_name, root)
        n_cls = len(class_names)
        print(f"         {n_cls} classes: {class_names}")

        arch_data = {}
        for arch in args.archs:
            ckpt = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{arch}_best.pth")
            if not os.path.exists(ckpt):
                print(f"  [WARN] Checkpoint not found, skipping: {ckpt}")
                continue

            print(f"  Loading checkpoint: {os.path.basename(ckpt)}")
            model = build_model(arch, n_cls)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.to(device)

            y_true, y_scores = _collect_scores(model, test_loader, device)
            arch_data[arch] = (y_true, y_scores)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not arch_data:
            print(f"  [SKIP] No valid checkpoints found for {ds_name}.")
            continue

        plot_roc_for_dataset(ds_name, class_names, arch_data, out_dir, fig_num=fig_idx)

    print("\n  ROC curve generation complete.")


if __name__ == "__main__":
    main()
