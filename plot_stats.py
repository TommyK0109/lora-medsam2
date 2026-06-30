import json
import os
import numpy as np
import matplotlib.pyplot as plt


def read_jsonlines(filepath):
    data = []
    with open(filepath, "r") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def smooth(values, window=5):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    pad = window // 2
    smoothed = np.convolve(values, kernel, mode="same")
    # Replace edge artifacts with raw values
    smoothed[:pad] = values[:pad]
    smoothed[-pad:] = values[-pad:]
    return smoothed.tolist()


def extract(data, key):
    return [d.get(key, None) for d in data]


def plot_metric(ax, train_epochs, train_vals, val_epochs, val_vals, title, smoothing=5):
    if any(v is not None for v in train_vals):
        ax.plot(train_epochs, train_vals, color="blue", alpha=0.25, linewidth=0.8)
        ax.plot(
            train_epochs,
            smooth(train_vals, smoothing),
            color="blue",
            linewidth=1.5,
            label="Train",
        )
    if val_vals and any(v is not None for v in val_vals):
        ax.plot(val_epochs, val_vals, color="red", alpha=0.25, linewidth=0.8)
        ax.plot(
            val_epochs,
            smooth(val_vals, smoothing),
            color="red",
            linewidth=1.5,
            label="Val",
        )
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)


def main():
    log_dir = "exp_log/medsam2_202116/logs"
    train_file = os.path.join(log_dir, "train_stats.json")
    val_file = os.path.join(log_dir, "val_stats.json")
    
    if not os.path.exists(train_file):
        print(f"Error: {train_file} not found.")
        return

    train_data = read_jsonlines(train_file)
    val_data = read_jsonlines(val_file) if os.path.exists(val_file) else []

    te = extract(train_data, "Trainer/epoch")
    ve = extract(val_data, "Trainer/epoch")

    # ── Loss metrics ─────────────────────────────────────────────────────────
    metrics = [
        ("Losses/train_vos_loss",       "Losses/val_vos_loss",       "Total Loss"),
        ("Losses/train_vos_loss_mask",  "Losses/val_vos_loss_mask",  "Mask (Focal) Loss"),
        ("Losses/train_vos_loss_dice",  "Losses/val_vos_loss_dice",  "Dice Loss"),
        ("Losses/train_vos_loss_iou",   "Losses/val_vos_loss_iou",   "IoU Loss"),
        ("Losses/train_vos_loss_class", "Losses/val_vos_loss_class", "Class Loss"),
        ("Losses/train_vos_core_loss",  "Losses/val_vos_core_loss",  "Core Loss"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Training Progress — Loss Curves", fontsize=14, fontweight="bold")

    for ax, (train_key, val_key, title) in zip(axes.flat, metrics):
        plot_metric(
            ax,
            te, extract(train_data, train_key),
            ve, extract(val_data, val_key),
            title,
        )

    plt.tight_layout()
    loss_path = "exp_log/medsam2_202116/training_progress_losses.png"
    plt.savefig(loss_path, dpi=150)
    print(f"Loss curves saved to {loss_path}")
    plt.close()

    # ── Segmentation metrics (val only) ──────────────────────────────────────
    seg_metrics = [
        ("Metrics/val_dsc",     "Dice Similarity Coefficient (DSC)"),
        ("Metrics/val_jaccard", "Jaccard Index (IoU)"),
        ("Metrics/val_nsd",     "Normalised Surface Distance (NSD)"),
    ]

    has_seg = val_data and any(
        any(d.get(k) is not None for d in val_data) for k, _ in seg_metrics
    )

    if has_seg:
        fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
        fig2.suptitle("Validation Segmentation Metrics", fontsize=14, fontweight="bold")

        for ax, (key, title) in zip(axes2, seg_metrics):
            vals = extract(val_data, key)
            if any(v is not None for v in vals):
                ax.plot(ve, vals, color="green", alpha=0.25, linewidth=0.8)
                ax.plot(ve, smooth(vals), color="green", linewidth=1.5, label="Val")
                best_val = max((v for v in vals if v is not None), default=None)
                if best_val is not None:
                    ax.axhline(best_val, color="green", linestyle="--", alpha=0.5,
                               label=f"Best: {best_val:.4f}")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Score")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        seg_path = "exp_log/medsam2_202116/training_progress_metrics.png"
        plt.savefig(seg_path, dpi=150)
        print(f"Segmentation metrics saved to {seg_path}")
        plt.close()


if __name__ == "__main__":
    main()
