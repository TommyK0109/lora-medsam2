"""
Evaluate CNN segmentation models (Vanilla U-Net / U-Net + ResNet34) on a data split.

Usage:
    python cnn_inference.py --model unet_resnet34 --ckpt checkpoints/unet_resnet34_best.pt --img_dir data/Full_Images/test
    python cnn_inference.py --model vanilla_unet   --ckpt checkpoints/vanilla_unet_best.pt   --img_dir data/Full_Images/test

Outputs (saved to --result_dir):
    individual/<stem>_result.png  — side-by-side: original | overlay + GT contour + metrics
    predictions/<stem>_pred.png   — binary prediction mask  (0/255)
    summary.json                  — per-image + overall Dice / Jaccard / HD95
    metrics.csv                   — one row per image, easy to open in Excel
"""

import argparse
import csv
import json
import os
import sys
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ── Optional imports (warn if missing) ────────────────────────────────────────
try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False
    print("[WARN] segmentation_models_pytorch not installed — unet_resnet34 unavailable.")

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALB_AVAILABLE = True
except ImportError:
    ALB_AVAILABLE = False
    print("[WARN] albumentations not installed — falling back to torchvision transforms.")

IMG_SIZE = 512
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

MASK_COLOR = (0, 230, 100)   # green overlay for predicted mask


# ══════════════════════════════════════════════════════════════════════════════
# Model definitions  (must match cnn_baseline.ipynb exactly)
# ══════════════════════════════════════════════════════════════════════════════

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class VanillaUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1,
                 features=(64, 128, 256, 512), dropout=0.0):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool     = nn.MaxPool2d(2)
        self.upconvs  = nn.ModuleList()
        self.decoders = nn.ModuleList()

        in_ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(in_ch, f, dropout=0.0))
            in_ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout=dropout)

        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(f * 2, f, dropout=dropout))

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for up, dec, skip in zip(self.upconvs, self.decoders, skips):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([skip, x], dim=1))
        return self.head(x)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_name: str, ckpt_path: str, device: str) -> nn.Module:
    if model_name == "unet_resnet34":
        if not SMP_AVAILABLE:
            raise RuntimeError("segmentation_models_pytorch is required for unet_resnet34.")
        model = smp.Unet(
            encoder_name    = "resnet34",
            encoder_weights = None,
            in_channels     = 3,
            classes         = 1,
            activation      = None,
            decoder_dropout = 0.1,
        )
    elif model_name == "vanilla_unet":
        model = VanillaUNet(in_channels=3, out_channels=1, dropout=0.1)
    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    ckpt = torch.load(ckpt_path, map_location=device)
    # Support both raw state_dict and wrapped checkpoint
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model = model.to(device).eval()
    print(f"Loaded {model_name} from {ckpt_path}")
    return model


def build_transform():
    if ALB_AVAILABLE:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    # Fallback: manual numpy transform
    return None


def preprocess(img_np: np.ndarray, transform):
    """img_np: HxWx3 uint8 RGB → 1xCxHxW float tensor."""
    if transform is not None:
        out = transform(image=img_np)["image"]   # CxHxW float32 tensor
        return out.unsqueeze(0)
    # Manual fallback
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    img  = (img - mean) / std
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


def labelme_to_mask(json_path: str, H: int, W: int) -> np.ndarray:
    with open(json_path) as f:
        data = json.load(f)
    canvas = np.zeros((H, W), dtype=np.uint8)
    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "polygon" and len(shape.get("points", [])) >= 3:
            pts = np.array(shape["points"], dtype=np.float32).reshape((-1, 1, 2)).astype(np.int32)
            cv2.fillPoly(canvas, [pts], 1)
    return canvas


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """pred_mask, gt_mask: HxW bool/uint8. Returns (dice, jaccard, hd95)."""
    pred = pred_mask.astype(bool)
    gt   = gt_mask.astype(bool)
    inter    = int((pred & gt).sum())
    pred_sum = int(pred.sum())
    gt_sum   = int(gt.sum())

    dice    = (2 * inter + 1e-6) / (pred_sum + gt_sum + 1e-6)
    jaccard = (inter + 1e-6)     / (pred_sum + gt_sum - inter + 1e-6)
    hd95    = _hd95(pred, gt)
    return float(dice), float(jaccard), hd95


def _hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")

    def boundary(mask):
        pts = np.argwhere(mask & ~binary_erosion(mask))
        return pts if len(pts) > 0 else np.argwhere(mask)

    pred_pts = boundary(pred)
    gt_pts   = boundary(gt)
    d1, _ = cKDTree(gt_pts).query(pred_pts)
    d2, _ = cKDTree(pred_pts).query(gt_pts)
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def apply_overlay(img: np.ndarray, mask: np.ndarray,
                  color=(0, 230, 100), alpha=0.45) -> np.ndarray:
    out = img.copy()
    out[mask.astype(bool)] = (
        (1 - alpha) * out[mask.astype(bool)] + alpha * np.array(color)
    ).astype(np.uint8)
    return out


def draw_metrics(img: np.ndarray, metrics: dict) -> np.ndarray:
    img  = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    fsc  = 0.7; th = 2; lh = 28; pad = 8
    lines = [f"{k}: {v}" for k, v in metrics.items()]
    max_w = max(cv2.getTextSize(l, font, fsc, th)[0][0] for l in lines)
    W = img.shape[1]
    x0 = W - max_w - pad * 2
    y1 = lh * len(lines) + pad
    roi = img[0:y1, x0:W]
    img[0:y1, x0:W] = (roi * 0.45).astype(np.uint8)
    for i, line in enumerate(lines):
        tw = cv2.getTextSize(line, font, fsc, th)[0][0]
        cv2.putText(img, line, (W - tw - pad, (i + 1) * lh - pad // 2),
                    font, fsc, (255, 255, 255), th, cv2.LINE_AA)
    return img


# ══════════════════════════════════════════════════════════════════════════════
# Per-image inference
# ══════════════════════════════════════════════════════════════════════════════

def infer_one(model, img_path: str, json_path: str | None,
              transform, device: str, threshold: float = 0.5):
    img_pil = Image.open(img_path).convert("RGB")
    img_np  = np.array(img_pil)
    H, W    = img_np.shape[:2]

    # GT mask
    gt_mask = None
    if json_path and os.path.exists(json_path):
        try:
            gt_mask = labelme_to_mask(json_path, H, W)
        except Exception as e:
            print(f"  [WARN] could not read GT: {e}")

    # Inference
    inp = preprocess(img_np, transform).to(device)
    with torch.no_grad():
        logit = model(inp)          # 1x1xHxW
    prob = torch.sigmoid(logit).squeeze().cpu().numpy()   # HxW float32
    pred_small = (prob >= threshold).astype(np.uint8)

    # Resize prediction back to original size
    pred_mask = cv2.resize(pred_small, (W, H), interpolation=cv2.INTER_NEAREST)

    # Metrics
    dice = jaccard = hd95 = None
    if gt_mask is not None:
        dice, jaccard, hd95 = compute_metrics(pred_mask, gt_mask)

    # Visualisation: original | overlay
    overlay = apply_overlay(img_np, pred_mask, color=MASK_COLOR)

    if gt_mask is not None:
        contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 220, 0), 2)
        cv2.putText(overlay, "GT (yellow)", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2)

    cv2.putText(overlay, "Prediction (green)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, MASK_COLOR, 2)

    if dice is not None:
        hd95_str = f"{hd95:.2f}px" if (hd95 is not None and np.isfinite(hd95)) else "inf"
        overlay = draw_metrics(overlay, {
            "Dice":    f"{dice:.4f}",
            "Jaccard": f"{jaccard:.4f}",
            "HD95":    hd95_str,
        })

    result_img = np.concatenate([img_np, overlay], axis=1)
    return result_img, pred_mask, dice, jaccard, hd95


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",      required=True,
                   choices=["unet_resnet34", "vanilla_unet"])
    p.add_argument("--ckpt",       required=True,
                   help="Path to best checkpoint .pt file")
    p.add_argument("--img_dir",    default="data/Full_Images/test",
                   help="Folder with *.jpg images (+ paired *.json for GT metrics)")
    p.add_argument("--result_dir", default="results/cnn",
                   help="Root output folder")
    p.add_argument("--threshold",  type=float, default=0.5,
                   help="Sigmoid threshold for binary prediction")
    p.add_argument("--device",     default=None,
                   help="cuda / cpu (auto-detect if omitted)")
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or DEVICE
    print(f"Device : {device}")

    img_dir    = Path(args.img_dir)
    result_dir = Path(args.result_dir)
    indiv_dir  = result_dir / "individual"
    pred_dir   = result_dir / "predictions"
    for d in [indiv_dir, pred_dir]:
        d.mkdir(parents=True, exist_ok=True)

    model     = load_model(args.model, args.ckpt, device)
    transform = build_transform()

    img_paths = sorted(
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png"))
    )
    if not img_paths:
        print(f"No images found in {img_dir}"); return
    print(f"Found {len(img_paths)} images in {img_dir}")

    all_records = []

    for img_path in tqdm(img_paths, desc=f"Inference [{args.model}]"):
        stem      = img_path.stem
        json_path = img_path.with_suffix(".json")

        try:
            result_img, pred_mask, dice, jaccard, hd95 = infer_one(
                model, str(img_path),
                str(json_path) if json_path.exists() else None,
                transform, device, args.threshold,
            )
        except Exception as e:
            tqdm.write(f"[ERROR] {stem}: {e}")
            continue

        # Save visualisation
        Image.fromarray(result_img).save(indiv_dir / f"{stem}_result.png")

        # Save binary prediction mask (0 / 255 for easy viewing)
        Image.fromarray((pred_mask * 255).astype(np.uint8)).save(
            pred_dir / f"{stem}_pred.png")

        has_gt   = dice is not None
        hd95_val = hd95 if (hd95 is not None and np.isfinite(hd95)) else None

        if has_gt:
            hd95_str = f"{hd95:.2f}px" if hd95_val is not None else "inf"
            tqdm.write(f"[{stem}]  Dice: {dice:.4f}  Jaccard: {jaccard:.4f}  HD95: {hd95_str}")

        all_records.append({
            "image":   stem,
            "has_gt":  has_gt,
            "dice":    round(dice,    6) if has_gt else None,
            "jaccard": round(jaccard, 6) if has_gt else None,
            "hd95":    round(hd95_val, 4) if hd95_val is not None else None,
        })

    # ── Summary ──────────────────────────────────────────────────────────────
    with_gt = [r for r in all_records if r["has_gt"]]

    def mean(key):
        vals = [r[key] for r in with_gt if r[key] is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    summary = {
        "model":      args.model,
        "checkpoint": args.ckpt,
        "img_dir":    str(img_dir),
        "threshold":  args.threshold,
        "overall": {
            "num_images":   len(all_records),
            "num_with_gt":  len(with_gt),
            "mean_dice":    mean("dice"),
            "mean_jaccard": mean("jaccard"),
            "mean_hd95":    mean("hd95"),
        },
        "per_image": all_records,
    }

    with open(result_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # CSV for easy Excel / pandas analysis
    if all_records:
        csv_path = result_dir / "metrics.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "has_gt", "dice", "jaccard", "hd95"])
            writer.writeheader()
            writer.writerows(all_records)
        print(f"\nMetrics CSV : {csv_path}")

    ov = summary["overall"]
    print(f"\n{'='*50}")
    print(f"Model      : {args.model}")
    print(f"Images     : {ov['num_images']}  (with GT: {ov['num_with_gt']})")
    if ov["mean_dice"] is not None:
        print(f"Mean Dice    : {ov['mean_dice']:.4f}")
        print(f"Mean Jaccard : {ov['mean_jaccard']:.4f}")
        hd = ov['mean_hd95']
        print(f"Mean HD95    : {f'{hd:.2f}px' if hd is not None else 'N/A'}")
    print(f"{'='*50}")
    print(f"\nResults saved to: {result_dir}/")


if __name__ == "__main__":
    main()
