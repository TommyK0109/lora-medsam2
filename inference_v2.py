"""
inference_v2.py — MedSAM2 2-frame memory-path inference

Replicates the exact training forward pass:
  frame 0: box prompt  → SAM decoder (no prior memory)
  frame 1: same image  → memory_attention on frame-0 output → refined mask

Box prompt sources (--prompt_mode):
  gt        — derive box from LabelMe JSON polygon (requires annotation)
  boxes     — load from a user-supplied JSON file   (--boxes_file)
  auto      — HSV background removal + colour-anomaly lesion detection
              (works for gross-pathology images with blue/purple backgrounds)
  amg       — grid of foreground point prompts, pick largest high-confidence mask
              (slowest, most general, no memory used — frame 0 only)

Usage
-----
  # Annotated images — GT box, full memory path, reports Dice/IoU
  python inference_v2.py \\
      --img_dir   2021_images \\
      --checkpoint exp_log/medsam2_2021_no_lora/checkpoints/checkpoint_best_val.pt \\
      --config    medsam2_2021_no_lora \\
      --result_dir results_v2 --split val

  # New images, no annotation — auto-detect specimen box
  python inference_v2.py \\
      --img_dir   new \\
      --checkpoint exp_log/medsam2_2021_no_lora/checkpoints/checkpoint_best_val.pt \\
      --config    medsam2_2021_no_lora \\
      --result_dir results_v2_new --prompt_mode auto

  # New images with your own boxes JSON  {stem: [x0,y0,x1,y1], ...}
  python inference_v2.py \\
      --img_dir   new \\
      --checkpoint exp_log/medsam2_2021_no_lora/checkpoints/checkpoint_best_val.pt \\
      --config    medsam2_2021_no_lora \\
      --result_dir results_v2_new --prompt_mode boxes --boxes_file my_boxes.json
"""

import argparse
import json
import os
import sys
from glob import glob
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from sam2.utils.transforms import SAM2Transforms


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(config_name: str, ckpt_path: str, device: str):
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg_path = os.path.join(script_dir, "sam2", "configs", f"{config_name}.yaml")
    if not os.path.isfile(cfg_path):
        cfg_path = os.path.join(script_dir, "sam2", "configs", config_name)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = OmegaConf.load(cfg_path)
    model_cfg = cfg.trainer.model
    if hasattr(cfg, "scratch") and hasattr(cfg.scratch, "resolution"):
        OmegaConf.update(model_cfg, "image_size", cfg.scratch.resolution, merge=True)

    model = instantiate(model_cfg, _recursive_=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=True)
    print(f"Loaded weights from {ckpt_path}")

    return model.to(device).eval()


# ── Annotation helpers ────────────────────────────────────────────────────────

def load_labelme(json_path: str):
    """Return (polygons, imageHeight, imageWidth) from a LabelMe JSON."""
    with open(json_path) as f:
        data = json.load(f)
    polygons = [
        np.array(s["points"], dtype=np.float32)
        for s in data.get("shapes", [])
        if s.get("shape_type") == "polygon" and len(s.get("points", [])) >= 3
    ]
    return polygons, data.get("imageHeight"), data.get("imageWidth")


def polygons_to_box(polygons, pad: float, H: int, W: int) -> np.ndarray:
    """Tight bounding box over all polygons, with fractional padding."""
    pts = np.concatenate(polygons, axis=0)  # (N, 2) xy
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    bw, bh = x1 - x0, y1 - y0
    x0 -= pad * bw;  y0 -= pad * bh
    x1 += pad * bw;  y1 += pad * bh
    x0 = max(0.0, x0);  y0 = max(0.0, y0)
    x1 = min(W - 1.0, x1);  y1 = min(H - 1.0, y1)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def polygons_to_mask(polygons, H: int, W: int) -> np.ndarray:
    """Rasterise all polygons into a single binary (H, W) mask."""
    mask = np.zeros((H, W), dtype=np.uint8)
    for pts in polygons:
        pts_int = pts.astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts_int], 1)
    return mask.astype(bool)


# ── Auto box detection (no GT) ────────────────────────────────────────────────

def auto_detect_box(img_np: np.ndarray, pad: float = 0.05) -> np.ndarray | None:
    """
    Detect a bounding box for the lesion/specimen in a gross-pathology image
    that has a relatively uniform (often blue/dark) background.

    Strategy
    --------
    1. Segment the specimen from the background using Otsu thresholding on the
       saturation channel — the background is typically desaturated or a single
       hue while the specimen has varied, saturated colours.
    2. Keep only the largest connected component (= the specimen itself).
    3. Within the specimen mask, find the colour-anomaly region: pixels whose
       colour (in CIE-Lab) is furthest from the specimen's median colour.
       This highlights lesions/abnormal tissue that differs from the surrounding.
    4. Threshold the anomaly map and compute the bounding box of the result.
    5. If the anomaly region is too small or absent, fall back to the full
       specimen bounding box — it still gives the model a meaningful region.

    Returns [x0, y0, x1, y1] in image pixel coordinates, or None if no
    foreground at all was found (pure-background image).
    """
    H, W = img_np.shape[:2]

    # ── 1. Specimen mask via saturation Otsu ─────────────────────────────────
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]

    # Gentle Gaussian blur to reduce JPEG artefacts before thresholding
    sat_blur = cv2.GaussianBlur(sat, (15, 15), 0)
    _, fg_mask = cv2.threshold(sat_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_mask = fg_mask.astype(np.uint8)

    # Morphological clean-up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    # Keep largest connected component
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if n_labels < 2:
        return None   # blank / uniform image
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    specimen_mask = (labels == best).astype(np.uint8)

    # Specimen bounding box (fallback)
    sx0 = int(stats[best, cv2.CC_STAT_LEFT])
    sy0 = int(stats[best, cv2.CC_STAT_TOP])
    sx1 = sx0 + int(stats[best, cv2.CC_STAT_WIDTH])
    sy1 = sy0 + int(stats[best, cv2.CC_STAT_HEIGHT])

    # ── 2. Colour-anomaly map in CIE-Lab ─────────────────────────────────────
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2Lab).astype(np.float32)

    pix_lab = lab[specimen_mask == 1]   # all specimen pixels in Lab
    if len(pix_lab) == 0:
        return None

    median_lab = np.median(pix_lab, axis=0)                     # [3]
    diff = np.linalg.norm(lab - median_lab, axis=2)              # (H, W) float

    # Only consider anomaly inside the specimen
    diff_in  = diff * specimen_mask.astype(np.float32)
    threshold = np.percentile(diff_in[specimen_mask == 1], 85)   # top 15% most anomalous
    anomaly_mask = ((diff_in >= threshold) & (specimen_mask == 1)).astype(np.uint8)

    # Clean the anomaly mask
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, k2)
    anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, k2)

    anomaly_pts = np.argwhere(anomaly_mask)   # (N, 2) row,col
    if len(anomaly_pts) < 100:
        # Anomaly region too small — fall back to full specimen box
        x0, y0, x1, y1 = float(sx0), float(sy0), float(sx1), float(sy1)
    else:
        y0 = float(anomaly_pts[:, 0].min())
        y1 = float(anomaly_pts[:, 0].max())
        x0 = float(anomaly_pts[:, 1].min())
        x1 = float(anomaly_pts[:, 1].max())

    # Apply padding
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0.0, x0 - pad * bw);  y0 = max(0.0, y0 - pad * bh)
    x1 = min(W - 1.0, x1 + pad * bw);  y1 = min(H - 1.0, y1 + pad * bh)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


# ── Coordinate conversion ─────────────────────────────────────────────────────

def box_to_point_inputs(box_xyxy: np.ndarray, orig_hw, model_size: int, device):
    """
    Convert [x0,y0,x1,y1] in original image pixels to the SAM2 point_inputs
    dict expected by track_step.

    SAM2 encodes a box as two corner points:
      top-left  → label 2
      bottom-right → label 3
    Coordinates must be in model-pixel space [0, model_size].
    """
    H, W = orig_hw
    x0, y0, x1, y1 = box_xyxy
    sx, sy = model_size / W, model_size / H

    coords = torch.tensor(
        [[[x0 * sx, y0 * sy],
          [x1 * sx, y1 * sy]]],
        dtype=torch.float32, device=device,
    )  # [1, 2, 2]

    labels = torch.tensor([[2, 3]], dtype=torch.int32, device=device)  # [1, 2]

    return {"point_coords": coords, "point_labels": labels}


# ── Core inference ────────────────────────────────────────────────────────────

@torch.inference_mode()
def infer_two_frame(model, img_np: np.ndarray, box_xyxy: np.ndarray,
                    device: str, model_size: int = 512):
    """
    Run the 2-frame memory-path inference that mirrors training:

      frame 0  (is_init_cond_frame=True):
        - box prompt as two corner points (labels 2, 3)
        - no prior memory  →  no_mem_embed added internally
        - output is encoded into memory via memory_encoder

      frame 1  (is_init_cond_frame=False):
        - same image features
        - no prompt  →  model attends to frame-0 memory via memory_attention
        - produces the refined prediction

    Returns
    -------
    mask0 : (H, W) bool  — frame-0 prediction (box prompt only, no memory)
    mask1 : (H, W) bool  — frame-1 prediction (memory-refined)
    """
    H, W = img_np.shape[:2]
    amp_dtype = torch.bfloat16 if device != "cpu" else torch.float32
    dev_type  = "cuda" if device.startswith("cuda") else "cpu"

    # Preprocess: resize + normalise to [0,1] 3-channel tensor
    transform = SAM2Transforms(resolution=model_size, mask_threshold=0.0)
    img_t = transform(img_np)[None].to(device)          # [1, 3, S, S]

    with torch.autocast(device_type=dev_type, dtype=amp_dtype):

        # ── Encode image features (shared for both frames) ───────────────────
        backbone_out = model.forward_image(img_t)
        _, vision_feats, vision_pos_embeds, feat_sizes = \
            model._prepare_backbone_features(backbone_out)
        # vision_feats : list of (HW, B=1, C) tensors, one per FPN level

        # ── Convert box → point_inputs ────────────────────────────────────────
        point_inputs = box_to_point_inputs(box_xyxy, (H, W), model_size, device)

        # output_dict carries the encoded memory from frame 0 to frame 1
        output_dict = {
            "cond_frame_outputs":     {},
            "non_cond_frame_outputs": {},
        }

        # ── Frame 0: box prompt, no prior memory ─────────────────────────────
        # track_step internally sees empty output_dict → uses no_mem_embed
        frame0_out = model.track_step(
            frame_idx=0,
            is_init_cond_frame=True,
            current_vision_feats=[f[:, [0]] for f in vision_feats],
            current_vision_pos_embeds=[p[:, [0]] for p in vision_pos_embeds],
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=None,
            gt_masks=None,
            output_dict=output_dict,
            num_frames=2,
            run_mem_encoder=True,       # encode prediction into memory
        )
        output_dict["cond_frame_outputs"][0] = frame0_out

        # ── Frame 1: same image, reads frame-0 memory via memory_attention ───
        frame1_out = model.track_step(
            frame_idx=1,
            is_init_cond_frame=False,
            current_vision_feats=[f[:, [0]] for f in vision_feats],
            current_vision_pos_embeds=[p[:, [0]] for p in vision_pos_embeds],
            feat_sizes=feat_sizes,
            point_inputs=None,          # no prompt — relies entirely on memory
            mask_inputs=None,
            gt_masks=None,
            output_dict=output_dict,
            num_frames=2,
            run_mem_encoder=False,      # last frame; no need to encode again
        )

    def to_mask(out):
        logits = out["pred_masks_high_res"].float()     # [1, 1, S, S]
        logits_up = F.interpolate(
            logits, size=(H, W), mode="bilinear", align_corners=False
        )
        return (torch.sigmoid(logits_up[0, 0]) > 0.5).cpu().numpy()

    return to_mask(frame0_out), to_mask(frame1_out)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    p_sum, g_sum = pred.sum(), gt.sum()
    dice = (2 * inter + 1e-6) / (p_sum + g_sum + 1e-6)
    iou  = (inter + 1e-6) / ((pred | gt).sum() + 1e-6)

    # HD95
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    if not pred.any() or not gt.any():
        hd95 = float("inf")
    else:
        def boundary(m):
            b = m & ~binary_erosion(m)
            pts = np.argwhere(b)
            return pts if len(pts) else np.argwhere(m)
        pb, gb = boundary(pred), boundary(gt)
        d1, _ = cKDTree(gb).query(pb)
        d2, _ = cKDTree(pb).query(gb)
        hd95 = float(np.percentile(np.concatenate([d1, d2]), 95))

    return float(dice), float(iou), hd95


# ── Visualisation ─────────────────────────────────────────────────────────────

def overlay_mask(img_rgb, mask, color, alpha=0.45):
    out = img_rgb.copy()
    idx = mask.astype(bool)
    out[idx] = ((1 - alpha) * out[idx] + alpha * np.array(color)).astype(np.uint8)
    return out


def draw_box(img_rgb, box, color=(60, 120, 255), thickness=2):
    x0, y0, x1, y1 = box.astype(int)
    return cv2.rectangle(img_rgb.copy(), (x0, y0), (x1, y1), color, thickness)


def draw_contour(img_rgb, mask, color=(255, 220, 0), thickness=2):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return cv2.drawContours(img_rgb.copy(), contours, -1, color, thickness)


def put_text(img, text, pos=(10, 30), color=(255, 255, 255), scale=0.7, thickness=2):
    return cv2.putText(
        img.copy(), text, pos,
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def make_result_panel(img_np, box, mask0, mask1, gt_mask=None,
                      metrics0=None, metrics1=None):
    """
    Returns a side-by-side panel:
      col 0 — original + prompt box
      col 1 — frame-0 prediction (box prompt only)
      col 2 — frame-1 prediction (memory-refined)
      col 3 — GT mask overlay (if available)
    """
    H, W = img_np.shape[:2]
    font_scale = max(0.5, W / 1200)

    def label(img, text, color=(255, 255, 255)):
        return put_text(img, text, (10, int(30 * font_scale / 0.5)), color, font_scale)

    # col 0: original + box
    col0 = draw_box(img_np, box, color=(60, 120, 255))
    col0 = label(col0, "Prompt box", (60, 120, 255))

    # col 1: frame 0 (no memory)
    col1 = overlay_mask(img_np, mask0, color=(0, 180, 255))
    if metrics0:
        d, iou, hd = metrics0
        col1 = label(col1, f"Frame0  Dice:{d:.3f} IoU:{iou:.3f}", (0, 200, 255))
    else:
        col1 = label(col1, "Frame 0 (no memory)", (0, 200, 255))

    # col 2: frame 1 (memory-refined)
    col2 = overlay_mask(img_np, mask1, color=(0, 230, 100))
    if metrics1:
        d, iou, hd = metrics1
        col2 = label(col2, f"Frame1  Dice:{d:.3f} IoU:{iou:.3f}", (0, 230, 100))
    else:
        col2 = label(col2, "Frame 1 (memory)", (0, 230, 100))

    panels = [col0, col1, col2]

    # col 3: GT
    if gt_mask is not None:
        col3 = draw_contour(img_np, gt_mask, color=(255, 220, 0))
        col3 = label(col3, "Ground truth", (255, 220, 0))
        panels.append(col3)

    return np.concatenate(panels, axis=1)


def build_grid(images, ncols, bg=(30, 30, 30)):
    th = max(img.shape[0] for img in images)
    tw = max(img.shape[1] for img in images)

    def pad(img):
        out = np.full((th, tw, 3), bg, dtype=np.uint8)
        out[:img.shape[0], :img.shape[1]] = img
        return out

    images = [pad(img) for img in images]
    nrows = ceil(len(images) / ncols)
    while len(images) < nrows * ncols:
        images.append(np.full((th, tw, 3), bg, dtype=np.uint8))
    rows = [np.concatenate(images[r * ncols:(r + 1) * ncols], axis=1)
            for r in range(nrows)]
    return np.concatenate(rows, axis=0)


# ── Split helpers ─────────────────────────────────────────────────────────────

def load_splits(split_dir):
    splits = {}
    for name in ("train", "val", "test"):
        txt = os.path.join(split_dir, f"{name}.txt")
        if os.path.exists(txt):
            with open(txt) as f:
                splits[name] = {l.strip() for l in f if l.strip()}
        else:
            splits[name] = set()
    return splits


def get_split(stem, splits):
    for name, stems in splits.items():
        if stem in stems:
            return name
    return "unknown"


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--img_dir",    default="2021_images")
    p.add_argument("--checkpoint", default="exp_log/medsam2_2021_no_lora/checkpoints/checkpoint_best_val.pt")
    p.add_argument("--config",     default="medsam2_2021_no_lora")
    p.add_argument("--result_dir", default="results_v2")
    p.add_argument("--split",      default="all",
                   help="Which split to run: train | val | test | all")
    p.add_argument("--prompt_mode", default="gt",
                   choices=["gt", "boxes", "auto"],
                   help=(
                       "gt    — derive box from LabelMe JSON (requires annotation)\n"
                       "boxes — load from --boxes_file JSON {stem:[x0,y0,x1,y1]}\n"
                       "auto  — HSV background removal + colour-anomaly detection\n"
                   ))
    p.add_argument("--boxes_file", default=None,
                   help="JSON file mapping image stem → [x0,y0,x1,y1] for prompt_mode=boxes")
    p.add_argument("--box_pad",    type=float, default=0.05,
                   help="Fractional padding added to GT polygon bbox (prompt_mode=gt)")
    p.add_argument("--max_images", type=int,   default=None)
    p.add_argument("--grid_cols",  type=int,   default=4)
    p.add_argument("--device",     default=None)
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    img_dir    = os.path.abspath(args.img_dir)
    ckpt_path  = os.path.abspath(args.checkpoint)
    result_dir = os.path.abspath(args.result_dir)
    os.makedirs(result_dir, exist_ok=True)
    indiv_dir = os.path.join(result_dir, "individual")

    # Device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load splits
    split_dir = os.path.join(script_dir, "data", "2021_splits")
    splits    = load_splits(split_dir)
    print(f"Splits — train:{len(splits['train'])}  val:{len(splits['val'])}  "
          f"test:{len(splits['test'])}")

    # Load model
    print("Loading model …")
    model      = load_model(args.config, ckpt_path, device)
    model_size = model.image_size
    print(f"Model size: {model_size}x{model_size}")

    # Gather images
    all_imgs = sorted(
        glob(os.path.join(img_dir, "*.jpg"))
        + glob(os.path.join(img_dir, "*.jpeg"))
        + glob(os.path.join(img_dir, "*.png"))
    )

    # Filter by split
    if args.split != "all":
        keep = splits.get(args.split, set())
        all_imgs = [p for p in all_imgs if Path(p).stem in keep]
        print(f"Filtered to {args.split} split: {len(all_imgs)} images")
    else:
        print(f"Total images: {len(all_imgs)}")

    if args.max_images:
        all_imgs = all_imgs[:args.max_images]

    if not all_imgs:
        print("No images to process.")
        return

    # Per-split output dirs
    for sp in ("train", "val", "test", "unknown"):
        os.makedirs(os.path.join(indiv_dir, sp), exist_ok=True)

    # Load user-supplied boxes if needed
    user_boxes = {}
    if args.prompt_mode == "boxes":
        if not args.boxes_file or not os.path.exists(args.boxes_file):
            raise FileNotFoundError(
                f"--prompt_mode boxes requires --boxes_file. "
                f"Expected JSON mapping stem → [x0,y0,x1,y1]."
            )
        with open(args.boxes_file) as f:
            user_boxes = json.load(f)
        print(f"Loaded {len(user_boxes)} boxes from {args.boxes_file}")

    print(f"Prompt mode: {args.prompt_mode}")

    # ── Inference loop ─────────────────────────────────────────────────────────
    records       = []
    grid_panels   = {"train": [], "val": [], "test": [], "unknown": []}
    MAX_PANEL_W   = 600

    for img_path in tqdm(all_imgs, desc="Inference"):
        stem      = Path(img_path).stem
        split     = get_split(stem, splits)
        json_path = os.path.join(img_dir, stem + ".json")
        has_gt    = os.path.exists(json_path)

        img_pil = Image.open(img_path).convert("RGB")
        img_np  = np.array(img_pil)
        H, W    = img_np.shape[:2]
        gt_mask = None

        # ── Derive box prompt based on mode ───────────────────────────────
        if args.prompt_mode == "gt":
            if not has_gt:
                tqdm.write(f"[SKIP] {stem}: no JSON (use --prompt_mode auto or boxes)")
                continue
            polygons, _, _ = load_labelme(json_path)
            if not polygons:
                tqdm.write(f"[SKIP] {stem}: JSON has no valid polygon")
                continue
            box     = polygons_to_box(polygons, pad=args.box_pad, H=H, W=W)
            gt_mask = polygons_to_mask(polygons, H, W)

        elif args.prompt_mode == "boxes":
            if stem not in user_boxes:
                tqdm.write(f"[SKIP] {stem}: not found in boxes_file")
                continue
            box = np.array(user_boxes[stem], dtype=np.float32)
            if has_gt:
                polygons, _, _ = load_labelme(json_path)
                if polygons:
                    gt_mask = polygons_to_mask(polygons, H, W)

        elif args.prompt_mode == "auto":
            box = auto_detect_box(img_np, pad=args.box_pad)
            if box is None:
                tqdm.write(f"[SKIP] {stem}: auto-detect found no foreground")
                continue
            tqdm.write(
                f"[auto] {stem}: box=[{box[0]:.0f},{box[1]:.0f},"
                f"{box[2]:.0f},{box[3]:.0f}]"
            )
            if has_gt:
                polygons, _, _ = load_labelme(json_path)
                if polygons:
                    gt_mask = polygons_to_mask(polygons, H, W)

        # ── 2-frame memory inference ───────────────────────────────────────
        try:
            mask0, mask1 = infer_two_frame(model, img_np, box, device, model_size)
        except Exception as e:
            tqdm.write(f"[ERROR] {stem}: {e}")
            continue

        # ── Metrics (only when GT available) ──────────────────────────────
        m0 = m1 = None
        if gt_mask is not None:
            m0 = compute_metrics(mask0, gt_mask)
            m1 = compute_metrics(mask1, gt_mask)
            d0, iou0, hd0 = m0
            d1, iou1, hd1 = m1
            tqdm.write(
                f"[{split}/{stem}]  "
                f"frame0  Dice:{d0:.4f} IoU:{iou0:.4f} HD95:{hd0:.1f}px  |  "
                f"frame1  Dice:{d1:.4f} IoU:{iou1:.4f} HD95:{hd1:.1f}px"
            )
            records.append({
                "image": stem, "split": split,
                "dice0": round(d0, 6), "iou0": round(iou0, 6),
                "hd95_0": round(hd0, 2) if np.isfinite(hd0) else None,
                "dice1": round(d1, 6), "iou1": round(iou1, 6),
                "hd95_1": round(hd1, 2) if np.isfinite(hd1) else None,
            })
        else:
            tqdm.write(f"[{split}/{stem}]  segmentation saved (no GT for metrics)")
            records.append({"image": stem, "split": split})

        # ── Visualise ──────────────────────────────────────────────────────
        panel = make_result_panel(
            img_np, box, mask0, mask1,
            gt_mask=gt_mask,
            metrics0=m0,
            metrics1=m1,
        )

        out_path = os.path.join(indiv_dir, split, stem + "_result.png")
        Image.fromarray(panel).save(out_path)

        pw = panel.shape[1]
        if pw > MAX_PANEL_W * 4:
            scale = (MAX_PANEL_W * 4) / pw
            ph    = int(panel.shape[0] * scale)
            thumb = cv2.resize(panel, (int(pw * scale), ph),
                               interpolation=cv2.INTER_AREA)
        else:
            thumb = panel
        grid_panels[split].append(thumb)

    # ── Grids ─────────────────────────────────────────────────────────────────
    for sp, panels in grid_panels.items():
        if not panels:
            continue
        grid = build_grid(panels, ncols=args.grid_cols)
        grid_path = os.path.join(result_dir, f"grid_{sp}.png")
        Image.fromarray(grid).save(grid_path)
        print(f"Grid saved: {grid_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if not records:
        print("No results.")
        return

    def mean(key, recs):
        vals = [r[key] for r in recs if r.get(key) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    split_names = sorted({r["split"] for r in records})
    summary = {
        "config":     args.config,
        "checkpoint": args.checkpoint,
        "img_dir":    args.img_dir,
        "overall": {
            "n":           len(records),
            "mean_dice0":  mean("dice0", records),
            "mean_dice1":  mean("dice1", records),
            "mean_iou0":   mean("iou0",  records),
            "mean_iou1":   mean("iou1",  records),
            "mean_hd95_0": mean("hd95_0", records),
            "mean_hd95_1": mean("hd95_1", records),
        },
        "per_split": {
            sp: {
                "n":           len([r for r in records if r["split"] == sp]),
                "mean_dice0":  mean("dice0",  [r for r in records if r["split"] == sp]),
                "mean_dice1":  mean("dice1",  [r for r in records if r["split"] == sp]),
                "mean_iou0":   mean("iou0",   [r for r in records if r["split"] == sp]),
                "mean_iou1":   mean("iou1",   [r for r in records if r["split"] == sp]),
                "mean_hd95_0": mean("hd95_0", [r for r in records if r["split"] == sp]),
                "mean_hd95_1": mean("hd95_1", [r for r in records if r["split"] == sp]),
            }
            for sp in split_names
        },
        "per_image": records,
    }

    summary_path = os.path.join(result_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {summary_path}")

    ov = summary["overall"]
    print(f"\n{'─'*60}")
    print(f"{'':30s}  {'Frame 0':>12}  {'Frame 1 (mem)':>13}")
    print(f"{'─'*60}")
    print(f"{'Mean Dice':30s}  {ov['mean_dice0']:>12.4f}  {ov['mean_dice1']:>13.4f}")
    print(f"{'Mean IoU':30s}  {ov['mean_iou0']:>12.4f}  {ov['mean_iou1']:>13.4f}")
    if ov["mean_hd95_0"] is not None:
        print(f"{'Mean HD95 (px)':30s}  {ov['mean_hd95_0']:>12.1f}  {ov['mean_hd95_1']:>13.1f}")
    print(f"{'─'*60}")
    print(f"n = {ov['n']} images")

    for sp in split_names:
        sv = summary["per_split"][sp]
        print(f"  [{sp}] n={sv['n']}  "
              f"Dice0:{sv['mean_dice0']:.4f}→Dice1:{sv['mean_dice1']:.4f}")


if __name__ == "__main__":
    main()
