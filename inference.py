"""
python inference.py \
    --img_dir   data/Full_Images/test \
    --checkpoint exp_log/medsam2_202116/checkpoints/checkpoint.pt \
    --config    medsam2_202116.yaml \
    --result_dir results \
    --no_json_only \
    --amg_points_per_side 24 \      
    --amg_pred_iou_thresh 0.6 \     
    --amg_nms_thresh 0.6 \        
    --amg_min_mask_area 300 \       
    --amg_max_masks 3               


Loads train / val / test splits from subdirectories inside --img_dir automatically.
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
from PIL import Image
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import torch

from sam2.sam2_image_predictor import SAM2ImagePredictor

MASK_COLORS = [
    (0, 230, 100),    # green
    (0, 150, 255),    # blue
    (255, 150, 0),    # orange
    (200, 0, 255),    # purple
    (255, 200, 50),   # yellow
]


def load_labelme_polygons(json_path: str):
    with open(json_path) as f:
        data = json.load(f)
    polygons = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "polygon" and len(shape.get("points", [])) >= 3:
            pts = np.array(shape["points"], dtype=np.float32)  # (N, 2) xy
            polygons.append((shape.get("label", "unknown"), pts))
    return polygons


def polygon_to_bbox(pts: np.ndarray, pad: float = 0.05, img_hw=None):
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
    w, h = x_max - x_min, y_max - y_min
    x_min -= pad * w
    y_min -= pad * h
    x_max += pad * w
    y_max += pad * h
    if img_hw is not None:
        H, W = img_hw
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(W - 1, x_max)
        y_max = min(H - 1, y_max)
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def polygon_to_mask(pts: np.ndarray, H: int, W: int) -> np.ndarray:
    """Rasterise a polygon into a binary mask of shape (H, W)."""
    mask = np.zeros((H, W), dtype=np.uint8)
    pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts_int], 1)
    return mask


def find_lesion_center_in_specimen(img_np: np.ndarray,
                                   specimen_mask: np.ndarray,
                                   n_candidates: int = 3,
                                   anomaly_percentile: float = 75.0) -> list:
    """
    Identify likely lesion centres inside a specimen mask via colour-anomaly detection.

    Liver lesions in gross-pathology images typically appear as regions whose
    colour deviates from the surrounding normal parenchyma (lighter necrotic
    areas, yellow fatty change, white fibrosis, etc.).  We compute the median
    CIELAB colour of the specimen, find pixels that deviate most from it,
    cluster them into connected components, and return the centroids of the
    largest anomalous blobs as SAM-2 positive point prompts.

    Returns a list of (x, y) tuples (up to n_candidates), or [] if nothing found.
    """
    spec_bool = specimen_mask.astype(bool)
    if not spec_bool.any():
        return []

    # Convert to CIELAB for perceptual colour distance
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Median colour of the specimen (= normal liver parenchyma)
    spec_pixels   = lab[spec_bool]                   # (N, 3)
    median_color  = np.median(spec_pixels, axis=0)   # (3,)

    # Per-pixel Euclidean distance from the median in Lab space
    diff       = lab - median_color                  # (H, W, 3)
    color_dist = np.sqrt((diff ** 2).sum(axis=2))    # (H, W)

    # Zero out pixels outside the specimen
    color_dist_spec = color_dist * spec_bool.astype(np.float32)

    # Threshold: keep the top (100 - anomaly_percentile)% most anomalous pixels
    thresh       = np.percentile(color_dist_spec[spec_bool], anomaly_percentile)
    anomaly_mask = (color_dist_spec >= thresh) & spec_bool

    # Connected components on the anomaly mask
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        anomaly_mask.astype(np.uint8), connectivity=8)

    spec_area     = max(1, int(spec_bool.sum()))
    min_comp_area = max(50, int(spec_area * 0.01))  # >= 1 % of specimen
    candidates = []
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_comp_area:
            continue
        cx, cy = int(centroids[lbl, 0]), int(centroids[lbl, 1])
        x, y, w, h = stats[lbl, cv2.CC_STAT_LEFT], stats[lbl, cv2.CC_STAT_TOP], \
                     stats[lbl, cv2.CC_STAT_WIDTH], stats[lbl, cv2.CC_STAT_HEIGHT]
        mean_dist = float(color_dist_spec[labels == lbl].mean())
        candidates.append((mean_dist, cx, cy, x, y, w, h))

    candidates.sort(key=lambda c: -c[0])
    results = []
    for mean_dist, cx, cy, x, y, w, h in candidates[:n_candidates]:
        pad_x, pad_y = 0.15 * w, 0.15 * h
        bbox = np.array([x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y], dtype=np.float32)
        results.append({"point": (cx, cy), "bbox": bbox, "score": mean_dist})
    return results


def generate_masks_amg(predictor: SAM2ImagePredictor,
                        img_np: np.ndarray,
                        device: str,
                        points_per_side: int = 16,
                        pred_iou_thresh: float = 0.7,
                        nms_iou_thresh: float = 0.7) -> list[dict]:
    """
    Lightweight Automatic Mask Generation using a grid of foreground point prompts.

    Samples a regular grid of points, predicts a mask for each, filters by
    predicted IoU, then applies mask-IoU NMS to remove duplicates.

    Returns a list of dicts with keys:
        segmentation  : (H, W) bool ndarray
        area          : int  (pixel count)
        bbox          : [x, y, w, h]  (XYWH, int)
        predicted_iou : float
    """
    H, W = img_np.shape[:2]
    margin_x, margin_y = 0.05 * W, 0.05 * H
    xs = np.linspace(margin_x, W - margin_x, points_per_side)
    ys = np.linspace(margin_y, H - margin_y, points_per_side)

    autocast_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if device == "cuda" else torch.autocast("cpu", enabled=False))

    results = []
    for y in ys:
        for x in xs:
            with torch.inference_mode(), autocast_ctx:
                masks, scores, _ = predictor.predict(
                    point_coords=np.array([[x, y]]),
                    point_labels=np.array([1]),
                    multimask_output=True,
                )
            best_idx = int(np.argmax(scores))
            score = float(scores[best_idx])
            if score < pred_iou_thresh:
                continue

            mask = masks[best_idx].astype(bool)
            area = int(mask.sum())
            if area == 0:
                continue

            ys_m, xs_m = np.where(mask)
            x0, y0 = int(xs_m.min()), int(ys_m.min())
            x1, y1 = int(xs_m.max()), int(ys_m.max())
            results.append({
                "segmentation": mask,
                "area": area,
                "bbox": [x0, y0, x1 - x0, y1 - y0],   # XYWH
                "predicted_iou": score,
            })

    # Greedy mask-IoU NMS: keep higher-scored mask when two overlap heavily
    results.sort(key=lambda m: -m["predicted_iou"])
    kept = []
    for r in results:
        mask_r = r["segmentation"]
        overlap = False
        for k in kept:
            intersection = int((mask_r & k["segmentation"]).sum())
            union = int((mask_r | k["segmentation"]).sum())
            if union > 0 and intersection / union > nms_iou_thresh:
                overlap = True
                break
        if not overlap:
            kept.append(r)

    return kept


def auto_detect_specimen_bboxes(img_np: np.ndarray,
                                pad: float = 0.02,
                                min_area_frac: float = 0.01,
                                max_specimens: int = 5) -> list:
    """
    Detect individual specimen bounding boxes by segmenting out the blue/purple
    background common in gross pathology images.

    Returns a list of [x0, y0, x1, y1] arrays sorted by area (largest first),
    one per detected specimen. Returns [] if nothing is found.
    """
    H, W = img_np.shape[:2]
    min_area = min_area_frac * H * W

    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

    # Blue/cyan background: hue 85–140 (OpenCV 0–180), saturation > 60, value > 30
    lower_bg = np.array([85, 60, 30], dtype=np.uint8)
    upper_bg = np.array([140, 255, 255], dtype=np.uint8)
    bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
    fg_mask = cv2.bitwise_not(bg_mask)

    # Morphological cleanup: close small holes, remove noise
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  k_open)

    # Find individual specimen contours — NOT unioned
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return []

    # Keep top-N by area, build a tight padded bbox for each
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_specimens]
    bboxes = []
    for c in contours:
        pts = c.reshape(-1, 2)
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x1, y1 = int(pts[:, 0].max()), int(pts[:, 1].max())
        bw, bh = x1 - x0, y1 - y0
        x0 = max(0,     int(x0 - pad * bw))
        y0 = max(0,     int(y0 - pad * bh))
        x1 = min(W - 1, int(x1 + pad * bw))
        y1 = min(H - 1, int(y1 + pad * bh))

        # ── Filter out name-tag strips and ruler bars ────────────────────────
        bw_f  = x1 - x0
        bh_f  = y1 - y0
        cy_f  = (y0 + y1) / 2.0
        # Must have reasonable height and width (thin strips are not specimens)
        if bh_f < 0.10 * H or bw_f < 0.08 * W:
            continue
        # Must not be extremely elongated in either direction
        aspect = bw_f / (bh_f + 1e-6)
        if aspect > 5.0 or aspect < 0.2:
            continue
        # Centroid must not sit in the top or bottom 7% of the image
        # (name tags appear at the very top; ruler scale bars at the very bottom)
        if cy_f < 0.07 * H or cy_f > 0.93 * H:
            continue
        # ─────────────────────────────────────────────────────────────────────

        bboxes.append(np.array([x0, y0, x1, y1], dtype=np.float32))
    return bboxes


def compute_hd95(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    pred_bool = pred_mask.astype(bool)
    gt_bool   = gt_mask.astype(bool)

    if not pred_bool.any() and not gt_bool.any():
        return 0.0
    if not pred_bool.any() or not gt_bool.any():
        return np.inf

    def get_boundary(mask):
        eroded = binary_erosion(mask)
        boundary = mask & ~eroded
        pts = np.argwhere(boundary)
        return pts if len(pts) > 0 else np.argwhere(mask)

    pred_pts = get_boundary(pred_bool)
    gt_pts   = get_boundary(gt_bool)

    dist_p2g, _ = cKDTree(gt_pts).query(pred_pts)
    dist_g2p, _ = cKDTree(pred_pts).query(gt_pts)

    return float(np.percentile(np.concatenate([dist_p2g, dist_g2p]), 95))


def draw_metrics_topright(img: np.ndarray, metrics: dict) -> np.ndarray:
    img = img.copy()
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.72
    thickness  = 2
    line_h     = 30
    pad        = 8
    H, W       = img.shape[:2]

    lines = [f"{k}: {v}" for k, v in metrics.items()]
    max_w = max(cv2.getTextSize(l, font, font_scale, thickness)[0][0] for l in lines)
    rect_x0 = W - max_w - pad * 2
    rect_y0 = 0
    rect_x1 = W
    rect_y1 = line_h * len(lines) + pad

    roi = img[rect_y0:rect_y1, rect_x0:rect_x1]
    img[rect_y0:rect_y1, rect_x0:rect_x1] = (roi * 0.45).astype(np.uint8)

    for i, line in enumerate(lines):
        tw, _ = cv2.getTextSize(line, font, font_scale, thickness)[0]
        x = W - tw - pad
        y = (i + 1) * line_h - pad // 2
        cv2.putText(img, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return img


def apply_mask_overlay(img_rgb: np.ndarray, mask: np.ndarray,
                       color=(0, 255, 100), alpha=0.45) -> np.ndarray:
    overlay = img_rgb.copy()
    overlay[mask.astype(bool)] = (
        (1 - alpha) * overlay[mask.astype(bool)] + alpha * np.array(color)
    ).astype(np.uint8)
    return overlay


def draw_ellipse(img_rgb: np.ndarray, bbox: np.ndarray,
                 color=(255, 60, 60), thickness=3) -> np.ndarray:
    x0, y0, x1, y1 = bbox.astype(int)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    axes = max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)
    return cv2.ellipse(img_rgb.copy(), (cx, cy), axes, 0, 0, 360, color, thickness)


def build_grid(images: list, ncols: int, bg: tuple = (30, 30, 30)) -> np.ndarray:
    if not images:
        raise ValueError("No images to arrange in grid")

    target_h = max(img.shape[0] for img in images)
    target_w = max(img.shape[1] for img in images)

    def pad_to(img, h, w):
        out = np.full((h, w, 3), bg, dtype=np.uint8)
        out[: img.shape[0], : img.shape[1]] = img
        return out

    images = [pad_to(img, target_h, target_w) for img in images]
    nrows = ceil(len(images) / ncols)
    while len(images) < nrows * ncols:
        images.append(np.full((target_h, target_w, 3), bg, dtype=np.uint8))

    rows = [np.concatenate(images[r * ncols: (r + 1) * ncols], axis=1)
            for r in range(nrows)]
    return np.concatenate(rows, axis=0)


def parse_args():
    parser = argparse.ArgumentParser(description="MedSAM2 inference on 2021_images dataset")
    parser.add_argument("--img_dir", type=str, default="data/Full_Images")
    parser.add_argument("--checkpoint", type=str,
                        default="exp_log/medsam2_2021/checkpoints/checkpoint.pt")
    parser.add_argument("--config", type=str, default="medsam2_2021",
                        help="Hydra config name in sam2/configs/")
    parser.add_argument("--result_dir", type=str, default="results")
    parser.add_argument("--grid_cols", type=int, default=4)
    parser.add_argument("--no_json_only", action="store_true",
                        help="Only process images without a JSON annotation file")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--device", type=str, default=None,
                        help="cuda / cpu. Defaults to auto-detect.")
    parser.add_argument("--bbox_pad", type=float, default=0.0,
                        help="Fractional padding added to GT polygon bbox prompt")
    # AMG parameters (used when no annotation JSON is present)
    parser.add_argument("--amg_points_per_side", type=int, default=16,
                        help="Grid density of point prompts (higher = finds smaller objects, slower)")
    parser.add_argument("--amg_pred_iou_thresh", type=float, default=0.7,
                        help="Minimum predicted IoU score to keep a mask")
    parser.add_argument("--amg_nms_thresh", type=float, default=0.7,
                        help="Mask-IoU threshold for NMS duplicate removal")
    parser.add_argument("--amg_min_mask_area", type=int, default=500,
                        help="Minimum mask area in pixels to keep")
    parser.add_argument("--amg_max_masks", type=int, default=5,
                        help="Keep only the top-N largest masks after filtering")
    return parser.parse_args()


def load_model(config_name: str, ckpt_path: str, device: str) -> SAM2ImagePredictor:
    """
    Build the SAM2Train model from the training YAML config and load fine-tuned weights.
    """
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg_path = os.path.join(script_dir, "sam2", "configs", f"{config_name}.yaml")
    if not os.path.isfile(cfg_path):
        cfg_path = os.path.join(script_dir, "sam2", "configs", config_name)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    print(f"Loading training config from: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)
    model_cfg = cfg.trainer.model

    if hasattr(cfg, "scratch") and hasattr(cfg.scratch, "resolution"):
        OmegaConf.update(model_cfg, "image_size", cfg.scratch.resolution, merge=True)

    print(f"Instantiating {model_cfg._target_} ...")
    model = instantiate(model_cfg, _recursive_=True)

    print(f"Loading fine-tuned weights from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=True)
    print("Weights loaded successfully.")

    model = model.to(device).eval()
    return SAM2ImagePredictor(model)



def infer_image(predictor: SAM2ImagePredictor,
                img_path: str,
                json_path: str | None,
                bbox_pad: float,
                device: str,
                prompt_bbox: list | None = None,
                amg_points_per_side: int = 16,
                amg_pred_iou_thresh: float = 0.7,
                amg_nms_thresh: float = 0.7,
                amg_min_mask_area: int = 500,
                amg_max_masks: int = 5):
    """
    Run inference on a single image.

    - With annotation (JSON):  GT bbox → single SAM2 predict → single mask.
    - Without annotation:      grid-point AMG → filter → top-N masks.

    Returns
    -------
    result_img  : np.ndarray  HxWx3 RGB — side-by-side (original | overlay)
    pred_masks  : list[np.ndarray]  each HxW bool
    pred_bboxes : list[np.ndarray]  each [x0, y0, x1, y1]
    pred_areas  : list[int]  pixel area of each predicted mask
    gt_mask     : np.ndarray | None
    iou / dice / hd95 : float | None  (only when GT is available)
    """
    img_pil = Image.open(img_path).convert("RGB")
    img_np = np.array(img_pil)
    H, W = img_np.shape[:2]

    gt_mask = None
    gt_polygons = []
    if json_path is not None and os.path.exists(json_path):
        gt_polygons = load_labelme_polygons(json_path)

    autocast_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if device == "cuda" else torch.autocast("cpu", enabled=False))

    # ── Path C: Manual bbox drawn by user ────────────────────────────────────
    if prompt_bbox is not None:
        box = np.array(prompt_bbox, dtype=np.float32)
        with torch.inference_mode(), autocast_ctx:
            predictor.set_image(img_np)
            masks, scores, _ = predictor.predict(box=box, multimask_output=True)
        best_idx  = int(np.argmax(scores))
        pmask     = masks[best_idx].astype(bool)
        pred_masks  = [pmask]
        ys_m, xs_m  = np.where(pmask)
        if len(xs_m) > 0:
            pred_bboxes = [np.array(
                [xs_m.min(), ys_m.min(), xs_m.max(), ys_m.max()], dtype=np.float32)]
        else:
            pred_bboxes = [box.copy()]
        prompt_bboxes = [box]
        grid_points   = []

    # ── Path A: GT annotation available — one tight bbox prompt per polygon ────
    elif gt_polygons:
        gt_mask = np.zeros((H, W), dtype=np.uint8)
        for _, pts in gt_polygons:
            gt_mask |= polygon_to_mask(pts, H, W)
        gt_mask = gt_mask.astype(bool)

        pred_masks   = []
        pred_bboxes  = []
        prompt_bboxes_a = []

        with torch.inference_mode(), autocast_ctx:
            predictor.set_image(img_np)
            for _, pts in gt_polygons:
                box = polygon_to_bbox(pts, pad=bbox_pad, img_hw=(H, W))
                prompt_bboxes_a.append(box)
                masks, scores, _ = predictor.predict(box=box, multimask_output=True)

                # Prefer a mask whose area is 50–150 % of the GT polygon area
                # (avoids picking the over-expanded whole-organ mask).
                gt_poly_area = max(1, int(polygon_to_mask(pts, H, W).sum()))
                best_idx   = int(np.argmax(scores))
                best_score = -1.0
                for i, (m, s) in enumerate(zip(masks, scores)):
                    ratio = int(m.astype(bool).sum()) / gt_poly_area
                    if 0.5 <= ratio <= 1.5 and float(s) > best_score:
                        best_score = float(s)
                        best_idx   = i

                pmask = masks[best_idx].astype(bool)
                # Hard-clip to the prompt box — prediction cannot expand beyond it
                x0c, y0c, x1c, y1c = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                clip = np.zeros_like(pmask)
                clip[y0c:y1c + 1, x0c:x1c + 1] = True
                pmask = pmask & clip
                pred_masks.append(pmask)
                ys_m, xs_m = np.where(pmask)
                if len(xs_m) > 0:
                    pred_bboxes.append(np.array(
                        [xs_m.min(), ys_m.min(), xs_m.max(), ys_m.max()], dtype=np.float32))
                else:
                    pred_bboxes.append(box.copy())

    # ── Path B: No annotation — per-specimen auto-bbox → lesion-bbox refine ────
    else:
        prompt_bboxes = []   # one per detected specimen (used for visualisation only)
        grid_points   = []   # only populated in AMG fallback

        auto_bboxes = auto_detect_specimen_bboxes(img_np, pad=0.02)

        if auto_bboxes:
            print(f"  [auto-bbox] {len(auto_bboxes)} specimen(s) detected")
            with torch.inference_mode(), autocast_ctx:
                predictor.set_image(img_np)

            pred_masks  = []
            pred_bboxes = []
            for ab in auto_bboxes:
                # ── Stage 1: get the coarse specimen mask ────────────────────
                # Using the specimen bbox as a box prompt gives the whole organ.
                # We need this mask only to locate anomalous sub-regions.
                with torch.inference_mode(), autocast_ctx:
                    spec_masks, _, _ = predictor.predict(box=ab, multimask_output=False)
                spec_mask = spec_masks[0].astype(bool)

                # ── Stage 2: find lesion candidates (colour anomaly) ─────────
                # Now returns point AND a lesion-scale bbox per candidate,
                # instead of only a centroid.
                lesion_info = find_lesion_center_in_specimen(img_np, spec_mask,
                                                             n_candidates=3)

                # ── Stage 3: re-prompt with lesion points + LESION bbox ──────
                # IMPORTANT: the box prompt here must match the scale the
                # model was trained on (lesion-sized), not the specimen bbox
                # `ab`. Using `ab` here is what causes the model to fall back
                # to whole-organ segmentation, since SAM2's box prompt is a
                # tight, authoritative geometric prior learned at train time
                # from lesion-sized boxes only.
                with torch.inference_mode(), autocast_ctx:
                    if lesion_info:
                        pts_arr = np.array([d["point"] for d in lesion_info],
                                            dtype=np.float32)
                        lbl_arr = np.ones(len(pts_arr), dtype=np.int32)

                        # Use the most anomalous candidate's bbox as the box
                        # prompt (candidates are pre-sorted by score).
                        lesion_box = lesion_info[0]["bbox"]

                        masks, scores, _ = predictor.predict(
                            point_coords=pts_arr,
                            point_labels=lbl_arr,
                            box=lesion_box,
                            multimask_output=True,
                        )
                        # Prefer a mask that is lesion-sized (3–85 % of specimen),
                        # rather than the whole-organ mask that the box alone gives.
                        spec_area = max(1, int(spec_mask.sum()))
                        best_idx  = int(np.argmax(scores))   # fallback
                        best_score = -1.0
                        for i, (m, s) in enumerate(zip(masks, scores)):
                            ratio = int(m.astype(bool).sum()) / spec_area
                            if 0.03 <= ratio <= 0.85 and float(s) > best_score:
                                best_score = float(s)
                                best_idx   = i
                        print(f"    [lesion-pts] {len(lesion_info)} candidate(s), "
                              f"using bbox={lesion_box.round(1).tolist()} → "
                              f"mask idx {best_idx} selected "
                              f"(score={lesion_info[0]['score']:.1f})")
                    else:
                        # No anomalous region found; fall back to specimen bbox
                        masks, scores, _ = predictor.predict(box=ab, multimask_output=True)
                        best_idx = int(np.argmax(scores))
                        print("    [lesion-pts] no anomaly found, using specimen bbox")

                pmask = masks[best_idx].astype(bool)
                pred_masks.append(pmask)
                prompt_bboxes.append(ab)
                ys_m, xs_m = np.where(pmask)
                if len(xs_m) > 0:
                    pred_bboxes.append(np.array(
                        [xs_m.min(), ys_m.min(), xs_m.max(), ys_m.max()], dtype=np.float32))
                else:
                    pred_bboxes.append(ab.copy())

        else:
            # Fallback: AMG grid-point scanning
            prompt_bbox = None
            print(f"  [AMG fallback] scanning {amg_points_per_side}x{amg_points_per_side} grid …",
                  end="", flush=True)

            with torch.inference_mode(), autocast_ctx:
                predictor.set_image(img_np)

            margin_x, margin_y = 0.05 * W, 0.05 * H
            grid_xs = np.linspace(margin_x, W - margin_x, amg_points_per_side)
            grid_ys = np.linspace(margin_y, H - margin_y, amg_points_per_side)
            grid_points = [(int(x), int(y)) for y in grid_ys for x in grid_xs]

            amg_results = generate_masks_amg(
                predictor, img_np, device,
                points_per_side=amg_points_per_side,
                pred_iou_thresh=amg_pred_iou_thresh,
                nms_iou_thresh=amg_nms_thresh,
            )
            amg_results = [m for m in amg_results if m["area"] >= amg_min_mask_area]
            amg_results = sorted(amg_results, key=lambda m: m["area"], reverse=True)[:amg_max_masks]
            print(f" {len(amg_results)} mask(s) kept")

            pred_masks  = [m["segmentation"] for m in amg_results]
            pred_bboxes = []
            for m in amg_results:
                x, y, w, h = m["bbox"]
                pred_bboxes.append(np.array([x, y, x + w, y + h], dtype=np.float32))

    # ── Normalise prompt_bboxes for Path A ───────────────────────────────────
    if gt_polygons:
        prompt_bboxes = prompt_bboxes_a

    # ── Visualise ─────────────────────────────────────────────────────────────
    orig_panel    = img_np.copy()
    overlay_panel = img_np.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if prompt_bboxes:
        for pb in prompt_bboxes:
            orig_panel    = draw_ellipse(orig_panel,    pb, color=(60, 120, 255), thickness=2)
            overlay_panel = draw_ellipse(overlay_panel, pb, color=(60, 120, 255), thickness=2)
        label = "Original + prompt bbox" if len(prompt_bboxes) == 1 else \
                f"Original + prompt bbox x{len(prompt_bboxes)}"
        cv2.putText(orig_panel, label, (10, 30), font, 0.8, (60, 120, 255), 2)
    elif grid_points:
        for (gx, gy) in grid_points:
            cv2.circle(orig_panel, (gx, gy), radius=3, color=(255, 200, 0), thickness=-1)
        cv2.putText(orig_panel, "Original + AMG grid points (yellow)", (10, 30),
                    font, 0.8, (255, 200, 0), 2)
    else:
        cv2.putText(orig_panel, "Original (no annotation — detection failed)", (10, 30),
                    font, 0.8, (200, 200, 200), 2)

    pred_areas = []
    for i, pmask in enumerate(pred_masks):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        overlay_panel = apply_mask_overlay(overlay_panel, pmask, color=color, alpha=0.45)
        area_px = int(pmask.sum())
        pred_areas.append(area_px)

        if i < len(pred_bboxes):
            overlay_panel = draw_ellipse(overlay_panel, pred_bboxes[i],
                                         color=(0, 230, 100), thickness=2)
            # Label area near the top-left of the ellipse bbox
            bx0 = int(pred_bboxes[i][0])
            by0 = max(0, int(pred_bboxes[i][1]) - 6)
            cv2.putText(overlay_panel, f"Area: {area_px}px",
                        (bx0, by0), font, 0.6, (0, 230, 100), 2, cv2.LINE_AA)

    cv2.putText(overlay_panel, f"Predicted mask(s) x{len(pred_masks)}",
                (10, 30), font, 0.8, (0, 230, 100), 2)

    if gt_mask is not None:
        gt_contours, _ = cv2.findContours(gt_mask.astype(np.uint8),
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_panel, gt_contours, -1, (255, 220, 0), 2)
        cv2.putText(overlay_panel, "GT contour (yellow)", (10, 60), font, 0.8, (255, 220, 0), 2)

    # ── Metrics (only when GT is available) ───────────────────────────────────
    iou = dice = hd95 = None
    if gt_mask is not None:
        combined_pred = np.zeros((H, W), dtype=bool)
        for pm in pred_masks:
            combined_pred |= pm

        intersection = np.logical_and(combined_pred, gt_mask).sum()
        union        = np.logical_or(combined_pred, gt_mask).sum()
        iou  = float(intersection) / float(union) if union > 0 else 0.0
        dice = (2.0 * float(intersection) / float(combined_pred.sum() + gt_mask.sum())
                if (combined_pred.sum() + gt_mask.sum()) > 0 else 0.0)
        hd95 = compute_hd95(combined_pred, gt_mask)

        hd95_str = f"{hd95:.2f}px" if np.isfinite(hd95) else "inf"
        overlay_panel = draw_metrics_topright(overlay_panel, {
            "Dice": f"{dice:.3f}",
            "IoU":  f"{iou:.3f}",
            "HD95": hd95_str,
        })
    else:
        cv2.putText(overlay_panel, "Metrics: N/A (no GT)", (10, 60), font, 0.8, (200, 200, 200), 2)

    result_img = np.concatenate([orig_panel, overlay_panel], axis=1)
    return result_img, pred_masks, pred_bboxes, pred_areas, gt_mask, iou, dice, hd95



def main():
    args = parse_args()

    img_dir    = os.path.abspath(args.img_dir)
    ckpt_path  = os.path.abspath(args.checkpoint)
    result_dir = os.path.abspath(args.result_dir)
    os.makedirs(result_dir, exist_ok=True)
    indiv_dir = os.path.join(result_dir, "individual")

    # Discover split subdirectories (train / val / test) inside img_dir
    known_splits = [s for s in ("train", "val", "test")
                    if os.path.isdir(os.path.join(img_dir, s))]
    if not known_splits:
        known_splits = ["all"]   # fallback: treat img_dir itself as one split

    for split in known_splits:
        os.makedirs(os.path.join(indiv_dir, split), exist_ok=True)

    print(f"Splits found: {known_splits}")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    print("Loading MedSAM2 model …")
    predictor = load_model(args.config, ckpt_path, device)
    print("Model loaded.")

    # Build (img_path, split) list from subdirectories
    img_list: list[tuple[str, str]] = []
    for split in known_splits:
        split_folder = os.path.join(img_dir, split) if split != "all" else img_dir
        imgs = sorted(
            glob(os.path.join(split_folder, "*.jpg")) +
            glob(os.path.join(split_folder, "*.jpeg")) +
            glob(os.path.join(split_folder, "*.png"))
        )
        if args.no_json_only:
            imgs = [p for p in imgs
                    if not os.path.exists(os.path.splitext(p)[0] + ".json")]
        img_list.extend((p, split) for p in imgs)
        print(f"  {split}: {len(imgs)} image(s)")

    if args.max_images is not None:
        img_list = img_list[: args.max_images]
        print(f"Processing first {len(img_list)} images.")

    if not img_list:
        print("No images to process. Exiting.")
        return

    grid_panels: dict[str, list] = {s: [] for s in known_splits}
    all_results: list[dict] = []

    for img_path, split in tqdm(img_list, desc="Inference"):
        stem = Path(img_path).stem
        json_path = os.path.splitext(img_path)[0] + ".json"
        if not os.path.exists(json_path):
            json_path = None

        try:
            result_img, pred_masks, pred_bboxes, pred_areas, gt_mask, iou, dice, hd95 = infer_image(
                predictor, img_path, json_path,
                bbox_pad=args.bbox_pad,
                device=device,
                amg_points_per_side=args.amg_points_per_side,
                amg_pred_iou_thresh=args.amg_pred_iou_thresh,
                amg_nms_thresh=args.amg_nms_thresh,
                amg_min_mask_area=args.amg_min_mask_area,
                amg_max_masks=args.amg_max_masks,
            )
            areas_str = ", ".join(f"{a}px" for a in pred_areas)
            if iou is not None:
                hd95_str = f"{hd95:.2f}px" if (hd95 is not None and np.isfinite(hd95)) else "inf"
                tqdm.write(f"[{split}/{stem}] Dice: {dice:.4f} | IoU: {iou:.4f} | HD95: {hd95_str} | Areas: [{areas_str}]")
            else:
                tqdm.write(f"[{split}/{stem}] {len(pred_masks)} mask(s) found — Areas: [{areas_str}] — no GT for metrics")
        except Exception as e:
            print(f"\n[ERROR] Failed on {img_path}: {e}")
            continue

        record: dict = {
            "image":       stem,
            "split":       split,
            "num_masks":   len(pred_masks),
            "areas_px":    pred_areas,
            "total_area_px": int(sum(pred_areas)),
            "dice":        round(dice, 6) if dice is not None else None,
            "iou":         round(iou,  6) if iou  is not None else None,
            "hd95":        round(hd95, 4) if (hd95 is not None and np.isfinite(hd95)) else None,
            "has_gt":      gt_mask is not None,
        }
        all_results.append(record)

        out_path = os.path.join(indiv_dir, split, stem + "_result.png")
        Image.fromarray(result_img).save(out_path)

        max_panel_w = 512
        h, w = result_img.shape[:2]
        if w > max_panel_w * 2:
            scale = (max_panel_w * 2) / w
            thumb = cv2.resize(result_img, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        else:
            thumb = result_img
        grid_panels[split].append(thumb)

    if not any(grid_panels.values()):
        print("No successful predictions.")
        return

    for split, panels in grid_panels.items():
        if not panels:
            continue
        print(f"\nBuilding {split} grid ({len(panels)} panels, {args.grid_cols} cols) …")
        grid = build_grid(panels, ncols=args.grid_cols)
        grid_path = os.path.join(result_dir, f"inference_grid_{split}.png")
        Image.fromarray(grid).save(grid_path)
        print(f"  Saved: {grid_path}")

    # ── Build & save summary JSON ─────────────────────────────────────────────
    def _avg_metrics(records: list[dict]) -> dict:
        with_gt = [r for r in records if r["has_gt"]]
        def _mean(key):
            vals = [r[key] for r in with_gt if r[key] is not None]
            return round(sum(vals) / len(vals), 6) if vals else None
        return {
            "num_images":       len(records),
            "num_with_gt":      len(with_gt),
            "mean_dice":        _mean("dice"),
            "mean_iou":         _mean("iou"),
            "mean_hd95":        _mean("hd95"),
            "mean_total_area_px": round(
                sum(r["total_area_px"] for r in records) / len(records), 2
            ) if records else None,
        }

    split_names = sorted({r["split"] for r in all_results})
    summary = {
        "config":     args.config,
        "checkpoint": args.checkpoint,
        "img_dir":    args.img_dir,
        "overall":    _avg_metrics(all_results),
        "per_split":  {s: _avg_metrics([r for r in all_results if r["split"] == s])
                       for s in split_names},
        "per_image":  all_results,
    }

    summary_path = os.path.join(result_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Print overall averages to console
    ov = summary["overall"]
    print(f"Overall  — images: {ov['num_images']}  with GT: {ov['num_with_gt']}")
    if ov["mean_dice"] is not None:
        print(f"  Dice: {ov['mean_dice']:.4f} | IoU: {ov['mean_iou']:.4f} | "
              f"HD95: {ov['mean_hd95']:.2f}px")
    print(f"  Mean area: {ov['mean_total_area_px']}px")
    for sp, sv in summary["per_split"].items():
        line = f"  [{sp}] n={sv['num_images']}"
        if sv["mean_dice"] is not None:
            line += (f" | Dice: {sv['mean_dice']:.4f} | IoU: {sv['mean_iou']:.4f}"
                     f" | HD95: {sv['mean_hd95']:.2f}px")
        print(line)

    print(f"\nIndividual results saved under: {indiv_dir}/{{train,val,test}}/")


if __name__ == "__main__":
    main()
