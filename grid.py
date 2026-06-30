"""
Regenerate inference grid images from already-saved individual result PNGs.

Usage:
    python grid.py --result_dir results_full_ckpt
    python grid.py --result_dir results_full_ckpt --splits test --grid_cols 8
    python grid.py --result_dir results_full_ckpt --max_panel_w 640 --grid_cols 6

Reads from:   <result_dir>/individual/{split}/*_result.png
Writes to:    <result_dir>/inference_grid_{split}.png
"""

import argparse
import os
from glob import glob
from math import ceil

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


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


def load_thumbnail(img_path: str, max_panel_w: int) -> np.ndarray:
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    if w > max_panel_w:
        scale = max_panel_w / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build inference grid images from saved individual result PNGs")
    parser.add_argument("--result_dir", type=str, default="results_full_ckpt",
                        help="Root result directory (contains individual/ subfolder)")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Which splits to process (default: all found under individual/)")
    parser.add_argument("--grid_cols", type=int, default=10,
                        help="Number of columns in the grid")
    parser.add_argument("--max_panel_w", type=int, default=1024,
                        help="Max width of each thumbnail panel (px). "
                             "Matches inference.py default of 512*2=1024")
    parser.add_argument("--sort_by", choices=["name", "dice"], default="name",
                        help="Sort panels by filename or by Dice score (requires summary.json)")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="Optional suffix appended to output filename, e.g. '_v2'")
    return parser.parse_args()


def load_dice_map(result_dir: str) -> dict[str, float]:
    """Load per-image Dice scores from summary.json if it exists."""
    import json
    summary_path = os.path.join(result_dir, "summary.json")
    if not os.path.isfile(summary_path):
        return {}
    with open(summary_path) as f:
        data = json.load(f)
    dice_map = {}
    for rec in data.get("per_image", []):
        stem = rec.get("image", "")
        dice = rec.get("dice")
        if stem and dice is not None:
            dice_map[stem] = float(dice)
    return dice_map


def main():
    args = parse_args()
    result_dir = os.path.abspath(args.result_dir)
    indiv_dir  = os.path.join(result_dir, "individual")

    if not os.path.isdir(indiv_dir):
        raise FileNotFoundError(
            f"individual/ subfolder not found under: {result_dir}\n"
            f"Make sure inference.py has already been run.")

    # Discover which splits exist
    available_splits = sorted(
        d for d in os.listdir(indiv_dir)
        if os.path.isdir(os.path.join(indiv_dir, d))
    )
    if not available_splits:
        print("No split subdirectories found. Nothing to do.")
        return

    splits_to_process = args.splits if args.splits else available_splits
    splits_to_process = [s for s in splits_to_process if s in available_splits]
    if not splits_to_process:
        print(f"None of the requested splits {args.splits} found in {indiv_dir}")
        return

    dice_map = load_dice_map(result_dir) if args.sort_by == "dice" else {}

    for split in splits_to_process:
        split_dir = os.path.join(indiv_dir, split)
        png_paths = sorted(glob(os.path.join(split_dir, "*.png")))
        if not png_paths:
            print(f"[{split}] No PNG files found, skipping.")
            continue

        if args.sort_by == "dice" and dice_map:
            def dice_key(p):
                stem = os.path.basename(p).replace("_result.png", "")
                return dice_map.get(stem, -1.0)
            png_paths = sorted(png_paths, key=dice_key, reverse=True)
            print(f"[{split}] Sorted {len(png_paths)} panel(s) by Dice score (desc)")
        else:
            print(f"[{split}] Sorted {len(png_paths)} panel(s) by filename")

        thumbnails = []
        for p in tqdm(png_paths, desc=f"  Loading {split}", leave=False):
            try:
                thumb = load_thumbnail(p, args.max_panel_w)
                thumbnails.append(thumb)
            except Exception as e:
                print(f"  [WARN] Could not load {p}: {e}")

        if not thumbnails:
            print(f"[{split}] No thumbnails loaded, skipping.")
            continue

        print(f"[{split}] Building grid: {len(thumbnails)} panels, "
              f"{args.grid_cols} cols → "
              f"{ceil(len(thumbnails) / args.grid_cols)} rows …")

        grid = build_grid(thumbnails, ncols=args.grid_cols)
        out_name = f"inference_grid_{split}{args.output_suffix}.png"
        out_path = os.path.join(result_dir, out_name)
        Image.fromarray(grid).save(out_path)
        h, w = grid.shape[:2]
        print(f"  Saved: {out_path}  ({w}x{h})")


if __name__ == "__main__":
    main()
