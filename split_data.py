"""
Splits all jpg+json pairs from a source directory into train/val/test
and copies them into data/2021_images/{train,val,test}/.

Split ratio: 85% train / 10% val / 5% test  (fixed seed for reproducibility)

Usage:
    python split_data.py
    python split_data.py --src 2021_images_label --dst data/2021_images --seed 42
"""

import argparse
import random
import shutil
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src",  default="2021_images_label",
                   help="Source folder containing *.jpg and paired *.json files")
    p.add_argument("--dst",  default="data/2021_images",
                   help="Destination root; train/val/test subdirs are created here")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_ratio", type=float, default=0.85)
    p.add_argument("--val_ratio",   type=float, default=0.10)
    # test gets the remainder (1 - train - val)
    p.add_argument("--move", action="store_true",
                   help="Move files instead of copying (default: copy)")
    return p.parse_args()


def split_indices(n: int, train_r: float, val_r: float, seed: int):
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    t = round(n * train_r)
    v = round(n * val_r)
    return indices[:t], indices[t:t+v], indices[t+v:]


def main():
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)

    if not src.is_dir():
        raise SystemExit(f"Source directory not found: {src}")

    # Collect stems (sorted for determinism before shuffling)
    stems = sorted(p.stem for p in src.glob("*.jpg"))
    if not stems:
        raise SystemExit(f"No .jpg files found in {src}")

    n = len(stems)
    train_idx, val_idx, test_idx = split_indices(n, args.train_ratio, args.val_ratio, args.seed)

    splits = {
        "train": [stems[i] for i in train_idx],
        "val":   [stems[i] for i in val_idx],
        "test":  [stems[i] for i in test_idx],
    }

    print(f"Total images : {n}")
    print(f"  train      : {len(splits['train'])} ({len(splits['train'])/n*100:.1f}%)")
    print(f"  val        : {len(splits['val'])}   ({len(splits['val'])/n*100:.1f}%)")
    print(f"  test       : {len(splits['test'])}   ({len(splits['test'])/n*100:.1f}%)")
    print(f"Seed         : {args.seed}")
    print(f"Action       : {'move' if args.move else 'copy'}")
    print()

    transfer = shutil.move if args.move else shutil.copy2
    img_exts = [".jpg", ".jpeg", ".png"]

    for split_name, split_stems in splits.items():
        out_dir = dst / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        missing_json = 0

        for stem in split_stems:
            # transfer image (first matching extension)
            for ext in img_exts:
                img_file = src / (stem + ext)
                if img_file.exists():
                    transfer(str(img_file), str(out_dir / img_file.name))
                    break

            # transfer paired annotation
            json_file = src / (stem + ".json")
            if json_file.exists():
                transfer(str(json_file), str(out_dir / json_file.name))
            else:
                missing_json += 1

        print(f"[{split_name:5s}] {len(split_stems)} images → {out_dir}"
              + (f"  ({missing_json} without JSON)" if missing_json else ""))

    print("\nDone.")


if __name__ == "__main__":
    main()
