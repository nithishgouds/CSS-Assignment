"""
Part 2 - Conventional Augmentation + Dataset Split [5 Marks]

Applies horizontal flip, brightness jitter, rotation (+/-15 deg), and
Gaussian noise to build Class A and Class B up to a minimum of 500 images
each, then splits each class 80/10/10 into train/val/test.

IMPORTANT: point --classA_dirs / --classB_dirs at your GENERATED pool
(front-facing diffusion output + the angle-warped set from Part 1b), not
just the single original seed photo. Augmenting a large, already-diverse
base pool means each augmented image inherits different lighting/pose to
begin with; augmenting one photo 500 times produces highly correlated
near-duplicates and risks the classifier memorizing that one image
instead of learning the person's face.

    pip install opencv-python numpy pillow

Usage:
    # Both classes ready:
    python part2_augment_and_split.py \
        --classA_dirs classA_gen classA_angled \
        --classB_dirs classB_gen classB_angled \
        --out_dir dataset --target 500 --val_frac 0.1 --test_frac 0.1

    # Only Class A ready so far -- just omit --classB_dirs:
    python part2_augment_and_split.py \
        --classA_dirs classA_gen \
        --out_dir dataset --target 500 --val_frac 0.1 --test_frac 0.1
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg"}

# Parameter ranges per the assignment spec.
ROTATION_MAX_DEG = 15.0
BRIGHTNESS_RANGE = (0.7, 1.3)   # multiplicative factor
NOISE_SIGMA_RANGE = (5.0, 18.0)  # on 0-255 scale


def list_images(dirs):
    paths = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            print(f"WARNING: input dir {d} does not exist, skipping")
            continue
        paths.extend(sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS))
    return paths


def horizontal_flip(img, rng):
    return cv2.flip(img, 1), {}


def brightness_jitter(img, rng):
    factor = rng.uniform(*BRIGHTNESS_RANGE)
    out = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return out, {"brightness_factor": round(factor, 3)}


def rotate(img, rng):
    angle = rng.uniform(-ROTATION_MAX_DEG, ROTATION_MAX_DEG)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return out, {"rotation_deg": round(angle, 2)}


def gaussian_noise(img, rng):
    sigma = rng.uniform(*NOISE_SIGMA_RANGE)
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out, {"noise_sigma": round(float(sigma), 2)}


AUGMENTATIONS = {
    "flip": horizontal_flip,
    "brightness": brightness_jitter,
    "rotation": rotate,
    "noise": gaussian_noise,
}


def apply_random_augmentation(img, py_rng, np_rng):
    """Randomly selects 1-4 of the augmentations (at least one, so every
    output actually differs from its source) and applies them in a fixed,
    sensible order: geometric transforms before pixel-level ones."""
    names = list(AUGMENTATIONS.keys())
    k = py_rng.randint(1, len(names))
    chosen = py_rng.sample(names, k)
    order = ["flip", "rotation", "brightness", "noise"]
    chosen = [n for n in order if n in chosen]

    applied = {}
    out = img
    for name in chosen:
        fn = AUGMENTATIONS[name]
        rng_arg = np_rng if name in ("noise",) else py_rng
        out, params = fn(out, rng_arg)
        if params:
            applied[name] = params
        else:
            applied[name] = True
    return out, applied


def build_class_pool(label, base_images, target, out_dir, py_rng, np_rng, manifest_writer):
    """Copies base images into out_dir, then generates augmented images
    (sampled from the full base pool, not just the original seed) until
    the class reaches `target` total images. Returns list of final image
    paths for this class."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final_paths = []

    for i, src_path in enumerate(base_images):
        dst_name = f"{label}_base_{i:04d}{src_path.suffix.lower()}"
        dst_path = out_dir / dst_name
        shutil.copy(src_path, dst_path)
        final_paths.append(dst_path)
        manifest_writer.writerow([dst_name, "original", str(src_path.name), ""])

    needed = target - len(final_paths)
    if needed <= 0:
        print(f"  {label}: base pool already has {len(final_paths)} images "
              f">= target {target}; no augmentation needed (trimming not applied, "
              f"consider raising --target if you want fewer).")
        return final_paths

    print(f"  {label}: {len(final_paths)} base images, generating {needed} augmented images "
          f"sampled from the base pool...")

    for i in range(needed):
        src_path = py_rng.choice(base_images)
        img = cv2.imread(str(src_path))
        if img is None:
            continue
        aug_img, applied = apply_random_augmentation(img, py_rng, np_rng)
        dst_name = f"{label}_aug_{i:04d}.png"
        dst_path = out_dir / dst_name
        cv2.imwrite(str(dst_path), aug_img)
        final_paths.append(dst_path)
        manifest_writer.writerow([dst_name, "augmented", str(src_path.name), str(applied)])

    return final_paths


def split_and_move(label, image_paths, out_root, val_frac, test_frac, py_rng):
    """80/10/10 (or whatever fractions given) split, moved into
    out_root/{train,val,test}/{label}/."""
    paths = list(image_paths)
    py_rng.shuffle(paths)

    n = len(paths)
    n_val = int(round(n * val_frac))
    n_test = int(round(n * test_frac))
    n_train = n - n_val - n_test

    splits = {
        "train": paths[:n_train],
        "val": paths[n_train:n_train + n_val],
        "test": paths[n_train + n_val:],
    }

    for split_name, split_paths in splits.items():
        split_dir = out_root / split_name / label
        split_dir.mkdir(parents=True, exist_ok=True)
        for p in split_paths:
            shutil.move(str(p), str(split_dir / p.name))

    print(f"  {label}: {n_train} train / {n_val} val / {n_test} test "
          f"({n} total)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classA_dirs", nargs="+", required=True,
                     help="one or more folders of Class A source images (generated + angled)")
    ap.add_argument("--classB_dirs", nargs="+", default=None,
                     help="one or more folders of Class B source images (generated + angled). "
                          "Omit this if you only have Class A ready yet -- the script will "
                          "process Class A alone.")
    ap.add_argument("--out_dir", required=True, help="output dataset root")
    ap.add_argument("--target", type=int, default=500, help="target images per class before split")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    py_rng = random.Random(args.seed)
    np_rng = np.random.RandomState(args.seed)

    out_root = Path(args.out_dir)
    staging = out_root / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "augmentation_manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "type", "source_image", "augmentations_applied"])

        class_configs = [("classA", args.classA_dirs)]
        if args.classB_dirs:
            class_configs.append(("classB", args.classB_dirs))
        else:
            print("No --classB_dirs given -- processing Class A only.\n")
        all_class_paths = {}

        for label, dirs in class_configs:
            base_images = list_images(dirs)
            if not base_images:
                raise SystemExit(f"No images found for {label} in {dirs}")
            print(f"{label}: found {len(base_images)} base images across {dirs}")
            class_staging_dir = staging / label
            final_paths = build_class_pool(label, base_images, args.target,
                                            class_staging_dir, py_rng, np_rng, writer)
            all_class_paths[label] = final_paths

    print("\nSplitting into train/val/test...")
    for label, paths in all_class_paths.items():
        split_and_move(label, paths, out_root, args.val_frac, args.test_frac, py_rng)

    shutil.rmtree(staging, ignore_errors=True)
    print(f"\nDone. Dataset written to {out_root} (train/val/test subfolders per class).")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()