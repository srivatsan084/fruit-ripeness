import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image
import requests
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1] / "backend"))
from config import CLASS_NAMES, DATA_DIR, IMG_SIZE

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
AUGMENTED_DIR = DATA_DIR / "augmented"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def setup_directories() -> None:
    """Create raw, augmented, and processed split directories.

    Args:
        None.

    Returns:
        None.

    Raises:
        OSError: If a directory cannot be created.
    """
    for directory in (RAW_DIR, AUGMENTED_DIR, PROCESSED_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        logger.info("Created directory: %s", directory)
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            path = PROCESSED_DIR / split / class_name
            path.mkdir(parents=True, exist_ok=True)
            logger.info("Created directory: %s", path)


def validate_image_file(filepath: Path) -> bool:
    """Validate image extension and integrity with Pillow.

    Args:
        filepath: Candidate image path.

    Returns:
        True when the image is usable, otherwise False.

    Raises:
        None.
    """
    if filepath.suffix.lower() not in IMAGE_EXTENSIONS:
        logger.warning("Rejected %s: unsupported extension", filepath)
        return False
    try:
        with Image.open(filepath) as image:
            image.verify()
        return True
    except Exception as exc:
        logger.warning("Rejected %s: corrupt image: %s", filepath, exc)
        return False


def _class_for_path(filepath: Path) -> str | None:
    for part in reversed(filepath.parts):
        if part in CLASS_NAMES:
            return part
    logger.warning("Rejected %s: no class folder in path", filepath)
    return None


def clean_dataset(source_dir: Path) -> dict:
    """Clean and resize valid images into RAW_DIR/class_name.

    Args:
        source_dir: Root folder containing class-subfolder images.

    Returns:
        Dict with total, valid, and rejected counts.

    Raises:
        FileNotFoundError: If source_dir does not exist.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    files = [path for path in source_dir.rglob("*") if path.is_file()]
    total_valid = total_rejected = 0
    for filepath in tqdm(files, desc="Cleaning images"):
        class_name = _class_for_path(filepath)
        if not class_name or not validate_image_file(filepath):
            total_rejected += 1
            continue
        image = cv2.imread(str(filepath))
        if image is None:
            logger.warning("Rejected %s: OpenCV decode failed", filepath)
            total_rejected += 1
            continue
        resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        target_dir = RAW_DIR / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target_dir / filepath.name), resized)
        total_valid += 1
    stats = {"total": len(files), "valid": total_valid, "rejected": total_rejected}
    logger.info("Clean summary: %s", stats)
    return stats


def augment_image(image_array: np.ndarray) -> List[np.ndarray]:
    """Generate seven deterministic augmentations for one image.

    Args:
        image_array: Source image array.

    Returns:
        List of seven augmented image arrays.

    Raises:
        cv2.error: If OpenCV augmentation fails.
    """
    height, width = image_array.shape[:2]
    center = (width // 2, height // 2)
    rot_pos = cv2.getRotationMatrix2D(center, 15, 1.0)
    rot_neg = cv2.getRotationMatrix2D(center, -15, 1.0)
    return [
        cv2.flip(image_array, 1),
        cv2.flip(image_array, 0),
        cv2.warpAffine(image_array, rot_pos, (width, height)),
        cv2.warpAffine(image_array, rot_neg, (width, height)),
        cv2.convertScaleAbs(image_array, alpha=1.0, beta=30),
        cv2.convertScaleAbs(image_array, alpha=1.0, beta=-30),
        cv2.GaussianBlur(image_array, (5, 5), 0),
    ]


def augment_dataset() -> int:
    """Augment every cleaned image from RAW_DIR.

    Args:
        None.

    Returns:
        Total number of augmented images written.

    Raises:
        None.
    """
    total = 0
    for class_dir in tqdm([path for path in RAW_DIR.iterdir() if path.is_dir()], desc="Augmenting classes"):
        count = 0
        target_dir = AUGMENTED_DIR / class_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for filepath in tqdm(list(class_dir.glob("*")), desc=f"Augmenting {class_dir.name}", leave=False):
            image = cv2.imread(str(filepath))
            if image is None:
                logger.warning("Skipping unreadable image: %s", filepath)
                continue
            for index, augmented in enumerate(augment_image(image)):
                cv2.imwrite(str(target_dir / f"{filepath.stem}_aug_{index}.jpg"), augmented)
                count += 1
        logger.info("Generated %s augmented images for %s", count, class_dir.name)
        total += count
    return total


def split_dataset(train: float = 0.7, val: float = 0.15, test: float = 0.15) -> dict:
    """Split raw and augmented images into train, val, and test folders.

    Args:
        train: Training split ratio.
        val: Validation split ratio.
        test: Test split ratio.

    Returns:
        Dict with total image counts for each split.

    Raises:
        ValueError: If split ratios or class counts are invalid.
    """
    if round(train + val + test, 6) != 1.0:
        raise ValueError("Split ratios must sum to 1.0")
    samples = []
    for root in (RAW_DIR, AUGMENTED_DIR):
        for class_name in CLASS_NAMES:
            samples.extend((path, class_name) for path in (root / class_name).glob("*") if path.is_file())
    paths, labels = zip(*samples) if samples else ([], [])
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, train_size=train, stratify=labels, random_state=42
    )
    val_ratio = val / (val + test)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, train_size=val_ratio, stratify=temp_labels, random_state=42
    )
    splits = {"train": (train_paths, train_labels), "val": (val_paths, val_labels), "test": (test_paths, test_labels)}
    summary = {split: {class_name: 0 for class_name in CLASS_NAMES} for split in splits}
    for split, (split_paths, split_labels) in splits.items():
        for source, class_name in tqdm(list(zip(split_paths, split_labels)), desc=f"Copying {split}"):
            target = PROCESSED_DIR / split / class_name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            summary[split][class_name] += 1
    with (PROCESSED_DIR / "split_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    logger.info("Split summary: %s", summary)
    return {split: sum(counts.values()) for split, counts in summary.items()}


def run_pipeline(source_dir: Path, skip_augment: bool = False, split_ratio: tuple[float, float, float] = (0.7, 0.15, 0.15)) -> bool:
    """Run directory setup, cleaning, augmentation, and dataset splitting.

    Args:
        source_dir: Folder containing raw class-subfolder images.
        skip_augment: Whether to skip augmentation.
        split_ratio: Train, validation, and test ratio tuple.

    Returns:
        True on success, False on failure.

    Raises:
        None.
    """
    started = time.time()
    summary = []
    try:
        setup_directories()
        clean_stats = clean_dataset(source_dir)
        summary.append(("clean", clean_stats["total"], clean_stats["valid"], "ok"))
        augmented = 0 if skip_augment else augment_dataset()
        summary.append(("augment", clean_stats["valid"], augmented, "skipped" if skip_augment else "ok"))
        split_stats = split_dataset(*split_ratio)
        summary.append(("split", clean_stats["valid"] + augmented, sum(split_stats.values()), "ok"))
        logger.info("Pipeline completed in %.2fs", time.time() - started)
        print("Step | Input count | Output count | Status")
        for step, input_count, output_count, status in summary:
            print(f"{step} | {input_count} | {output_count} | {status}")
        return True
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted")
        return False
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare fruit ripeness training data")
    parser.add_argument("--source", required=True, type=Path, help="Path to raw downloaded images")
    parser.add_argument("--skip-augment", action="store_true", help="Skip augmentation")
    parser.add_argument("--split-ratio", nargs=3, type=float, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    args = parser.parse_args()
    run_pipeline(args.source, args.skip_augment, tuple(args.split_ratio))
