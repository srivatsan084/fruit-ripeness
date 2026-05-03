import argparse
import json
import logging
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "ml_models"
DATASET_SLUG = "fruits-fresh-and-rotten-for-classification"
DATASET_REF = f"datasets/{DATASET_SLUG}"
KAGGLE_DATASET = f"sriramr/fruits-fresh-and-rotten-for-classification"

CLASS_LABELS = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges",
]
LABEL_MAP = {str(index): label for index, label in enumerate(CLASS_LABELS)}

BATCH_SIZE = 32
EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 1e-4
IMG_SIZE = 224
RANDOM_SEED = 42
VAL_SPLIT = 0.2

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _run_with_progress(command: list[str], cwd: Path | None = None) -> None:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip())
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}")


def download_dataset(force: bool = False) -> Path:
    dataset_dir = DATA_DIR / "kaggle" / DATASET_SLUG
    marker = dataset_dir / ".download_complete"
    if marker.exists() and not force:
        logger.info("Using existing Kaggle dataset at %s", dataset_dir)
        return dataset_dir

    dataset_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Kaggle dataset %s into %s", DATASET_REF, dataset_dir)
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(dataset_dir),
        "--unzip",
    ]
    _run_with_progress(command)

    for archive in dataset_dir.glob("*.zip"):
        logger.info("Extracting %s", archive.name)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(dataset_dir)
        archive.unlink()

    marker.write_text("ok\n", encoding="utf-8")
    return dataset_dir


def _contains_classes(path: Path) -> bool:
    return path.exists() and all((path / label).is_dir() for label in CLASS_LABELS)


def _candidate_split_dirs(dataset_dir: Path, names: Iterable[str]) -> Iterable[Path]:
    for name in names:
        yield dataset_dir / name
    for directory in dataset_dir.rglob("*"):
        if directory.is_dir() and directory.name.lower() in names:
            yield directory


def find_dataset_splits(dataset_dir: Path) -> tuple[Path, Path | None, Path | None]:
    train_dir = next((path for path in _candidate_split_dirs(dataset_dir, {"train", "training"}) if _contains_classes(path)), None)
    val_dir = next((path for path in _candidate_split_dirs(dataset_dir, {"val", "valid", "validation"}) if _contains_classes(path)), None)
    test_dir = next((path for path in _candidate_split_dirs(dataset_dir, {"test", "testing"}) if _contains_classes(path)), None)

    if train_dir is None and _contains_classes(dataset_dir):
        train_dir = dataset_dir
    if train_dir is None:
        raise FileNotFoundError(
            "Could not find a Kaggle ImageFolder train split with the expected "
            f"classes: {', '.join(CLASS_LABELS)}"
        )
    return train_dir, val_dir, test_dir


def _validate_class_order(dataset: datasets.ImageFolder) -> None:
    if dataset.classes != CLASS_LABELS:
        raise ValueError(
            "Dataset classes do not match the expected Kaggle label order. "
            f"Expected {CLASS_LABELS}, found {dataset.classes}"
        )


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transforms = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transforms = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transforms, eval_transforms


def build_loaders(dataset_dir: Path, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    train_dir, val_dir, test_dir = find_dataset_splits(dataset_dir)
    train_transforms, eval_transforms = build_transforms()

    if val_dir is None:
        full_train_for_indices = datasets.ImageFolder(train_dir, transform=eval_transforms)
        _validate_class_order(full_train_for_indices)
        indices = np.arange(len(full_train_for_indices))
        rng = np.random.default_rng(RANDOM_SEED)
        rng.shuffle(indices)
        val_size = max(1, int(len(indices) * VAL_SPLIT))
        val_indices = indices[:val_size].tolist()
        train_indices = indices[val_size:].tolist()
        train_dataset = Subset(datasets.ImageFolder(train_dir, transform=train_transforms), train_indices)
        val_dataset = Subset(datasets.ImageFolder(train_dir, transform=eval_transforms), val_indices)
    else:
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
        val_dataset = datasets.ImageFolder(val_dir, transform=eval_transforms)
        _validate_class_order(train_dataset)
        _validate_class_order(val_dataset)

    test_dataset = None
    if test_dir is not None:
        test_dataset = datasets.ImageFolder(test_dir, transform=eval_transforms)
        _validate_class_order(test_dataset)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2) if test_dataset else None
    return train_loader, val_loader, test_loader


def build_model() -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_LABELS))
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_model(train_loader: DataLoader, val_loader: DataLoader, epochs: int, patience: int) -> nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_epoch = 0
    best_path = MODEL_DIR / "freshness_classifier_best.pt"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        logger.info(
            "Epoch %s/%s train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)
        elif epoch - best_epoch >= patience:
            logger.info("Early stopping at epoch %s; best epoch was %s", epoch, best_epoch)
            break

    model.load_state_dict(torch.load(best_path, map_location=device))
    return model.to("cpu").eval()


def evaluate_model(model: nn.Module, test_loader: DataLoader | None) -> None:
    if test_loader is None:
        logger.info("No test split found; skipping test evaluation")
        return

    y_true: list[int] = []
    y_pred: list[int] = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(outputs.argmax(dim=1).numpy().tolist())

    report = classification_report(y_true, y_pred, target_names=CLASS_LABELS, output_dict=True)
    report_path = MODEL_DIR / "freshness_evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    logger.info("Saved evaluation report to %s", report_path)


def export_onnx(model: nn.Module) -> Path:
    output_path = MODEL_DIR / "freshness_classifier.onnx"
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    if not output_path.exists():
        raise FileNotFoundError(f"ONNX export failed; {output_path} does not exist")
    logger.info("Exported ONNX model to %s", output_path)
    return output_path


def export_label_map() -> Path:
    label_map_path = MODEL_DIR / "label_map.json"
    with label_map_path.open("w", encoding="utf-8") as file:
        json.dump(LABEL_MAP, file, indent=2)
        file.write("\n")
    logger.info("Exported label map to %s", label_map_path)
    return label_map_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Kaggle fruit freshness classifier")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Training batch size")
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE, help="Early stopping patience")
    parser.add_argument("--dataset-dir", type=Path, help="Use an already downloaded Kaggle dataset directory")
    parser.add_argument("--force-download", action="store_true", help="Download the Kaggle dataset again")
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    started = time.time()

    dataset_dir = args.dataset_dir or download_dataset(force=args.force_download)
    train_loader, val_loader, test_loader = build_loaders(dataset_dir, args.batch_size)
    model = train_model(train_loader, val_loader, args.epochs, args.patience)
    evaluate_model(model, test_loader)
    export_onnx(model)
    export_label_map()
    logger.info("Training completed in %.2fs", time.time() - started)


if __name__ == "__main__":
    main()
