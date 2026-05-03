import os
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "sriramr/fruits-fresh-and-rotten-for-classification"
EXPECTED_CLASSES = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_kaggle_token() -> None:
    kaggle_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_path):
        print("kaggle.json not found.")
        print("Please:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Scroll to API section")
        print("  3. Click 'Create New Token'")
        print("  4. It downloads kaggle.json to your Downloads folder")
        input("Press Enter once you have downloaded kaggle.json...")

    if os.path.exists(kaggle_path):
        return

    downloads = os.path.expanduser("~/Downloads/kaggle.json")
    if os.path.exists(downloads):
        os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
        shutil.copy(downloads, kaggle_path)
        os.chmod(kaggle_path, 0o600)
        print("kaggle.json moved successfully.")
    else:
        print("Could not find kaggle.json in Downloads. Please move it manually to ~/.kaggle/kaggle.json")
        sys.exit(1)


def download_dataset(project_root: Path) -> None:
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        DATASET,
        "-p",
        str(data_dir),
        "--unzip",
    ]
    print("Downloading Kaggle dataset...")
    subprocess.run(command, check=True)


def find_dataset_dir(data_dir: Path) -> Path | None:
    direct = data_dir / "fruits-fresh-and-rotten-for-classification"
    if direct.exists():
        return direct

    for candidate in [data_dir, *data_dir.rglob("*")]:
        if candidate.is_dir() and all((candidate / class_name).is_dir() for class_name in EXPECTED_CLASSES):
            return candidate
    return None


def count_images(dataset_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for class_name in EXPECTED_CLASSES:
        class_dir = dataset_dir / class_name
        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def verify_download(project_root: Path) -> None:
    data_dir = project_root / "data"
    dataset_dir = find_dataset_dir(data_dir)
    expected_dir = data_dir / "fruits-fresh-and-rotten-for-classification"

    if dataset_dir is None:
        print(f"Dataset folder not found. Expected {expected_dir}")
        sys.exit(1)

    if dataset_dir != expected_dir and not expected_dir.exists():
        try:
            shutil.copytree(dataset_dir, expected_dir)
            dataset_dir = expected_dir
        except Exception:
            pass

    counts = count_images(dataset_dir)
    total = sum(counts.values())
    print(f"Dataset ready. Found {total} images across 6 classes:")
    for class_name in EXPECTED_CLASSES:
        print(f"  - {class_name}: {counts[class_name]} images")


def ask_to_train(project_root: Path) -> None:
    answer = input("Start training now? This takes 20-40 mins on CPU. (y/n): ")
    if answer.lower() == "y":
        subprocess.run([sys.executable, "ml_models/train.py"], cwd=project_root, check=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    ensure_kaggle_token()
    download_dataset(project_root)
    verify_download(project_root)
    ask_to_train(project_root)


if __name__ == "__main__":
    main()
