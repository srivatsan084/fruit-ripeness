from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except Exception as exc:
    ort = None
    ONNXRUNTIME_IMPORT_ERROR = exc
else:
    ONNXRUNTIME_IMPORT_ERROR = None

try:
    from .config import CONFIDENCE_THRESHOLD, IMG_SIZE, LABEL_MAP_PATH as CONFIG_LABEL_MAP_PATH, MODEL_DIR as CONFIG_MODEL_DIR
except ImportError:
    from config import CONFIDENCE_THRESHOLD, IMG_SIZE, LABEL_MAP_PATH as CONFIG_LABEL_MAP_PATH, MODEL_DIR as CONFIG_MODEL_DIR

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "ml_models"
FRESHNESS_MODEL_PATH = MODEL_DIR / "freshness_classifier.onnx"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"
IMAGE_NET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_NET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

freshness_session = None
detector_model = None
label_map: dict[str, str] = {}
_last_prediction_key: int | None = None
_last_prediction: dict[str, Any] | None = None
MOCK_PREDICTION = {
    "class_index": 1,
    "class_label": "freshbanana",
    "freshness": "fresh",
    "fruit": "banana",
    "confidence": 0.91,
}


def _as_path(value: Any) -> str:
    return str(Path(value))


def _load_label_map() -> dict[str, str]:
    path = LABEL_MAP_PATH if LABEL_MAP_PATH.exists() else Path(CONFIG_LABEL_MAP_PATH)
    if not path.exists():
        print(f"WARNING: Label map not found at {path}. Using default labels.")
        return {
            "0": "freshapples",
            "1": "freshbanana",
            "2": "freshoranges",
            "3": "rottenapples",
            "4": "rottenbanana",
            "5": "rottenoranges",
        }

    with path.open("r", encoding="utf-8") as file:
        raw_map = json.load(file)

    loaded = {str(index): str(name) for index, name in raw_map.items()}
    if not loaded:
        raise ValueError(f"Label map at {path} is empty")
    return loaded


def load_models() -> None:
    global freshness_session, detector_model, label_map

    try:
        label_map = _load_label_map()
    except Exception as exc:
        print(f"WARNING: Could not load label map: {exc}. Using default labels.")
        label_map = {
            "0": "freshapples",
            "1": "freshbanana",
            "2": "freshoranges",
            "3": "rottenapples",
            "4": "rottenbanana",
            "5": "rottenoranges",
        }

    try:
        if ort is None:
            raise RuntimeError(f"onnxruntime is not available: {ONNXRUNTIME_IMPORT_ERROR}")
        freshness_session = ort.InferenceSession(str(FRESHNESS_MODEL_PATH), providers=["CPUExecutionProvider"])
        detector_model = freshness_session
        print("Freshness model loaded.")
    except Exception as exc:
        print(f"WARNING: Could not load freshness model: {exc}. Using mock.")
        freshness_session = None
        detector_model = None


def _decode_image(image: bytes | bytearray | np.ndarray | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 4:
            array = array[0]
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array[..., :3]).convert("RGB")
    return Image.open(BytesIO(bytes(image))).convert("RGB")


def _preprocess_image(image: bytes | bytearray | np.ndarray | Image.Image) -> np.ndarray:
    pil_image = _decode_image(image)
    pil_image = pil_image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(pil_image).astype(np.float32) / 255.0
    array = (array - IMAGE_NET_MEAN) / IMAGE_NET_STD
    array = np.transpose(array, (2, 0, 1))
    return np.expand_dims(array, axis=0).astype(np.float32)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def _fruit_from_label(label: str) -> str:
    fruit = label.replace("fresh", "").replace("rotten", "")
    if fruit == "apples":
        return "apple"
    if fruit == "oranges":
        return "orange"
    if fruit == "banana":
        return "banana"
    return "unknown"


def _freshness_from_label(label: str) -> str:
    if label.startswith("fresh"):
        return "fresh"
    if label.startswith("rotten"):
        return "rotten"
    return "unknown"


def _prediction_cache_key(image: bytes | bytearray | np.ndarray | Image.Image) -> int:
    if isinstance(image, (bytes, bytearray)):
        return hash(bytes(image))
    if isinstance(image, np.ndarray):
        return hash(image.tobytes())
    return id(image)


def _predict(image: bytes | bytearray | np.ndarray | Image.Image) -> dict[str, Any]:
    global _last_prediction_key, _last_prediction

    if freshness_session is None:
        return MOCK_PREDICTION

    cache_key = _prediction_cache_key(image)
    if _last_prediction_key == cache_key and _last_prediction is not None:
        return _last_prediction

    input_array = _preprocess_image(image)
    input_name = freshness_session.get_inputs()[0].name
    outputs = freshness_session.run(None, {input_name: input_array})
    probs = _softmax(np.asarray(outputs[0][0], dtype=np.float32))
    class_index = int(np.argmax(probs))
    confidence = float(probs[class_index])
    class_label = label_map[str(class_index)]
    print(f"Predicted: {class_label} ({confidence:.2%})")

    prediction = {
        "class_index": class_index,
        "class_label": class_label,
        "freshness": _freshness_from_label(class_label),
        "fruit": _fruit_from_label(class_label),
        "confidence": confidence,
    }
    _last_prediction_key = cache_key
    _last_prediction = prediction
    return prediction


def classify(image: bytes | bytearray | np.ndarray | Image.Image) -> tuple[str, float]:
    if freshness_session is None:
        return MOCK_PREDICTION["freshness"], MOCK_PREDICTION["confidence"]
    prediction = _predict(image)
    return prediction["freshness"], prediction["confidence"]


def detect_fruit(image: bytes | bytearray | np.ndarray | Image.Image) -> str:
    if freshness_session is None:
        return MOCK_PREDICTION["fruit"]
    prediction = _predict(image)
    if prediction["confidence"] < CONFIDENCE_THRESHOLD:
        return "unknown"
    return prediction["fruit"]


def get_model_info() -> dict[str, Any]:
    return {
        "model_dir": _as_path(MODEL_DIR),
        "config_model_dir": _as_path(CONFIG_MODEL_DIR),
        "freshness_model": _as_path(FRESHNESS_MODEL_PATH),
        "label_map": _as_path(LABEL_MAP_PATH),
        "freshness_loaded": freshness_session is not None,
        "detector_loaded": detector_model is not None,
        "freshness_mock": freshness_session is None,
        "detector_mock": detector_model is None,
        "freshness_mock_prediction": MOCK_PREDICTION if freshness_session is None else None,
        "detector_mock_prediction": MOCK_PREDICTION if detector_model is None else None,
        "classes": label_map,
    }
