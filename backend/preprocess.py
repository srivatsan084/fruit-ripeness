"""Image validation and preprocessing utilities for fruit ripeness inference."""

from io import BytesIO
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image

try:
    from .config import ALLOWED_EXTENSIONS, IMG_SIZE as CONFIG_IMG_SIZE
except ImportError:
    from config import ALLOWED_EXTENSIONS, IMG_SIZE as CONFIG_IMG_SIZE

IMG_SIZE = CONFIG_IMG_SIZE or 224
CHANNELS = 3
NORM_FACTOR = 255.0
MAX_FILE_SIZE_MB = 5
JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG"

logger = logging.getLogger(__name__)


def validate_image(image_bytes: bytes) -> bool:
    """Validate image size and signature.

    Args:
        image_bytes: Raw uploaded image bytes.

    Returns:
        True when the file is a valid JPEG or PNG under the size limit.

    Raises:
        HTTPException: If the image is too large or has an invalid format.
    """
    if len(image_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image exceeds 5 MB limit")

    is_jpeg = image_bytes.startswith(JPEG_SIGNATURE)
    is_png = image_bytes.startswith(PNG_SIGNATURE)
    if not (is_jpeg or is_png):
        raise HTTPException(status_code=400, detail="Invalid image format")

    return True


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw bytes into an RGB image array.

    Args:
        image_bytes: Raw JPEG or PNG bytes.

    Returns:
        RGB image array with shape (height, width, 3).

    Raises:
        ValueError: If OpenCV and Pillow cannot decode the bytes.
    """
    buffer = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    try:
        pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return np.asarray(pil_image)
    except Exception as exc:
        raise ValueError("Could not decode image") from exc


def resize_image(image_array: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize an RGB image to a square target.

    Args:
        image_array: RGB image array.
        size: Target width and height.

    Returns:
        Resized RGB image array with shape (size, size, 3).

    Raises:
        cv2.error: If OpenCV cannot resize the input.
    """
    return cv2.resize(image_array, (size, size), interpolation=cv2.INTER_AREA)


def normalize_image(image_array: np.ndarray) -> np.ndarray:
    """Normalize an image array for model inference.

    Args:
        image_array: RGB image array with integer pixel values.

    Returns:
        Float32 image array clipped to range [0.0, 1.0].

    Raises:
        ValueError: If conversion to float32 fails.
    """
    normalized = image_array.astype(np.float32) / NORM_FACTOR
    return np.clip(normalized, 0.0, 1.0)


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Validate, decode, resize, normalize, and batch an uploaded image.

    Args:
        image_bytes: Raw uploaded image bytes.

    Returns:
        Float32 numpy array with shape (1, 224, 224, 3).

    Raises:
        HTTPException: With status 422 when preprocessing fails.
    """
    try:
        logger.debug("Validating image")
        validate_image(image_bytes)
        logger.debug("Decoding image")
        image = decode_image(image_bytes)
        logger.debug("Resizing image to %s", IMG_SIZE)
        image = resize_image(image, IMG_SIZE)
        logger.debug("Normalizing image")
        image = normalize_image(image)
        return np.expand_dims(image, axis=0)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Image preprocessing failed")
        raise HTTPException(status_code=422, detail=f"Image preprocessing failed: {exc}") from exc


def get_image_info(image_bytes: bytes) -> dict:
    """Return basic image metadata for debugging.

    Args:
        image_bytes: Raw uploaded image bytes.

    Returns:
        Dict with size_kb, width, height, and channels.

    Raises:
        ValueError: If the image cannot be decoded.
    """
    image = decode_image(image_bytes)
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == CHANNELS else 1
    return {
        "size_kb": round(len(image_bytes) / 1024, 2),
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
    }


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Backward-compatible alias for preprocess().

    Args:
        image_bytes: Raw uploaded image bytes.

    Returns:
        Float32 numpy array with shape (1, 224, 224, 3).

    Raises:
        HTTPException: If validation or preprocessing fails.
    """
    return preprocess(image_bytes)
