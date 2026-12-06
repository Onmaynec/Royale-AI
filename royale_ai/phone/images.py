"""Ограничения входных изображений до передачи декодеру OpenCV."""
from __future__ import annotations

from io import BytesIO

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000


def decode_image(raw: bytes):
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Недопустимый размер файла изображения.")
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(raw)) as header:
            width, height = header.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Изображение превышает ограничение разрешения.")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать заголовок изображения.") from exc
    import cv2
    import numpy as np
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Не удалось декодировать изображение.")
    return frame
