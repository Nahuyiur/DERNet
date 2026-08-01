"""PIL-related utilities.

Some remote-sensing datasets (e.g., DOTA) contain extremely large images.
Pillow (PIL) has a safety limit (MAX_IMAGE_PIXELS) that may raise
DecompressionBombWarning/Error during training-time augmentations that
perform crops before resize.

This module provides a small, explicit hook to configure that limit.
"""

from __future__ import annotations

from typing import Optional, Union


def _parse_max_image_pixels(value: Union[str, int, None]) -> Optional[int]:
    if value is None:
        return None

    if isinstance(value, int):
        return value

    text = str(value).strip().lower()
    if text in {"none", "null", "disable", "disabled"}:
        return None
    if text == "":
        return None

    # Accept floats or scientific notation, but convert to int.
    return int(float(text))


def configure_pil_max_image_pixels(value: Union[str, int, None], *, default: int = 500_000_000) -> None:
    """Configure PIL.Image.MAX_IMAGE_PIXELS.

    Args:
        value: One of:
            - int: set MAX_IMAGE_PIXELS to this value
            - str: parse to int; or "none" to disable
            - None: set to default
        default: Used when value is None. Set large enough for very large imagery.
    """

    try:
        import PIL.Image
    except Exception:
        return

    parsed = _parse_max_image_pixels(value)
    if parsed is None and value is None:
        parsed = default

    PIL.Image.MAX_IMAGE_PIXELS = parsed
