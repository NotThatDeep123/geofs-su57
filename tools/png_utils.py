"""Minimal pure-Python PNG encoder backed by NumPy + zlib."""
import struct
import zlib
import numpy as np


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(image: np.ndarray) -> bytes:
    """Encode an HxWx3 (RGB) or HxWx4 (RGBA) uint8 array to PNG bytes."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 array, got {arr.shape}")
    h, w, c = arr.shape
    color_type = 2 if c == 3 else 6  # RGB or RGBA
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)

    # Prepend filter byte 0 to each scanline
    raw = np.empty((h, w * c + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * c)
    idat = zlib.compress(raw.tobytes(), level=6)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def save_png(path: str, image: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(encode_png(image))
