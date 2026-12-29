# SPDX-License-Identifier: Apache-2.0
"""Weights of the NeDO network, from a flat float32 file.

File format ("NEDW" version 1, the one the NeDO web demo uses, optionally gzip-compressed):
a 20-byte little-endian header ``magic 'NEDW', version u32 = 1, count u32, contact scale f32, initial step
scale f32`` followed by ``count`` float32 values: the tensors of `_LAYERS` in order, the weight and the
bias of each, in PyTorch layout (``[out, in]``, row-major).
"""

import gzip
import hashlib
import math
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

WIDTH = 96
INPUTS = 9
MAGIC = b"NEDW"

_LAYERS = (
    ("input_encoder.0", (WIDTH, INPUTS)),
    ("input_encoder.2", (WIDTH, WIDTH)),
    ("blocks.0.norm1", None),
    ("blocks.0.projection", (WIDTH, WIDTH)),
    ("blocks.0.norm2", None),
    ("blocks.0.mlp.0", (4 * WIDTH, WIDTH)),
    ("blocks.0.mlp.2", (WIDTH, 4 * WIDTH)),
    ("output_norm", None),
    ("direction_head.0", (WIDTH, WIDTH)),
    ("direction_head.2", (3, WIDTH)),
    ("scale_head.0", (WIDTH, WIDTH)),
    ("scale_head.2", (3, WIDTH)),  # one row per step scale, along the axes of the world
)


RELEASE_NAME = "nedo_2026-12-05.nedw"
RELEASE_SHA256 = "b8c72bf567d5dcda1cb25fb1a6778bada681889ed89a7e5a4b9cb7fe77a3569b"
RELEASE_URL = "https://raw.githubusercontent.com/astefanutti/shaderbang/main/weights/" + RELEASE_NAME


def release_weights() -> Path:
    """Path of the converted release checkpoint: the one of a clone of the repository, or a copy downloaded once
    into the user's cache. The package does not contain it: see weights/README.md for its terms of use."""
    clone = Path(__file__).resolve().parents[3] / "weights" / RELEASE_NAME
    if clone.is_file():
        return clone
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "shaderbang" / RELEASE_NAME
    if cache.is_file() and hashlib.sha256(cache.read_bytes()).hexdigest() == RELEASE_SHA256:
        return cache
    print(f"Downloading the NeDO network's weights (research use only) from {RELEASE_URL}")
    with urllib.request.urlopen(RELEASE_URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != RELEASE_SHA256:
        raise RuntimeError(f"{RELEASE_URL} is not the file expected (SHA-256 {RELEASE_SHA256})")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as file:  # whole or not at all
        file.write(data)
    os.replace(file.name, cache)
    return cache


def load_nedw(path):
    """The tensors of a NEDW version 1 file: float32 arrays by name."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a NEDW file")
    version, count = struct.unpack("<II", data[4:12])  # the two scales that follow are not used
    if version != 1:
        raise ValueError(f"{path}: NEDW version {version} is not supported (only 1, float32)")
    shapes = {}
    for name, shape in _LAYERS:  # None: a layer norm
        shapes[name + ".weight"], shapes[name + ".bias"] = shape or (WIDTH,), (shape or (WIDTH,))[:1]
    if count != sum(math.prod(shape) for shape in shapes.values()) or len(data) != 20 + 4 * count:
        raise ValueError(f"{path}: unexpected parameter count {count}")
    values = np.frombuffer(data, dtype="<f4", offset=20)
    weights, offset = {}, 0
    for name, shape in shapes.items():
        size = math.prod(shape)
        weights[name] = values[offset:offset + size].reshape(shape).astype(np.float32)
        offset += size
    return weights
