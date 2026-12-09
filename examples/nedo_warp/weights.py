# SPDX-License-Identifier: Apache-2.0
"""Weights of the NeDO network: a flat float32 file, and a converter from the official checkpoint.

File format ("NEDW" version 1, the one the NeDO web demo uses, optionally gzip-compressed):
a 20-byte little-endian header ``magic 'NEDW', version u32 = 1, count u32, contact scale f32, initial step
scale f32`` followed by ``count`` float32 values: the tensors of ``LAYOUT`` in order, each in PyTorch layout
(``[out, in]``, row-major).

The converter reads a PyTorch ``.pt`` checkpoint without unpickling it (no code of the file is executed and
PyTorch is not needed): it scans the pickle opcodes for the tensor records and reads the raw storages from
the zip archive.

    python -m nedo_warp.weights checkpoint.pt weights.nedw
"""

import gzip
import pickletools
import struct
import sys
import zipfile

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
    ("scale_head.2", (-1, WIDTH)),  # one row per step scale: 3 (world frame) or 1 (isotropic)
)


def layout(scales: int):
    """Names and shapes of the tensors, in file order, for a network with ``scales`` step scales."""
    out = []
    for name, shape in _LAYERS:
        if shape is None:  # layer norm
            out += [(name + ".weight", (WIDTH,)), (name + ".bias", (WIDTH,))]
        else:
            rows = scales if shape[0] < 0 else shape[0]
            out += [(name + ".weight", (rows, shape[1])), (name + ".bias", (rows,))]
    return out


def parameter_count(scales: int) -> int:
    return sum(int(np.prod(shape)) for _, shape in layout(scales))


def load_nedw(path):
    """Read a NEDW version 1 file.

    Returns:
        ``(weights, meta)``: a dict of float32 arrays by tensor name, and
        ``{"contact_scale", "initial_scale", "scales"}``.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a NEDW file")
    version, count, contact_scale, initial_scale = struct.unpack("<IIff", data[4:20])
    if version != 1:
        raise ValueError(f"{path}: NEDW version {version} is not supported (only 1, float32)")
    scales = next((s for s in (3, 1) if parameter_count(s) == count), None)
    if scales is None or len(data) != 20 + 4 * count:
        raise ValueError(f"{path}: unexpected parameter count {count}")
    values = np.frombuffer(data, dtype="<f4", offset=20)
    weights, offset = {}, 0
    for name, shape in layout(scales):
        size = int(np.prod(shape))
        weights[name] = values[offset:offset + size].reshape(shape).astype(np.float32)
        offset += size
    return weights, {"contact_scale": contact_scale, "initial_scale": initial_scale, "scales": scales}


def save_nedw(path, weights, *, contact_scale: float = 1.0, initial_scale: float = 1.0e-4):
    """Write the tensors of ``weights`` (a dict by PyTorch name) as a NEDW version 1 file."""
    scales = int(np.asarray(weights["scale_head.2.bias"]).size)
    parts = []
    for name, shape in layout(scales):
        tensor = np.asarray(weights[name], dtype="<f4")
        if tensor.shape != shape:
            raise ValueError(f"{name}: shape {tensor.shape}, expected {shape}")
        parts.append(tensor.ravel())
    values = np.concatenate(parts)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<IIff", 1, len(values), contact_scale, initial_scale))
        f.write(values.tobytes())


_STORAGE_TYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
                  "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}
_PUT = ("BINPUT", "LONG_BINPUT", "MEMOIZE")
_GET = ("BINGET", "LONG_BINGET")
_INT = ("BININT", "BININT1", "BININT2")
_TEXT = ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8")


def read_checkpoint_tensors(path):
    """Tensors of a PyTorch zip checkpoint by name, read without unpickling.

    Only what the NeDO state dicts need is understood: contiguous tensors stored as
    ``name -> _rebuild_tensor_v2(storage, offset, shape, ...)`` entries of a dict.
    """
    archive = zipfile.ZipFile(path)
    pickle_name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
    root = pickle_name[:-len("data.pkl")]
    ops = list(pickletools.genops(archive.read(pickle_name)))
    memo, tensors, puts = {}, {}, 0
    for i, (op, arg, _) in enumerate(ops):
        if op.name in _PUT:  # remember the strings and globals that later BINGET ops refer to
            index = puts if op.name == "MEMOIZE" else arg
            puts += 1
            previous, value, _ = ops[i - 1]
            if previous.name in _TEXT:
                memo[index] = value
            elif previous.name == "GLOBAL":
                memo[index] = "G:" + value
            continue
        if op.name != "BINPERSID":
            continue
        # The persistent id is the tuple ('storage', <storage type>, '<key>', 'cpu', <numel>) pushed since the last MARK.
        j, items = i - 1, []
        while ops[j][0].name != "MARK":
            o, a, _ = ops[j]
            if o.name in _TEXT:
                items.append(a)
            elif o.name in _GET:
                items.append(memo.get(a))
            elif o.name == "GLOBAL":
                items.append("G:" + a)
            j -= 1
        storage_type = next(s for s in items if isinstance(s, str) and s.startswith("G:")).split()[-1]
        key = next(s for s in items if isinstance(s, str) and s.isdigit())
        # Before the two MARKs: <name push> [put] <rebuild function push> [put].
        k = j - 2
        while ops[k][0].name in _PUT:
            k -= 1
        k -= 1
        while ops[k][0].name in _PUT:
            k -= 1
        name = memo.get(ops[k][1]) if ops[k][0].name in _GET else ops[k][1]
        m = i + 1
        offset = ops[m][1]
        m += 1
        shape = []
        while ops[m][0].name in _INT:
            shape.append(ops[m][1])
            m += 1
        raw = np.frombuffer(archive.read(f"{root}data/{key}"), dtype=_STORAGE_TYPES[storage_type])
        size = int(np.prod(shape)) if shape else 1
        tensors[name] = raw[offset:offset + size].reshape(shape).copy()
    return tensors


def convert_checkpoint(source, target, *, initial_scale: float = 1.0e-4):
    """Convert an official NeDO ``.pt`` checkpoint (a state dict) into a NEDW file."""
    tensors = read_checkpoint_tensors(source)
    scales = int(np.asarray(tensors["scale_head.2.bias"]).size)
    weights = {name: np.asarray(tensors[name], dtype=np.float32) for name, _ in layout(scales)}
    save_nedw(target, weights, initial_scale=initial_scale)
    return weights


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m nedo_warp.weights checkpoint.pt weights.nedw")
    converted = convert_checkpoint(sys.argv[1], sys.argv[2])
    print(f"{sys.argv[2]}: {sum(v.size for v in converted.values())} parameters, "
          f"{converted['scale_head.2.bias'].size} step scale(s)")
