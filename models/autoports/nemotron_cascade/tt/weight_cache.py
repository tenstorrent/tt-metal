# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Atomic, versioned local storage for the immutable TP4 expert matrices."""

import hashlib
import json
import os
import shutil
import stat
import tempfile
from functools import lru_cache
from pathlib import Path

# Increment for any change to the expert order, padding or physical layout.
PACK_VERSION = "experts-130x480-v1"
DEFAULT_ROOT = "/tmp/cascade-reference/weights"


def _stamp(path):
    s = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid():
        raise OSError("Expected a private regular weight archive")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


@lru_cache(maxsize=1)
def _stack():
    # Include the exact prepatched base. Also detect a local rebuild with
    # a changed TensorBin schema without invalidating for every kernel edit.
    spec = json.loads((Path(__file__).parent.parent / "run_spec.json").read_bytes())["stack"]
    tensor = Path(os.environ["TT_METAL_HOME"]) / "ttnn/core/tensor"
    digest = hashlib.sha256()
    for p in [tensor / "serialization.cpp", *sorted((tensor / "flatbuffer").glob("*.fbs"))]:
        digest.update(p.read_bytes())
    return spec["tt_metal"], spec["tt_metal_base"], digest.hexdigest()


def _identity(snapshot):
    index = (snapshot / "model.safetensors.index.json").read_bytes()
    signature = {
        "stack": _stack(),
        "snapshot": snapshot.name,
        "index": hashlib.sha256(index).hexdigest(),
        "mesh": [1, 4],
        "layout": PACK_VERSION,
        "sources": [],
    }
    for name in sorted(set(json.loads(index)["weight_map"].values())):
        source = (snapshot / name).stat()
        signature["sources"].append(
            [name, source.st_dev, source.st_ino, source.st_size, source.st_mtime_ns, source.st_ctime_ns]
        )
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def _location(root, snapshot, index, kind, dtype):
    # Every directory in the mutable namespace belongs to this user.
    location = Path(root)
    location.mkdir(mode=0o700, parents=True, exist_ok=True)
    family = location / _identity(snapshot)
    for folder in (location, family):
        folder.mkdir(mode=0o700, exist_ok=True)
        info = folder.stat(follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise OSError("Unsafe weight-cache directory")
    return family / f"{index:02d}-{kind}-{dtype}"


def _read(entry):
    path = entry / "weights.tensorbin"
    if entry.is_symlink() or (entry / "stamp.json").is_symlink():
        raise OSError("Unexpected symbolic link in weight cache")
    expected = json.loads((entry / "stamp.json").read_bytes())
    if expected != [entry.parent.name, entry.name, _stamp(path)]:
        raise OSError("Weight cache entry changed after publication")
    return path


def _publish(entry, host):
    import ttnn

    # One layer matrix fits in 1.35 GB. Leave local space for trace logs
    # and the serialized model tests even if the disk starts filling up.
    if shutil.disk_usage(entry.parent).free < 12 * (1 << 30):
        raise OSError("Insufficient free disk for another weight archive")
    with tempfile.TemporaryDirectory(dir=entry.parent, prefix=".packing-") as temp:
        work = Path(temp) / "entry"
        work.mkdir(mode=0o700)
        path = work / "weights.tensorbin"
        ttnn.dump_tensor(path, host, mode=ttnn.DumpTensorMode.LOCAL)
        path.chmod(0o400)
        with path.open("rb") as f:
            os.fsync(f.fileno())
        with (work / "stamp.json").open("x") as manifest:
            json.dump([entry.parent.name, entry.name, _stamp(path)], manifest)
            manifest.flush()
            os.fsync(manifest.fileno())
        # Readers see both complete files at once. A simultaneous publisher
        # cannot overwrite a non-empty directory.
        work.rename(entry)


def expert(mesh, snapshot, index, kind, dtype, build):
    import ttnn

    root = os.getenv("CASCADE_WEIGHT_CACHE", DEFAULT_ROOT)
    entry = None
    if root and root != "0":
        try:
            entry = _location(root, snapshot, index, kind, "bfp8_b" if dtype == ttnn.bfloat8_b else "bf16")
            if entry.exists():
                path = _read(entry)
                host = ttnn.load_tensor(path)
                dims = (480, 2688) if kind.startswith("down") else (2688, 480)
                if host.dtype != dtype or tuple(host.shape)[-2:] != dims:
                    raise OSError("Weight cache tensor type or shape mismatch")
                return ttnn.to_device(host, mesh)
        except (OSError, ValueError) as error:
            print(f"Cascade skips expert cache layer={index} {kind} ({error})", flush=True)
            entry = None
    data = build()
    if dtype == ttnn.bfloat8_b:
        data = data.float()
    host = ttnn.from_torch(
        data.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
    )
    del data
    if entry is not None:
        try:
            _publish(entry, host)
            print(f"Cascade packed {entry.name}", flush=True)
        except OSError as error:
            print(f"Cascade skips expert cache write ({error})", flush=True)
    return ttnn.to_device(host, mesh)
