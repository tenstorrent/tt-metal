# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Engram rows as bfloat8_b TILE bytes straight from the table's 8-bit bytes: integer operations only, no float.

A table value is an e4m3 byte times its group's e8m0 power of two (32 values a scale). bfloat8_b (tt-metal
blockfloat_common.cpp convert_u32_to_bfp, round to nearest even) keeps, per 16 consecutive values of a row, the
largest fp32 exponent and per value a sign + 7-bit magnitude: the value's 24-bit significand shifted down by its
exponent's gap to the shared one, rounded to 7 bits, capped at 127. An e4m3 value has a 4-bit significand q (8..15
after normalizing), so its magnitude is RNE(q * 2^(3 - gap)): a lookup on (byte, gap). The output bytes equal
ttnn's packing of the same values as floats (tests/test_engram_bfp8.py), so the device sees what
from_torch(dtype=bfloat8_b) would give it.

TILE bytes per 32 x 32 tile: 64 exponent bytes (face 0..3, 16 rows each) then 1024 sign-magnitude bytes (face 0..3,
row-major 16 x 16); tiles row-major over the tensor's [rows / 32, cols / 32].
Each packed row contains 16 exponents followed by 256 sign-magnitude bytes.
Build once on the CPU, outside the device lock. Keep caches separate for each checkpoint.
"""

import hashlib
import json
import stat
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.utils.checkpoint import CHECKPOINT_INDEX

from .artifact import PackedArtifact, file_generation

BLOCK_ROWS = 1 << 20
_GAPS = 32  # a gap past 10 already rounds every e4m3 significand to 0


def _tables():
    b = torch.arange(256)
    sign = (b >> 7) & 1
    e = (b >> 3) & 0xF
    m = b & 7
    # normal: value = (8 + m) / 8 * 2^(e - 7); subnormal (e = 0): m / 8 * 2^-6 -> normalize m into 8..15
    q = torch.where(e > 0, 8 + m, m)
    exp = torch.where(e > 0, e - 7, torch.full_like(e, -6))  # exponent of q / 8 (before normalizing subnormals)
    for _ in range(3):
        small = (e == 0) & (q > 0) & (q < 8)
        q = torch.where(small, q << 1, q)
        exp = torch.where(small, exp - 1, exp)
    zero = q == 0  # +-0 (e4m3fn has no inf; 0x7f / 0xff are NaN and never stored)
    # magnitude for a gap g: RNE(q * 2^(3 - g)), capped at 127
    g = torch.arange(_GAPS).view(1, -1)
    qq = q.view(-1, 1)
    sh = (g - 3).clamp(min=0)
    num = qq << (3 - g).clamp(min=0)
    half = torch.where(sh > 0, 1 << (sh - 1).clamp(min=0), torch.zeros_like(sh))
    rem = qq & ((1 << sh) - 1)
    mag = num >> sh
    up = (sh > 0) & ((rem > half) | ((rem == half) & ((mag & 1) == 1)))
    mag = (mag + up.long()).clamp(max=127)
    mag = torch.where(zero.view(-1, 1), torch.zeros_like(mag), mag)
    byte = torch.where(mag > 0, (sign.view(-1, 1) << 7) | mag, torch.zeros_like(mag)).to(torch.uint8)
    return exp.to(torch.int16), zero, byte  # exp: fp32 exponent minus 127 minus the e8m0 bias, before the scale


_EXP, _ZERO, _BYTE = _tables()


def _run(threads, kernel, *args):
    """Restore PyTorch's thread count after packing.

    Numba's first parallel launch can reset the shared OpenMP thread limit,
    slowing down later PyTorch weight preparation.
    """
    import numba

    n = torch.get_num_threads()
    try:
        if threads:  # (set_num_threads launches the pool too)
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        return kernel(*args)
    finally:
        if torch.get_num_threads() != n:
            torch.set_num_threads(n)


def _numba_kernel():
    import numba
    import numpy as np

    @numba.njit(parallel=True, cache=True, nogil=True)
    def pack(w, s, exps, mags, exp_t, zero_t, byte_t):
        n, d = w.shape
        per_scale = d // s.shape[1]
        for r in numba.prange(n):
            for k in range(d // 16):
                sc = np.int32(s[r, (k * 16) // per_scale])
                mx = 0
                for j in range(16):
                    b = w[r, k * 16 + j]
                    if not zero_t[b]:
                        mx = max(mx, exp_t[b] + sc)
                exps[r, k] = mx
                for j in range(16):
                    b = w[r, k * 16 + j]
                    mags[r, k * 16 + j] = 0 if zero_t[b] else byte_t[b, min(mx - (exp_t[b] + sc), _GAPS - 1)]

    return pack


_KERNEL = None


def pack_into(w: torch.Tensor, s: torch.Tensor, out, threads: int | None = None):
    """pack_rows of w [N, 256], s [N, 8] written into packed rows out [N, 272] (numpy uint8: exponents then
    magnitudes)."""
    if not (
        w.dtype == s.dtype == torch.uint8
        and w.ndim == 2
        and w.shape[1] == 256
        and s.shape == (len(w), 8)
        and out.shape == (len(w), 272)
        and out.dtype == np.uint8
    ):
        raise ValueError("Expected uint8 weights [N,256], scales [N,8] and packed rows [N,272]")
    global _KERNEL

    if _KERNEL is None:
        _KERNEL = _numba_kernel()
    g = w.shape[1] // 16
    _run(
        threads, _KERNEL, w.numpy(), s.numpy(), out[:, :g], out[:, g:], _EXP.int().numpy(), _ZERO.numpy(), _BYTE.numpy()
    )


def engram_artifact(checkpoint: FlashCheckpoint, cache: Path, layer: int) -> PackedArtifact:
    # Bump when the E4M3 conversion or packed row layout changes.
    rows = checkpoint.text["engram_num_embeddings"][checkpoint.text["engram_layer_ids"].index(layer)]
    return PackedArtifact(
        cache / f"layers.{layer}.engram.embed.bfp8", checkpoint.identity, layer, "bfp8-row-v1", (rows, 272), 1
    )


def _prefix_digest(path: Path, size: int):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while size:
            data = f.read(min(size, 8 << 20))
            if not data:
                raise ValueError(f"Invalid incomplete table {path}")
            digest.update(data)
            size -= len(data)
    return digest


def _resume(progress: PackedArtifact, verify_legacy_prefix):
    """Read and authenticate committed bytes once; at most one uncommitted block needs repacking."""
    path = progress.path
    try:
        info = path.lstat()
    except FileNotFoundError:
        if progress.manifest.exists():
            raise ValueError(f"Invalid incomplete table {path}") from None
        return 0, 0, hashlib.sha256()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Invalid incomplete table {path}")
    size = info.st_size
    if not progress.manifest.is_file():
        if size:
            raise ValueError(f"Missing or incompatible Flash cache manifest for {path}")
        return 0, 0, hashlib.sha256()
    saved = json.loads(progress.manifest.read_text())
    shape = saved.get("shape") if isinstance(saved, dict) else None
    if not isinstance(shape, list) or len(shape) != 2 or not isinstance(shape[0], int):
        raise ValueError(f"Invalid incomplete table {path}")
    rows = shape[0]
    count, width = progress.shape
    if (
        not 0 <= rows <= count
        or (rows != count and rows % BLOCK_ROWS)
        or not rows * width <= size <= min(count, rows + BLOCK_ROWS) * width
    ):
        raise ValueError(f"Invalid incomplete table {path}")
    digest = _prefix_digest(path, rows * width)
    legacy = "prefix_sha256" not in saved
    prefix = replace(progress, shape=(rows, width), prefix_sha256=None if legacy else digest.hexdigest())
    if size == rows * width:
        prefix.verify()
    else:
        prefix.check_recovery(saved)
    if legacy:
        verify_legacy_prefix(path, rows * width)
    return rows, size, digest


def prepare(
    checkpoint: FlashCheckpoint, cache: Path, layer: int, threads: int = 12, *, adopt: Path | None = None
) -> Path:
    """One writer owns the table and manifests. An adopted source must remain immutable while in use.

    Recovery reads the committed prefix once and repacks at most one interrupted block.
    Legacy in-progress manifests without a digest require byte comparison against the checkpoint.
    """
    root = checkpoint.root
    artifact = engram_artifact(checkpoint, cache, layer)
    target = artifact.path
    partial = target.with_suffix(".partial")
    progress = replace(artifact, path=partial)
    if artifact.manifest.exists() or artifact.manifest.is_symlink() or target.is_symlink():
        if adopt is not None and not target.exists() and not target.is_symlink() and artifact.manifest.is_file():
            # Adoption publishes the verified source generation before linking it. A replacement inode cannot resume.
            source = (adopt / target.name).resolve(strict=True)
            artifact.verify(source)
            target.symlink_to(source)
        return artifact.verify()
    renamed = target.exists()
    if renamed:
        if partial.exists() or not progress.manifest.is_file():
            raise ValueError(f"Missing or incompatible Flash cache manifest for {target}")
        saved = json.loads(progress.manifest.read_text())
        if "prefix_sha256" in saved:
            digest = _prefix_digest(target, target.stat().st_size)
            replace(artifact, prefix_sha256=digest.hexdigest()).check_recovery(saved)
            artifact.publish()
            progress.manifest.unlink()
            return target
        artifact.check_recovery(saved)
    index = json.loads((root / CHECKPOINT_INDEX).read_text())["weight_map"]
    name = f"layers.{layer}.engram.embed"
    weight, scale = (name + suffix for suffix in (".weight", ".scale"))
    cache.mkdir(parents=True, exist_ok=True)
    with safe_open(root / index[weight], framework="pt") as f, safe_open(root / index[scale], framework="pt") as g:
        w = f.get_slice(weight)
        s = g.get_slice(scale)
        if w.get_dtype() not in ("U8", "F8_E4M3") or s.get_dtype() not in ("U8", "F8_E8M0"):
            raise ValueError("Expected E4M3 weights and E8M0 scales or their raw uint8 encodings")
        count = artifact.shape[0]
        if w.get_shape() != [count, 256] or s.get_shape() != [count, 8]:
            raise ValueError("Expected 256 bytes and eight scales per row")

        def packed(lo, hi):
            out = np.empty((hi - lo, 272), np.uint8)
            pack_into(w[lo:hi].view(torch.uint8), s[lo:hi].view(torch.uint8), out, threads)
            return out

        def verify_bytes(path, size):
            # Older in-progress manifests lack a prefix digest and require a one-time full comparison.
            if not size:
                return
            data = np.memmap(path, mode="r", dtype=np.uint8, shape=(size,))
            for lo in range(0, (size + 271) // 272, BLOCK_ROWS):
                hi = min(count, lo + BLOCK_ROWS)
                chunk = data[lo * 272 : hi * 272]
                if not np.array_equal(chunk, packed(lo, hi).ravel()[: len(chunk)]):
                    raise ValueError(f"Missing or incompatible Flash cache data for {path}")

        if renamed:
            verify_bytes(target, count * 272)
            artifact.publish()
            progress.manifest.unlink()
            return target
        if adopt is not None:
            source = (adopt / target.name).resolve(strict=True)
            generation = file_generation(source)
            if generation[-1] != count * 272:
                raise ValueError(f"Invalid packed length for {source}")
            verify_bytes(source, count * 272)
            if file_generation(source) != generation:
                raise ValueError(f"Engram source changed during adoption: {source}")
            artifact.publish(generation)
            target.symlink_to(source)
            return artifact.verify()
        block = BLOCK_ROWS
        restart, size, digest = _resume(progress, verify_bytes)
        with partial.open("ab") as out:
            if not progress.manifest.exists():
                # Identify the empty inode before the first append.
                replace(progress, shape=(0, 272), prefix_sha256=digest.hexdigest()).publish()
            for lo in range(restart, count, block):
                hi = min(count, lo + block)
                data = packed(lo, hi).ravel()
                pending = max(0, size - lo * 272)
                if pending:
                    existing = np.memmap(partial, mode="r", dtype=np.uint8, offset=lo * 272, shape=(pending,))
                    if not np.array_equal(existing, data[:pending]):
                        raise ValueError(f"Missing or incompatible Flash cache data for {partial}")
                data[pending:].tofile(out)
                out.flush()
                digest.update(data)
                replace(progress, shape=(hi, 272), prefix_sha256=digest.hexdigest()).publish()
                if lo % (16 * block) == 0 or hi == count:
                    print(f"Layer {layer} packed {hi}/{count} rows", flush=True)
        partial.replace(target)
    artifact.publish()
    progress.manifest.unlink()
    return target
