# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline BFP4_B weight fitting on separate, full-chunk Flash activations."""

import json

import numpy as np
import torch
from numba import njit, prange
from safetensors import safe_open

from ..reference.golden import fingerprint
from ..reference.model import clamped_relu2
from ..tt.stage import CHUNK
from .block_inputs import check_checkpoint
from .routed_rounding import _closest_grid, _resolve_ties


@njit(parallel=True, fastmath={"contract", "reassoc"})
def _descend(weight, q, step, basis, norm, residual, regularization):
    # One independent discrete least-squares problem per output. With
    # E = target - Q @ basis, moving Q[row,col] by d subtracts d * basis[col]
    # from E[row]. Test the exact change in ||E||² + lambda * ||W-Q||².
    # Keep the exponent shared by the same 16 outputs throughout.
    rows, width = weight.shape
    rank = basis.shape[1]
    for row in prange(rows):
        for sweep in range(2):
            for j in range(width):
                col = j if sweep == 0 else width - 1 - j
                direction = np.float32(0)
                for i in range(rank):
                    direction += basis[col, i] * residual[row, i]
                direction += (weight[row, col] - q[row, col]) * regularization
                delta = step[row // 16, 0, col]
                if np.abs(direction) <= np.float32(0.5) * (norm[col] + regularization) * delta:
                    continue
                change = delta if direction > 0 else -delta
                rounded = q[row, col] + change
                if np.abs(rounded) <= np.float32(7) * delta:
                    q[row, col] = rounded
                    for i in range(rank):
                        residual[row, i] -= change * basis[col, i]


def _fit(weight, basis, target=None):
    """Restrict every coordinate to a valid signed BFP4_B code at the chosen scale."""
    if weight.ndim != 2 or basis.ndim != 2 or weight.shape[1] != basis.shape[0]:
        raise ValueError("Invalid projection or calibration basis")
    if target is not None and target.shape != (weight.shape[0], basis.shape[1]):
        raise ValueError("Expected one target response per output and sample")
    weight = weight.float().contiguous()
    basis = basis.contiguous()
    groups, scale = _closest_grid(weight)
    rounded = groups.reshape_as(weight).contiguous()
    residual = (weight - rounded) @ basis if target is None else target - rounded @ basis
    norm = basis.square().sum(1)
    # Two times the average diagonal curvature damps changes on directions
    # absent from the short calibration set. A zero feature needs no update.
    regularization = np.float32(2.0 * norm.mean().item())
    _descend(
        weight.numpy(),
        rounded.numpy(),
        scale.numpy(),
        basis.numpy(),
        norm.numpy(),
        residual.contiguous().numpy(),
        regularization,
    )
    return rounded, scale


def _directions(latent, rank):
    # Normalize each token before estimating the latent covariance. Its
    # leading direction is handled separately so it cannot swamp the others.
    x = torch.nn.functional.normalize(latent, dim=1)
    values, vectors = torch.linalg.eigh((x.T @ x).double())
    values = values.flip(0)[1 : rank + 1].float().clamp_min(1e-12)
    vectors = vectors.flip(1).float()
    basis = vectors[:, 1 : rank + 1] * (values / values.mean()).sqrt()
    return vectors[:, 0].contiguous(), basis.contiguous()


def _samples(latent, routes, count, seed):
    # Select distinct active tokens. Extend sparse or unused experts with
    # evenly spaced inputs from the same independent calibration sequences.
    used = min(count, int((routes > 0).sum()))
    if used:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.multinomial(routes.square(), used, replacement=False, generator=generator)
    else:
        indices = torch.empty(0, dtype=torch.long)
    if used < count:
        missing = count - used
        indices = torch.cat((indices, torch.arange(missing) * (len(latent) // missing)))
    return latent[indices]


class CalibratedExperts:
    """Hold at most one layer of fitted weights for a block accuracy experiment."""

    def __init__(self, layer, source, latent, routes, clamp, *, rank=128, points=128):
        if latent.ndim != 2 or routes.shape != (len(latent), source.n):
            raise ValueError("Expected one router row per calibration token")
        if not 0 < rank < latent.shape[1] or not 0 < points <= len(latent):
            raise ValueError("Invalid projection rank or calibration sample count")
        if not torch.isfinite(latent).all() or not torch.isfinite(routes).all() or (routes < 0).any():
            raise ValueError("Expected finite activations and nonnegative route weights")
        self.layer = layer
        self.source = source
        self.latent, self.routes = latent.float(), routes.float()
        self.clamp, self.points = clamp, points
        self.direction, self.basis = _directions(self.latent, rank)
        self.pairs = {}

    @torch.inference_mode()
    def _pair(self, expert):
        up = self.source.weight(expert, "w1").float().contiguous()
        down = self.source.weight(expert, "w2").float().contiguous()
        rounded, step = _fit(up, self.basis)
        rounded = _resolve_ties(up, rounded.reshape(-1, 16, up.shape[1]), step, self.direction)
        x = _samples(self.latent, self.routes[:, expert], self.points, 2412 + self.layer * 1000 + expert)
        original = clamped_relu2(x @ up.T, self.clamp)
        actual = clamped_relu2(x @ rounded.T, self.clamp)
        # Fit W2 to the unrounded two-matrix response. This accounts for
        # changes in the nonlinear hidden activation from fitting W1.
        projected, _ = _fit(down, actual.T, target=down @ original.T)
        return {"w1": rounded.bfloat16(), "w2": projected.bfloat16()}

    def weight(self, expert, projection):
        if projection not in ("w1", "w2") or not 0 <= expert < self.source.n:
            raise ValueError("Expected a valid routed expert and projection")
        if expert not in self.pairs:
            self.pairs[expert] = self._pair(expert)
        return self.pairs[expert][projection]


def check_disjoint(tokens, evaluation, length=24):
    """Disallow shared contiguous spans, even across different chunk boundaries."""
    if tokens.ndim != 2 or not tokens.shape[0] or tokens.shape[1] != CHUNK or tokens.dtype != torch.int64:
        raise ValueError("Expected nonempty full calibration chunks of integer token IDs")
    if len(evaluation) < CHUNK:
        raise ValueError("Expected evaluation tokens from the original replay")
    segments = set()
    for prompt in tokens.tolist():
        for start in range(len(prompt) - length + 1):
            segments.add(tuple(prompt[start : start + length]))
    if any(tuple(evaluation[i : i + length]) in segments for i in range(len(evaluation) - length + 1)):
        raise ValueError("Calibration overlaps the evaluation prompt")


def load_calibrated(ref, layer, folder, manifest, *additional):
    """Require a separate calibration set from the same checkpoint before using the trial."""
    path = folder / f"{layer}.safetensors"
    with safe_open(str(path), framework="pt") as data:
        meta = data.metadata()
        inputs = json.loads(meta["checkpoint_inputs"])
        tokens = data.get_tensor("tokens")
        for replay in (manifest, *additional):
            if int(meta["layer"]) != layer or inputs != replay["inputs"]:
                raise ValueError("Calibration names a different checkpoint or layer")
            _check_replay(replay)
            check_disjoint(tokens, replay["tokens"])
        check_checkpoint(ref.ckpt.path, inputs)
        latent = data.get_tensor("latent")
        routes = data.get_tensor("router")
    w = ref.w[layer]
    width = w["routed_expert_down_proj.weight"].shape[0]
    if latent.dtype != torch.float32 or routes.dtype != torch.float32:
        raise ValueError("Expected original FP32 calibration data")
    if latent.shape != (*tokens.shape, width) or routes.shape != (*tokens.shape, ref.n_experts):
        raise ValueError("Calibration tensors do not match the layer")
    if not ((routes > 0).sum(-1) == ref.top_k).all():
        raise ValueError("Incomplete calibration routes")
    experts = CalibratedExperts(
        layer,
        w["experts"],
        latent.flatten(0, 1),
        routes.flatten(0, 1),
        ref.clamp,
    )
    return experts, fingerprint(path)


def _check_replay(manifest):
    from .stored_replay import ORIGINAL_PROFILE

    if manifest["profile"] != ORIGINAL_PROFILE or manifest["chunk_size"] != CHUNK or not manifest["inputs"]:
        raise ValueError("Expected an original full-chunk evaluation replay")


def save_layer(folder, layer, tokens, latent, routes, inputs):
    from safetensors.torch import save_file

    save_file(
        {"tokens": tokens, "latent": latent, "router": routes},
        str(folder / f"{layer}.safetensors"),
        metadata={"layer": str(layer), "checkpoint_inputs": json.dumps(inputs, sort_keys=True)},
    )


@torch.inference_mode()
def collect(checkpoint, tokens, manifest, dest):
    """Run independent input chunks through the original reference, keeping only MoE fitting data."""
    from ..reference.model import NemoChonkReference
    from ..reference.weights import RoutedExperts

    _check_replay(manifest)
    check_disjoint(tokens, manifest["tokens"])
    check_checkpoint(checkpoint, manifest["inputs"])
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    ref = NemoChonkReference({"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"})
    try:
        if tokens.min() < 0 or tokens.max() >= ref.cfg["vocab_size"]:
            raise ValueError("Calibration token outside the vocabulary")
        state = ref.new_state(CHUNK)
        hidden = [ref.embed_chunk(row) for row in tokens]
        for i in ref.layer_ids:
            weights = ref.w[i]
            source = weights.get("experts")
            # As in reference.golden, expand only one layer at a time.
            if source is not None:
                weights["experts"] = RoutedExperts(source.ckpt, source.prefix, source.n, source.dtype, dense=True)
            rows = {"latent": [], "router": []}

            def record(key, value):
                name = key.rsplit(".", 1)[-1]
                if name in rows:
                    rows[name].append(value.float().contiguous().clone())

            try:
                # Each independent chunk starts at zero, resetting GDP and
                # overwriting all live attention rows before they are read.
                for j, x in enumerate(hidden):
                    hidden[j] = ref.forward_layer(i, x, 0, state, record)
            finally:
                if source is not None:
                    weights["experts"] = source
            if source is not None:
                latent, routes = torch.stack(rows["latent"]), torch.stack(rows["router"])
                save_layer(dest, i, tokens, latent, routes, manifest["inputs"])
                print(f"Collected calibration layer {i}", flush=True)
    finally:
        ref.ckpt.close()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path, help="Evaluation replay used for checkpoint and overlap checks only")
    parser.add_argument("tokens", type=Path, help="JSON array of separate, full 2,560-token sequences")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    collect(
        args.checkpoint,
        torch.as_tensor(json.loads(args.tokens.read_text())),
        json.loads((args.replay / "manifest.json").read_text()),
        args.dest,
    )
