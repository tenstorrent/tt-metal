# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Native checkpoint inputs and reference outputs for the shared MoE tests."""

import hashlib
import inspect
import json
import os
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.cache import cached_reference
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import ORIGINAL_PROFILE, load_inputs
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import Recording
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import open_weight_cache
from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import ROUTED_CONVERSION, CheckpointExperts
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter


def checkpoint_ids(moe):
    """Map the shared block's physical expert IDs back to checkpoint order."""
    return torch.tensor([expert.expert for expert in moe.host_sd["routed_expert_weights"]])


class StoredExperts(CheckpointExperts):
    def weight(self, expert, projection):
        return _bfp4_round_trip(super().weight(expert, projection))


def stored_routed(ref, layer, shortcut, routes, *, cache=None):
    def project():
        weights = ref.w[layer]
        stored = {**weights, "experts": StoredExperts(weights["experts"], weights["routed_expert_down_proj.weight"])}
        gated = ref.component(layer, "latent_down")(None, shortcut)
        result = ref.component(layer, "latent_up")(None, ref._experts(stored, gated, routes))
        return (result.contiguous(),)

    if cache is None:
        return project()[0]
    # Use the same validated checkpoint identity as the stage's persistent tensorbins.
    base = hashlib.sha256(f"{ROUTED_CONVERSION} {layer} {ref.dtype}".encode())
    base.update((cache / "identity.json").read_bytes())
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash import model, weights

    for module in (inspect.getmodule(CheckpointExperts), model, weights):
        base.update(Path(module.__file__).read_bytes())
    # Changes to routing probes and replay tests do not invalidate the CPU weight projection.
    for fn in (stored_routed, StoredExperts, _bfp4_round_trip):
        base.update(inspect.getsource(fn).encode())
    # CPU reference results are disposable test data, separate from the shared TTNN weights.
    folder = Path(ttnn.CONFIG.cache_path) / "mistral_5_flash" / "reference"
    return cached_reference(folder, base, (shortcut, routes), ("routed",), project)[0]


def routed_cache(mesh, checkpoint):
    folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
    return open_weight_cache(folder, checkpoint, mesh.arch())


def _checkpoint_inputs(layer, live):
    from safetensors.torch import load_file

    root = Path(os.environ["PREFILL_HF_MODEL"])
    file = f"0-L{layer}.safetensors"
    if (folder := os.getenv("M5_BLOCK_INPUTS")) and (Path(folder) / file).is_file():
        values, _ = load_inputs(Path(folder), root, layer)
    elif (folder := os.getenv("PREFILL_TRACE_DIR")) and (Path(folder) / file).is_file():
        values = load_file(Path(folder) / file)
    else:
        values = {}
    keys = ("shortcut", "ffn_norm")
    if not values.keys() >= set(keys):
        ref = NemoChonkReference(root, layers=list(range(layer + 1)))

        def collect(name, tensor):
            if name in (f"L{layer}.shortcut", f"L{layer}.ffn_norm"):
                values[name.split(".")[-1]] = tensor

        try:
            ref.forward_chunk([1, 1723, 123, 451, 897, 612, 1111, 7], 0, ref.new_state(CHUNK), rec=collect)
        finally:
            ref.ckpt.close()
    return (values[k][:live].bfloat16().clone() for k in keys)


def recording(mesh, case, request):
    layer = case.layer
    root = Path(os.environ["PREFILL_HF_MODEL"])
    ref = NemoChonkReference(root, layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    with routed_cache(mesh, ref.ckpt) as cache:
        op = build_moe(mesh, layer, ref.w[layer], cache_path=cache)

    if case.pad:
        # Eight independent native rows suffice for isolated component and routing checks.
        live = case.pad[1]
        x, shared = _checkpoint_inputs(layer, live)

        def run(key, *args):
            return ref.component(layer, key)(None, *args)

        sc = x.float()
        routes = run("router", sc)
        routed = run("latent_up", run("experts", run("latent_down", sc), routes))
        sh = run("shared_mlp", shared.float())
        packed = stored_routed(ref, layer, sc, routes, cache=cache)
        return op, Recording(
            x,
            shared,
            routed + sh,
            components=(sh, packed),
            router=routes[:, checkpoint_ids(op)],
            route_tolerance=(0.003, 0.005),
        )

    records = []
    for slot, start, _ in case.chunks or [(0, case.offset, case.offset + case.chunk)]:
        folder = Path(os.environ["M5_LONG_BLOCK_INPUTS" if slot else "M5_BLOCK_INPUTS"])
        v, source = load_inputs(folder, root, layer, start)
        if case.chunks:
            trace = Path(os.environ["M5_REAL_REPLAY" if slot else "PREFILL_TRACE_DIR"])
            manifest = json.loads((trace / "manifest.json").read_text())
            if (
                manifest["profile"] != ORIGINAL_PROFILE
                or manifest["chunk_size"] != CHUNK
                or manifest["records"][f"{start}-L{layer}"] != source
                or len(manifest["tokens"]) < start + CHUNK
            ):
                raise ValueError(f"Wrong MoE recording for layer {layer}, offset {start}")
            if not slot:
                prefix = manifest["tokens"][: 3 * CHUNK]
            elif prefix == manifest["tokens"][: 3 * CHUNK]:
                raise ValueError("Expected an independent prompt in the last lane")
        records.append(v)

    def rows(key):
        return torch.cat([v[key] for v in records])

    projected = None
    if not case.chunks:
        projected = records[0].get("routed_projected_v1")
        if projected is None:
            projected = stored_routed(ref, layer, rows("shortcut"), rows("router"), cache=cache)
        projected = rows("shared_out") + projected
    return op, Recording(
        rows("shortcut"),
        rows("ffn_norm"),
        rows("shared_out") + rows("routed_out"),
        stored=projected,
        router=rows("router")[:, checkpoint_ids(op)],
    )


def gather_weights(mesh, tmp_path, request):
    ref = NemoChonkReference(os.environ["PREFILL_HF_MODEL"], layers=[5])
    request.addfinalizer(ref.ckpt.close)
    w = ref.w[5]
    with open_weight_cache(tmp_path, ref.ckpt, mesh.arch()) as cache:
        op = build_moe(mesh, 5, w, cache_path=cache)
    expert = w["experts"]
    pair = [tuple(expert.weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    return pair, op, expert
