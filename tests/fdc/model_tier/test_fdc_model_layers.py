# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FDC model tier: a pipeline stage of model layers on random weights, replayed from a trace for a set time under a set
MoE load.

fdc_model_runner.py runs one case per step with FDC_* env (PLAN.md section 6) and judges what this test prints and
writes (verdict.py). The test measures; it applies no threshold. The stage comes from FDC_STAGE at collection, so a
case's node id is the same on every stage. FDC_MODE=map only opens the mesh and writes its chip map.

The forward is captured as production captures it: through a SubDeviceTraceController, with the sparse-MLA overlap
on, reading the chunk's slot, start and end from device metadata only. Iteration 0 is the first replay of the capture,
after the eager warm-up passes. Every later iteration runs `replays` replays back to back and compares the last one's
output with iteration 0's, bit for bit, on every chip: the read-back is kept under a tenth of an iteration so the
chips stay busy.
"""

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
    torus_y_device_params,
)
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_layer_state_dict, glm_random_moe_weights
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import to_mesh_order
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params, moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from tests.fdc.model_tier.load_plan import MODELS, STAGES, TESTS, bias_vector, chip_experts, kv_stripe, plan
from tests.fdc.model_tier.steer import Steer, hot_signs

STAGE = STAGES[os.environ.get("FDC_STAGE", "8x4")]
TRACE_REGION_SIZE = 256 << 20
PCC_SAMPLE_ROWS = 64
READBACK_SHARE = 0.1
MAX_ITERATION_S = 30.0
TRAY_OF_BUS_HIGH = {0x0: 1, 0x4: 2, 0xC: 3, 0x8: 4}
SENTINEL = 0xFFFFFFFF  # a top-k slot holding no pick
CASES = {  # test key -> (model family, first layer index)
    "glm-5.3-l6-l7": ("glm", 6),
    "kimi-k3.1-l1": ("kimi", 1),
    "kimi-k3.1-l3": ("kimi", 3),
}


FABRICS = {
    "xy": torus_xy_device_params,
    "x": torus_x_device_params,
    "y": torus_y_device_params,
    "2d": fabric2d_device_params,
}
# The tray half keeps only its 4-wide X ring; 8x4 and the sub-torus are wrapped both ways where the galaxy is cabled.
STAGE_FABRIC = {"8x4": "xy", "4x4": "x", "4x4-subtorus": "xy"}


def _fabric_maker():
    """FDC_FABRIC names the fabric a galaxy's probe found it can open; unset, the stage's production fabric."""
    return FABRICS[os.environ.get("FDC_FABRIC") or STAGE_FABRIC[STAGE.name]]


def _glm_device_params() -> dict:
    return _fabric_maker()(
        fabric_payload_size=moe_block_fabric_payload_size(GLM53Config, GLM53Config.FABRIC_PAYLOAD_SIZE),
        worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
        l1_small_size=GLM53Config.L1_SMALL_SIZE,
        trace_region_size=TRACE_REGION_SIZE,
    )


def _kimi_device_params() -> dict:
    params = _fabric_maker()(
        fabric_payload_size=KimiK31Config.FABRIC_PAYLOAD_SIZE,
        l1_small_size=KimiK31Config.L1_SMALL_SIZE,
        trace_region_size=TRACE_REGION_SIZE,
    )
    return moe_block_device_params(KimiK31Config, params)


def _cases() -> list:
    shape = (STAGE.rows, STAGE.cols)
    makers = {"glm": _glm_device_params, "kimi": _kimi_device_params}
    return [pytest.param(key, shape, makers[family](), id=key) for key, (family, _) in CASES.items()]


@dataclass(frozen=True)
class FdcEnv:
    """The step's FDC_* env; defaults let the case run by hand."""

    mode: str
    duration_s: float
    out: Path
    determinism_reps: int
    progress_s: float | None
    pattern: str
    hot_bias: float
    seed: int
    hot_chip: tuple | None
    hot_ubb: int | None
    hot_asic: tuple | None
    hot_tray: int | None
    indexer: str
    prefix_tokens: int | None
    kv_cache_rows: int | None

    @classmethod
    def read(cls, key: str) -> "FdcEnv":
        e = os.environ

        def pair(name):
            v = e.get(name)
            return tuple(int(x) for x in v.split(",")) if v else None

        def num(name, kind=int):
            v = e.get(name)
            return kind(v) if v else None

        out = Path(e.get("FDC_OUT") or Path("generated/fdc_model/manual") / key)
        return cls(
            mode=e.get("FDC_MODE", "smoke"),
            duration_s=float(e.get("FDC_DURATION_S", "60")),
            out=out,
            determinism_reps=int(e.get("FDC_DETERMINISM_REPS", "3")),
            progress_s=num("FDC_PROGRESS_S", float),
            pattern=e.get("FDC_LOAD", "average"),
            hot_bias=float(e.get("FDC_HOT_BIAS", "2.0")),
            seed=int(e.get("FDC_SEED", "1234")),
            hot_chip=pair("FDC_HOT_CHIP"),
            hot_ubb=num("FDC_HOT_UBB"),
            hot_asic=pair("FDC_HOT_ASIC"),
            hot_tray=num("FDC_HOT_TRAY"),
            indexer=e.get("FDC_INDEXER", "none"),
            prefix_tokens=num("FDC_PREFIX_TOKENS"),
            kv_cache_rows=num("FDC_KV_CACHE_ROWS"),
        )


def fdc(kind: str, **fields) -> None:
    """One contract line for verdict.py, on stdout."""
    print(" ".join([f"FDC {kind}"] + [f"{k}={v}" for k, v in fields.items()]), flush=True)


def write_json(path: Path, doc) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, path)


def chip_map(mesh_device) -> list[dict]:
    """Mesh coord -> host identity, as this process opened the mesh. Device ids are row-major over the mesh."""
    rows, cols = tuple(mesh_device.shape)
    ids = list(mesh_device.get_device_ids())
    out = [{"mesh": [i // cols, i % cols], "device_id": d} for i, d in enumerate(ids)]
    try:
        import tt_umd

        path = ttnn.cluster.serialize_cluster_descriptor()
        cd = tt_umd.ClusterDescriptor.create_from_yaml_content(open(path).read())
        bdfs = cd.get_chip_pci_bdfs()
        for e in out:
            bus = cd.get_bus_id(e["device_id"])
            e.update(bdf=bdfs.get(e["device_id"]), tray=TRAY_OF_BUS_HIGH.get(bus >> 4), asic=bus & 0xF)
    except Exception as err:  # the map keeps mesh coords; the runner then omits host identity
        logger.warning(f"chip map without host identity: {err!r}")
    return out


def shards(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(tensor)]


def bits(t: torch.Tensor) -> torch.Tensor:
    """Raw bits: a float compare would take -0 for +0 and fail an unchanged NaN."""
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def shard_delta(ref: torch.Tensor, got: torch.Tensor) -> tuple[int, float]:
    """(elements whose bits differ, max abs difference among them); a NaN on one side counts as inf."""
    mask = bits(ref) != bits(got)
    diff = (got.float() - ref.float()).abs().nan_to_num(nan=float("inf"))[mask]
    return int(mask.sum()), float(diff.max()) if diff.numel() else 0.0


def gather_rows(tensor, mesh_shape, sp_axis: int, hidden: int) -> torch.Tensor:
    """[rows, hidden] fp32 from a tokens-over-SP activation, hidden either TP-sharded or replicated over TP."""
    shards = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(tensor)]
    cols = mesh_shape[1]
    sp, tp = mesh_shape[sp_axis], mesh_shape[1 - sp_axis]
    blocks = []
    for s in range(sp):
        parts = []
        for t in range(tp):
            r, c = (s, t) if sp_axis == 0 else (t, s)
            sh = shards[r * cols + c]
            parts.append(sh.reshape(-1, sh.shape[-1]))
        blocks.append(torch.cat(parts, -1) if parts[0].shape[-1] * tp == hidden else parts[0])
    return torch.cat(blocks, 0)


def moe_rows(ffn: TtMoEBlockFfn, chunk: int) -> list[list[int]]:
    """[[r, c, n]]: (row, expert) picks the MoE block planned for each chip's own experts in its last call."""
    mesh = ffn.mesh
    chips = mesh.get_num_devices()
    cols = tuple(mesh.shape)[1]
    epc = ffn.dims.num_experts // chips
    order = to_mesh_order(list(range(chips)), mesh.shape, ffn.options.sp_axis)
    block = ffn._block(chunk)
    out = []
    for i, d in enumerate(ttnn.get_device_tensors(block.last_head.counts)):
        counts = ttnn.to_torch(d).reshape(-1)[order[i] * epc : (order[i] + 1) * epc]
        out.append([i // cols, i % cols, int(counts.to(torch.int64).sum())])
    return out


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def hot_bias_vector(key: str, requested: dict, hot_bias: float) -> torch.Tensor:
    model = MODELS[TESTS[key]]
    hot = [e for m in requested.get("hot_mesh", []) for e in chip_experts(tuple(m), model, STAGE)]
    return torch.tensor(bias_vector(model.experts, hot, hot_bias), dtype=torch.float32)


def chunk_metadata(mesh_device, start: int, end: int) -> ChunkMetadata:
    """Slot, start and end of the one chunk on device: a trace capture cannot upload them from host ints."""
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import device_scalar

    return ChunkMetadata(*(device_scalar(mesh_device, v) for v in (0, start, end)))


def preload_prefix(mesh_device, storage, prefix: int, seed: int) -> None:
    """Seeded random rows for every KV position below ``prefix`` of a block-cyclic, TP-deduped cache; the chunk's own
    rows stay zero for the forward to write. The prefix is whole chunks, so every chip holds prefix / chips rows."""
    from models.demos.deepseek_v3_d_p.utils.test_utils import preload_cache

    rows, cols = STAGE.rows, STAGE.cols
    sp, tp = (rows, cols) if STAGE.sp_axis == 0 else (cols, rows)
    b, _, local, dim = tuple(storage.shape)
    keep = prefix // (sp * tp)
    assert keep * sp * tp == prefix and keep < local, (prefix, local, sp, tp)
    g = torch.Generator().manual_seed(seed)
    host = torch.zeros(b, tp, sp, local, dim, dtype=torch.bfloat16)
    for i in range(b):
        for t in range(tp):
            host[i, t, :, :keep] = torch.randn(sp, keep, dim, generator=g).to(torch.bfloat16)
    dims = [None, None]
    dims[STAGE.sp_axis], dims[1 - STAGE.sp_axis] = 2, 1
    staged = ttnn.from_torch(
        host.reshape(b, tp, sp * local, dim),
        dtype=storage.dtype,
        layout=storage.layout,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=dims),
    )
    preload_cache(staged, storage)


def idx_picks(indices) -> list[list[int]]:
    """[[r, c, n]]: top-k slots of the whole chunk per chip holding the selected KV, read from the device."""
    vals = torch.cat(
        [ttnn.to_torch(d).reshape(-1).to(torch.int64) & SENTINEL for d in ttnn.get_device_tensors(indices)]
    )
    vals = vals[vals != SENTINEL]
    chips = STAGE.rows * STAGE.cols
    counts = torch.bincount((vals % STAGE.chunk) // (STAGE.chunk // chips), minlength=chips)
    mesh_of = {kv_stripe((r, c), STAGE): (r, c) for r in range(STAGE.rows) for c in range(STAGE.cols)}
    return [[*mesh_of[n], int(counts[n])] for n in range(chips)]


def upload_hidden(mesh_device, x: torch.Tensor):
    """[chunk, hidden] host rows -> the block input layout: tokens over SP, hidden over TP."""
    dims = [None, None]
    dims[1 - STAGE.sp_axis], dims[STAGE.sp_axis] = -1, -2
    return ttnn.from_torch(
        x.to(torch.bfloat16).reshape(1, 1, *x.shape[-2:]),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


class GlmStage:
    """GLM-5.3 layers 6 and 7 as one pipeline stage, built as production builds a stage: layer 6 runs the indexer and
    layer 7 reuses its top-k. Random weights; both layers hold the same routed and shared experts (one layer's draw
    is ~19 GB of host RAM), each its own gate and attention."""

    FIRST, LAYERS = 6, 2

    def __init__(
        self, mesh_device, device_params, bias: torch.Tensor, seed: int, requested: dict, prefix: int, kv_rows
    ):
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank
        from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import sparse_kv_dispatch_supported
        from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
            MlaKvCacheFormat,
            init_kvpe_cache,
            init_mla_kv_cache,
        )

        chunk, sp_axis = STAGE.chunk, STAGE.sp_axis
        tp_axis = 1 - sp_axis
        shape = list(mesh_device.shape)
        first, n = self.FIRST, self.LAYERS
        self.prefix = prefix
        cache_rows = kv_rows if prefix else chunk
        config = glm_5_3_hf_config(cache_rows)
        hidden = config.hidden_size
        _, routed, shared = glm_random_moe_weights(
            hidden, GLM53Config.MOE_INTERMEDIATE_SIZE, GLM53Config.NUM_ROUTED_EXPERTS, seed=seed + 3
        )
        layers = [glm_random_layer_state_dict(config, GLM53Config, first + i, seed, (routed, shared)) for i in range(n)]
        for layer in layers:
            gate = layer["gate_weights"]
            gate["e_score_correction_bias"] = gate["e_score_correction_bias"] + bias
        self.model = TtPrefillTransformer(
            mesh_device=mesh_device,
            config=config,
            model_cfg=GLM53Config,
            state_dict={"layers": layers},
            num_layers=n,
            seq_len=chunk,
            num_links=2,
            topology=per_axis_topology(device_params["fabric_config"]),
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            gate_fallback_mode=GateComputeMode.DEVICE_FP32,
            is_chunked=True,
            slot_num=1,
            max_seq_len=cache_rows,
            first_layer_idx=first,
            is_first_rank=False,
            is_last_rank=False,
        )
        assert all(b.moe_block for b in self.model.layers), f"GLM-5.3 layers {first}-{first + n - 1}: no MoE block"
        assert self.model.forwards_indexer_indices, "the layer after the stage must reuse layer 6's top-k"
        self.kvpe = init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.BF16_RM,
            hf_config=config,
            mesh_device=mesh_device,
            seq_len=cache_rows,
            mesh_shape=shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=n,
            tp_axis=tp_axis,
        )
        self.index = init_kvpe_cache(
            kvpe_cache_head_dim=config.index_head_dim,
            mesh_device=mesh_device,
            seq_len=cache_rows,
            mesh_shape=shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=full_indexer_rank(config, first + n) - full_indexer_rank(config, first),
            num_users=1,
            dtype=ttnn.bfloat8_b,
            tp_axis=tp_axis,
        )
        hot = requested.get("hot_kv_stripes")
        steer = None
        if hot:
            mla = layers[0]["mla_weights"]
            steer = Steer(mla, config.index_n_heads, config.index_head_dim, config.qk_rope_head_dim)
            gamma = layers[0]["attn_norm_weight"].float()
        chips = shape[0] * shape[1]

        def hidden_rows(start: int):
            if steer is None:
                return upload_hidden(
                    mesh_device, torch.randn(chunk, hidden, generator=torch.Generator().manual_seed(seed + 7))
                )
            # Layer 6's attention RMSNorm multiplies by gamma; dividing first leaves the crafted direction.
            signs = hot_signs(torch.arange(start, start + chunk), chunk, chips, hot)
            return upload_hidden(mesh_device, steer.rows(signs, seed + 23 + start // chunk) / gamma)

        if prefix:
            t = time.time()
            if steer is None:
                preload_prefix(mesh_device, self.kvpe.storage, prefix, seed + 13)
                preload_prefix(mesh_device, self.index, prefix, seed + 17)
            else:
                # Steered index keys must be in the device's own cache format, so the stage writes them itself.
                for start in range(0, prefix, chunk):
                    x = hidden_rows(start)
                    out = self.model.forward(
                        x,
                        self.kvpe,
                        actual_isl=chunk,
                        actual_start=start,
                        actual_end=start + chunk,
                        cache_user_id=0,
                        index_kv_cache=self.index,
                    )
                    ttnn.deallocate(out)
                    ttnn.deallocate(x)
                    self.model.last_indexer_indices = None
            ttnn.synchronize_device(mesh_device)
            fdc(
                "prefix",
                tokens=prefix,
                cache_rows=cache_rows,
                written="forward" if steer else "random",
                dispatch_supported=sparse_kv_dispatch_supported(mesh_device, chunk // chips, cache_rows, 2),
                write_s=f"{time.time() - t:.1f}",
            )
        if steer is not None:
            fdc("note", indexer="crafted", steered="yes", hot_kv_stripes=",".join(map(str, hot)))
        self.x = hidden_rows(prefix)
        # The MoE block's counts are its last call's: layer 7's.
        self.ffn = self.model.layers[-1].ffn
        self.moe_state = layers[-1]
        self.metadata = chunk_metadata(mesh_device, prefix, prefix + chunk)
        self.indices = None

    def set_trace_controller(self, controller):
        self.model.set_trace_controller(controller)

    def forward(self):
        out = self.model.forward(
            self.x,
            self.kvpe,
            actual_isl=STAGE.chunk,
            actual_start=None,
            actual_end=None,
            cache_user_id=0,
            index_kv_cache=self.index,
            metadata=self.metadata,
        )
        self.indices = self.model.last_indexer_indices
        return out

    def drop_indices(self):
        """Drops the eager forward's top-k: it may alias the indexer's persistent gather buffer, so it is never
        deallocated by hand."""
        self.indices = self.model.last_indexer_indices = None

    def close(self):
        self.model.release_sub_device_managers()
        for t in self.metadata.scalars:
            ttnn.deallocate(t)


class HiddenStub:
    """Stands in for the first rank's embedding and returns a copy of rows the test set: the copy keeps the rows
    alive across trace replays while the layer consumes its input."""

    def __init__(self):
        self.rows = None

    def __call__(self, token_ids):
        return ttnn.clone(self.rows)


class IndexTap:
    """Keeps the top-k of one ttMLA's last forward; the caller of that forward still gets the bare output."""

    def __init__(self, mla):
        self.indices = None
        forward = mla.forward

        def tapped(*args, **kwargs):
            out, self.indices = forward(*args, return_indexer_indices=True, **kwargs)
            return out

        mla.forward = tapped


class KimiLayer:
    """One Kimi-K3.1 layer with the model's LatentMoE on random weights: a first and last rank of one layer, built
    as synthetic.build_stack builds one, with KimiK31Config in place of the dense-FFN stand-in."""

    def __init__(
        self,
        mesh_device,
        layer_idx: int,
        bias: torch.Tensor,
        seed: int,
        requested: dict,
        prefix: int,
        kv_rows: int,
        tap_indices: bool,
    ):
        import dataclasses

        from models.demos.common.prefill.adapter import get_adapter
        from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
        from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import sparse_kv_dispatch_supported
        from models.demos.deepseek_v3_d_p.tests.kimi_k3.synthetic import (
            CACHE_LEN,
            hf_config,
            run_params,
            stage_layout,
            synthetic_state_dict,
            token_ids,
            upload_tokens,
            use_synthetic_moe,
        )
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
        from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

        layout = stage_layout(mesh_device)
        assert layout.sp_axis == STAGE.sp_axis and layout.chunk == STAGE.chunk, (layout, STAGE)
        cache_rows = kv_rows if prefix else CACHE_LEN
        config = kimi_k3_1_hf_config(cache_rows) if prefix else hf_config()
        adapter = get_adapter("kimi_k3_1")
        state_dict = synthetic_state_dict(layer_idx, 1, moe_chips=mesh_device.get_num_devices())
        layer_state = state_dict["layers"][0]
        gate = layer_state["gate_weights"]
        gate["e_score_correction_bias"] = gate["e_score_correction_bias"].float() + bias
        params = run_params(mesh_device, layer_idx, 1)
        if prefix:
            params = dataclasses.replace(params, max_seq_len=cache_rows)
        self.model = TtKimiK3Transformer(
            mesh_device,
            config,
            KimiK31Config,
            state_dict,
            num_layers=1,
            seq_len=layout.chunk,
            first_layer_idx=layer_idx,
            is_first_rank=True,
            is_last_rank=True,
            kv_only_last_layer=False,
            sp_axis=layout.sp_axis,
            tp_axis=layout.tp_axis,
            max_seq_len=cache_rows,
            is_chunked=True,
            slot_num=1,
            sparse_kv_cache_format=adapter.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format),
            tp_shard_kv=True,
            forward_chunks=1,
        )
        chunk = layout.chunk
        chips = mesh_device.get_num_devices()
        hot = requested.get("hot_kv_stripes") if tap_indices else None
        steer = None
        # A first rank past layer 0 gets a one-tile stand-in embedding; this rank embeds real token ids, or takes
        # crafted hidden rows when its indexer is steered (attention norm weight 1: the rows go in as they are).
        ttnn.deallocate(self.model.embed.weight)
        if hot:
            steer = Steer(
                layer_state["mla_weights"], config.index_n_heads, config.index_head_dim, config.index_rope_dim
            )
            self.model.embed = HiddenStub()
        else:
            self.model.embed = TtParallelEmbedding(
                mesh_device=mesh_device,
                vocab_size=config.vocab_size,
                emb_dim=config.hidden_size,
                torch_weight=state_dict["embed_weight"],
                sp_axis=layout.sp_axis,
                tp_axis=layout.tp_axis,
            )
        use_synthetic_moe(self.model, state_dict["layers"])
        self.tap = IndexTap(self.model.layers[0].attention._mla) if tap_indices else None
        self.caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)
        self.model.kda_states = self.caches.kda_states
        self.tokens = upload_tokens(mesh_device, token_ids(chunk, seed=seed))

        def crafted(start: int) -> torch.Tensor:
            signs = hot_signs(torch.arange(start, start + chunk), chunk, chips, hot)
            return upload_hidden(mesh_device, steer.rows(signs, seed + 23 + start // chunk))

        if prefix:
            t = time.time()
            if steer is None:
                # The KVPE is scaled FP8, whose rows need their scales: zero rows are valid and the dispatch moves
                # them the same, so only the bf8 index keys get random rows.
                preload_prefix(mesh_device, self.caches.index, prefix, seed + 17)
            else:
                # Steered index keys must be in the device's own cache format, so the layer writes them itself.
                for start in range(0, prefix, chunk):
                    self.model.embed.rows = crafted(start)
                    out = self.model.forward(
                        self.tokens,
                        kvpe_cache=self.caches.kvpe,
                        index_kv_cache=self.caches.index,
                        actual_start=start,
                        actual_end=start + chunk,
                    )
                    ttnn.deallocate(out)
                    ttnn.deallocate(self.model.embed.rows)
                    if self.tap is not None:
                        ttnn.deallocate(self.tap.indices)
            ttnn.synchronize_device(mesh_device)
            fdc(
                "prefix",
                tokens=prefix,
                cache_rows=cache_rows,
                written="forward" if steer else "random",
                dispatch_supported=sparse_kv_dispatch_supported(mesh_device, chunk // chips, cache_rows, 2),
                write_s=f"{time.time() - t:.1f}",
            )
        if steer is not None:
            fdc("note", indexer="crafted", steered="yes", hot_kv_stripes=",".join(map(str, hot)))
            self.model.embed.rows = crafted(prefix)
        self.prefix = prefix
        self.ffn = self.model.layers[0].ffn
        assert isinstance(self.ffn, TtMoEBlockFfn), f"Kimi-K3.1 layer {layer_idx} did not build the MoE block"
        self.moe_state = layer_state
        self.metadata = chunk_metadata(mesh_device, prefix, prefix + chunk)
        self.indices = None

    def set_trace_controller(self, controller):
        self.model.set_trace_controller(controller)

    def forward(self):
        out = self.model.forward(
            self.tokens,
            kvpe_cache=self.caches.kvpe,
            actual_isl=STAGE.chunk,
            actual_start=None,
            actual_end=None,
            cache_user_id=0,
            index_kv_cache=self.caches.index,
            metadata=self.metadata,
        )
        if self.tap is not None:
            self.indices = self.tap.indices
        return out

    def drop_indices(self):
        """Frees the top-k tensor an eager forward returned: the capture's forward returns its own."""
        if self.indices is not None:
            ttnn.deallocate(self.indices)
            self.indices = None

    def close(self):
        from models.demos.deepseek_v3_d_p.tests.kimi_k3.synthetic import release

        release(self.model, self.caches)
        for t in self.metadata.scalars:
            ttnn.deallocate(t)
        if isinstance(self.model.embed, HiddenStub):
            ttnn.deallocate(self.model.embed.rows)


class MoeTap:
    """The MoE block's input and output of the next eager call, read to the host (never during a capture)."""

    def __init__(self, monkeypatch, hidden: int):
        self.armed, self.x, self.y = False, None, None
        call = TtMoEBlockFfn.__call__
        tap = self

        def tapped(ffn, x, *args, **kwargs):
            y = call(ffn, x, *args, **kwargs)
            if tap.armed:
                tap.armed = False
                shape = tuple(ffn.mesh.shape)
                out = y[0] if isinstance(y, tuple) else y
                tap.x = gather_rows(x, shape, ffn.options.sp_axis, hidden)
                tap.y = gather_rows(out, shape, ffn.options.sp_axis, hidden)
            return y

        monkeypatch.setattr(TtMoEBlockFfn, "__call__", tapped)


def kimi_moe_pcc(tap: MoeTap, moe_state: dict) -> float:
    """The MoE block on the warm-up's input vs the host reference with the same (biased) router, on strided rows."""
    from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _k3_reference

    rows = torch.linspace(0, tap.x.shape[0] - 1, PCC_SAMPLE_ROWS).long()
    want = _k3_reference(tap.x[rows].to(torch.bfloat16), moe_state)
    return pcc(want, tap.y[rows])


def achieved(layer, rows: list, iteration: int | None = None) -> dict:
    entry = {"moe_rows": rows} if iteration is None else {"iteration": iteration, "moe_rows": rows}
    if layer.indices is not None:
        entry["idx_picks"] = idx_picks(layer.indices)
    return entry


def replay_loop(mesh_device, layer, controller, env: FdcEnv, load_doc: dict, load_path: Path) -> None:
    controller.begin_capture()
    try:
        out = layer.forward()
    except BaseException:
        controller.abort_capture()
        controller.release()
        raise
    controller.end_capture()
    fdc("note", trace_segments=controller.num_segments)
    try:
        start = time.time()
        controller.replay()
        replay_s = time.time() - start
        t = time.time()
        ref = shards(out)
        read_s = time.time() - t
        rows0 = moe_rows(layer.ffn, STAGE.chunk)
        load_doc["achieved"] = [achieved(layer, rows0, 0)]
        write_json(load_path, load_doc)
        warm = load_doc.get("warmup", {}).get("moe_rows")
        fdc("counts", warmup_vs_replay="match" if warm == rows0 else "differ")
        fdc("iteration", n=0, elapsed_s=f"{time.time() - start:.3f}")
        # Enough replays per iteration that the read-back is at most READBACK_SHARE of it, and smoke still reaches
        # its determinism checks inside duration_s.
        cap_s = min(MAX_ITERATION_S, env.duration_s / (env.determinism_reps + 1))
        replays = max(1, math.ceil(read_s * (1 - READBACK_SHARE) / READBACK_SHARE / max(replay_s, 1e-6)))
        replays = max(1, min(replays, int(cap_s / max(replay_s, 1e-6))))
        fdc("replays", per_iteration=replays, replay_s=f"{replay_s:.4f}", readback_s=f"{read_s:.3f}")
        n, next_progress = 1, env.progress_s
        while time.time() - start < env.duration_s:
            for _ in range(replays - 1):
                controller.replay(sync=False)
            controller.replay()
            got = shards(out)
            cols = mesh_device.shape[1]
            differ = [i for i, (a, b) in enumerate(zip(ref, got)) if not torch.equal(bits(a), bits(b))]
            if differ:
                deltas = [shard_delta(ref[i], got[i]) for i in differ]
                fdc(
                    "determinism",
                    n=n,
                    result="differ",
                    mesh=";".join(f"{i // cols},{i % cols}" for i in differ),
                    elements=";".join(str(e) for e, _ in deltas),
                    max_abs=";".join(f"{m:.6g}" for _, m in deltas),
                )
            else:
                fdc("determinism", n=n, result="match")
            elapsed = time.time() - start
            fdc("iteration", n=n, elapsed_s=f"{elapsed:.3f}")
            if next_progress is not None and elapsed >= next_progress:
                fdc("progress", n=n, elapsed_s=f"{elapsed:.3f}")
                next_progress += env.progress_s
            n += 1
        last = n - 1
        if env.mode == "soak" and last > 0:
            load_doc["achieved"].append(achieved(layer, moe_rows(layer.ffn, STAGE.chunk), last))
            write_json(load_path, load_doc)
        fdc("done", iterations=n, duration_s=f"{time.time() - start:.3f}")
    finally:
        controller.release()


@pytest.mark.parametrize("key, mesh_device, device_params", _cases(), indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(0)
def test_fdc_layer(key, mesh_device, device_params, monkeypatch):
    family, layer_idx = CASES[key]
    env = FdcEnv.read(key)
    env.out.mkdir(parents=True, exist_ok=True)
    fabric = os.environ.get("FDC_FABRIC") or STAGE_FABRIC[STAGE.name]
    logger.info(f"{key}: stage {STAGE.name} fabric {fabric} sp_axis {STAGE.sp_axis} chunk {STAGE.chunk}, {env}")
    cmap = chip_map(mesh_device)
    write_json(env.out / "chip_map.json", cmap)
    if env.mode == "map":
        return
    requested = plan(
        key,
        STAGE.name,
        env.pattern,
        env.hot_bias,
        hot_chip=env.hot_chip,
        hot_ubb=env.hot_ubb,
        hot_asic=env.hot_asic,
        hot_tray=env.hot_tray,
        chip_map=cmap,
        steered_indexer=env.indexer != "none",
    )
    load_doc = {"requested": requested}
    load_path = env.out / "load.json"
    write_json(load_path, load_doc)
    if env.indexer == "crafted" and "hot_kv_stripes" not in requested:
        fdc("note", indexer=env.indexer, steered="no")
    bias = hot_bias_vector(key, requested, env.hot_bias)
    mesh_device.enable_program_cache()
    want_pcc = key == "kimi-k3.1-l1"
    tap = MoeTap(monkeypatch, KimiK31Config.EMB_SIZE) if want_pcc else None
    if family == "glm":
        prefix = env.prefix_tokens or 0
        layer = GlmStage(mesh_device, device_params, bias, env.seed, requested, prefix, env.kv_cache_rows)
    else:
        layer = KimiLayer(
            mesh_device,
            layer_idx,
            bias,
            env.seed,
            requested,
            env.prefix_tokens or 0,
            env.kv_cache_rows,
            tap_indices=env.indexer != "none",
        )
    # Set before the eager passes, as production does: the MoE and the sparse-MLA overlap then load and clear their
    # sub-device managers through it, and the capture splits at each.
    controller = SubDeviceTraceController(mesh_device)
    layer.set_trace_controller(controller)
    try:
        if tap is not None:
            tap.armed = True
        t = time.time()
        warm = layer.forward()
        ttnn.synchronize_device(mesh_device)
        logger.info(f"{key}: eager warm-up {time.time() - t:.2f} s")
        splits = layer.ffn._block(STAGE.chunk).splits
        if splits != 1:
            fdc("note", moe_splits=splits, counts="last split only")
        load_doc["warmup"] = achieved(layer, moe_rows(layer.ffn, STAGE.chunk))
        write_json(load_path, load_doc)
        ttnn.deallocate(warm)
        layer.drop_indices()
        if tap is not None:
            fdc("pcc", value=f"{kimi_moe_pcc(tap, layer.moe_state):.6f}")
        # The KV dispatch planner's first call on a plan exchanges it and later calls replay it, another program: a
        # second eager pass compiles the one the capture records.
        ttnn.deallocate(layer.forward())
        layer.drop_indices()
        replay_loop(mesh_device, layer, controller, env, load_doc, load_path)
    finally:
        layer.close()
