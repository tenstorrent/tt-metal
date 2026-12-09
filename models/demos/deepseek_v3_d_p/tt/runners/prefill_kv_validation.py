# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache PCC validation for the DeepSeek / Kimi (MLA) prefill model.

The single home for the block-cyclic KV-cache PCC check and its golden-trace
loaders. There is ONE PCC entrypoint, ``kv_cache_pcc_check`` (reached via
``TtPrefillRuntime.kv_cache_pcc_check``, which forwards here) — golden ``.pt`` or
trace dir + ``real_len``.

It has NO in-repo caller: the prefill runner never PCCs, so the callers are
out-of-tree (tt-llm-engine) and bring-up scripts. Keep the signature in sync with
them. Everything prefixed ``_`` is internal.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import DEFAULT_MODEL, get_adapter
from models.demos.common.prefill.runners.runner_utils import resolve_trace_dir

if TYPE_CHECKING:
    # Type-only: importing the runtime at module load would pull the device/model stack into the
    # host-only callers of the golden loaders (e.g. test_chunked_trace_helpers). The runtime forwards
    # into this module lazily, so by the time these functions run the runtime is already imported.
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

# Model-aware golden trace dir, used only when DEEPSEEK_PREFILL_TRACE_{PT,DIR} are unset.
DEFAULT_PREFILL_TRACE_DIR = get_adapter(os.environ.get("PREFILL_MODEL", DEFAULT_MODEL)).prefill_trace_default
_kv_pt_trace_cache: dict = {}


def _load_kv_pt_trace(pt_path: str) -> dict:
    """Load (and memoize) a `.pt` reference produced by `save_reference_cache`
    (see `utils.transformer_helpers`). Holds `ref_snapshots` + `ref_kvpe_list`;
    we only consume `ref_kvpe_list[i]` shape `[1, 1, seq, kv_lora + qk_rope_head_dim]`
    here. `mmap=True` keeps it lazy on first touch; subsequent layers are zero-copy
    slices into the same backing storage.

    Repeated PCC calls against the same `.pt` reuse one load via the module-level
    cache; the cache lives for the process's lifetime.
    """
    import torch

    cached = _kv_pt_trace_cache.get(pt_path)
    if cached is not None:
        return cached
    cached = torch.load(pt_path, map_location="cpu", weights_only=True, mmap=True)
    if "ref_kvpe_list" not in cached:
        raise KeyError(
            f"DEEPSEEK_PREFILL_TRACE_PT={pt_path} missing 'ref_kvpe_list'. "
            f"Got keys: {list(cached.keys())}. Expected a save_reference_cache .pt."
        )
    _kv_pt_trace_cache[pt_path] = cached
    return cached


def _load_sharded_rows(layer_dir: Path, key: str, start: int, total_len: int) -> "torch.Tensor":
    import torch
    from safetensors import safe_open

    end = start + total_len
    rows = []
    for shard in sorted(layer_dir.glob("rows_*.safetensors"), key=lambda p: int(p.stem.split("_")[1])):
        first, last = (int(x) for x in shard.stem.split("_")[1:3])
        if last <= start or first >= end:
            continue
        with safe_open(shard, framework="pt") as f:
            t = f.get_tensor(key)
        rows.append(t[max(start - first, 0) : min(end - first, t.shape[0])])
    if not rows:
        raise FileNotFoundError(f"{layer_dir} holds no shard covering rows [{start},{end})")
    out = torch.cat(rows, dim=0).to(torch.float32)
    if out.shape[0] != total_len:
        raise FileNotFoundError(f"{layer_dir} shards cover only {out.shape[0]} of rows [{start},{end})")
    return out


def _load_rows(single: Path, sharded: Path, key: str, start: int, total_len: int) -> "torch.Tensor":
    """Rows [start, start + total_len) of one golden stream as float32: one file holding the whole tensor if
    ``single`` exists, else the row shards under ``sharded``. A read short of ``total_len`` raises."""
    from safetensors import safe_open

    if not single.exists():
        return _load_sharded_rows(sharded, key, start, total_len)
    with safe_open(single, framework="pt") as f:
        out = f.get_slice(key)[start : start + total_len].to(torch.float32)
    if out.shape[0] != total_len:
        raise FileNotFoundError(f"{single} covers only {out.shape[0]} of rows [{start},{start + total_len})")
    return out


def _load_golden_kv_post(trace_dir, layer_idx: int, total_len: int, start: int = 0) -> "torch.Tensor":
    """[total_len, 576] golden kv_post_transform for one layer, format-agnostic:
    - DeepSeek: a single kv_cache/layer_N.safetensors holding the full tensor.
    - Kimi (vllm): kv_cache/layer_N/rows_<start>_<end>.safetensors shards, concatenated by start row.

    `start` skips that many golden rows first. A head+tail capture stores the two windows back to
    back, so its tail begins at the head length rather than at the prompt position it represents:
    reaching it needs a row offset, not a longer read. A read short of ``total_len`` raises in either layout.
    """
    root = Path(trace_dir) / "kv_cache"
    key = f"kv_post_transform_layer_{layer_idx}"
    return _load_rows(root / f"layer_{layer_idx}.safetensors", root / f"layer_{layer_idx}", key, start, total_len)


def golden_kvpe_layer(model_config, layer_idx: int) -> int:
    """The golden layer a device KVPE slot of ``layer_idx`` is scored against: the layer itself, or for a KV-sharing
    consumer (Mistral Large 4's 39, 43, ..., 71) its source. A consumer writes its source's record into its own slot
    (tt/mla/kv_sharing.py) and a trace writes no stream for it. ``model_config`` is the adapter's model-constants
    class; one without a ``kv_source_layers`` schedule maps every layer to itself."""
    schedule = getattr(model_config, "kv_source_layers", None)
    return layer_idx if schedule is None else schedule()[layer_idx]


def kvpe_golden_present(trace_dir, layer_idx: int) -> bool:
    """True when ``trace_dir`` carries a KVPE golden for this layer.

    A hybrid stack writes a KV slab on only some layers, so its golden holds only those: Kimi-K3's 1M
    trace ships 24 files for a 93-layer model. A reader walking every layer has to tell "no reference
    for this layer" apart from "reference missing", and both the single-file and the sharded (vllm)
    layouts have to be checked -- the same two reads ``_load_golden_kv_post`` does.
    """
    root = Path(trace_dir) / "kv_cache"
    if (root / f"layer_{layer_idx}.safetensors").exists():
        return True
    return any((root / f"layer_{layer_idx}").glob("rows_*.safetensors"))


def index_golden_present(trace_dir, layer_idx: int | None = None) -> bool:
    """True when ``trace_dir`` carries the indexer-key golden that ``_load_golden_index_k`` reads.

    Some vLLM dumps store only ``dsa/dsa_topk_indices_layer_*``, so a trace can hold a valid KVPE golden
    and no indexer key at all. Callers use this to skip index-cache validation instead of failing on the
    empty ``torch.cat([])`` the loader would hit. Lives next to the loader so the two indexer-key layouts
    (GLM's row-sharded ``dsa/indexer_k_layer_N/``, Kimi-K3.1's single ``indexer/indexer_k_layer_N.safetensors``)
    stay encoded in exactly one place."""
    layer = "*" if layer_idx is None else layer_idx
    root = Path(trace_dir)
    return any(root.glob(f"dsa/indexer_k_layer_{layer}")) or any(
        root.glob(f"indexer/indexer_k_layer_{layer}.safetensors")
    )


def _rebase_index_k_rope(golden_ik: "torch.Tensor", hf_config, position0: int = 0) -> "torch.Tensor":
    """A half-split-roped indexer-key golden re-based onto the device's interleaved rope pairing.

    GLM-5.3 is rope-asymmetric: MLA ropes k_pe half-split while the DSA indexer ropes interleaved, so
    a uniformly-roped trace has to be un-roped, re-paired and re-roped -- not column-permuted.
    Row r was roped at prompt position ``position0 + r``.
    """
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_cos_sin_matrix

    rope_dim = hf_config.qk_rope_head_dim
    n, width = golden_ik.shape[0], golden_ik.shape[-1]
    assert rope_dim % 2 == 0 and width >= rope_dim, f"index key [{n}, {width}] has no {rope_dim}-wide rope half"
    pe, nope = golden_ik[:, :rope_dim].float(), golden_ik[:, rope_dim:]

    def tables(interleave):
        cos, sin = get_cos_sin_matrix(hf_config, interleave=interleave, num_positions=position0 + n)
        assert cos.shape[-1] == rope_dim, f"rope table is {cos.shape[-1]} wide, expected {rope_dim}"
        return cos[0, 0, position0:].float(), sin[0, 0, position0:].float()

    def rot_half_split(x):  # rotate_half: [a, b] -> [-b, a]
        h = rope_dim // 2
        return torch.cat([-x[:, h:], x[:, :h]], dim=-1)

    def rot_interleaved(x):  # [x0, x1, x2, ..] -> [-x1, x0, -x3, ..]
        y = x.reshape(n, rope_dim // 2, 2)
        return torch.stack([-y[:, :, 1], y[:, :, 0]], dim=-1).reshape(n, rope_dim)

    cos_hs, sin_hs = tables(False)
    cos_il, sin_il = tables(True)
    pre = pe * cos_hs - rot_half_split(pe) * sin_hs
    fixed = pre * cos_il + rot_interleaved(pre) * sin_il

    before, after = pe.norm(dim=-1), fixed.norm(dim=-1)
    assert torch.allclose(
        before, after, rtol=1e-4, atol=1e-4
    ), f"re-basing changed the rope half's norm by up to {(before - after).abs().max():.3e}: not a rotation"
    return torch.cat([fixed.to(golden_ik.dtype), nope], dim=-1)


def _load_golden_index_k(
    trace_dir,
    layer_idx: int,
    total_len: int,
    start: int = 0,
    *,
    rope_layout: str = "interleaved",
    hf_config=None,
    position0: int | None = None,
) -> "torch.Tensor":
    """[total_len, index_head_dim] golden indexer key for one layer (post-LayerNorm, natural basis), format-
    agnostic as _load_golden_kv_post: Kimi-K3.1's single indexer/indexer_k_layer_N.safetensors, else GLM's
    row-sharded dsa/indexer_k_layer_N/rows_<start>_<end>.safetensors (concatenated by start row). ``rope_layout`` is
    the pairing the TRACE stored; ``interleaved`` is the device's own, ``half_split`` is re-based.
    ``position0`` is the prompt position of the first returned row, which re-basing rotates by. It
    defaults to ``start``; a windowed (tail) trace stores position ``capture_start + r`` at row r, so
    pass the absolute position there."""
    root = Path(trace_dir)
    key = f"indexer_k_layer_{layer_idx}"
    golden = _load_rows(root / "indexer" / f"{key}.safetensors", root / "dsa" / key, key, start, total_len)
    if rope_layout == "interleaved":
        return golden
    if rope_layout != "half_split":
        raise ValueError(f"unknown index rope layout {rope_layout!r} (expected 'interleaved' or 'half_split')")
    if hf_config is None:
        hf_config = get_adapter(os.environ.get("PREFILL_MODEL", DEFAULT_MODEL)).load_hf_config()
    return _rebase_index_k_rope(golden, hf_config, start if position0 is None else position0)


def kvpe_cache_to_host(kvpe_cache, mesh_device, cfg):
    """Read the engine-owned KVPE cache back to the host once, in either cache format, and return a function giving
    one cache row (``slot * num_layers + local_layer``, the user-major layout) as [max_seq_len, kv_lora + rope]
    float32 in natural token order (the block-cyclic stripes un-rotated). ``cfg`` is the runtime's config.

    The persistent representation is gathered and scaled FP8 reconstructed on the host only, so no BF16 copy of the
    cache is allocated on device."""
    from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import get_sp_mesh_composer
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import is_tp_deduped_kv_cache, striped_cache_to_host

    # Deduped: every (row, col) chip holds a distinct stripe, so reassemble in linear chip order.
    kv_dedup = is_tp_deduped_kv_cache(kvpe_cache.storage, cfg.mesh_shape)
    if kv_dedup:
        # [slots, 1, seq_len_cache, row] in linear chip order
        host = striped_cache_to_host(kvpe_cache.storage, mesh_device, cfg.sp_axis).unsqueeze(1)
    else:
        # TP-replicated: the SP shards concatenate on the sequence dim and only one TP replica is read back.
        host = ttnn.to_torch(
            kvpe_cache.storage, mesh_composer=get_sp_mesh_composer(mesh_device, cfg.sp_axis, concat_dim=2)
        )
    cache_full = kvpe_cache.unpack_host(host).to(torch.float32)
    p = blockcyclic_positions(
        cfg.sp_factor * cfg.tp_factor if kv_dedup else cfg.sp_factor, cfg.chunk_size, cfg.max_seq_len
    )

    def natural(batch_idx: int) -> "torch.Tensor":
        nat = torch.empty(cfg.max_seq_len, cache_full.shape[-1], dtype=torch.float32)
        nat[p] = cache_full[batch_idx, 0]  # un-rotate block-cyclic -> natural order
        return nat

    return natural


def kv_cache_pcc_check(
    pipeline: "TtPrefillRuntime",
    kvpe_cache,
    *,
    slot_id: int,
    n_chunks: int,
    trace_dir=None,
    pt_path_override: str | None = None,
    real_len: int | None = None,
    first_layer_idx: int = 0,
) -> float:
    """Gather the engine-owned KV cache for `slot_id`, un-rotate the block-cyclic layout to natural
    order, and PCC-compare each layer against the golden DeepSeek-R1 `kv_post_transform` trace.
    Returns the min per-layer PCC and asserts (unless PREFILL_STANDALONE_CHUNKED_RECORD_ONLY=1) when
    any layer is below threshold.

    The single PCC entrypoint; its callers are out-of-tree (tt-llm-engine) or bring-up scripts.
    Golden source, in priority order:
      1. `pt_path_override` / DEEPSEEK_PREFILL_TRACE_PT — a save_reference_cache .pt carrying
         ref_kvpe_list[layer] ([1, 1, seq, kv_lora + qk_rope_head_dim], already Meta-interleaved).
      2. `trace_dir` (caller-resolved) — the resolved PREFILL_TRACE_DIR golden, descended via
         resolve_trace_dir.
      3. DEEPSEEK_PREFILL_TRACE_DIR env (default: the longbook_qa 56320 trace) — last-resort fallback.
    A trace dir holds kv_cache/layer_*.safetensors (or a Kimi row-sharded dir) keyed by
    kv_post_transform_layer_<global_layer>.

    `real_len` bounds the compare to written, non-pad positions (a partial last chunk overshoots the
    prompt; falls back to total_len when unset). `first_layer_idx` offsets the golden layer index for
    a pipeline-parallel rank: the device cache holds this rank's `num_layers` slice at local indices,
    but the golden is indexed by global layer (golden layer = first_layer_idx + local_idx).

    Env:
      PREFILL_STANDALONE_CHUNKED_PCC          min per-layer KV-cache PCC threshold (default 0.88)
      PREFILL_STANDALONE_CHUNKED_RECORD_ONLY  "1" -> log PCC only, do not assert
    """

    import torch

    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    cfg = pipeline.config
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer

    assert not resolve_has_indexer(pipeline.hf_config), (
        "kv_cache_pcc_check checks the KVPE cache only, so a sparse/DSA model's index-key cache would go "
        "unchecked. Validate such a cache with the producer's device-less read-back instead of "
        "PREFILL_STANDALONE_PCC / PREFILL_VALIDATE_MIGRATION."
    )
    chunk_size = cfg.chunk_size
    num_layers = cfg.num_layers
    total_len = n_chunks * chunk_size
    # Compare only the REAL tokens. With a partial last chunk (prompt not a multiple of chunk_size),
    # total_len = n_chunks*chunk_size overshoots the prompt by the padding; real_len (the last chunk's
    # actual_end) bounds the compare to written, non-pad positions. Falls back to total_len for the
    # exact-multiple case (real_len unset).
    compare_len = real_len if real_len is not None else total_len

    pt_path = (pt_path_override or os.environ.get("DEEPSEEK_PREFILL_TRACE_PT", "")).strip()
    if pt_path:
        if not Path(pt_path).is_file():
            raise FileNotFoundError(f"DEEPSEEK_PREFILL_TRACE_PT={pt_path} does not exist or is not a file")
        kv_pt = _load_kv_pt_trace(pt_path)["ref_kvpe_list"]
        if len(kv_pt) < first_layer_idx + num_layers:
            raise RuntimeError(
                f"DEEPSEEK_PREFILL_TRACE_PT={pt_path} has {len(kv_pt)} layers in ref_kvpe_list "
                f"but this rank needs global layers [{first_layer_idx}, {first_layer_idx + num_layers}); "
                f"pick a .pt that matches the runner's layer count."
            )
        resolved_dir = None
    elif trace_dir is not None:
        # Caller passes the PREFILL_TRACE_DIR golden; descend to the dir holding it.
        resolved_dir = resolve_trace_dir(trace_dir)
        kv_pt = None
    else:
        resolved_dir = Path(os.environ.get("DEEPSEEK_PREFILL_TRACE_DIR", DEFAULT_PREFILL_TRACE_DIR))
        if not resolved_dir.exists():
            raise FileNotFoundError(
                f"golden trace dir not found: {resolved_dir} "
                "(set DEEPSEEK_PREFILL_TRACE_DIR or DEEPSEEK_PREFILL_TRACE_PT, or pass trace_dir)"
            )
        kv_pt = None

    threshold = float(os.environ.get("PREFILL_STANDALONE_CHUNKED_PCC", "0.88"))
    record_only = os.environ.get("PREFILL_STANDALONE_CHUNKED_RECORD_ONLY", "0") == "1"
    kv_lora = pipeline.hf_config.kv_lora_rank
    natural_layer = kvpe_cache_to_host(kvpe_cache, pipeline.mesh_device, cfg)
    logger.info(f"[kv-pcc] device KV cache vs golden kv_post_transform (slot={slot_id}, per layer):")
    min_pcc = 1.0
    failures = []
    for i in range(num_layers):
        # user-major slot layout: cache batch index = slot_id * num_layers + local_layer_idx
        global_layer = first_layer_idx + i  # golden trace is indexed by global layer (PP rank offset)
        dev_cache = natural_layer(slot_id * num_layers + i)[:compare_len]

        if kv_pt is not None:
            # ref_kvpe_list[global_layer] = ref_cache.key_cache[global_layer] from HF's DynamicCache
            # after the HF model's MLA forward. Per tests/test_prefill_transformer.py (canonical KVPE
            # PCC, lines ~664-671), this tensor is ALREADY in the device's rotary basis — pe is compared
            # directly with no re-interleave. Applying HF->Meta to it produces noise.
            g_post = kv_pt[global_layer][0, 0, :compare_len].to(torch.float32)
        else:
            # The safetensors trace stores `kv_post_transform_layer_<global_layer>` in HF half-split
            # layout (single-file DeepSeek or Kimi's row-sharded dir — _load_golden_kv_post auto-detects);
            # nope (kv_lora) compares directly, the pe slice is re-interleaved to Meta below. Load only
            # the populated [:compare_len] positions.
            g_post = _load_golden_kv_post(resolved_dir, global_layer, compare_len)
        _, pcc_nope = comp_pcc(g_post[:, :kv_lora], dev_cache[:, :kv_lora])
        ref_pe = g_post[:, kv_lora:]
        if kv_pt is not None:
            ref_pe_for_comp = ref_pe  # already Meta-interleaved (HF DynamicCache from save_reference_cache)
            basis_tag = "direct"
        else:
            d = ref_pe.shape[-1]
            ref_pe_for_comp = torch.stack([ref_pe[:, : d // 2], ref_pe[:, d // 2 :]], dim=-1).reshape(
                -1, d
            )  # HF -> Meta
            basis_tag = "interleaved"
        _, pcc_pe = comp_pcc(ref_pe_for_comp, dev_cache[:, kv_lora:])
        layer_pcc = min(pcc_nope, pcc_pe)
        min_pcc = min(min_pcc, layer_pcc)
        logger.info(
            f"  cache layer local={i} global={global_layer} PCC: "
            f"nope={pcc_nope:.6f} pe({basis_tag})={pcc_pe:.6f} -> {layer_pcc:.6f}"
        )
        if layer_pcc < threshold:
            failures.append((global_layer, layer_pcc))

    logger.info(f"[kv-pcc] KV cache min PCC across {num_layers} layers: {min_pcc:.6f} (threshold {threshold})")
    # stdout, not a log line: callers (tests / orchestrators) parse this.
    print(
        f"[standalone-chunked] kv_cache_pcc_complete slot={slot_id} n_chunks={n_chunks} "
        f"total_len={total_len} compare_len={compare_len} min_pcc={min_pcc:.6f}"
    )
    if failures:
        msg = "; ".join(f"layer {layer} PCC {pcc:.6f} < {threshold}" for layer, pcc in failures)
        if record_only:
            logger.warning(f"[kv-pcc] sub-threshold PCC (record-only, not asserted): {msg}")
        else:
            raise AssertionError(f"[kv-pcc] KV cache PCC below {threshold}: {msg}")
    else:
        logger.success(f"[kv-pcc] KV cache PCC PASSED (min {min_pcc:.6f} >= {threshold})")
    return min_pcc
