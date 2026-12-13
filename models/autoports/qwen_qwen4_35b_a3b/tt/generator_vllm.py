# SPDX-License-Identifier: Apache-2.0
"""vLLM / vllm-tt-plugin adapter for Qwen4-35B-A3B on QB2 (P300x2, mesh 1x4): SKELETON over a host-only stub model.

Interface source of truth: vllm-tt-plugin docs/MODEL_INTERFACE.md, MODEL_SETUP.md, MODEL_EXECUTION.md,
MODEL_LIFECYCLE.md, MODEL_CAPABILITIES.md, DECODE_RELOAD_CONTRACT.md at the commit pinned in doc/SERVING.md.

Registration (own architecture name, so vLLM's built-in Qwen4Exp* classes are never used):
    TT_MODEL_CLASS_OVERRIDES="Qwen4TTForCausalLM=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4TTForCausalLM"
    vllm serve ... --hf-overrides '{"architectures":["Qwen4TTForCausalLM"]}'
(key WITHOUT the "TT" prefix: the plugin then registers both "Qwen4TTForCausalLM" (vLLM validates this name) and
"TTQwen4TTForCausalLM" (what the platform resolves); the checkpoint architecture "Qwen4MoeForConditionalGeneration" is unused).
Also needed in every vLLM process: tools/qwen4_vllm_shim (registers the qwen4_moe HF config type, see doc/SERVING.md).

PLUG-IN POINTS for the real model are marked `# >>> REAL MODEL:`.  Everything else (capabilities, KV spec with the
GDN state in vLLM blocks (MambaSpec), call signatures, the decode reload contract, slot remap, mrope tuple, sampling
rules, warmup hooks) is the part that must stay as is.  `Qwen4StubModel` (tt/stub_model.py) is a deterministic toy with
the same interface and state shape, so this file serves end to end today (tools/serve_run.sh --profile qwen4).

Design choices for the hybrid model (40 layers: 30 GDN + 10 full attention, QSA), from the plugin docs:
  * GDN/conv state lives in vLLM state blocks (`MambaSpec`), not in model-owned slots: the model reads the start state
    from `mamba_state.groups[g].start_blocks[row]` and writes the end state to `windows[row, 0]` (docs MODEL_EXECUTION
    "Recurrent state blocks").  Row moves then need no state gather and preemption/resume just re-prefills.
  * prefix caching (`supports_prefix_caching`, vLLM `mamba_cache_mode=align`) works through those blocks: a hit arrives as
    `start_pos` = cached length (a multiple of the attention block size) and `start_blocks` naming the kept state block.
    Needs `supports_chunked_prefill`, prefix_cache_retention_interval 0, prefix_match_unit == block size.
  * reference implementation of the same pattern on device: models/demos/blackhole/qwen36 (tt/kv_cache_spec.py,
    tt/gdn_block_state.py, tt/qwen36_vllm.py).
"""

import json
import os
import time

import torch
from loguru import logger

from models.autoports.qwen_qwen4_35b_a3b.tt.stub_model import (  # >>> REAL MODEL: import the TT model
    Qwen4StubModel,
    StubCache,
)

try:  # the plugin applies fabric_config before opening the mesh; importing ttnn does not open the device
    import ttnn

    _FABRIC = {
        "config": ttnn.FabricConfig.FABRIC_2D_TORUS_X  # tt/mk/mesh.py: the fused decode programs' fabric
        if os.environ.get("QWEN4_BACKEND", "real") == "real"
        else ttnn.FabricConfig.FABRIC_1D_RING
    }
except Exception:  # host-only unit tests
    _FABRIC = None

_BACKEND = os.environ.get("QWEN4_BACKEND", "real")  # real: tt/generator.py (the TT model); stub: tt/stub_model.py
_PREFIX_CACHING = os.environ.get("QWEN4_PREFIX_CACHING", "1") == "1"  # skeleton default off; flip once the model's
# prefill resumes from a state block (see "prefix caching" in doc/SERVING.md)
_MAX_CONTEXT = 1048576
# image input (workstream V): QWEN4_VISION=1 registers the adapter as a vLLM multimodal (image) model; default off = the
# text-only class and code path exactly as before (tt/vision_vllm.py, tt/vision_host.py)
_VISION = os.environ.get("QWEN4_VISION", "0") == "1"
_TP = 4  # QB2 mesh (1, 4)

# QWEN4_FAST_HOST_SAMPLER=1 (opt-in): candidate-only top-k / top-p host sampler (tt/fast_host_sampler.py) for
# host-sampled decode steps (penalties / min_p / json_schema / logprobs rows). Same mask and distribution, ~36 -> 0.4 ms
try:
    from models.autoports.qwen_qwen4_35b_a3b.tt import fast_host_sampler as _FHS

    if _FHS.maybe_install():
        logger.info("Qwen4: fast host sampler installed (QWEN4_FAST_HOST_SAMPLER=1)")
except ImportError:  # no plugin (host-only unit tests)
    pass


# decode batch buckets on by default when served, up to max_num_seqs 16 (auto: 1, 2, 4, 8, 16 below max_num_seqs; one
# bucket above QWEN4_BUCKET_AUTO_MAX 16): one or a few users run the small stacks' trace. Known limit, ruled acceptable
# by the user (evals are the hard limit): the B 16 stack is not bitwise to B <= 8, so a request crossing 8 <-> 16 under
# load is not reproducible run to run (REPORT known limits, doc/AB_buckets.md). QWEN4_DECODE_BUCKETS=none: one bucket
os.environ.setdefault("QWEN4_DECODE_BUCKETS", "auto")
os.environ.setdefault("QWEN4_BUCKET_AUTO_MAX", "16")


def _bucket_extra_bytes(max_seqs: int) -> tuple:
    """(buckets, DRAM bytes per chip) the decode buckets beyond max_num_seqs take (QWEN4_DECODE_BUCKETS): per extra
    bucket stack its own small tensors (QWEN4_BUCKET_BASE_GB), plus one GR weight copy per extra GR layout variant
    (QWEN4_BUCKET_GR_GB; B <= 8 stacks share the ng16x variant under QWEN4_BUCKET_XL=1). Measured (bk_t2): a B=1 stack on a B=8 generator +8 MB per chip; bk_t5 (QWEN4_BUCKET_INVARIANT): B 1 / 2 / 4 +17 / 16 / 17 MB
    """
    from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import decode_buckets

    bks = decode_buckets(max_seqs)
    xl = os.environ.get("QWEN4_BUCKET_XL", "1") == "1"

    def variant(b, top):
        if b > 16:
            return "ng32h2"
        if b > 8:
            return "ng32x"
        return "ng16x" if (b >= 5 or (xl and not top)) else "ng16"

    var = {variant(b, b == max_seqs) for b in bks}
    base = float(os.environ.get("QWEN4_BUCKET_BASE_GB", "0.02"))
    gr = float(os.environ.get("QWEN4_BUCKET_GR_GB", "0.72"))
    return bks, int(((len(bks) - 1) * base + (len(var) - 1) * gr) * 1e9)


def _plugin_has_mamba_state():
    """vllm-tt-plugin with MambaSpec recurrent-state blocks (plugin 557c89f, #346, and later)"""
    import importlib.util

    try:
        return importlib.util.find_spec("vllm_tt_plugin.mamba_state") is not None
    except Exception:  # noqa: BLE001  (no plugin installed: host-only tests)
        return True


# QWEN4_STATE_IN_MODEL=1: GDN state stays in the model's slot rows for the whole request (attention specs only, no
# MambaSpec, no prefix caching through vLLM): the only mode a plugin without MambaSpec support (the agentic-models pin
# f6fe76b + its patches) can serve. auto (default): on when the installed plugin has no MambaSpec support.
_STATE_IN_MODEL = {"1": True, "0": False}.get(os.environ.get("QWEN4_STATE_IN_MODEL", "auto"))
if _STATE_IN_MODEL is None:
    _STATE_IN_MODEL = not _plugin_has_mamba_state()
if _STATE_IN_MODEL:
    _PREFIX_CACHING = False


def _mesh_tp():
    mesh = os.environ.get("MESH_DEVICE", "P300x2")
    return {"P300x2": 4, "P150x4": 4, "T3K": 8, "N300": 2, "P300": 2}.get(mesh, _TP)


def _text_cfg(cfg):
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)


def _is_mamba_entry(entry):
    """per_layer_specs entry: (shape, dtype, tensor_idx) for attention, (shapes, dtypes, tensor_idx) for MambaSpec."""
    return isinstance(entry[0][0], (tuple, list))


def _decode_context_token_limits(max_num_seqs):
    from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC

    return GC.decode_context_token_limits(int(max_num_seqs))


_SPEC_K = int(os.environ.get("QWEN4_SPEC_K", "0"))
# QWEN4_SPEC=mtp (with QWEN4_SPEC_K > 0): the checkpoint's MTP head drafts on device (custom_class
# vllm_tt_plugin.model_owned_drafter launch; tt/spec_gen.py propose, tt/spec_mtp.py)
_SPEC_MTP = _SPEC_K > 0 and os.environ.get("QWEN4_SPEC", "").strip().lower() == "mtp"
# QWEN4_SPEC_ASYNC=1 (default 0 until validated): declare supports_async_spec_decode, so a speculating server keeps
# vLLM async scheduling (plugin SPEC_DECODE_CONTRACT 4c): verifies stay serialized (their ids are read in the call),
# ordinary decode steps (more live rows than the chain stacks, steady decode) overlap again
_SPEC_ASYNC = _SPEC_K > 0 and os.environ.get("QWEN4_SPEC_ASYNC", "0") == "1"
# QWEN4_SPEC_CHAIN=1 (M4b, with QWEN4_SPEC_ASYNC=1, QWEN4_SPEC=mtp, QWEN4_MTP_DEV=1): declare
# supports_chained_spec_verify, so the runner submits verify n + 1 over the unread verify n and the device builds its rows
# (tt/spec_gen.py verify_chained; the plugin's MODEL_INTERFACE "Chained speculative verification")
_SPEC_CHAIN = _SPEC_ASYNC and _SPEC_MTP and os.environ.get("QWEN4_SPEC_CHAIN", "0") == "1"
# proposes with live rows <= N before a plain stack switches to a chain stack (see propose_draft_tokens)
_SPEC_HOLD = int(os.environ.get("QWEN4_SPEC_HOLD", "256"))


class _Handle:
    """Opaque decode output (the real model returns ttnn tensors / events here)."""

    def __init__(self, data, is_tokens):
        self.data, self.is_tokens = data, is_tokens


class Qwen4TTForCausalLM:
    # ---- declarations the plugin reads BEFORE the model is constructed (class level) ------------------------------
    model_capabilities = {
        "supports_chunked_prefill": True,  # prefill_forward resumes at any start_pos (needed for align + prefix cache)
        # >>> REAL MODEL: set False if prefill cannot continue from inside an attention KV block; the scheduler then
        # aligns every non-final chunk to the attention block size.
        # real: QSA prefill never resumes inside an indexer group (non-final chunks end on 1024-token blocks)
        "supports_prefill_resume_inside_kv_block": _BACKEND == "stub",
        "supports_prefix_caching": _PREFIX_CACHING,
        "supports_async_decode": True,  # split decode_forward(read_from_device=False)/read_decode_output/process_*
        "supports_sample_on_device": True,
        "max_device_top_k": 32,  # the device sampler's real candidate bound; greedy rows are unaffected
        "supports_device_penalties": False,  # penalties -> host sampling for the whole batch
        # the QSA batch-sum limit per decode step (rows sharing prefix blocks can sum past the pool): the plugin keeps
        # requests waiting / preempts the newest past it (tbperf REQUESTS 11:21Z option 1; coordinator 13:25Z GO, default
        # on). QWEN4_DECODE_ADMIT=0 turns it off (then a shared-prefix batch past the limit decodes NaN, as RC1 did)
        **({"decode_context_token_limits": _decode_context_token_limits}
           if _BACKEND == "real" and os.environ.get("QWEN4_DECODE_ADMIT", "1") != "0" else {}),  # fmt: skip
        **({"fabric_config": _FABRIC} if _FABRIC else {}),
        # state in the model: a continuing chunked prefill must keep the slot holding its GDN state (agentic-models
        # plugin patch vllm-tt-plugin-prefill-state-slot-continuation)
        # state in the model: the plugin's prefill_sampling_mask (False = an intermediate chunk) tells a chunk that
        # continues from one that ends the prompt (there is no mamba_state.intermediate_prefill_mask)
        **({"preserve_prefill_state_slots": True, "supports_prefill_sampling_mask": True} if _STATE_IN_MODEL else {}),
        # speculative decoding (workstream S, QWEN4_SPEC_K > 0, default off; tt/spec_gen.py): verify steps answer
        # argmax_ids; a sampled row's column is the device draw at that position (head: (seed, position) hash), so
        # the plugin's id walk is exact for sampled requests too
        **({"supports_spec_decode": True, "spec_ids_are_sampled": True} if _SPEC_K > 0 else {}),
        **({"spec_requirements": ["device_propose"]} if _SPEC_MTP else {}),
        **({"supports_async_spec_decode": True} if _SPEC_ASYNC else {}),
        **({"supports_chained_spec_verify": True} if _SPEC_CHAIN else {}),
    }
    decode_input_update_contract = (
        1  # plugin sends reload_inputs / reload_page_table / reload_sampling_params / reset_sampling_state
    )

    # vLLM inspects this protocol before it selects the TT loader; execution never goes through it.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("TT plugin calls prefill_forward/decode_forward")

    def forward(self, input_ids, positions):
        raise NotImplementedError("TT plugin calls prefill_forward/decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("the TT model owns the LM head and sampling")

    # ---- KV budget and specs (class callables, called before the model exists) --------------------------------------
    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        """speculative decoding (plugin docs/SPEC_DECODE_CONTRACT.md): K <= QWEN4_SPEC_K (<= 2, the PLE chain ring),
        argmax_ids accept, drafts from the plugin's proposer (ngram) or none of ours yet. Steps with more live rows
        than the largest chain stack (QWEN4_SPEC_USERS) run the plain stack inside the verify call"""
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        if _SPEC_K <= 0:
            return SpecReject("Qwen4: speculative decoding is off (QWEN4_SPEC_K=0)")
        k = min(int(requested_k), _SPEC_K)
        if k < 1:
            return SpecReject(f"Qwen4: requested k {requested_k}", supported_k=tuple(range(1, _SPEC_K + 1)))
        return SpecPlan(effective_k=k, lanes_per_request=k + 1, extra_bytes_per_seq=0, extra_bytes_per_token=0,
                        accept_modes=("argmax_ids",), drafter_state="internal",
                        k_by_rows=((max(int(max_num_seqs), 1), k),),
                        # ordinary [B, 1] decodes are served (before_plain / stay_on_chain): sampled requests (card
                        # sampling, spec_ids_are_sampled) are admitted instead of refused
                        supports_narrow_decode=True)  # fmt: skip

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name="", num_devices=4, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kw
    ):
        """KV token pool shared by all requests.  The plugin does NOT measure free DRAM: set this from the DRAM measured
        free after the weights load (>>> REAL MODEL), or QWEN4_KV_POOL_TOKENS.  Must admit one max_model_len request."""
        if _BACKEND != "real":
            env = os.environ.get("QWEN4_KV_POOL_TOKENS")
            return int(env) if env else max(262144, int(max_model_len or 0))
        from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC

        seqs = int(max_num_seqs or 32)
        pool = cls._pool_tokens(GC, seqs, max_model_len)
        if _SPEC_MTP and not os.environ.get("QWEN4_KV_POOL_TOKENS"):
            # the MTP drafter's layer 40 KV (DeviceState layers 0..40): one more attention layer over the same blocks
            pool = pool * GC.N_QSA // (GC.N_QSA + 1) // GC.VB * GC.VB
        # the QSA batch-sum limit of the B 2-7 bucket stacks (23 QSA cores; the generator refuses to start past it),
        # also over a pinned QWEN4_KV_POOL_TOKENS: bk_agentic8b (687104 from the measurement) and CI 47874139911 /
        # 47879390601 (vLLM's align-mode blocks on top of the pool) failed at start
        bks = GC.decode_buckets(seqs)
        cap = GC.qsa_pool_cap(bks, seqs, int(max_model_len or 65536), _PREFIX_CACHING, _SPEC_K)
        if cap is not None and pool > cap:
            logger.warning(f"Qwen4 KV pool {pool} tokens capped to {cap}: the QSA batch-sum limit of decode buckets "
                           f"{[b for b in bks if 2 <= b <= 7]} on {os.environ.get('QMK_QSA_MIN_CORES', 23)} QSA cores "
                           f"(+ {GC.vllm_extra_blocks(seqs, _PREFIX_CACHING, _SPEC_K)} vLLM blocks on top of the pool; "
                           f"QWEN4_POOL_LONG_CORES={os.environ.get('QWEN4_POOL_LONG_CORES')} "
                           f"QMK_QSA_LONG_MAXB={os.environ.get('QMK_QSA_LONG_MAXB')} pid {os.getpid()})")  # fmt: skip
            pool = cap
        if max_model_len and pool < int(max_model_len):
            raise ValueError(f"KV pool {pool} tokens < max_model_len {max_model_len} at {seqs} seqs")
        return pool

    @classmethod
    def _pool_tokens(cls, GC, seqs, max_model_len):
        """the pool before the QSA cap: QWEN4_KV_POOL_TOKENS, the measured DRAM plan, or the static plan"""
        env = os.environ.get("QWEN4_KV_POOL_TOKENS")
        if env:
            return int(env)
        if os.environ.get("QWEN4_DRAM_MEASURED", "1") == "1":
            # measured headroom (QWEN4_DRAM_PEAK=1 served init, tools/dram_measured.json): the warm-up's prefill
            # workspace (qsa_prefill.warm ~250 MB buffers) is in the measurement, not a guessed reserve
            m = GC.dram_plan_measured(
                seqs, max_ctx=int(max_model_len or 65536)
            )  # raises when there is no measurement: never the static plan (OOMs)
            if _PREFIX_CACHING:
                # mamba_cache_mode align: vLLM's MambaSpec sizing gives each running request 2 state blocks per GDN
                # group instead of 1 (pfx_val 14:00Z: 715 blocks for pool 616448 = 602 + 16 x 7 + 1, vs 705 = 640 +
                # 16 x 4 + 1 in mode none, where the measurement was taken). The measurement holds for its total block
                # count, so the pool gives up the extra blocks: same total for the same headroom
                extra = seqs * (GC.N_GDN // GC.N_QSA) * GC.VB
                m["align_extra_tokens"] = extra
                m["pool_tokens"] = max(0, (m["pool_tokens"] - extra) // GC.VB * GC.VB)
            if _SPEC_K > 0:  # MambaSpec num_speculative_blocks: K more state blocks per GDN group per request
                sx = seqs * _SPEC_K * (GC.N_GDN // GC.N_QSA) * GC.VB
                m["spec_extra_tokens"] = sx
                m["pool_tokens"] = max(0, (m["pool_tokens"] - sx) // GC.VB * GC.VB)
            bks, bb = _bucket_extra_bytes(seqs)
            if bb:  # the extra decode buckets' stacks come out of the pool
                m["bucket_extra_gb"], m["buckets"] = bb / 1e9, bks
                m["pool_tokens"] = max(0, (m["pool_tokens"] - bb // int(m["kv_bytes_per_token"])) // GC.VB * GC.VB)
            logger.info(f"Qwen4 DRAM plan (measured, per chip): {m}")
            if max_model_len and m["pool_tokens"] < int(max_model_len):
                raise ValueError(f"KV pool {m['pool_tokens']} tokens < max_model_len {max_model_len} ({m})")
            return m["pool_tokens"]
        plan = GC.dram_plan(slots=seqs)
        pool = plan["pool_tokens"]
        if os.environ.get("QWEN4_POOL_SEQ_BLOCKS", "0") == "1":
            # the plugin's MambaSpec sizing (_mamba_hybrid_num_blocks) adds blocks the token budget does not count,
            # each one VB tokens of the same per-layer device pool: per running request one output-reservation block
            # per attention group (1) and one state block per GDN group (N_GDN / N_QSA = 3), plus the null block.
            # serve_b16: pool 798720 = 780 blocks, vLLM allocated 845 = 780 + 16 x 4 + 1 (+0.72 GB/chip, DRAM OOM)
            extra = (seqs * (1 + GC.N_GDN // GC.N_QSA) + 1) * GC.VB
            plan["seq_blocks_tokens"] = extra
            pool = max(0, (pool - extra) // GC.VB * GC.VB)
            plan["pool_tokens"] = pool
        logger.info(f"Qwen4 DRAM plan (per chip): {plan}")
        if max_model_len and pool < int(max_model_len):
            raise ValueError(f"KV pool {pool} tokens < max_model_len {max_model_len} at {seqs} seqs ({plan})")
        return pool

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """One FullAttentionSpec per full-attention layer, one MambaSpec per GDN layer (names `model.layers.<i>.*` with
        the decoder layer index, GDN layers included).  Page of every layer = one unified page: the attention page is
        2 (K,V) * block * kv_heads_per_device * head_dim * 2 B; the GDN state page (fp32 [Nv/tp,128,128] + bf16 conv
        history) must fit in it, which picks the attention block size (1024 for TP4: 512 would be 0.5 MiB < 0.54 MiB).
        """
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

        tc = _text_cfg(vllm_config.model_config.hf_config)
        cc = vllm_config.cache_config
        tp = _mesh_tp()
        n_kv, head_dim = int(tc.num_key_value_heads), int(tc.head_dim)
        local_kv = max(1, n_kv // tp)
        nv, dk, dv = int(tc.linear_num_value_heads) // tp, int(tc.linear_key_head_dim), int(tc.linear_value_head_dim)
        conv_ch = (2 * int(tc.linear_num_key_heads) * dk + int(tc.linear_num_value_heads) * dv) // tp
        shapes = ((nv, dk, dv), (int(tc.linear_conv_kernel_dim) - 1, conv_ch))
        dtypes = (torch.float32, torch.bfloat16)
        state_bytes = nv * dk * dv * 4 + (shapes[1][0] * shapes[1][1]) * 2
        block = max(32, int(cc.block_size or 32))
        while 2 * block * local_kv * head_dim * 2 < state_bytes:
            block *= 2
        if _STATE_IN_MODEL:
            # attention layers only, named by attention ordinal (the order the plugin hands them to
            # allocate_kv_cache_per_layer); the block size stays the one the MambaSpec layout picks (the generator's VB)
            # (num_head_slots is not a FullAttentionSpec field before vLLM 0.33; the pinned plugin divides num_kv_heads by
            # the mesh size itself, _kv_cache_shape)
            attn = FullAttentionSpec(block_size=block, num_kv_heads=n_kv, head_size=head_dim, dtype=torch.bfloat16)
            specs = {f"model.layers.{j}.self_attn": attn for j in range(list(tc.layer_types).count("full_attention"))}
            logger.info(
                f"Qwen4 KV spec: attention block {block}, page {attn.page_size_bytes} B, GDN state in the model"
            )
            return specs
        attn = FullAttentionSpec(
            block_size=block, num_kv_heads=n_kv, num_head_slots=local_kv, head_size=head_dim, dtype=torch.bfloat16
        )
        mode = getattr(cc, "mamba_cache_mode", None) or "none"
        mamba_len = getattr(cc, "mamba_block_size", None) or vllm_config.model_config.max_model_len
        ckb = int(os.environ.get("QWEN4_PF_CKPT_BLOCKS", "0")) if mode == "align" else 0
        gdn = MambaSpec(
            shapes=shapes,
            dtypes=dtypes,
            page_size_padded=attn.page_size_bytes,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            mamba_cache_mode=mode,
            # speculative decoding: the plugin requires num_speculative_tokens extra blocks (upstream MambaBase); the
            # real model keeps its draft states in device slots (tt/spec_gen.py) and never reads them
            num_speculative_blocks=int(getattr(vllm_config.speculative_config, "num_speculative_tokens", 0) or 0)
            if getattr(vllm_config, "speculative_config", None) is not None
            else 0,
            # QWEN4_PF_CKPT_BLOCKS=1 (align mode): one prefill checkpoint block per request. vLLM then schedules an
            # agent call's new tokens in one step past the last cacheable block boundary, and the generator writes
            # the state at that boundary into the reserved block (generator.prefill: checkpoint_positions). With 0,
            # vLLM ends the chunk at that boundary and the tail is a second prefill step (agentic soak agt1:
            # 2-3 steps per call at ~270 ms fixed each)
            num_prefill_checkpoint_blocks=ckb,
            # vLLM requires an alignment with checkpoint blocks: checkpoint offsets from the query start are multiples
            # of it. The attention block keeps the cut on a prefix-cache boundary (and a GDN 32-token chunk boundary)
            prefill_checkpoint_alignment=block if ckb else None,
            # none: one state block per request for its whole life (a multiple of the attention block);
            # align: state blocks have the attention block size.  0 prefill checkpoint blocks: vLLM ends a chunk at the
            # last cacheable position instead (>>> REAL MODEL may set num_prefill_checkpoint_blocks=1 and write them).
            block_size=block if mode == "align" else -(-int(mamba_len) // block) * block,
        )
        specs = {}
        for i, kind in enumerate(tc.layer_types):
            specs[f"model.layers.{i}.self_attn" if kind == "full_attention" else f"model.layers.{i}.linear_attn"] = (
                attn if kind == "full_attention" else gdn
            )
        logger.info(f"Qwen4 KV spec: attention block {block}, page {attn.page_size_bytes} B, mamba mode {mode}")
        return specs

    # ---- construction ------------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kw
    ):
        """Called once, after the plugin opened the mesh.  max_batch_size = max_num_seqs (all lanes)."""
        from vllm.transformers_utils.config import uses_mrope

        if tt_data_parallel != 1:
            raise ValueError("Qwen4 QB2 serves DP=1 (TP4 over the 1x4 mesh)")
        if not 1 <= max_batch_size <= 32 or not 1 <= max_seq_len <= _MAX_CONTEXT:
            raise ValueError(
                f"serving dimensions outside the model contract: batch {max_batch_size}, context {max_seq_len}"
            )
        t0 = time.time()
        if _BACKEND == "real":
            from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator

            gen = Qwen4Generator(mesh_device, max_batch_size=max_batch_size, max_seq_len=max_seq_len)
            assert isinstance(gen, Qwen4Generator), type(gen)
            # served_check / serve_run.sh parse this line: no PASS unless the server reports the backend it was asked for
            logger.info(f"QWEN4_BACKEND_CLASS={type(gen).__name__} backend=real")
            logger.info(f"Qwen4 generator (real) constructed in {time.time() - t0:.1f}s")
            return cls(gen, max_batch_size, max_seq_len, request_specific_rope=bool(uses_mrope(hf_config)), real=True)
        if _BACKEND != "stub":
            raise ValueError(f"QWEN4_BACKEND={_BACKEND!r}: expected real or stub")
        model = Qwen4StubModel(max_batch_size, vocab_size=int(_text_cfg(hf_config).vocab_size))
        logger.info(f"QWEN4_BACKEND_CLASS={type(model).__name__} backend=stub")
        logger.info(f"Qwen4 stub model constructed in {time.time() - t0:.1f}s (mesh shape {tuple(mesh_device.shape)})")
        return cls(model, max_batch_size, max_seq_len, request_specific_rope=bool(uses_mrope(hf_config)))

    def __init__(self, model, max_batch_size, max_seq_len, request_specific_rope=False, *, vllm_config=None, prefix="",
                 real=False):  # fmt: skip
        # `vllm_config` in the signature is REQUIRED: vLLM's is_vllm_model() checks for it, and without it
        # `--runner generate` fails ("This model does not support --runner generate").
        self.model = model
        self.real = real  # model is a tt/generator.py Qwen4Generator
        self.captured = False
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        self.request_specific_rope = request_specific_rope  # prefill must then return (out, rope_deltas)
        # Decode batch buckets the model has traces for; decode pads to the nearest one that fits (else max_num_seqs).
        self.tt_supported_decode_batch_sizes = sorted(
            {b for b in (1, 2, 4, 8, 16, 32) if b < max_batch_size} | {max_batch_size}
        )
        if real:  # one traced bucket (= max_num_seqs) until decode stacks of several B share one PLE ring
            self.tt_supported_decode_batch_sizes = [max_batch_size]
        self.model_capabilities = dict(type(self).model_capabilities)  # instance copy: runtime reads it directly
        self.cache = None
        self._step_log = os.environ.get(
            "QWEN4_STEP_LOG"
        )  # jsonl, one line per prefill/decode step (host-sampled steps are not logged by the plugin)
        self.stats = dict(prefill=0, decode=0, host_sampled=0, device_sampled=0)
        if _VISION:  # load the host vision tower now (not inside the first image request's prefill step)
            self._vision_encoder()

    def _log_step(self, **kw):
        if self._step_log:
            with open(self._step_log, "a") as f:
                f.write(json.dumps(dict(t=time.time(), **kw)) + "\n")

    # ---- KV allocation -----------------------------------------------------------------------------------------------
    def allocate_kv_cache_per_layer(self, per_layer_specs):
        """per_layer_specs: one entry per decoder layer, in layer order.  Attention entries are (shape, dtype, tensor_idx)
        with shape (num_blocks, heads_per_device, block_size, head_dim); MambaSpec entries are (shapes, dtypes, tensor_idx).
        Layers with the same tensor_idx share one buffer (the GDN layer at position j of each state group lives inside the
        K/V buffers of attention layer slot j, at its own block ids).  The return value is passed back as `kv_cache`.
        >>> REAL MODEL: allocate ttnn K/V per tensor_idx (bfp8, TILE, DRAM), alias the GDN state pages inside them; allocate
        only after the weights are loaded and warm up/capture traces over THIS cache."""
        if self.real:
            self.model.allocate(list(per_layer_specs), _is_mamba_entry)
            self.cache = self.model.state
            return self.cache
        attn = [e for e in per_layer_specs if not _is_mamba_entry(e)]
        mamba = [e for e in per_layer_specs if _is_mamba_entry(e)]
        shape = tuple(int(x) for x in attn[0][0])
        num_blocks, _heads, block, _dim = shape
        groups = max(1, len(mamba) // max(1, len(attn)))
        self.cache = StubCache(num_blocks, block, groups)
        self.num_state_groups = groups
        logger.info(
            f"Qwen4 KV: {len(attn)} attention layers x {shape}, {len(mamba)} GDN layers in {groups} state groups"
        )
        return self.cache

    def zero_kv_cache_blocks(self, kv_cache=None, block_ids=()):
        """vLLM lists blocks newly given to attention groups: zero them in every K/V buffer, ordered before the step's
        forward (a reused block can hold fp32 state bytes that read as NaN/Inf in bf16)."""
        if self.real:
            self.model.zero_blocks(block_ids)
            return
        (kv_cache or self.cache).zero_blocks(block_ids)

    # ---- prefill ----------------------------------------------------------------------------------------------------
    def prefill_forward(
        self,
        tokens,
        start_pos,
        prompt_lens,
        page_table,
        kv_cache,
        empty_slots=None,
        sampling_params=None,
        enable_trace=False,
        mamba_state=None,
        page_tables_per_layer=None,
        **kw,
    ):
        """tokens [B, T] holds each row's token history from position 0 to the largest chunk end; row i computes
        tokens[i, start_pos[i]:prompt_lens[i]] at ABSOLUTE positions (prompt_lens = exclusive chunk end).  start_pos > 0 for
        a prefix-cache hit, a chunked continuation or a preemption resume.  empty_slots[i] = state slot of row i (need not
        be i).  Returns last-token logits [B,1,V] for host sampling, or sampled ids [B,1] when sampling_params is given
        (the plugin only gives it when no row is an intermediate chunk).  With M-RoPE configs (this checkpoint) the return
        is (out, rope_deltas[B]).
        >>> REAL MODEL: read back ONLY the last-token logits tile; batch rows of equal padded length in one program."""
        t0 = time.time()
        ends = torch.as_tensor(prompt_lens).reshape(-1).tolist()
        starts = [0] * len(ends) if start_pos is None else torch.as_tensor(start_pos).reshape(-1).tolist()
        slots = list(range(len(ends))) if empty_slots is None else [int(s) for s in empty_slots]
        # engine progress for tools/serve_run.sh's stall watchdog: a prefill in flight (may take minutes) vs a stuck step
        self._log_step(kind="prefill_start", rows=len(ends), tokens=int(sum(e - s for s, e in zip(starts, ends))))
        mm, deltas = self._mm_rows(tokens, starts, ends, kw) if _VISION else (None, None)
        if self.real:
            return self._prefill_real(tokens, starts, ends, page_table, slots, mamba_state, sampling_params, t0,
                                      kw.get("prefill_sampling_mask"), mm=mm, deltas=deltas)  # fmt: skip
        groups = mamba_state.groups if mamba_state is not None else []
        rows = [(tokens[i], int(starts[i]), int(ends[i]), slots[i]) for i in range(len(ends))]
        # >>> REAL MODEL: self.model.prefill(...) over the real caches
        logits = self.model.prefill(kv_cache, rows, page_table, groups, None)  # [B, V]
        self.stats["prefill"] += 1
        if sampling_params is not None:
            self.model.set_sampling(
                slots,
                list(sampling_params.temperature),
                list(sampling_params.top_k),
                list(sampling_params.top_p),
                list(sampling_params.seed),
            )
            out = self.model.sample(logits, slots, ends).reshape(-1, 1)  # token index drawn = prompt end
            self.stats["device_sampled"] += 1
        else:
            out = logits.reshape(len(ends), 1, -1)
            self.stats["host_sampled"] += 1
        self._log_step(
            kind="prefill",
            rows=len(ends),
            starts=starts,
            ends=ends,
            device_sampling=sampling_params is not None,
            ms=(time.time() - t0) * 1e3,
        )
        return (out, torch.zeros(len(ends), dtype=torch.int64)) if self.request_specific_rope else out

    # ---- image input (QWEN4_VISION) ---------------------------------------------------------------------------------
    def _vision_encoder(self):
        """QWEN4_VENC=host (default): fp32 CPU tower, encodes inside _mm_rows. QWEN4_VENC=device (phase 2): the device
        tower (tt/vision_tt.py) on the generator's mesh; _mm_rows hands lazy rows to the generator, which encodes after
        parking the decode stack's L1; every image bucket is compiled before the decode trace capture."""
        if getattr(self, "_venc", None) is None:
            from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT
            from models.autoports.qwen_qwen4_35b_a3b.tt.vision_host import Qwen4VisionHost

            t0 = time.time()
            host = Qwen4VisionHost.from_checkpoint(os.environ.get("QWEN4_CKPT", CKPT), dtype=torch.float32)
            self._venc_cache = {}  # identifier -> encoder rows [n, 2048] fp32 (or a Pending), while prefilling
            self._venc_device = os.environ.get("QWEN4_VENC", "host") == "device" and self.real
            if self._venc_device:
                from models.autoports.qwen_qwen4_35b_a3b.tt import vision_tt as VT

                self._venc = VT.Qwen4VisionTT(self.model.mesh, host)
                mx = int(os.environ.get("QWEN4_VENC_MAX_TOKENS", "8192"))  # 8 MP cap = 8192 tokens of 32x32 px
                buckets = VT.serve_buckets(mx, quantum=32 * self._venc.nd)
                # video (QWEN4_VIDEO=1): temporal groups up to QWEN4_VENC_GROUP_MAX tokens run nd at a time, one per
                # chip (encode_groups, own buckets); larger groups go one at a time through the image path
                gmax = int(os.environ.get("QWEN4_VENC_GROUP_MAX", "2048"))
                gbuckets = VT.serve_buckets(gmax, quantum=32) if os.environ.get("QWEN4_VIDEO", "0") == "1" else []

                def warm(enc=self._venc, buckets=buckets, gbuckets=gbuckets):
                    t1 = time.time()
                    per = enc.warm(buckets)
                    logger.info(f"Qwen4 vision encoder (device) warmed {len(per)} buckets in {time.time() - t1:.1f}s: "
                                f"{ {k: round(v, 2) for k, v in per.items()} }")  # fmt: skip
                    if gbuckets:
                        t1 = time.time()
                        per = enc.warm_groups(gbuckets)
                        logger.info(f"Qwen4 vision encoder (device) warmed {len(per)} video group buckets in "
                                    f"{time.time() - t1:.1f}s: { {k: round(v, 2) for k, v in per.items()} }")  # fmt: skip

                self.model.pre_capture_hooks = list(getattr(self.model, "pre_capture_hooks", [])) + [warm]
                logger.info(f"Qwen4 vision encoder (device, sp={self._venc.sp}) loaded in {time.time() - t0:.1f}s; "
                            f"buckets {buckets}")  # fmt: skip
            else:
                self._venc = host
                logger.info(f"Qwen4 vision encoder (host, fp32) loaded in {time.time() - t0:.1f}s")
        return self._venc

    def _mm_rows(self, tokens, starts, ends, kw):
        """Per prefill row: None (no image / video) or dict(P3, img_pos, img_emb, embed, delta) for Prefill.run. The
        plugin's multimodal kwargs are lists aligned with the rows (None for a text-only row), each a list per item in
        prompt order (images and videos interleaved; the other modality's fields are None on an item): pixel_values /
        image_grid_thw, pixel_values_videos / video_grid_thw (pixels None when the item lies in a cached prefix, grids
        always), and the item's placeholder offset / length / identifier. A video item (t, h, w) is t temporal groups,
        each its own placeholder run between timestamp text, encoded as an image (1, h, w) (the tower attends within a
        group only; its pixel rows are the item's rows [g*h*w, (g+1)*h*w)). Positions come from the whole token history
        and every run's grid."""
        from models.autoports.qwen_qwen4_35b_a3b.tt.vision_host import IMAGE_TOKEN, VIDEO_TOKEN, mrope_delta, rope_index

        n = len(ends)
        gi_all = kw.get("image_grid_thw") or [None] * n
        gv_all = kw.get("video_grid_thw") or [None] * n
        if all(not a and not b for a, b in zip(gi_all, gv_all)):
            return None, [0] * n
        pvs_all = kw.get("pixel_values") or [None] * n
        pvv_all = kw.get("pixel_values_videos") or [None] * n
        offs_all = kw.get("mm_placeholder_offsets") or [None] * n
        idents_all = kw.get("mm_identifiers") or [None] * n
        rows, deltas = [], []
        for i in range(n):
            gi, gv = gi_all[i] or [], gv_all[i] or []
            n_items = max(len(gi), len(gv))
            if not n_items:
                rows.append(None)
                deltas.append(0)
                continue
            pvs, pvv = pvs_all[i] or [None] * n_items, pvv_all[i] or [None] * n_items
            idents, offs = idents_all[i] or [None] * n_items, offs_all[i]
            units = []  # one per placeholder run, in prompt order
            for k in range(n_items):
                ig = gi[k] if k < len(gi) else None
                vg = gv[k] if k < len(gv) else None
                if ig is not None:
                    units.append(dict(kind=IMAGE_TOKEN, grid=tuple(int(v) for v in torch.as_tensor(ig).reshape(-1)[:3]),
                                      pv=pvs[k], key=idents[k], item=k))  # fmt: skip
                elif vg is not None:
                    t, h, w = (int(v) for v in torch.as_tensor(vg).reshape(-1)[:3])
                    p = pvv[k]
                    for g in range(t):
                        units.append(dict(kind=VIDEO_TOKEN, grid=(1, h, w), item=k,
                                          pv=None if p is None else p[g * h * w:(g + 1) * h * w],
                                          key=None if idents[k] is None else f"{idents[k]}#g{g}"))  # fmt: skip
            grids = [u["grid"] for u in units]
            e, s0 = int(ends[i]), int(starts[i])
            ids = torch.as_tensor(tokens[i]).reshape(-1)[:e].to(torch.int64)
            P3, _ = rope_index(ids, grids, partial_tail=True)
            delta = mrope_delta(grids)
            # placeholder runs (one per image, one per video group, in order; a change of pad kind starts a new run)
            kind = torch.where(ids == IMAGE_TOKEN, 1, torch.where(ids == VIDEO_TOKEN, 2, 0)).to(torch.int8)
            z = torch.zeros(1, dtype=torch.int8)
            prev, nxt = torch.cat([z, kind[:-1]]), torch.cat([kind[1:], z])
            run_s = torch.nonzero((kind != 0) & (kind != prev)).reshape(-1).tolist()
            run_e = (torch.nonzero((kind != 0) & (kind != nxt)).reshape(-1) + 1).tolist()
            pos_l, emb_l, lazy = [], [], False
            for k, (a, b) in enumerate(zip(run_s, run_e)):
                if b <= s0:
                    continue  # before the chunk (computed earlier / cached prefix)
                u = units[k]
                if int(ids[a]) != u["kind"]:
                    raise RuntimeError(f"row {i} run {k} at {a}: pad {int(ids[a])} but item {u['item']} is {u['kind']}")
                if u["kind"] == IMAGE_TOKEN and offs is not None and offs[u["item"]] is not None \
                        and int(offs[u["item"]]) != a:  # fmt: skip
                    raise RuntimeError(f"row {i} image {u['item']}: placeholder run at {a}, vLLM offset {offs[u['item']]}")
                ident = u["key"]
                emb = self._venc_cache.get(ident) if (ident is not None and hasattr(self, "_venc_cache")) else None
                if emb is None and u["kind"] == VIDEO_TOKEN and getattr(self, "_venc_device", False):
                    emb = self._video_batches(units, k, i)  # this group's PendingGroup (batched with its neighbours)
                if emb is None:
                    pv = u["pv"]
                    if pv is None:
                        raise RuntimeError(f"row {i} run {k} (item {u['item']}) at {a}..{b} is in the chunk but has no pixels")
                    if getattr(self, "_venc_device", False):
                        from models.autoports.qwen_qwen4_35b_a3b.tt.vision_tt import Pending

                        emb = Pending(self._vision_encoder(), pv, u["grid"])  # encoded by the generator, parked
                        lazy = True
                    else:
                        t1 = time.time()
                        # vLLM runs the engine with 1 torch thread (set_torch_threads_for_runtime); the encoder is the
                        # one large host op per image, so it gets QWEN4_VENC_THREADS threads for its duration
                        nth = torch.get_num_threads()
                        torch.set_num_threads(int(os.environ.get("QWEN4_VENC_THREADS", "8")))
                        try:
                            with torch.inference_mode():
                                emb = self._vision_encoder()(torch.as_tensor(pv), torch.tensor([u["grid"]]))
                        finally:
                            torch.set_num_threads(nth)
                        self._log_step(kind="vision", tokens=int(emb.shape[0]), threads=int(os.environ.get("QWEN4_VENC_THREADS", "8")),
                                       ms=(time.time() - t1) * 1e3)  # fmt: skip
                    if ident is not None:
                        self._venc_cache[ident] = emb
                elif not isinstance(emb, torch.Tensor):
                    lazy = True  # a Pending from an earlier chunk (resolved by then; LazyRows handles both)
                gt, gh, gw = u["grid"]
                full = gt * (gh // 2) * (gw // 2)
                assert emb.shape[0] == full, (emb.shape, full)
                pos_l.append(torch.arange(a, b))
                emb_l.append((emb, b - a))  # a run cut by the chunk end holds the unit's first b - a rows
                if ident is not None:
                    if b - a == full:  # the unit ends in this chunk: no later chunk needs its rows
                        self._venc_cache.pop(ident, None)
                    else:
                        self._venc_evict(ident)
            img_pos = torch.cat(pos_l) if pos_l else torch.zeros(0, dtype=torch.long)
            if lazy:
                from models.autoports.qwen_qwen4_35b_a3b.tt.vision_tt import LazyRows

                img_emb = LazyRows(emb_l)  # called by Qwen4Generator.prefill after parking the L1
            else:
                img_emb = torch.cat([e[:m] for e, m in emb_l]) if emb_l else torch.zeros(0, 2048)
            rows.append(dict(P3=P3, img_pos=img_pos, img_emb=img_emb, embed=self.model.embed if self.real else None,
                             delta=delta))  # fmt: skip
            deltas.append(delta)
        return rows, deltas

    def _venc_evict(self, keep, max_items=16):
        """aborted prefills leave rows / pending groups behind: above max_items distinct items (a video's groups share
        one item key "<id>#g<k>"), drop the oldest item's entries whole, never the item in progress"""
        root = lambda key: str(key).split("#g")[0]  # noqa: E731
        roots = list(dict.fromkeys(root(k_) for k_ in self._venc_cache))
        while len(roots) > max_items:
            old = next(r for r in roots if r != root(keep))
            for k_ in [k_ for k_ in self._venc_cache if root(k_) == old]:
                self._venc_cache.pop(k_)
            roots.remove(old)

    def _video_batches(self, units, k, i):
        """device path, video unit k first seen: PendingGroups for the item's groups k.. (nd * P per GroupBatch, P per
        chip); the other groups go to the identifier cache (later chunks find them there). None: no batching (group above
        the group buckets, no identifier, or no pixels) -> the caller encodes the unit alone."""
        enc = self._vision_encoder()
        gb = getattr(enc, "gbuckets", None)
        u = units[k]
        _, h, w = u["grid"]
        if not gb or (h // 2) * (w // 2) > gb[-1] or u["key"] is None or u["pv"] is None:
            return None
        from models.autoports.qwen_qwen4_35b_a3b.tt.vision_tt import GroupBatch, PendingGroup

        same = [j for j in range(k, len(units)) if units[j]["item"] == u["item"] and units[j]["key"] is not None
                and units[j]["pv"] is not None and units[j]["key"] not in self._venc_cache]  # fmt: skip
        per = enc.nd * (enc.gpack((h, w)) if hasattr(enc, "gpack") else 1)  # P groups per chip (packed call)
        for b0 in range(0, len(same), per):
            js = same[b0:b0 + per]
            batch = GroupBatch(enc, [units[j]["pv"] for j in js], (h, w))
            for q, j in enumerate(js):
                self._venc_cache[units[j]["key"]] = PendingGroup(batch, q)
        return self._venc_cache[u["key"]]

    def _prefill_real(self, tokens, starts, ends, page_table, slots, mamba_state, sampling_params, t0, final_mask=None,
                      mm=None, deltas=None):  # fmt: skip
        n = len(ends)
        mask = getattr(mamba_state, "intermediate_prefill_mask", None) if mamba_state is not None else None
        if mask is not None:
            inter = [bool(mask[i]) for i in range(n)]
        elif final_mask is not None:  # state in the model: the plugin's prefill_sampling_mask (True = last chunk)
            inter = [not bool(final_mask[i]) for i in range(n)]
        else:
            inter = [False] * n
        if sampling_params is not None and any(inter) and final_mask is None:
            raise ValueError("device sampling requested for an intermediate prefill chunk")
        pt = torch.as_tensor(page_table)
        pf = getattr(self.model, "pf", None)  # device runs of this step: Prefill.run's per-chunk (rows, s) record
        ch = pf.timing.setdefault("chunks", []) if pf is not None and hasattr(pf, "timing") else None
        n0 = len(ch) if ch is not None else 0
        outs = self.model.prefill(tokens, starts, ends, pt, slots, mamba_state, sampling_params, inter,
                                  **({"mm": mm} if mm is not None else {}))  # fmt: skip
        runs = (
            [[int(r), int(pf.padded(int(r))), round(float(s) * 1e3, 2)] for r, s in ch[n0:]] if ch is not None else None
        )
        if ch is not None and len(ch) > 4096:
            del ch[: len(ch) - 1024]
        self.stats["prefill"] += 1
        if sampling_params is not None:
            # an intermediate row (state in the model, prefill_sampling_mask False) samples nothing: its token is
            # discarded by the plugin, the slot's sampling state is untouched (book.admit runs on the final chunk only)
            out = torch.tensor([int(o) if o is not None else 0 for o in outs], dtype=torch.int64).reshape(n, 1)
            self.stats["device_sampled"] += 1
        else:
            V = next((int(o.numel()) for o in outs if o is not None), 248320)
            out = torch.stack([o.reshape(-1).float() if o is not None else torch.zeros(V) for o in outs]).reshape(
                n, 1, V
            )
            self.stats["host_sampled"] += 1
        self._log_step(
            kind="prefill",
            rows=n,
            starts=starts,
            ends=ends,
            intermediate=inter,
            device_sampling=sampling_params is not None,
            ms=(time.time() - t0) * 1e3,
            runs=runs,
        )  # fmt: skip  # runs: [[rows, padded rows, ms], ...] one per device run
        if self.request_specific_rope:
            return out, torch.tensor(deltas if deltas is not None else [0] * n, dtype=torch.int64)
        return out

    # ---- decode -----------------------------------------------------------------------------------------------------
    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=True,
        reset_sampling_state=True,
        slot_remap=None,
        mamba_state=None,
        page_tables_per_layer=None,
        num_valid_drafts=None,
        accepted_counts=None,
        spec_mode=None,
        **kw,
    ):
        """One decode step for B rows (B = the bucket the plugin chose).  start_pos[i] = absolute position of the token
        being fed, -1 = inactive row (touch nothing).  With reload_inputs=False (steady async device-sampled decode) the host
        `tokens`/`start_pos` are ONE STEP STALE: use only the device-resident token/position the previous step left,
        and refresh only the page tables (reload_page_table) / sampling params (reload_sampling_params).  slot_remap[i]=j:
        slot i takes the resident state of old slot j (apply once, absolute permutation over ALL slots).  Returns sampled ids
        [B,1] (sampling_params given) or logits [B,1,V]; with read_from_device=False an opaque handle that
        read_decode_output / process_decode_output_host convert.
        >>> REAL MODEL: trace replay; sampler writes the next token into the persistent input, positions advance on device,
        page table re-uploaded only when reload_* says so, no host work between steps beyond the token the caller reads.
        """
        if "reset_batch" in kw:
            raise TypeError("decode_input_update_contract=1 uses reload_inputs, not reset_batch")
        if reset_sampling_state and not reload_inputs:
            raise ValueError("reset_sampling_state requires reload_inputs (host positions authoritative)")
        if self.real:
            if not self.captured:
                raise RuntimeError("decode before warmup_model_decode(enable_trace=True) captured the decode trace")
            t0 = time.time()
            if spec_mode is not None:  # a verify step (tt/spec_gen.py)
                from vllm_tt_plugin.spec_decode import VerifyOutput

                if spec_mode != "argmax_ids":
                    raise NotImplementedError(f"Qwen4 verify: spec_mode {spec_mode!r} (argmax_ids only)")
                sp = self.model.spec
                if sp is None:
                    raise RuntimeError("verify step but the generator has no spec stacks (QWEN4_SPEC_K=0 at build)")
                pred = kw.get("spec_predecessor")
                if pred is not None:  # chained: rows built from the unread predecessor (ids: a ChainIds or host ids)
                    ids = sp.verify_chained(tokens, start_pos, torch.as_tensor(page_table), sampling_params,
                                            num_valid_drafts, reload_sampling_params=bool(reload_sampling_params),
                                            reset_sampling_state=bool(reset_sampling_state), slot_remap=slot_remap)  # fmt: skip
                    self.stats["chained"] = self.stats.get("chained", 0) + 1
                    if not isinstance(ids, torch.Tensor):
                        self.stats["decode"] += 1
                        self.stats["verify"] = self.stats.get("verify", 0) + 1
                        self._log_step(kind="verify", rows=ids.nb, chained=True, ms=(time.time() - t0) * 1e3)
                        return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids)
                else:
                    ids = sp.verify(tokens, start_pos, torch.as_tensor(page_table), sampling_params, num_valid_drafts,
                                    accepted_counts, reload_sampling_params=bool(reload_sampling_params),
                                    reset_sampling_state=bool(reset_sampling_state), slot_remap=slot_remap)  # fmt: skip
                    if _SPEC_CHAIN:
                        sp.note_sync(tokens, start_pos, num_valid_drafts, ids)
                self.stats["decode"] += 1
                self.stats["verify"] = self.stats.get("verify", 0) + 1
                if self.stats["verify"] % 500 == 0:
                    logger.info(f"Qwen4 spec timing after {self.stats['verify']} verify calls: {sp.timing}")
                self._log_step(kind="verify", rows=int(ids.shape[0]), active=int((ids[:, 0] >= 0).sum()),
                               drafts=int(torch.as_tensor(num_valid_drafts).sum()) if num_valid_drafts is not None
                               else 0, remap=slot_remap is not None, ms=(time.time() - t0) * 1e3)  # fmt: skip
                return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids.to(torch.int32))
            sp = self.model.spec
            # a live slot the drafter has no complete MTP KV for (prefilled next to another request) never drafts:
            # leave a resident chain stack instead of draftless verifies on it (the steady path cannot leave)
            # (steady calls too: host start_pos is stale there, the generator's position mirror is not. Checking only
            # reload calls ping-ponged a lone bad row between the stacks, ~100 ms a token: ab_adapt chat c2 -12 %)
            bad = False
            if sp is not None and self.model.mtp_bad:
                live_ = (torch.as_tensor(start_pos).reshape(len(tokens), -1)[:, 0].tolist() if reload_inputs
                         else self.model.pos[: len(tokens)])  # fmt: skip
                bad = any(int(p_) >= 0 and i in self.model.mtp_bad for i, p_ in enumerate(live_))
            if sp is not None and sampling_params is not None and not bad and sp.stay_on_chain(len(tokens)):
                # an ordinary (narrow) decode while a chain stack is resident: run it as a draftless verify on that
                # stack instead of switching stacks (~86 ms a switch); column 0 is this step's draw
                K = sp.K
                tok = torch.as_tensor(tokens).to(torch.int64).reshape(len(tokens), -1)[:, :1]
                sp0 = torch.as_tensor(start_pos).to(torch.int64).reshape(-1, 1)
                ids = sp.verify(tok.repeat(1, 1 + K), torch.where(sp0 >= 0, sp0 + torch.arange(1 + K), -1),
                                torch.as_tensor(page_table), sampling_params, torch.zeros(len(tokens), dtype=torch.int64),
                                None, reload_sampling_params=bool(reload_sampling_params),
                                reset_sampling_state=bool(reset_sampling_state), slot_remap=slot_remap)  # fmt: skip
                self.stats["decode"] += 1
                self.stats["narrow_on_chain"] = self.stats.get("narrow_on_chain", 0) + 1
                self._log_step(kind="decode", rows=int(ids.shape[0]), active=int((ids[:, 0] >= 0).sum()),
                               device_sampling=True, chain=True, ms=(time.time() - t0) * 1e3)  # fmt: skip
                out = (
                    ids[:, :1].contiguous().to(torch.int64)
                )  # already on the host: process_decode_output_host passes it
                if read_from_device:
                    self._log_step(kind="read")
                return out
            if sp is not None:  # speculation on: a plain step after verifies (tt/spec_gen.py)
                if not reload_inputs:  # steady device-fed decode on a plain stack (> N users): nothing to resolve
                    if sp.res is not None or sp.prev:
                        raise RuntimeError("Qwen4 spec: a steady decode (reload_inputs False) right after a verify")
                    sp.steady_plain()
                else:
                    if self.model.spec.before_plain(start_pos, slot_remap):
                        slot_remap = None
                    self.model.spec.after_plain(tokens, start_pos)
            h = self.model.decode(tokens, start_pos, torch.as_tensor(page_table), sampling_params,
                                  reload_inputs=bool(reload_inputs), reload_page_table=bool(reload_page_table),
                                  reload_sampling_params=bool(reload_sampling_params),
                                  reset_sampling_state=bool(reset_sampling_state), slot_remap=slot_remap)  # fmt: skip
            device_sampling = sampling_params is not None
            self.stats["decode"] += 1
            self.stats["device_sampled" if device_sampling else "host_sampled"] += 1
            self._log_step(kind="decode", rows=h["nb"], active=len(h["active"]), device_sampling=device_sampling,
                           reload_inputs=bool(reload_inputs), reload_page_table=bool(reload_page_table),
                           remap=slot_remap is not None, ms=(time.time() - t0) * 1e3)  # fmt: skip
            result = _Handle(h, device_sampling)
            return self.process_decode_output_host(result, is_tokens=device_sampling) if read_from_device else result
        m = self.model
        B = tokens.shape[0]
        if (
            slot_remap is not None
        ):  # >>> REAL MODEL: device gather of every slot-owned buffer (token, pos, sampler state)
            r = torch.as_tensor(slot_remap, dtype=torch.int64)
            for name in ("res_tok", "res_pos", "temp", "top_k", "top_p"):
                setattr(m, name, getattr(m, name)[r].clone())
            m.seed = [m.seed[int(j)] for j in r]
        if reload_inputs:
            m.res_tok[:B] = torch.as_tensor(tokens).reshape(B, -1)[:, 0].to(torch.int64)
            m.res_pos[:B] = torch.as_tensor(start_pos).reshape(-1)[:B].to(torch.int64)
            m.counters["reloads"] += 1
        else:
            m.counters["steady"] += 1
        device_sampling = sampling_params is not None
        if device_sampling and (reload_sampling_params or reset_sampling_state):
            m.set_sampling(
                range(B),
                list(sampling_params.temperature)[:B],
                list(sampling_params.top_k)[:B],
                list(sampling_params.top_p)[:B],
                list(sampling_params.seed)[:B],
            )
        tok, pos = m.res_tok[:B].clone(), m.res_pos[:B].clone()
        active = pos >= 0
        groups = mamba_state.groups if mamba_state is not None else []
        t0 = time.time()
        logits = m.decode_step(kv_cache, tok, pos, active, page_table, groups)  # [B, V]
        if device_sampling:
            rows = active.nonzero().reshape(-1).tolist()
            out = torch.zeros(B, dtype=torch.int64)
            if rows:
                out[rows] = m.sample(logits[rows], rows, (pos[rows] + 1).tolist())
            m.res_tok[:B] = torch.where(active, out, m.res_tok[:B])  # sampler feeds the next step on device
            m.res_pos[:B] = torch.where(active, pos + 1, pos)  # position advances on device
            result = _Handle(out.reshape(B, 1), True)
            self.stats["device_sampled"] += 1
        else:
            result = _Handle(logits.reshape(B, 1, -1), False)
            self.stats["host_sampled"] += 1
        self.stats["decode"] += 1
        self._log_step(
            kind="decode",
            rows=B,
            active=int(active.sum()),
            device_sampling=device_sampling,
            reload_inputs=bool(reload_inputs),
            reload_page_table=bool(reload_page_table),
            remap=slot_remap is not None,
            ms=(time.time() - t0) * 1e3,
        )
        return self.process_decode_output_host(result, is_tokens=device_sampling) if read_from_device else result

    def read_decode_output(self, tt_out, async_read=False, **kw):
        """Start the device->host read; async: return (handle, [events]) and keep the buffers valid until consumed."""
        return (tt_out, []) if async_read else tt_out  # >>> REAL MODEL: tensor.cpu(blocking=False) + ttnn.record_event

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        """the model-owned drafter (plugin SPEC_DECODE_CONTRACT 4b; QWEN4_SPEC=mtp): MTP drafts from the last
        verify's stashed layer-39 rows (tt/spec_gen.py propose). Rows the drafter has nothing for offer 0."""
        from vllm_tt_plugin.spec_decode import DraftOutput

        sp = self.model.spec if self.real else None
        if sp is None:
            B = int(torch.as_tensor(committed_tokens).shape[0])
            return DraftOutput(draft_token_ids=torch.zeros(B, int(num_drafts), dtype=torch.int32),
                               num_valid=torch.zeros(B, dtype=torch.int32))  # fmt: skip
        if _SPEC_CHAIN:
            # chaining only while the live rows fit a chain stack. The runner chains every verify step on the unread one
            # (plan_chain: the scheduler gives K placeholders either way), and a chained call over more rows than N
            # drains inside the model and verifies on the plain stack, blocking, every step (served c2 with
            # QWEN4_SPEC_USERS=1, 02:15Z: 59 tok/s per user vs 117 plain). Withdrawn, the runner drains instead and
            # the auto-off below makes the steps ordinary overlapped decodes; plan_chain reads the flag every step
            live0 = int((torch.as_tensor(committed_positions).reshape(len(committed_tokens), -1)[:, 0] >= 0).sum())
            on = live0 <= sp.N
            if self.model_capabilities.get("supports_chained_spec_verify") != on:
                self.model_capabilities["supports_chained_spec_verify"] = on
                self.stats["chain_toggle"] = self.stats.get("chain_toggle", 0) + 1
        if getattr(sp, "link", None) is not None:  # a chained verify continued this one: the drafts it ran
            d, nv = sp.propose_linked(num_drafts, committed_tokens, committed_positions, accepted_counts)
            return DraftOutput(draft_token_ids=d, num_valid=nv)
        d, nv = sp.propose(num_drafts, committed_tokens, committed_positions, accepted_counts)
        if self.model.mtp_bad:  # no drafts for a request without complete MTP KV (generator.mtp_bad)
            for i in self.model.mtp_bad:
                if i < len(nv):
                    nv[i] = 0
        # auto-off above the chain stacks (QWEN4_SPEC_USERS): more live rows than the largest chain stack verify on a
        # plain stack, one sequential plain step per accepted draft (served c4 21:20Z: 15.6 ms a verify, slower than
        # plain decode). Offering nothing makes the plugin send the step as an ordinary, overlapped decode
        # (supports_narrow_decode)
        live = int((torch.as_tensor(committed_positions).reshape(len(nv), -1)[:, 0] >= 0).sum())
        if live > sp.N:
            if bool(nv.any()):
                n_ = self.stats.get("propose_over_n", 0)
                if n_ == 0:
                    logger.info(f"Qwen4 spec auto-off: {live} live rows > {sp.N}; propose offered {nv.tolist()} "
                                f"(res {sp.res}, stash {sorted(sp.mtp.stash) if sp.mtp else None}): declined")  # fmt: skip
                self.stats["propose_over_n"] = n_ + 1
            nv = torch.zeros_like(nv)
        # hold: a plain -> chain-stack switch (+ the way back) costs ~250 ms (ring read-back, stack residency) against a
        # ~5 % gain, so the plain stack switches only after the live rows stayed <= N for QWEN4_SPEC_HOLD proposes: a
        # request alone while the next one prefills (served c2 with QWEN4_SPEC_USERS=1, 03:00Z: 118 vs 127.5 tok/s per
        # user at plain-speed steps) stays plain. The count runs on across idle gaps (no live row is <= N)
        self._calm = 0 if live > sp.N else getattr(self, "_calm", 0) + 1
        if sp.res is None and self._calm <= _SPEC_HOLD and bool(nv.any()):
            self.stats["propose_hold"] = self.stats.get("propose_hold", 0) + 1
            nv = torch.zeros_like(nv)
        if sp.mtp is not None and sp.mtp.timing["propose"] % 500 == 1:
            logger.info(f"Qwen4 MTP propose timing: {sp.mtp.timing}")
        return DraftOutput(draft_token_ids=d, num_valid=nv)

    def process_decode_output_host(self, tt_out, is_tokens=False, **kw):
        """Handle -> host torch: tokens [B,1] int64, or logits [B,1,V]."""
        if isinstance(tt_out, torch.Tensor) and self.real:  # a verify's host argmax_ids (already read)
            return tt_out
        if self.real and type(tt_out).__name__ == "ChainIds":  # a chained verify's ids (tt/spec_gen.py read_ids)
            out = self.model.spec.read_ids(tt_out).to(torch.int32)
            self._log_step(kind="read")
            return out
        d = tt_out.data if isinstance(tt_out, _Handle) else tt_out
        if self.real:
            out = (
                self.model.read_tokens(d).reshape(-1, 1).to(torch.int64)
                if is_tokens
                else d["logits"].reshape(d["nb"], 1, -1)
            )
        else:
            out = d.reshape(-1, 1).to(torch.int64) if is_tokens else d
        # the step's output is on the host: a "decode" step line with no "read" after it = a step in flight (the stall
        # watchdog in tools/serve_run.sh)
        self._log_step(kind="read")
        return out

    # ---- warmup, lifecycle ------------------------------------------------------------------------------------------
    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=False, enable_trace=False, **kw):
        """Compile every prefill program/length the server will use (eager warmup must cover traced ops)."""
        logger.info(f"Qwen4 warmup_model_prefill(sample_on_device={can_sample_on_device}, trace={enable_trace})")

    def warmup_model_decode(
        self, kv_cache=None, max_batch_size=None, num_blocks=None, can_sample_on_device=False, enable_trace=False, **kw
    ):
        """Compile + (enable_trace) capture decode for every bucket in tt_supported_decode_batch_sizes, over `kv_cache`,
        with the allocation tracker on (TT_METAL_TRACE_ALLOC_TRACKING=1); nothing may allocate after capture."""
        logger.info(
            f"Qwen4 warmup_model_decode(batch={max_batch_size}, blocks={num_blocks}, trace={enable_trace}); buckets "
            f"{self.tt_supported_decode_batch_sizes}"
        )
        # the plugin warms up eagerly (enable_trace=False) and then captures (enable_trace=True): the real decode is
        # one traced step (capture() runs every program once before capturing), so the eager pass is a no-op
        if self.real and enable_trace and not self.captured:
            self.model.capture()
            self.captured = True
            # decode buckets (QWEN4_DECODE_BUCKETS): declared only now that every bucket's trace is captured
            self.tt_supported_decode_batch_sizes = list(getattr(self.model, "buckets", [self.max_batch_size]))
            logger.info(f"Qwen4 decode buckets declared: {self.tt_supported_decode_batch_sizes}")

    def release_request(
        self, slot
    ):  # slot-owned state of a finished/preempted request; GDN state is in vLLM blocks: none
        pass

    def note_state_slots_moved(
        self, moves
    ):  # {old: new}; the decode that carries slot_remap already gathered the state
        pass

    def release_persistent_capture(self):  # release traces while the mesh is still open (called at shutdown)
        if self.real:
            logger.info(f"Qwen4 stats: {self.stats} generator timing: {self.model.timing}")
            self.model.release()
            return
        logger.info(f"Qwen4 stats: {self.stats} stub counters: {self.model.counters}")


if _VISION:
    from models.autoports.qwen_qwen4_35b_a3b.tt.vision_vllm import enable_vision

    Qwen4TTForCausalLM = enable_vision(Qwen4TTForCausalLM)
