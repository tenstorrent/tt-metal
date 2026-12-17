# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
GPT-OSS ModelArgs class that's compatible with tt_transformers interface
"""

import gc
import json
import os
from pathlib import Path

import torch
from loguru import logger
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import ttnn
from models.common.utility_functions import is_blackhole, is_wormhole_b0
from models.demos.gpt_oss.settings import configure_release_defaults, setting
from models.demos.gpt_oss.utils.lazy_state_dict import GptOssLazyStateDict
from models.tt_transformers.tt.common import (
    calculate_prefill_warmup_seq_lens,
    cap_seq_lens_to_max_prefill_chunk_size,
    get_base_model_name,
)
from models.tt_transformers.tt.load_checkpoints import convert_hf_qkv_to_meta_format

# Batched prefill in groups (generator hook batched_prefill_group_size): padded length -> users per forward, for
# lengths where all 32 users exceed the generator's token budget (B x S < 128K). Measured on BH 1x4 (keep 05).
BATCHED_PREFILL_GROUPS = {4096: 16, 8192: 8}


class ModelArgs:
    """GPT-OSS ModelArgs compatible with tt_transformers create_tt_model interface"""

    def __init__(
        self,
        mesh_device,
        dummy_weights=False,
        max_batch_size=1,
        max_seq_len=1024 * 128,
        optimizations=None,
        cache_hf=False,
    ):
        self.mesh_device = mesh_device
        self.dummy_weights = dummy_weights
        self.max_batch_size = max_batch_size
        if self.max_batch_size > 32:
            assert (
                self.max_batch_size % self.mesh_device.shape[0] == 0
            ), "max_batch_size must be divisible by the number of device rows"
            self.max_local_batch_size = self.max_batch_size // self.mesh_device.shape[0]
        else:
            self.max_local_batch_size = self.max_batch_size
        self.max_seq_len = max_seq_len
        if optimizations is not None:
            logger.warning("GPT-OSS doesn't support any performance optimizations - ignoring optimizations argument")
        self.optimizations = None
        self.cache_hf = cache_hf

        # GPT-OSS specific paths - use HF_MODEL environment variable (tt_transformers standard)
        # Default paths are internal CI paths for automated testing
        default_models = [
            "/mnt/MLPerf/tt_dnn-models/openai/gpt-oss-20b",  # Internal CI path
            "/mnt/MLPerf/tt_dnn-models/openai/gpt-oss-120b",  # Internal CI path
        ]

        # Use first available model as default, or HF_MODEL environment variable override
        default_path = None
        for model_path in default_models:
            if os.path.exists(model_path):
                default_path = model_path
                break

        if default_path is None:
            default_path = default_models[-1]  # Fallback to first in list

        # Use HF_MODEL environment variable (consistent with tt_transformers)
        dir = os.getenv("HF_MODEL", default_path)
        self.model_path = dir
        self.weights_path = dir

        logger.info(
            f"Using GPT-OSS model from: {self.model_path}"
            f"{' (dummy weights — no checkpoint load)' if self.dummy_weights else ''}"
        )
        # The gpt-oss-20b release settings (settings.py), resolved for this model and mesh before any weight is read.
        # Environment variables that are set still override them.
        release = configure_release_defaults(self.model_path, mesh_device, self.dummy_weights)
        if release:
            logger.info(
                f"gpt-oss-20b release settings on ({len(release)} switches without an environment override; "
                "QuietBox 2 default, GPT_OSS_RELEASE_DEFAULTS=0 turns them off)"
            )

        if self.dummy_weights:
            # Skip loading HF config for testing - use default values
            logger.info("Using dummy weights mode - skipping HuggingFace config loading")

        else:
            # Load HF config to get model parameters
            self.hf_config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
            # Set key attributes that tt_transformers expects
            self.vocab_size = self.hf_config.vocab_size
            self.n_layers = getattr(self.hf_config, "num_hidden_layers", 32)
            self.head_dim = self.hf_config.hidden_size // self.hf_config.num_attention_heads
            self.rope_theta = getattr(self.hf_config, "rope_theta", 10000.0)
            self.rope_scaling = None  # Keep simple like original GPT-OSS

        # Add missing attributes that Generator expects
        self.max_prefill_chunk_size = int(
            os.environ.get("DFLASH_MAX_PF_CHUNK", str(128 * 1024))
        )  # (DFLASH_MAX_PF_CHUNK) prompts above this prefill in chunks; smaller frees transient DRAM for KV
        self.model_name = Path(self.model_path).name
        assert self.model_name in [
            "gpt-oss-20b",
            "gpt-oss-120b",
        ], f"Unrecognized model name {self.model_name} inferred from model path {self.model_path}. Make sure you're using standard huggingface naming convention for your model checkpoint e.g openai/gpt-oss-20b"  # Model identifier
        self.max_context_len = max_seq_len  # Context length for tt_transformers compatibility

        if self.dummy_weights:
            # Skip tokenizer loading for testing
            self.tokenizer = None
            self.processor = None
        else:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.weights_path, trust_remote_code=True)
            self.processor = None  # GPT-OSS doesn't use vision processor

        # Batched prefill (several users flattened into one [1, 1, B*S, H] forward, attention per user) is validated
        # for gpt-oss-20b on the Blackhole 1x4 mesh only (the routed-MoE prefill placement,
        # experts/prefill_routed_placement.py, and the per-user exact reductions of batched_prefill.py); other models
        # and meshes keep the sequential per-user prefill.
        mesh_shape = tuple(mesh_device.shape) if mesh_device is not None else ()
        self.disable_batched_prefill = not (
            self.model_name == "gpt-oss-20b" and mesh_shape == (1, 4) and is_blackhole()
        )
        import os as _os_nbp

        if _os_nbp.environ.get("DFLASH_NO_BATCHED_PREFILL", "0") == "1":  # AgentX: long prompts, sequential prefill
            self.disable_batched_prefill = True
        # Padded length -> users per batched forward where all users do not fit the generator's token budget
        # (batched_prefill_group_size).
        self.batched_prefill_groups = dict(BATCHED_PREFILL_GROUPS)
        # QuietBox 2 (vLLM serves up to 128K-token prompts): warm every prefill bucket up to max_seq_len, so that no
        # program is built for the first time after the decode trace is captured -- its kernel binaries would be
        # allocated where a trace replay can overwrite them (TT_METAL_TRACE_ALLOC_TRACKING=1) -- and no request waits
        # on a bucket's first build (13-16 s at 4K, measured).
        # gpt-oss-20b only: 120B on the same machine keeps the capped warmup (its every-bucket warmup is unmeasured).
        self.warm_every_bucket = (
            self.model_name == "gpt-oss-20b" and determine_device_name(self.mesh_device) == "P150x4"
        )
        if self.warm_every_bucket:
            # The bucket a max_seq_len prompt pads to (get_padded_prefill_len), which can exceed max_seq_len (32768 for
            # 32000), at most the prefill chunk: a longer prompt is prefilled in chunks of that size.
            self.capped_warmup_seq_len = min(self.get_padded_prefill_len(self.max_seq_len), self.max_prefill_chunk_size)
        else:
            self.capped_warmup_seq_len = 2048
        self.trace_prefill_supported_seq_lens = self.get_trace_prefill_supported_seq_lens()

    def batched_prefill_group_size(self, padded_len, batch_size):
        """Users per batched prefill forward for batch_size users of padded_len (generator opt-in hook), or None
        (the generator default: all users in one forward if they fit its token budget, else sequential)."""
        if self.disable_batched_prefill:
            return None
        group = self.batched_prefill_groups.get(padded_len)
        return group if group is not None and 1 < group < batch_size else None

    def get_warmup_prefill_supported_seq_lens(self):
        DEFAULT_VALUE = self.capped_warmup_seq_len
        # This dictionary is used to override the default ceil warmup prefill value
        model_specific_ceil_warmup_lengths = {
            # e.g. "gpt-oss-120b": 4096
        }

        max_seq_len_to_warmup = model_specific_ceil_warmup_lengths.get(self.base_model_name, DEFAULT_VALUE)
        if max_seq_len_to_warmup > self.capped_warmup_seq_len:
            max_seq_len_to_warmup = self.capped_warmup_seq_len

        to_warmup_seq_lens = calculate_prefill_warmup_seq_lens(
            max_seq_len_to_warmup, self.trace_prefill_supported_seq_lens
        )
        # calculate_prefill_warmup_seq_lens lists the shared buckets (128, 1024, 2048, ...). Add every bucket that
        # self.get_padded_prefill_len can produce up to the cap (256 and 512), so those compile during warmup too.
        bucket = 128
        while bucket <= max_seq_len_to_warmup:
            if bucket not in to_warmup_seq_lens:
                to_warmup_seq_lens.append(bucket)
            bucket = self.get_padded_prefill_len(bucket + 1)
        to_warmup_seq_lens.sort()

        to_warmup_seq_lens = self.filter_warmup_seq_lens(to_warmup_seq_lens)

        return to_warmup_seq_lens

    def filter_warmup_seq_lens(self, to_warmup_seq_lens):
        # TODO: Add more model-specific filtering here
        # This filtering is based on the current PR's (https://github.com/tenstorrent/tt-metal/pull/33143) sequence lengths that are used for warmup

        # TODO: https://github.com/tenstorrent/tt-metal/issues/33722
        if self.model_name == "gpt-oss-120b":
            if 6144 in to_warmup_seq_lens:
                to_warmup_seq_lens.remove(6144)

        for seq_len in to_warmup_seq_lens:
            if seq_len >= 64 * 1024 and not self.warm_every_bucket:
                to_warmup_seq_lens = to_warmup_seq_lens[: to_warmup_seq_lens.index(seq_len)]
                break
        return to_warmup_seq_lens

    @property
    def base_model_name(self):
        return get_base_model_name(self.model_name)

    # (generator: a resumed prompt's suffix is padded with get_padded_prefill_len(n, resumed=True))
    pads_resumed_suffix = True

    def get_padded_prefill_len(self, seq_len, resumed=False):
        """Prefill bucket, read by the generator in place of common.get_padded_prefill_len (opt-in hook).

        The next power of two, at least 128. It differs from the shared rule only for 129-512 tokens, which pad to
        256 or 512 instead of 1024. Every bucket is a multiple of 64 and at least 128, as the routed MoE needs.
        """
        if seq_len <= 128:
            return 128
        p = 1 << (int(seq_len) - 1).bit_length()
        q = int(os.environ.get("DFLASH_PAD_Q", "1"))  # sub-buckets per octave above 8K (multiples of 2048)
        # (DFLASH_PAD_RESUMED_MIN / _STEP_MIN: finer buckets for a resumed suffix only. Fresh prompts keep the coarse
        # ones: with the extra fresh buckets warmed, a fresh 98304-row prefill's rms_norm sized its circular buffers
        # into the batch-1 runner's resident L1 and segfaulted)
        pmin = int(
            os.environ.get(
                "DFLASH_PAD_RESUMED_MIN" if resumed and "DFLASH_PAD_RESUMED_MIN" in os.environ else "DFLASH_PAD_MIN",
                "8192",
            )
        )
        smin = int(os.environ.get("DFLASH_PAD_RESUMED_STEP_MIN", "2048")) if resumed else 2048
        if p > 65536 and not resumed:  # (DFLASH_PAD_Q_BIG: sub-buckets per octave for fresh prompts past 64K only)
            q = int(os.environ.get("DFLASH_PAD_Q_BIG", str(q)))
        if q > 1 and pmin < p <= int(os.environ.get("DFLASH_PAD_MAX", str(1 << 30))):
            # a multiple of 256 (q or the step minimum need not divide p into one: DFLASH_PAD_Q=3), so every bucket is
            # a multiple of 64; capped at the power of two
            step = -(-max(smin, p // (2 * q)) // 256) * 256
            b = -(-int(seq_len) // step) * step
            skip = {
                int(x) for x in os.environ.get("DFLASH_PAD_SKIP", "").split(",") if x
            }  # (sizes that fail: next one)
            while b in skip and b < p:
                b += step
            return min(b, p)
        return p

    def can_enable_trace(self, prefill_seq_len, num_cached_tokens=0):
        """
        This function is used to determine if trace should be enabled for the prefill.
        Tracing is used only for certain sequence lengths, because for bigger sequence lengths, op2op gaps are already small, so we don't need tracing.
        # TODO: Support chunked prefill with tracing - https://github.com/tenstorrent/tt-metal/issues/32056
        """

        allowed_seq_lens = self.trace_prefill_supported_seq_lens

        return (
            prefill_seq_len in allowed_seq_lens
            and prefill_seq_len <= self.max_prefill_chunk_size
            and prefill_seq_len <= self.max_seq_len
            and num_cached_tokens == 0
        )

    def get_trace_prefill_supported_seq_lens(self):
        # No supported sequence lengths for GPT-OSS model, see issue below
        # TODO: https://github.com/tenstorrent/tt-metal/issues/32818
        default_supported_seq_lens = {}

        # TODO: If no specific sequence lengths are listed for a model and device, the default one will be used (from the default_supported_seq_lens dictionary)
        model_specific_supported_seq_lens = {
            "gpt-oss-120b": {
                "T3K": [128],
                "TG": [128],
            },
            "gpt-oss-20b": {
                "T3K": [128],
                "TG": [128],
                # QuietBox 2: 1.3-2.2 ms less TTFT up to 1024 tokens (vLLM server, 41-59 ms); none from 2048 up
                "P150x4": [128, 256, 512, 1024],
            },
            # exmaple : #base_model_name : {device_name : [sequence_lengths]}
        }

        model_name = self.model_name
        device_name = determine_device_name(self.mesh_device)

        # If there is no entry for a model in model_specific_supported_seq_lens, use the entry in default_supported_seq_lens
        result = model_specific_supported_seq_lens.get(model_name, {}).get(
            device_name, default_supported_seq_lens.get(device_name)
        )

        if result is not None:
            return cap_seq_lens_to_max_prefill_chunk_size(result, self.capped_warmup_seq_len)
        else:
            return []

    def encode_prompt(self, prompt_text, instruct=False, system_prompt_text=None):
        """
        Encode prompts using HuggingFace tokenizer with chat template
        Compatible with tt_transformers interface
        """
        assert not instruct, "GPT-OSS does not support instruct mode"
        chat = []
        if isinstance(prompt_text, str):
            if system_prompt_text:
                chat.append({"role": "system", "content": system_prompt_text})
            if prompt_text:
                chat.append({"role": "user", "content": prompt_text})
            encoded = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=True)
        else:
            # prompt_text is already a list of chat messages
            encoded = self.tokenizer.apply_chat_template(prompt_text, add_generation_prompt=True, tokenize=True)

        # Normalize whatever apply_chat_template(tokenize=True) returns into a flat List[int].
        # Across tokenizer/transformers versions this may be a List[int], a tokenizers.Encoding,
        # a list of Encodings, or a BatchEncoding/dict ({"input_ids": ...}). The GPT-OSS fast
        # tokenizer in CI returns a non-list form, which made downstream torch.tensor(...) raise
        # "Could not infer dtype of tokenizers.Encoding".
        raw_type = type(encoded).__name__
        # BatchEncoding / dict -> take input_ids
        if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
            encoded = encoded["input_ids"] if "input_ids" in encoded else getattr(encoded, "input_ids")

        def _to_ids(obj):
            if hasattr(obj, "ids"):  # tokenizers.Encoding
                return list(obj.ids)
            if isinstance(obj, (list, tuple)):
                flat = []
                for item in obj:
                    flat.append(item) if isinstance(item, int) else flat.extend(_to_ids(item))
                return flat
            return obj

        encoded = _to_ids(encoded)
        if not (isinstance(encoded, list) and (len(encoded) == 0 or isinstance(encoded[0], int))):
            logger.warning(
                f"[gpt-oss encode_prompt] unexpected token container: raw={raw_type}, "
                f"normalized={type(encoded).__name__}"
            )
        return encoded

    @staticmethod
    def load_state_dict(weights_path, dummy_weights=False, convert_to_meta_format=True):
        """Load model state dict compatible with tt_transformers

        Args:
            weights_path (str or Path): Path to the model weights directory or file.
            dummy_weights (bool): If True, returns a dummy state dict for testing purposes.
            convert_to_meta_format (bool): If True, convert HF QKV weights to Meta format for RoPE.
                Set to False when loading for HuggingFace reference models.
        """
        if dummy_weights:
            # Return dummy state dict for testing
            return {}
        if convert_to_meta_format and os.getenv("GPT_OSS_EAGER_HF_LOAD") != "1":
            # Lazy view over the safetensors files: each tensor is read (and its MXFP4 experts
            # dequantized to bf16) only when a layer is built, and is not kept afterwards. The eager
            # from_pretrained path below holds the whole bf16 model on the host first (~234 GB for
            # 120B), which OOMs a QuietBox 2 on a cold cache (#60193). Same keys and values as the
            # eager path; set GPT_OSS_EAGER_HF_LOAD=1 to use the eager path instead.
            head_dim = AutoConfig.from_pretrained(weights_path, trust_remote_code=True).head_dim
            logger.info("Loading GPT-OSS weights lazily from safetensors (per-layer MXFP4 dequant)")
            return GptOssLazyStateDict(weights_path, head_dim, convert_to_meta_format=True)

        # Eager load: HF reference models (convert_to_meta_format=False) and GPT_OSS_EAGER_HF_LOAD=1.
        if convert_to_meta_format and setting("GPT_OSS_DENSE_ROUNDED_DECODE").strip():
            # The GPTQ-rounded dense weights are served only by the lazy state dict (utils/lazy_state_dict.py), while
            # the TT caches are named by them (weight_source.dense_rounded_tag): an eager build would write checkpoint
            # values into those caches, which later runs would load as the rounded weights.
            raise ValueError(
                "GPT_OSS_EAGER_HF_LOAD=1 does not apply GPT_OSS_DENSE_ROUNDED_DECODE; unset one of them "
                "(GPT_OSS_DENSE_ROUNDED_DECODE= turns the rounded dense weights off)"
            )
        # from_pretrained dequantizes the MXFP4 experts to bf16 (torch_dtype=bfloat16 makes every
        # other float tensor bf16 too), so the state dict needs no further dtype pass.
        model = AutoModelForCausalLM.from_pretrained(
            weights_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        head_dim = model.config.head_dim
        state_dict = model.state_dict()
        del model
        gc.collect()
        # Convert HF QKV weights to Meta format for RoPE compatibility (if requested)
        if convert_to_meta_format:
            logger.info("Converting QKV weights from HuggingFace to Meta format for RoPE")
            state_dict = convert_hf_qkv_to_meta_format(state_dict, head_dim)
        return state_dict

    def weight_cache_path(self, dtype):
        """Return weight cache path for the model"""
        cache_dir = os.getenv("TT_CACHE_PATH")
        if cache_dir:
            cache_dir = Path(cache_dir)  # If we specify a TT_CACHE_PATH, use that for the cache
        else:
            cache_dir = Path(self.model_path)  # Use same directory as model
        logger.info(f"Cache directory: {cache_dir}")
        dtype_str = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bfp8"}[dtype]
        cache_path = cache_dir / f"tensor_cache_{dtype_str}_{self.mesh_device.shape}"

        cache_path.mkdir(parents=True, exist_ok=True)
        return cache_path

    # Name of the marker file dropped into a weight-cache directory once every weight
    # for that (model, dtype, mesh shape) has been materialized to disk.
    WEIGHT_CACHE_MARKER = ".weights_complete"
    # Cache-format version embedded in the marker. Bump this whenever the set/naming/layout of
    # cached weight tensors changes in a way that an existing cache would not satisfy (e.g. a
    # weight tensor is added or renamed without changing the layer count). A marker written by an
    # older format is then rejected -> the run cold-loads and regenerates the cache, rather than
    # skipping the load and hard-failing in ttnn.as_tensor(None, ...) on a missing .tensorbin.
    # (Mirrors DeepSeek's WEIGHT_CACHE_FORMAT_VERSION in deepseek_v3/utils/weight_config.py.)
    WEIGHT_CACHE_FORMAT_VERSION = 1
    # Layout version of the fused decode (DRAM-streaming) weights; a marker from an older fused build is rejected.
    FUSED_DECODE_WEIGHTS_VERSION = 4  # 4: QKV stream in K/V-first slot order (wqkv_kvfirst)
    # Layout version of the batched dense decode MoE weights (experts dense_decode_*). 2: each expert padded to whole
    # tiles (dense_decode_p736_*, experts/dense_layout.py); the routed prefill reads them (no routed copy). 3: with
    # GPT_OSS_DECODE_SPLIT_ROUND_DIR the GPTQ experts in transposed tiles (experts/weights.py dense_gptq_dir); the
    # marker records that directory (_dense_moe_decode_version). 4: the experts' tiles interleaved
    # (dense_decode_i736_*, dense_layout.py expert_tile) so the routed prefill reads every expert from all the banks.
    DENSE_MOE_DECODE_WEIGHTS_VERSION = 4

    # Settings that choose which weight values or layouts the cache holds: the marker records them, so a run with other
    # values (another pinned revision of the rounded weights, say) loads the HF weights once and writes its own files
    # instead of trusting a marker for files it does not have. Each group only for the builds that read it: the dense
    # weights (every build), the fused decode streams (QuietBox 2) and the routed prefill experts.
    DENSE_SETTING_VARS = ("GPT_OSS_DENSE_ROUNDED_DECODE",)
    FUSED_DECODE_SETTING_VARS = (
        "GPT_OSS_DECODE_EXPERTS_SPLIT",
        "GPT_OSS_DECODE_SPLIT_RANKS",
        "GPT_OSS_DECODE_SPLIT_ROUND_DIR",
        "GPT_OSS_DECODE_SPLIT_ROUND_ONLY",
        "GPT_OSS_DECODE_SPLIT_NATIVE",
        "GPT_OSS_DENSE_ROUNDED_DECODE",
        "GPT_OSS_QKV_FUSED_ROPE_KV",
        "GPT_OSS_ROUTED_DECODE_BF8_LAYERS",
    )
    ROUTED_PREFILL_SETTING_VARS = ("GPT_OSS_PREFILL_GPTQ", "GPT_OSS_DECODE_SPLIT_ROUND_DIR")

    @staticmethod
    def _settings(names):
        """The variables of names that are set (recorded in the weight-cache marker)."""
        return {k: setting(k).strip() for k in names if setting(k).strip()}

    def _dense_moe_decode_version(self):
        """The marker's batched dense MoE weights entry: the layout version and the GPTQ source they were built from
        (the raw GPT_OSS_DECODE_SPLIT_ROUND_DIR value, "" for the checkpoint values)."""
        return f"{self.DENSE_MOE_DECODE_WEIGHTS_VERSION}:{setting('GPT_OSS_DECODE_SPLIT_ROUND_DIR').strip()}"

    @staticmethod
    def _built_with(meta, **fields):
        """Whether a completed build of this cache had every field (a settings group, with its weight version) at the
        given value: the marker's top-level entries (the last build; a settings group an old marker lacks counts as
        none set) or one of its complete_settings records (every build of this cache with its n_layers). Each setting
        names the cache files it changes (the dense ones: weight_source.dense_rounded_tag; the decode expert streams:
        "_g" + hash of the round dir; the routed prefill experts: "_tt" + hash), so the files of every recorded
        combination are still on disk: CI alternates release and GPT_OSS_RELEASE_DEFAULTS=0 builds on one cache."""
        if all(meta.get(k, {} if k.endswith("_settings") else None) == v for k, v in fields.items()):
            return True
        records = meta.get("complete_settings")
        return isinstance(records, list) and any(
            isinstance(r, dict) and all(k in r and r[k] == v for k, v in fields.items()) for r in records
        )

    def weight_cache_is_complete(self, dtype, fused_decode=False, dense_moe=False):
        """True when the on-disk ttnn weight cache for this (model, dtype, mesh shape) was
        fully built by a previous run.

        When True, ttnn.as_tensor loads every weight from its cached .tensorbin and the HF
        state_dict is never read, so the caller can skip the expensive from_pretrained host
        load entirely (the load that OOMs/hangs during prefill, #48509) without needing the
        manual --skip-model-load flag. Set GPT_OSS_FORCE_MODEL_LOAD=1 to force a fresh load
        (e.g. to regenerate the cache).

        fused_decode: the model about to be built uses the fused decode layers (fused_decode/), whose
        decode-only weights are only written by a fused build; a marker from a non-fused build of the same
        model (e.g. batch > 1 on the same mesh) does not cover them."""
        if os.getenv("GPT_OSS_FORCE_MODEL_LOAD") == "1":
            return False
        cache_path = self.weight_cache_path(dtype)
        marker = cache_path / self.WEIGHT_CACHE_MARKER
        if not marker.is_file():
            return False
        try:
            meta = json.loads(marker.read_text())
        except (ValueError, OSError):
            return False
        # Reject a stale marker: an older cache format, a different model, or a partial
        # (num_layers-limited) build whose cache does not cover the full model we are about to
        # construct. A rejected marker falls back to a cold load (which regenerates the cache)
        # rather than skipping the load and crashing on a missing/renamed .tensorbin.
        if meta.get("format_version") != self.WEIGHT_CACHE_FORMAT_VERSION:
            return False
        if meta.get("model_name") != self.model_name or meta.get("n_layers") != self.n_layers:
            return False
        if not self._built_with(meta, dense_settings=self._settings(self.DENSE_SETTING_VARS)):
            # the dense weights' caches (prefill and decode) are named by their values: checkpoint or GPTQ-rounded
            return False
        if fused_decode and not self._built_with(
            meta,
            fused_decode_settings=self._settings(self.FUSED_DECODE_SETTING_VARS),
            fused_decode_weights=self.FUSED_DECODE_WEIGHTS_VERSION,
        ):
            return False
        if not fused_decode and not meta.get("conventional_weights", True):
            # Only fused (batch-1) builds wrote this cache: they read QKV, o_proj, the router and the LM head from
            # their decode streams and do not write those weights' own files (wqkv, o_proj, router weight,
            # lm_head_padded_pow2), which every other build loads. A marker without the entry predates that and
            # every build then wrote them.
            return False
        if self._expert_prefill_weights_built(fused_decode, dense_moe) and not meta.get(
            "expert_prefill_weights", self._legacy_expert_prefill_weights(meta)
        ):
            # The per-expert prefill weights (experts/weights.py load_expert_weights) are not written by a build whose
            # prefill runs only on the routed GPTQ experts or the dense MoE (mlp.py routed_only_prefill), but this one
            # loads them: e.g. the fused model with GPT_OSS_ROUTED_PREFILL=0 on a cache only routed GPTQ builds wrote.
            return False
        decode_bf8 = self._routed_decode_bf8_layers(fused_decode)
        built = str(meta.get("routed_decode_bf8_layers", "")).split(";")
        if decode_bf8 and decode_bf8 not in built and "all" not in built:  # "all" wrote every layer's bf8 streams
            # bf8 decode expert streams (fused_decode/config.py) are extra cache files: cold-load once to write them
            return False
        if dense_moe and meta.get("dense_moe_decode_weights") != self._dense_moe_decode_version():
            return False
        if dense_moe and not self._dense_moe_weights_cached(cache_path):
            # A marker can vouch for weights the cache does not hold: it keeps the optional weight sets an earlier
            # build of the same directory recorded, and a shared cache can be built by other code. Seen on CI's
            # read-only QuietBox 2 cache (2026-11-24): the marker had the dense MoE set, the dense_decode_* files were
            # missing, and the batched model failed in ttnn.as_tensor(None, ...). Without the files, load the HF
            # weights so the build writes them.
            return False
        routed_version = self._routed_prefill_weights_version(fused_decode, dense_moe)
        routed_settings = self._settings(self.ROUTED_PREFILL_SETTING_VARS)
        if (
            routed_version
            and self._routed_prefill_reads_own_files(routed_version)
            and not self._built_with(
                meta, routed_prefill_settings=routed_settings, routed_prefill_weights=routed_version
            )
            and not self._legacy_routed_ep_built(meta, routed_version, routed_settings)
        ):
            # The routed prefill experts (experts/prefill_routed.py) cache their own weight layout; a cache built
            # without them must cold-load once so they get written. The version names the layout (_routed_prefill_mode):
            # a build whose routed experts read the decode weights (TP modes) wrote no EP expert files.
            return False
        # Belt-and-suspenders: the cache dir must still actually hold tensor files.
        return any(cache_path.glob("*.tensorbin"))

    def _dense_moe_weight_names(self):
        """Cache names of the batched dense MoE weights gate / up / down this model builds, as
        experts/weights.py load_dense_decode_expert_weights names them (fused_decode/config.py dense_moe_weight_tag):
        the padded width per expert at the dense MoE's TP and the GPTQ source (GPT_OSS_DECODE_SPLIT_ROUND_DIR)."""
        from models.demos.gpt_oss.tt.fused_decode.config import DENSE_MOE_TP, dense_moe_weight_tag

        inter_local = self.hf_config.intermediate_size // DENSE_MOE_TP
        inter_padded = -(-inter_local // 32) * 32  # experts/dense_layout.py padded_expert_width
        tag = dense_moe_weight_tag(inter_padded, setting("GPT_OSS_DECODE_SPLIT_ROUND_DIR").strip())
        return tuple(f"{tag}_{w}" for w in ("gate", "up", "down"))

    def _dense_moe_weights_cached(self, cache_path):
        """Whether every layer's batched dense MoE weights (experts/weights.py load_dense_decode_expert_weights) have a
        cache file: model.layers.<i>/mlp/experts/<name>_dtype_..._layout_TILE.tensorbin."""
        names = self._dense_moe_weight_names()
        for i in range(self.n_layers):
            experts = cache_path / f"model.layers.{i}" / "mlp" / "experts"
            for name in names:
                if not any(experts.glob(f"{name}_dtype_*.tensorbin")):
                    return False
        return True

    @staticmethod
    def _routed_decode_bf8_layers(fused_decode):
        """GPT_OSS_ROUTED_DECODE_BF8_LAYERS when the fused decode streams are built, else ""."""
        from models.demos.gpt_oss.tt.fused_decode.config import routed_decode_bf8_layers

        return routed_decode_bf8_layers() if fused_decode else ""

    def _routed_prefill_weights_version(self, fused_decode=False, dense_moe=False):
        """Routed prefill expert weight-cache version when this model builds them (env flag + mesh), else None: the
        cached weights' version and settings, then the layout this build's routed experts use (_routed_prefill_mode)."""
        base = self._routed_prefill_base_version()
        return None if base is None else f"{base}:{self._routed_prefill_layout(fused_decode, dense_moe)}"

    @staticmethod
    def _routed_prefill_mode(fused_decode, dense_moe, gptq, tp_stream_layers, n_layers):
        """The routed prefill experts' layout of a build (experts/prefill_routed.py RoutedPrefillExperts; mlp.py picks
        it per layer), recorded in the marker as the end of the routed version:
        "dense": the batched dense-decode model's experts read its dense MoE weights (dense TP mode, GPT_OSS_PREFILL_GPTQ:
        routed_tp_dense_supported; no routed files; without GPTQ that model's prefill keeps EP weights, as below);
        "tp": every layer reads the fused decode's expert streams (TP mode, GPT_OSS_PREFILL_GPTQ: routed_tp_stream_
        supported); it caches only biases, which it rebuilds from the streams when missing (no HF weights needed);
        "ep": every layer holds expert-parallel weights of its own (the experts_routed_ep files, written only when the
        HF weights are loaded); "tp+ep=<layers>": TP mode except those layers (no rounded part in their streams),
        which hold EP weights. A cache whose recorded builds only had another layout lacks this one's EP files."""
        if dense_moe and gptq:
            return "dense"
        tp = set(tp_stream_layers) if fused_decode and gptq else set()
        ep = [i for i in range(n_layers) if i not in tp]
        if not ep:
            return "tp"
        if len(ep) == n_layers:
            return "ep"
        return "tp+ep=" + ",".join(str(i) for i in ep)

    def _legacy_routed_ep_built(self, meta, routed_version, routed_settings):
        """A marker from before the routed layout was recorded (version without it) covers an all-EP build of the
        checkpoint values: only EP builds wrote routed files then (the TP modes need the GPTQ experts), so existing
        caches, read-only CI ones included, are not reloaded. Its GPTQ versions are ambiguous (TP or EP): reloaded."""
        base, _, layout = str(routed_version).rpartition(":")
        return (
            layout == "ep"
            and ":gptq" not in base
            and self._built_with(meta, routed_prefill_settings=routed_settings, routed_prefill_weights=base)
        )

    @staticmethod
    def _routed_prefill_reads_own_files(routed_version):
        """Whether routed experts of this version read cache files only a build with the HF weights writes (EP mode on
        some layer): not the TP modes, which read the decode weights. A version without a layout (an older marker)
        counts as reading them."""
        return str(routed_version).rsplit(":", 1)[-1] not in ("tp", "dense")

    def _routed_prefill_layout(self, fused_decode, dense_moe):
        """_routed_prefill_mode of this model: the layers whose routed experts read the fused decode streams are those
        whose streams both carry a rounded part (experts/prefill_routed.py decode_stream_kinds)."""
        from models.demos.gpt_oss.tt.experts.prefill_routed import decode_stream_kinds, prefill_gptq_enabled

        gptq = prefill_gptq_enabled()
        tp_layers = []
        if fused_decode and gptq:
            tp_layers = [i for i in range(self.n_layers) if decode_stream_kinds(i) is not None]
        return self._routed_prefill_mode(fused_decode, dense_moe, gptq, tp_layers, self.n_layers)

    def _routed_prefill_base_version(self):
        """The routed version without the layout (_routed_prefill_weights_version), else None."""
        from models.demos.gpt_oss.tt.experts.prefill_routed import (
            ROUTED_GPTQ_CACHE_VERSION,
            ROUTED_PREFILL_NUM_EXPERTS,
            ROUTED_PREFILL_WEIGHTS_VERSION,
            prefill_gptq_enabled,
            routed_prefill_bf8_layers,
            routed_prefill_enabled,
            routed_prefill_mesh_supported,
        )

        num_experts = getattr(getattr(self, "hf_config", None), "num_local_experts", None)
        if (
            routed_prefill_enabled()
            and num_experts == ROUTED_PREFILL_NUM_EXPERTS
            and routed_prefill_mesh_supported(self.mesh_device, num_experts)
        ):
            bf8 = routed_prefill_bf8_layers()
            # The bf8 layer set and the GPTQ switch change which routed caches must exist, so both are in the marker.
            version = f"{ROUTED_PREFILL_WEIGHTS_VERSION}:bf8={bf8}" if bf8 else ROUTED_PREFILL_WEIGHTS_VERSION
            return f"{version}:gptq{ROUTED_GPTQ_CACHE_VERSION}" if prefill_gptq_enabled() else version
        return None

    def _expert_prefill_weights_built(self, fused_decode, dense_moe):
        """Whether this build loads (and so writes) the per-expert prefill weights (Experts.weights,
        experts/weights.py load_expert_weights). Not with the batched dense MoE, whose weights serve prefill, nor in the
        fused decode model with the GPTQ routed prefill experts, which run every prefill (mlp.py
        routed_only_prefill)."""
        if dense_moe:
            return False
        routed = self._routed_prefill_weights_version(fused_decode, dense_moe)
        return not (fused_decode and routed is not None and ":gptq" in routed)

    @staticmethod
    def _legacy_expert_prefill_weights(meta):
        """For a marker without the "expert_prefill_weights" entry: whether its builds wrote the per-expert prefill
        weights. Assumed unless it records GPTQ routed prefill experts, with which a fused build skips them."""
        return ":gptq" not in str(meta.get("routed_prefill_weights", ""))

    def mark_weight_cache_complete(self, dtype, fused_decode=False, dense_moe=False):
        """Record that the ttnn weight cache for this (model, dtype, mesh shape) was fully
        built, so subsequent runs can skip the HF state_dict load (see weight_cache_is_complete).
        The optional decode weight sets a previous build of the same cache recorded stay recorded."""
        cache_path = self.weight_cache_path(dtype)
        marker = cache_path / self.WEIGHT_CACHE_MARKER
        previous = {}
        try:
            previous = json.loads(marker.read_text()) if marker.is_file() else {}
        except (ValueError, OSError):
            previous = {}
        if (
            previous.get("format_version") != self.WEIGHT_CACHE_FORMAT_VERSION
            or previous.get("model_name") != self.model_name
        ):
            previous = {}
        # The weight sets a build may skip (conventional, per-expert prefill) stay recorded from a previous build only
        # if it covered the same layers with the same dense weight values (the conventional files are named by them).
        same_files = previous.get("n_layers") == self.n_layers and previous.get("dense_settings", {}) == self._settings(
            self.DENSE_SETTING_VARS
        )

        # This build's settings, added to those of the earlier builds of the same files (complete_settings; see
        # _built_with). A build with another layer count wrote other files: its records are dropped.
        record = {"dense_settings": self._settings(self.DENSE_SETTING_VARS)}
        if fused_decode:
            record["fused_decode_settings"] = self._settings(self.FUSED_DECODE_SETTING_VARS)
            record["fused_decode_weights"] = self.FUSED_DECODE_WEIGHTS_VERSION
        routed_version = self._routed_prefill_weights_version(fused_decode, dense_moe)
        if routed_version:
            record["routed_prefill_settings"] = self._settings(self.ROUTED_PREFILL_SETTING_VARS)
            record["routed_prefill_weights"] = routed_version
        complete_settings = previous.get("complete_settings") if previous.get("n_layers") == self.n_layers else None
        if not isinstance(complete_settings, list):
            complete_settings = []
        complete_settings = [r for r in complete_settings if isinstance(r, dict)]
        if record not in complete_settings:
            complete_settings.append(record)
        try:
            marker.write_text(
                json.dumps(
                    {
                        "format_version": self.WEIGHT_CACHE_FORMAT_VERSION,
                        "model_name": self.model_name,
                        "n_layers": self.n_layers,
                        "dtype": str(dtype),
                        "fused_decode_weights": (
                            self.FUSED_DECODE_WEIGHTS_VERSION
                            if fused_decode
                            else previous.get("fused_decode_weights", False)
                        ),
                        "dense_moe_decode_weights": (
                            self._dense_moe_decode_version()
                            if dense_moe
                            else previous.get("dense_moe_decode_weights", False)
                        ),
                        # whether a build wrote the conventional QKV / o_proj / router / LM-head weights (a fused
                        # build does not, see weight_cache_is_complete); a previous marker without the entry predates
                        # the fused builds that skip them
                        "conventional_weights": (
                            not fused_decode or (same_files and previous.get("conventional_weights", True))
                        ),
                        # whether a build wrote the per-expert prefill weights (_expert_prefill_weights_built)
                        "expert_prefill_weights": (
                            self._expert_prefill_weights_built(fused_decode, dense_moe)
                            or (
                                same_files
                                and previous.get(
                                    "expert_prefill_weights", self._legacy_expert_prefill_weights(previous)
                                )
                            )
                        ),
                        "routed_prefill_weights": (routed_version or previous.get("routed_prefill_weights", False)),
                        "dense_settings": self._settings(self.DENSE_SETTING_VARS),
                        "fused_decode_settings": (
                            self._settings(self.FUSED_DECODE_SETTING_VARS)
                            if fused_decode
                            else previous.get("fused_decode_settings", {})
                        ),
                        "routed_prefill_settings": (
                            self._settings(self.ROUTED_PREFILL_SETTING_VARS)
                            if routed_version
                            else previous.get("routed_prefill_settings", {})
                        ),
                        # every bf8 decode expert layer set this cache has been built with (";"-separated)
                        "routed_decode_bf8_layers": ";".join(
                            sorted(
                                {v for v in str(previous.get("routed_decode_bf8_layers", "")).split(";") if v}
                                | ({self._routed_decode_bf8_layers(fused_decode)} - {""})
                            )
                        ),
                        "complete_settings": complete_settings,
                    }
                )
            )
            logger.info(f"Marked ttnn weight cache complete: {marker}")
        except OSError as e:
            logger.warning(f"Could not write weight-cache completion marker {marker}: {e}")

    def get_model_config(self):
        """Return model configuration dict"""
        return {
            "vocab_size": self.vocab_size,
            "n_layers": self.n_layers,
            "max_seq_len": self.max_seq_len,
            "max_batch_size": self.max_batch_size,
        }

    def get_state_dict_prefix(self, prefix, layer_idx):
        """Get state dict prefix for layer weights"""
        if layer_idx is None:
            return prefix
        return f"{prefix}layers.{layer_idx}."

    @property
    def max_grid_size(self):
        """Return maximum grid size for the device"""
        return ttnn.CoreGrid(y=8, x=8)  # Standard grid size


def determine_device_name(mesh_device):
    """
    Determine device name based on number of devices and architecture.

    Args:
        mesh_device (MeshDevice): MeshDevice object

    Returns:
        str: Device name (e.g., "CPU", "N150", "P100", etc.)

    Raises:
        ValueError: If architecture or device count is unsupported
    """
    num_devices = mesh_device.get_num_devices() if mesh_device else 0
    arch_name = ttnn.get_arch_name()
    dram_grid_size = mesh_device.dram_grid_size() if mesh_device else None  # CoreCoord with (x, y)

    if num_devices == 0:
        return "CPU"

    if is_blackhole():
        dict_device_names = {
            1: "P100" if dram_grid_size and dram_grid_size.x == 7 else "P150",  # P100 DRAM grid is 7x1, P150 is 8x1
            2: "P300",
            4: "P150x4",
            8: "P150x8",
            32: "BHGLX",
        }
    elif is_wormhole_b0():
        dict_device_names = {
            1: "N150",
            2: "N300",
            4: "N150x4",
            8: "T3K",
            32: "TG",
        }
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

    if num_devices in dict_device_names:
        return dict_device_names[num_devices]
    else:
        raise ValueError(f"Unsupported number of devices: {num_devices} for {arch_name}")
