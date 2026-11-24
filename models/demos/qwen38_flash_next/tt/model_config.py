# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next (qwen4_exp) ModelArgs, built on the Qwen3.6 ones.

Flash-Next keeps the Qwen3.5-MoE skeleton (GDN, gated full attention, MoE, M-RoPE), so everything that
Qwen36ModelArgs parses applies unchanged. On top of it this class:
- registers the qwen4_exp AutoConfig shim (released transformers has no qwen4_exp),
- snapshots a hub id WITHOUT weights (~360 GB bf16) at its pinned revision (weight_mapping.hub_snapshot); shards
  are fetched per layer by load_state_dict,
- loads weights from raw safetensors, bounded to the first n_layers, instead of through an HF model class,
- takes the RoPE parameters of the served config (vLLM's hf_config with --hf-overrides; without vLLM
  QWEN38_HF_OVERRIDES, else the model card's YaRN the server runs) instead of config.json's, and resolves them to plain
  or YaRN RoPE (tt/rope.py).
"""

import functools
import os
from collections import OrderedDict
from pathlib import Path

from loguru import logger

from models.demos.blackhole.qwen36.tt.model_config import Qwen36ModelArgs
from models.demos.qwen38_flash_next.tt.qwen4_exp_config import QWEN4_EXP_MODEL_TYPES, register_qwen4_exp_config
from models.demos.qwen38_flash_next.tt.rope import (
    HF_OVERRIDES_ENV,
    RopeConfig,
    RopeTables,
    rope_parameters_from_env,
    rope_parameters_without_vllm,
)
from models.demos.qwen38_flash_next.tt.run_config import RunConfig
from models.demos.qwen38_flash_next.tt.weight_mapping import hub_snapshot

DEFAULT_HF_MODEL = "Qwen/Qwen3.8-Flash-Next"
# Everything in the repo except the safetensors shards.
SNAPSHOT_ALLOW_PATTERNS = ["*.json", "*.txt", "*.jinja", "*.model", "*.tiktoken"]


class Qwen38FlashNextModelArgs(Qwen36ModelArgs):
    """ModelArgs for Qwen3.8-Flash-Next; target Blackhole Galaxy (BHGLX, (8, 4) mesh)."""

    def __init__(
        self,
        mesh_device=None,
        max_batch_size=1,
        max_seq_len=2048,
        hf_config=None,
        yarn_correction_max_position=None,
        run_config=None,
        **kwargs,
    ):
        """hf_config: the served config (vLLM's model_config.hf_config, --hf-overrides applied). Its text
        rope_parameters replace config.json's; without it, QWEN38_HF_OVERRIDES (same JSON as --hf-overrides) does, else the
        model card's YaRN the server runs (QWEN38_HF_OVERRIDES=none: config.json's RoPE).
        yarn_correction_max_position: see RopeConfig.from_text_config (None: HF's correction range).
        run_config: the switches the model is built with (tt/run_config.py); RunConfig.from_env() when None."""
        self.run_config = RunConfig.from_env() if run_config is None else run_config
        self._served_rope_parameters = None if hf_config is None else dict(hf_config.get_text_config().rope_parameters)
        # max_batch_size is the batch per device, i.e. users per mesh row: the qwen36 blocks size the KV cache and
        # the GDN / conv state as [max_batch_size, ...] replicated buffers, one copy per device, and the data-parallel
        # layout gives every row its own user. The total batch is mesh rows x max_batch_size; only 1 is supported.
        assert max_batch_size == 1, f"max_batch_size={max_batch_size}: Flash-Next runs one user per mesh row"
        hf_model = os.environ.setdefault("HF_MODEL", DEFAULT_HF_MODEL)
        # Hub id behind a weight-less snapshot; load_state_dict fetches missing shards from it.
        self.hf_repo_id = None
        if not os.path.isfile(os.path.join(hf_model, "config.json")):
            # Resolved before Qwen36ModelArgs sees HF_MODEL, so its full-repo snapshot is skipped.
            os.environ["HF_MODEL"] = hub_snapshot(hf_model, SNAPSHOT_ALLOW_PATTERNS)
            self.hf_repo_id = hf_model
        # The base tt_transformers ModelArgs builds Llama/TG-shaped device configs when given a mesh (they
        # assert n_kv_heads % cols == 0 and divide by zero for hidden 2560 on 32 devices) that the Flash-Next
        # path never uses. Initialise host-only, then attach the mesh and build only the qwen36 TP config.
        super().__init__(None, max_batch_size=max_batch_size, max_seq_len=max_seq_len, **kwargs)
        if mesh_device is not None:
            self._attach_mesh(mesh_device)
        self.run_config.apply_to_args(self)
        assert (
            self.hf_config.model_type in QWEN4_EXP_MODEL_TYPES
        ), f"HF_MODEL={os.environ['HF_MODEL']} is {self.hf_config.model_type!r}, not a qwen4_exp checkpoint"

        text_config = self.hf_config.get_text_config()
        # Flash-Next-only modules (see the Task 1 report, Section 5).
        self.hc_count = text_config.hc_count  # parallel residual streams
        self.hc_lowrank = text_config.hc_lowrank  # rank of the stream-mixing projection
        self.ple_layer_ids = [i - 1 for i in text_config.ple_layer_ids]  # config is 1-indexed
        self.indexer_budget = text_config.indexer_budget  # QSA keeps all tokens up to this context

        # MoE (every layer is sparse: 512 routed experts, top-10, plus a gated shared expert).
        self.moe_num_experts = getattr(text_config, "num_experts", 0) or 0
        self.moe_top_k = getattr(text_config, "num_experts_per_tok", 0) or 0
        self.moe_intermediate_size = getattr(text_config, "moe_intermediate_size", 0) or 0
        self.moe_shared_intermediate_size = getattr(text_config, "shared_expert_intermediate_size", None)
        self.moe_norm_topk_prob = bool(getattr(text_config, "norm_topk_prob", True))
        self.moe_decoder_sparse_step = getattr(text_config, "decoder_sparse_step", 1) or 1
        self.mlp_only_layers = set(getattr(text_config, "mlp_only_layers", None) or [])

        # RoPE: Qwen36ModelArgs has read rope_theta, rope_head_dim and mrope_section from the served parameters;
        # inv_freq and the YaRN attention scaling come from here.
        self.rope = RopeConfig.from_text_config(text_config, correction_max_position=yarn_correction_max_position)
        assert self.rope.dim == self.rope_head_dim, f"rope dim {self.rope.dim} != rope_head_dim {self.rope_head_dim}"
        assert self.rope.theta == self.rope_theta, f"rope theta {self.rope.theta} != rope_theta {self.rope_theta}"
        self.rope_attention_scaling = self.rope.attention_scaling
        max_position = self.rope.max_position or text_config.max_position_embeddings
        if max_seq_len > max_position:
            # Plain RoPE past the trained context runs without error and is silently wrong.
            raise ValueError(
                f"max_seq_len {max_seq_len} > {max_position} positions of {self.rope.rope_type} RoPE (from "
                f"{self.rope_parameters_source}); longer contexts need the YaRN --hf-overrides"
            )
        logger.info(f"Flash-Next RoPE from {self.rope_parameters_source}: {self.rope.describe()}")

    @functools.cached_property
    def rope_tables(self):
        """cos / sin of every position below max_seq_len, built on first use and shared by all layers. Rounded up to
        whole 128-position tiles of QSA blocks: the indexer also rotates the padding blocks of a padded prefill."""
        return RopeTables(self.rope, -(-self.max_seq_len // 128) * 128)

    @functools.cached_property
    def qsa_tail_rows(self):
        """Device store of the QSA indexers' prefill tail rows, shared by the attention layers of one model (see
        IndexerConfig.tails)."""
        return OrderedDict()

    def _set_hf_params(self, checkpoint_dir):
        register_qwen4_exp_config()
        super()._set_hf_params(checkpoint_dir)
        self._apply_served_rope_parameters()

    def _apply_served_rope_parameters(self):
        """Replace the text config's rope_parameters with the served ones. Called from the base tt_transformers
        ModelArgs.__init__ (via _set_hf_params), which has already parsed config.json's; its rope_scaling (Meta-layout
        RoPE) is not used here. Qwen36ModelArgs reads rope_theta, partial_rotary_factor and mrope_section later, in
        its own __init__ after super().__init__() returns, so it sees the served values."""
        text_config = self.hf_config.get_text_config()
        served = self._served_rope_parameters
        if served is not None:
            # vLLM's config is what the server runs; a QWEN38_HF_OVERRIDES set as well must agree with it.
            from_env = rope_parameters_from_env(text_config.rope_parameters)
            if from_env is not None and served != from_env:
                raise ValueError(f"hf_config rope_parameters {served} disagree with {HF_OVERRIDES_ENV}: {from_env}")
            self.rope_parameters_source = "hf_config"
        else:
            # Without vLLM: QWEN38_HF_OVERRIDES, else the model card's YaRN the server runs (tt/run_config.py).
            served, self.rope_parameters_source = rope_parameters_without_vllm(text_config.rope_parameters)
            if served is None:
                return
        text_config.rope_parameters = served

    def _set_params_from_dict(self, config):
        # Flash-Next has no dense `intermediate_size`, but the base ModelArgs needs it (or
        # ffn_dim_multiplier) to derive the dense `hidden_dim`. That hidden_dim is unused for an all-MoE
        # model, so the per-expert intermediate stands in.
        if not config.get("intermediate_size") and config.get("moe_intermediate_size"):
            config = {**config, "intermediate_size": config["moe_intermediate_size"]}
        super()._set_params_from_dict(config)

    def is_moe_layer(self, layer_idx: int) -> bool:
        """HF Qwen3-Next / Qwen3.5-MoE rule: MoE when there are experts, the layer is not forced dense
        (mlp_only_layers) and it falls on the decoder_sparse_step cadence."""
        if self.moe_num_experts <= 0:
            return False
        if layer_idx in self.mlp_only_layers:
            return False
        return (layer_idx + 1) % self.moe_decoder_sparse_step == 0

    def _attach_mesh(self, mesh_device):
        """Device-dependent state of Qwen36ModelArgs.__init__, without the base model's device configs."""
        import ttnn
        from models.tt_transformers.tt.model_config import determine_device_name

        self.mesh_device = mesh_device
        # Device-qualified cache root, as the base ModelArgs builds it when given a device:
        # $TT_CACHE_PATH/<device> (or model_cache/<HF_MODEL>/<device>).
        self.device_name = determine_device_name(mesh_device)
        cache_root = os.getenv("TT_CACHE_PATH") or os.path.join("model_cache", os.environ["HF_MODEL"])
        self.CACHE_PATH = os.path.join(cache_root, self.device_name)
        self.model_cache_path = Path(self.CACHE_PATH)
        self.cluster_shape = list(mesh_device.shape)
        self.num_devices = mesh_device.get_num_devices()
        self.weight_dtype = ttnn.bfloat8_b
        self.act_dtype = ttnn.bfloat16
        if self.num_devices > 1:
            self._init_tp_config(mesh_device)
            if self.run_config.gdn_dram_readers:
                self._init_gdn_dram_sharded(self.run_config.gdn_dram_readers)

    def _init_gdn_dram_sharded(self, readers):
        """The GDN in / out projections as DRAM-sharded decode matmuls with `readers` readers per DRAM bank
        (QWEN38_GDN_DRAM_READERS). Qwen36ModelArgs turns the DRAM-sharded weights off on the Galaxy (2D mesh);
        this turns them back on for the GDN only. Each bank's shard is a whole number of tiles per reader.

        The prefill matmul reads a DRAM-sharded weight with partly filled last banks wrongly
        (test_gdn_dram_sharded_layout), so every bank is full: the qkvzab weight is zero-padded to the full width
        (gdn.load_gdn_qkvzab_dram_sharded, in place of the interleaved one qwen36 loads without
        gdn_qkvz_weight_memcfg), and the out weight, whose 2560 columns fill the banks, takes the most readers up to
        `readers` that split its tiles per bank evenly (3 -> 2)."""
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        if not self.run_config.fused_projections:
            raise ValueError(
                "QWEN38_GDN_DRAM_READERS shards the folded [qkv | z | a | b] weight: needs QWEN38_FUSED_PROJ=1"
            )
        qkvzab_tiles = -(-(-(-self.gdn_qkvzab_dim_tp // tpc.TILE_SIZE)) // tpc.DRAM_CORES)
        qkvzab_n = -(-qkvzab_tiles // readers) * readers * tpc.DRAM_CORES * tpc.TILE_SIZE
        out_tiles, rest = divmod(self.dim // tpc.TILE_SIZE, tpc.DRAM_CORES)
        assert rest == 0 and self.dim % tpc.TILE_SIZE == 0, f"the GDN out width {self.dim} does not fill the DRAM banks"
        out_readers = max(r for r in range(1, readers + 1) if out_tiles % r == 0)
        self.gdn_qkvzab_padded_dim_tp = qkvzab_n
        self.gdn_qkvzab_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, qkvzab_n)
        self.gdn_out_weight_memcfg = tpc.create_dram_sharded_mem_config(self.gdn_value_dim_tp, self.dim)
        self.gdn_qkvzab_progcfg = tpc.create_dram_sharded_matmul_program_config(1, self.dim, qkvzab_n)
        self.gdn_out_progcfg = tpc.create_dram_sharded_matmul_program_config(1, self.gdn_value_dim_tp, self.dim)
        self.gdn_qkvzab_progcfg.num_workers_per_dram_bank = readers
        self.gdn_out_progcfg.num_workers_per_dram_bank = out_readers

    def checkpoint(self):
        """The safetensors checkpoint, for streaming weights layer by layer (Qwen4ExpCheckpoint)."""
        from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint

        return Qwen4ExpCheckpoint(self.CKPT_DIR, repo_id=self.hf_repo_id)

    def layer_cache_dir(self, layer_idx):
        """Device-weight cache dir of one decoder layer: <weight_cache_path>/layers.<idx> (mesh-qualified)."""
        return self.weight_cache_path() / f"layers.{layer_idx}"

    def load_state_dict(self):
        """Raw-safetensors load of the first n_layers (+ embedding, final mixer, lm_head); no n-gram table."""
        from models.demos.qwen38_flash_next.tt.weight_mapping import load_qwen4_exp_state_dict

        return load_qwen4_exp_state_dict(self.CKPT_DIR, n_layers=self.n_layers, repo_id=self.hf_repo_id)
