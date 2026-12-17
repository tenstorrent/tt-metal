# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``Qwen35PupPrefillAdapter``: the FLUX.3 Klein prompt upsampler (Qwen3.5-9B VLM) as a tt-d-gen prefill runner model.

Plugs into ``models/demos/common/prefill/runners/prefill_runner.py`` (``PREFILL_MODEL=qwen35_9b_pup``, manifest
``manifests/qwen35_9b_pup.json``). The adapter is a factory + descriptor; the runtime (``runtime.py``) runs chunks and
publishes state. Precedents: MiniMax-M3 (GQA K/V per TP head, media spliced from the embedding store) and Kimi-K3
(linear-attention state as Snapshot table configs).

What it publishes (``kv_table.py``): the 8 attention layers' K / V (configs 00-07, Kv) and the 24 GDN layers'
recurrent + convolution state (configs 08 / 09, Snapshot, the decode ring's form); with ``PREFILL_MTP_LEVELS=1`` also
the MTP layer's K / V as model layer 32 of configs 00-07 (decode's ``kv_migration_spec(mtp_level=1)``). Nothing else:
no logits / first token (decode computes the last prompt token), no hidden state (one rank), no per-request decode
parameters (tt-d-gen writes the M-RoPE offset and presence penalty on decode's pages).

Env read here (the runner's convention, not model knobs): ``PREFILL_HF_MODEL`` / ``HF_MODEL`` (checkpoint dir),
``TT_CACHE_PATH`` (weight cache root, read by ``Qwen36ModelArgs``), ``PREFILL_MEDIA_STORE_*`` (the embedding store),
``PUP_PREFILL_PREFIX=0`` (A/B: no system-turn snapshot), ``PREFILL_MTP_WEIGHTS`` (with ``PREFILL_MTP_LEVELS=1``: the
MTP layer's ``mtp.*`` tensors, a checkpoint directory or an ``mtp.safetensors``: the file decode's ``--mtp-weights``
reads; the PUP checkpoint ships none). Every model setting is ``config.PupPrefillConfig``.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from models.demos.blackhole.qwen36.tt.runners.config import DEFAULT_CONFIG, PupPrefillConfig
from models.demos.common.prefill.adapter import PrefillModelAdapter, PrefillRunParams

_DEFAULT_CKPT = (
    "/mnt/models/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup/snapshots/"
    "3f3edb52b2c55de0d49feab28598b68f7f8e4830"
)
_FULL_ATTENTION_INTERVAL = 4  # Qwen3.5: every 4th layer is full attention (3, 7, ..., 31)


def layer_ids(num_layers: int, layer_types=None, mtp_levels: int = 0):
    """(K / V row ids, GDN layer ids): the text model's attention layers, then the MTP levels' rows (ids from
    ``num_layers`` on, after the trunk's, as decode numbers them)."""
    if layer_types:
        attn = tuple(i for i, t in enumerate(layer_types[:num_layers]) if t == "full_attention")
    else:
        attn = tuple(i for i in range(num_layers) if (i + 1) % _FULL_ATTENTION_INTERVAL == 0)
    gdn = tuple(i for i in range(num_layers) if i not in attn)
    return attn + tuple(range(num_layers, num_layers + mtp_levels)), gdn


def load_mtp_weights(path: str) -> dict:
    """The ``mtp.*`` tensors of ``path``: a checkpoint directory (its safetensors, through the index when it has one)
    or one ``.safetensors`` file holding them (decode's ``--mtp-weights``)."""
    if not path:
        raise ValueError(
            "PREFILL_MTP_LEVELS=1 needs PREFILL_MTP_WEIGHTS: the mtp.* weights decode's --mtp-weights reads"
        )
    p = Path(path)
    if p.is_dir():
        from models.demos.blackhole.qwen36.tt.weight_mapping import load_mtp_tensors

        out = load_mtp_tensors(p)
    else:
        from safetensors import safe_open

        with safe_open(str(p), framework="pt") as sf:
            out = {k: sf.get_tensor(k) for k in sf.keys() if k.startswith("mtp.")}
    if "mtp.fc.weight" not in out or not any(k.startswith("mtp.layers.0.") for k in out):
        raise ValueError(f"{path}: no MTP layer (mtp.fc.weight + mtp.layers.0.*) among {len(out)} mtp.* tensors")
    return out


def gdn_geometry(hf_config=None, mesh_shape=(1, 4), sp_axis: int = 0):
    """The published GDN geometry (``gdn_state.gdn_geometry``: the decode ring's form, a KDA state of the value heads),
    Qwen3.5-9B's head counts unless ``hf_config`` says otherwise."""
    from models.demos.blackhole.qwen36.tt.runners.gdn_state import gdn_geometry as _geometry

    g = lambda name, default: int(getattr(hf_config, name, default))  # noqa: E731
    return _geometry(
        num_v_heads=g("linear_num_value_heads", 32),
        head_dim=g("linear_key_head_dim", 128),
        conv_kernel=g("linear_conv_kernel_dim", 4),
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
    )


class Qwen35PupPrefillAdapter(PrefillModelAdapter):
    name = "qwen35_9b_pup"
    model_config = SimpleNamespace(NUM_LAYERS=32, EMB_SIZE=4096, FABRIC_PAYLOAD_SIZE=4096, NUM_KEY_VALUE_HEADS=4)
    hf_model_default = _DEFAULT_CKPT
    ttnn_cache_default = ""
    prefill_trace_default = ""
    default_gate_mode = "DEVICE_FP32"  # unused (dense)
    supports_media = True
    # MTP level 1: the MTP layer's K / V over the prompt, from the engine's lookahead token (PREFILL_MTP_LEVELS=1)
    supports_mtp = True
    # The MTP layer embeds an image position's placeholder id: the lookahead needs no media ref
    supports_media_mtp = True
    # The GDN conv1d's L1_SMALL (model_config.GDN_CONV1D_L1_SMALL_SIZE) and the runtime's own bucket traces.
    l1_small_size = 24576
    trace_region_size = 1024 * 1024 * 1024
    supports_pretrained = False

    def __init__(self, pup_config: PupPrefillConfig = DEFAULT_CONFIG, media_reader=None):
        super().__init__()
        self.pup_config = pup_config
        self.media_reader = media_reader

    # --- HF config / weights -----------------------------------------------------------------------------------
    @property
    def hf_model_path(self) -> str:
        """The checkpoint: PREFILL_HF_MODEL, else HF_MODEL, else the PUP snapshot. The one source of the weights, the
        HF config, the tokenizer and the descriptor's ``model.id``."""
        return os.environ.get("PREFILL_HF_MODEL") or os.environ.get("HF_MODEL") or self.hf_model_default

    def load_hf_config(self):
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(self.hf_model_path)
        return getattr(cfg, "text_config", cfg)

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        root = os.environ.get("TT_CACHE_PATH")
        return Path(root) if root else None

    # --- table semantics ---------------------------------------------------------------------------------------
    def cache_kind(self, config_id: int) -> str:
        from models.demos.blackhole.qwen36.tt.runners.kv_table import cache_kind

        return cache_kind(config_id, int(self.model_config.NUM_KEY_VALUE_HEADS))

    def layer_position_range(self, layer_idx: int, real_len: int) -> tuple[int, int]:
        from models.demos.blackhole.qwen36.tt.runners.kv_table import layer_position_range

        _, gdn = layer_ids(int(self.model_config.NUM_LAYERS))
        return layer_position_range(layer_idx, real_len, gdn, gdn_geometry())  # an MTP row: the tokens, as attention

    # --- caches + runtime --------------------------------------------------------------------------------------
    def _serving_config(self, params: PrefillRunParams) -> PupPrefillConfig:
        levels = int(getattr(params, "mtp_levels", 0) or 0)
        decode_levels = int(getattr(params, "mtp_decode_levels", 0) or 0) or levels
        if decode_levels != levels:
            raise ValueError(
                f"PREFILL_MTP_DECODE_LEVELS={decode_levels} vs PREFILL_MTP_LEVELS={levels}: the PUP prefill publishes "
                "exactly decode's MTP rows (level 1 at most)"
            )
        return self.pup_config.with_serving(
            num_users=params.num_users, max_seq_len=params.max_seq_len, chunk_size=params.chunk_size, mtp_levels=levels
        )

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        from models.demos.blackhole.qwen36.tt.runners import kv_table

        assert params.is_first_rank and params.is_last_rank, "the PUP prefill is one rank (one (1, 4) column)"
        cfg = self._serving_config(params)
        n = int(getattr(hf_config, "num_hidden_layers", self.model_config.NUM_LAYERS))
        attn, gdn = layer_ids(n, getattr(hf_config, "layer_types", None), cfg.mtp_levels)
        return kv_table.allocate(
            mesh_device,
            attn_layer_ids=attn,
            gdn_layer_ids=gdn,
            geometry=gdn_geometry(hf_config, params.mesh_shape, params.sp_axis),
            num_users=cfg.num_users,
            max_seq_len=cfg.max_seq_len,
            head_dim=int(getattr(hf_config, "head_dim", 256)),
            num_model_layers=n + cfg.mtp_levels,
        )

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        import ttnn
        from models.demos.blackhole.qwen36.tt.model import Qwen36Model
        from models.demos.blackhole.qwen36.tt.runners.runtime import RuntimeConfig, TtQwen35PupPrefillRuntime

        os.environ["HF_MODEL"] = self.hf_model_path  # Qwen36ModelArgs reads the checkpoint from HF_MODEL
        cfg = self._serving_config(params)
        model = Qwen36Model.from_pretrained(
            mesh_device, max_batch_size=1, max_seq_len=cfg.max_seq_len, enable_mtp=False, prefill_profile="column"
        )
        if cfg.mtp_levels:
            # The MTP layer from decode's weights (the PUP checkpoint ships no mtp.*): KV warm only, no draft head.
            # Built before allocate_kv_caches, which gives it its own paged cache (the base shape + one block). No
            # weight cache: the file is the deployment's, not the checkpoint's.
            from models.demos.blackhole.qwen36.tt.mtp import Qwen36MTP

            mtp_path = os.environ.get("PREFILL_MTP_WEIGHTS", "")
            model.mtp = Qwen36MTP(
                mesh_device,
                model.args,
                load_mtp_weights(mtp_path),
                parent=model,
                tensor_cache_path=None,
                tt_ccl=model.tt_ccl,
                drafter=False,
            )
        # the model's working paged cache: the slot's blocks, then the trash block the padded rows of a bucket land
        # in; the published copy is the engine's M3-layout cache
        args = model.args
        model.allocate_kv_caches(
            [TtQwen35PupPrefillRuntime.paged_cache_blocks(cfg), args.n_local_kv_heads, cfg.block_size, args.head_dim],
            ttnn.bfloat8_b,
            batch_size=1,
        )
        rc = RuntimeConfig(
            chunk_size=cfg.chunk_size,
            max_seq_len=cfg.max_seq_len,
            num_users=cfg.num_users,
            num_layers=int(self.model_config.NUM_LAYERS),
            pup=cfg,
        )
        reader = self.media_reader
        if reader is None:
            # The encoder service writes image embeddings into this host's segment of the media store; the store is
            # on when PREFILL_MEDIA_STORE_MASTER is set.
            from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

            store = MediaEmbeddingStoreConfig.from_env()
            if store is not None:
                from models.common.multimedia_store.mooncake_store import MooncakeEmbeddingReader

                reader = self.media_reader = MooncakeEmbeddingReader.open(store)
        end_tok = None
        if os.environ.get("PUP_PREFILL_PREFIX", "1") != "0":
            from transformers import AutoTokenizer

            # the system turn ends at the first <|im_end|> (Qwen chat template): the snapshot boundary
            end_tok = AutoTokenizer.from_pretrained(self.hf_model_path).convert_tokens_to_ids("<|im_end|>")
        return TtQwen35PupPrefillRuntime(
            mesh_device=mesh_device, model=model, config=rc, media_reader=reader, prefix_end_token=end_tok
        )
