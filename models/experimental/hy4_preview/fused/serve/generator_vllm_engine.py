# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview on the REAL engine as a vLLM model class for the Tenstorrent vLLM plugin: the prefill stack in
its workbench, the pool of frames, the fused decode model on pool frames through the rows' frame tables
(``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)``: what ``board_engine.BoardEngine`` drives
for ``server.py --engine board``). Select it with

    TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM"

(``serve_vllm.sh`` does). ``generator_vllm.py`` beside this file is the decode-only class (prompts through decode steps).

Who owns what. vLLM owns the requests, the schedule and the KV BLOCKS; this class owns nothing but the device:

    a vLLM KV block        = a POOL FRAME (launch with --block-size 8192): block id b is pool frame b. A request's
                             page-table row is its conversation's frame list. vLLM's block pool allocates, frees and
                             evicts them; ``kv_store.manager.KvStore`` is not used here.
    prefix caching         = vLLM's block hashes: a later prompt that starts with a stored conversation gets that
                             conversation's FULL frames in its page table (read-only: a full block is never written
                             again) and its prefill starts at a multiple of 8,192. Our own store reuses on a 4,096
                             grid and continues a conversation inside its last frame: here the tokens above the last
                             full frame are prefilled again (half a frame = half a pass more per request on average).
    chunked prefill        = the stack's passes: --max-num-batched-tokens 4096 with the plugin's
                             ``prefill_chunk_alignment`` 4096 makes every prefill STEP one pass of one request
                             (4,096 tokens from a multiple of 4,096), or the short ends of several requests.
    1 prefill : k decode   = the plugin's ``decode_interleave_prefill_steps`` / ``decode_interleave_decode_steps``.

How the plugin's calls become the engine's six operations (engine.py ``Engine``):

    prefill_forward    per row, per pass: [copy_in of what the workbench does not hold of this conversation]
                       -> prefill_pass(start, end, ids) -> copy_out of the frames the pass wrote. For a row whose
                       chunk ends its prompt: write_tables binding a decode row to its frames and ONE decode pass of
                       the last prompt token at position n - 1 (as the serving loop does: "decode runs the last
                       prompt token itself"): its token (or logits) is the request's first output.
    decode_forward     [write_tables when a row's frame list changed] -> decode_pass of the live rows.
    copy_pool          not used: vLLM shares full frames between requests instead of copying them. The decode model
                       refuses a frame in the tables of two rows with different lists (decode_model.set_tables), so
                       rows that share frames run in SEPARATE passes of one step (tables rewritten between them):
                       correct, slower for those steps; it only happens while two requests with a common first frame
                       are both generating.

The workbench is one conversation's scratch: this class tracks per workbench frame which pool frame, at which
version, it equals (every write of a pool frame bumps its version: a copy_out, a decode pass's append), copies in
exactly the frames that are not current and copies out after every pass, so nothing lives only in the workbench.

Rows. The class is front-packed and holds no per-request state: a decode row is the batch row, its conversation is
its page-table row; ``slot_remap`` / ``empty_slots`` / ``release_request`` have nothing to move or free.

Sampling. The model's own choice is argmax (ids). By default ``initialize_vllm_model`` builds with ``keep_logits=True``
so the pass's logits can be read ([8, vocab] from DRAM) on host-sampled steps and vLLM's host sampler serves
temperature, top_p, penalties, and logprobs from real logits. When explicitly built with ``keep_logits=False``
(requiring the ``vllm-tt-plugin-hy4`` fork for ``greedy_tokens_only`` admission, or explicit ``HY4_VLLM_ONE_HOT=1``),
the model has no logits, and two things follow:
  the class DECLARES it (``model_capabilities["greedy_tokens_only"]``, from HY4_VLLM_MODEL_ARGS: the plugin reads the
      class before the model exists), and the fork's plugin refuses at admission, with a 400 for that request alone,
      what needs the model's logits on the host: logprobs / top_logprobs, logprob_token_ids, structured output,
      logit_bias, bad_words, allowed_token_ids, min_tokens, the penalties, n > 1 (the plugin's
      docs/MODEL_CAPABILITIES.md). A request with a temperature, top_p, top_k, min_p or a seed is NOT refused: it is
      answered with the model's greedy tokens, as the serving class (generator_vllm_board.py with the plugin's loop)
      answers it;
  a step the plugin still samples on the host gets ONE-HOT logits of the model's argmax (1e4 on the token, -1e4 on
      the others): a PREFILL step with an intermediate chunk in it (the plugin samples it on the host for greedy
      requests too), and a prefill or DECODE step with a request of the kind above in it (a temperature with top-k
      other than 1: the host's draw from one-hot logits is the argmax). Each kind is said once in the log. This is
      also the backstop under a plugin that does not know the capability: nothing is refused there, and logprobs
      read from such a step are 0 / -9999. HY4_VLLM_ONE_HOT=0 is the strict form: a host-sampled decode step RAISES
      (``HostSamplingRefused``) before anything of it runs. The class is handed no request and cannot answer one of
      them with an error, so that error ends vLLM's engine (500 for every request, /health 503): for a launch that
      prefers a dead server to a greedy answer nobody asked for.

Verify blocks (``draft_steps`` in the model's arguments, --speculative-config with the plugin's model-owned drafter).
The model is the draft form on the base model's RANGE form (PrefillDecodeModel builds ``DecodeModel(mtp=True)``):
the MTP layer runs on every live row of every pass, the plain first-token pass included,
so a request's entries of the layer begin at its last prompt position n - 1 and every block of it carries that as
its ``start``; every live row runs the draft steps, so any anchor (the last row whose token was right) hands on as
many drafts as the next block can use. The rows are dealt by the serving loop's rule (``_deal``). What the plugin's
contract costs against the loop: it asks the class for drafts after a DECODE step only, so a request's first decode
step verifies none (counted: ``draftless_first_steps``), where the loop's second pass already does.

Environment: HY4_VLLM_MODEL_ARGS (JSON keyword arguments of PrefillDecodeModel: layers, shared_layers, reserve_gb,
check_every, keep_logits, draft_steps, ...; max_positions defaults to --max-model-len rounded up to frames),
HY4_VLLM_POOL_FRAMES (the pool's frames = vLLM's KV blocks; required: the plugin sizes its block pool before the
model exists), HY4_VLLM_STATS (a JSON file the counters are written to, at most once a second), HY4_VLLM_BLOCK_RULE
(auto | short | young | equal), HY4_VLLM_ACCEPT_HIST and HY4_VLLM_DRAFT_PASS_S (the rule's gains and what a drafting
pass costs more: see ``_deal``), HY4_VLLM_DEAL_LOG (a JSON line a deal).
"""

from __future__ import annotations

import importlib
import json
import os
import time

import torch
from loguru import logger

from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV, _ints, mesh_fabric

DEFAULT_MODEL = "models.experimental.hy4_preview.fused.model.prefill_decode_model:PrefillDecodeModel"
POOL_ENV, STATS_ENV = "HY4_VLLM_POOL_FRAMES", "HY4_VLLM_STATS"
RULE_ENV, DRAFT_S_ENV, DEAL_LOG_ENV = "HY4_VLLM_BLOCK_RULE", "HY4_VLLM_DRAFT_PASS_S", "HY4_VLLM_DEAL_LOG"
ACCEPT_ENV = "HY4_VLLM_ACCEPT_HIST"
ONE_HOT_ENV = "HY4_VLLM_ONE_HOT"  # "0": a host-sampled decode step of a model without logits raises (the strict form)
FRAME = 8192  # positions of a pool frame (kv_store/frames.py FRAME_TOKENS) = the vLLM block size
ROWS = 8  # decode rows of a pass
_IGNORED = {"page_tables_per_layer", "prompt_tokens", "output_tokens", "finishing_slots", "rope_deltas_all_users"}


def pool_frames_env() -> int:
    value = os.environ.get(POOL_ENV)
    assert value, f"{POOL_ENV}: the pool's frames (the plugin sizes its KV block pool before the model is built)"
    return int(value)


def accept_hist(cfg) -> tuple:
    """The histogram the row rule's gains are of (blocks of three drafts with 0 / 1 / 2 / 3 accepted): the serving
    loop's configured one (config.py: "prefilled", the host control behind a prefilled prompt), or
    HY4_VLLM_ACCEPT_HIST: a name of config.ACCEPT_HIST or four counts."""
    from models.experimental.hy4_preview.fused.serve.config import ACCEPT_HIST

    value = os.environ.get(ACCEPT_ENV)
    if not value:
        return tuple(cfg.hist())
    if value in ACCEPT_HIST:
        return tuple(ACCEPT_HIST[value])
    hist = tuple(int(v) for v in value.split(","))
    assert (
        len(hist) == 4 and sum(hist) > 0 and min(hist) >= 0
    ), f"{ACCEPT_ENV}={value}: a name of ACCEPT_HIST or four counts"
    return hist


def mock_bench(mesh_device, layers: int, max_positions: int):
    """On the mock mesh PrefillDecodeModel builds no prefill stack and takes the workbench from its caller
    (``stores=``): two tensors of the stack's layout for one slot (serve/tests/test_board_engine.py mock_bench)."""
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    full = sum(PP.is_full(n) for n in range(layers))
    lat = fr.Kind("latent", layers, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    return tuple(
        kv_device.allocate(mesh_device, fr.Store(kind, 1, max_positions // FRAME).geometry, 1) for kind in (lat, idx)
    )


def dfly2_block_max(args: dict) -> int:
    """Rows of the widest verify block of the DFly2 form with these arguments: plan.MAX_WIDTH (the drafter's block,
    1 + its drafts), at most ``block_max`` when the arguments set it (BoardEngine's cap)."""
    from models.experimental.hy4_preview.fused.mtp import plan as MP

    top = MP.MAX_WIDTH
    return top if args.get("block_max") is None else max(1, min(top, int(args["block_max"])))


def keeps_logits() -> bool:
    """Whether the launch builds its model with logits (``keep_logits`` in HY4_VLLM_MODEL_ARGS): what is known of it
    before the model exists, when the plugin reads the class's capabilities. Defaults to True so standard
    vllm-tt-plugin launches (which have no ``greedy_tokens_only`` admission gate) serve real logprobs and
    stochastic sampling instead of synthetic one-hot logits."""
    return bool(json.loads(os.environ.get(MODEL_ARGS_ENV, "{}")).get("keep_logits", True))


def _configured_prefill_grid() -> int:
    """The configured prefill continuation grid from HY4_VLLM_MODEL_ARGS / HY4_PREFILL_* (default 4,096)."""
    args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
    if args.get("prefill_grid") is not None:
        return int(args["prefill_grid"])
    short_raw = args.get("prefill_short")
    prefill_long = args.get("prefill_long", True)
    if short_raw is None:
        env_short = os.environ.get("HY4_PREFILL_SHORT", "")
        if env_short:
            short_raw = env_short
            prefill_long = os.environ.get("HY4_PREFILL_LONG", "1") != "0"
    if not bool(prefill_long) and short_raw:
        if isinstance(short_raw, str):
            short = [int(v) for v in short_raw.split(",") if v and int(v)]
        elif isinstance(short_raw, (list, tuple)):
            short = [int(v) for v in short_raw if int(v)]
        else:
            short = [int(short_raw)]
        if short:
            return max(short)
    return 4096


def _hy4_fork_import_error() -> str | None:
    """Return None if ``vllm_tt_plugin.hy4`` is available (without mutating ``sys.path``), else a reason string."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec("vllm_tt_plugin")
    here = [Path(p).parent for p in (spec.submodule_search_locations or [])] if spec is not None else []
    for src in here:
        if (src / "vllm_tt_plugin" / "hy4" / "scheduler.py").is_file():
            return None
    tree = Path(__file__).resolve().parents[5]
    env = os.environ.get("HY4_PLUGIN")
    candidates = ([Path(env) / "src"] if env else []) + [
        tree.parent / "vllm-tt-plugin-hy4" / "src",
        tree.parent.parent / "vllm-tt-plugin-hy4" / "src",
    ]
    for src in candidates:
        if (src / "vllm_tt_plugin" / "hy4" / "scheduler.py").is_file():
            if "vllm_tt_plugin" in __import__("sys").modules:
                return f"vllm_tt_plugin is already imported from {here} without vllm_tt_plugin.hy4"
            return None
    return "package vllm_tt_plugin.hy4 (from tenstorrent/vllm-tt-plugin-hy4) was not found"


def _role_from_kv_role(kv_role: str | None) -> str:
    """Map vLLM's ``kv_transfer_config.kv_role`` to ``PrefillDecodeModel(role=)``."""
    if kv_role is None or kv_role == "kv_both":
        return "both"
    if kv_role == "kv_producer":
        return "prefill"
    if kv_role == "kv_consumer":
        return "decode"
    raise ValueError(f"HY4_VLLM engine class: unsupported kv_role {kv_role!r}")


def _wants_logprobs(sampling_params) -> bool:
    """Whether ``sampling_params`` asks the model for sampled-token logprobs (e.g. ``logprobs=0``)."""
    flags = getattr(sampling_params, "enable_log_probs", None)
    if flags is None:
        return False
    if isinstance(flags, torch.Tensor):
        return bool(flags.any().item())
    if isinstance(flags, (list, tuple)):
        return any(bool(v) for v in flags)
    return bool(flags)


class HostSamplingRefused(RuntimeError):
    """The strict form (HY4_VLLM_ONE_HOT=0): a decode step asked for logits (host sampling) and the model has none
    (built without keep_logits)."""


class HYV4EngineForCausalLM:
    model_capabilities = {
        "supports_chunked_prefill": True,  # a chunk is a pass of the prefill stack
        "supports_prefix_caching": True,  # vLLM's blocks are the pool's frames
        "prefill_next_token_ids": True,  # (-1 marks a chunk that ends its prompt)
        "supports_sample_on_device": True,  # the model's argmax
        "max_device_top_k": 1,  # ... and nothing but argmax
        "supports_device_top_p_without_top_k": False,
        "supports_device_penalties": False,
        "supports_device_logprobs": False,
        "supports_device_grammar": False,
        # default keep_logits=True sets greedy_tokens_only=False so standard vllm-tt-plugin serves real logits; an
        # explicit keep_logits=False in HY4_VLLM_MODEL_ARGS sets greedy_tokens_only=True for vllm-tt-plugin-hy4
        # admission (verified against the built model in __init__)
        "greedy_tokens_only": not keeps_logits(),
        "supports_async_decode": False,  # every decode carries the host's tokens, positions and page table
        "output_tokens_per_step": 1,
        "fabric_config": mesh_fabric(),
        # verify blocks (a model built with draft_steps=; a launch with --speculative-config, see spec_plan)
        "supports_spec_decode": True,
        "spec_requirements": ("device_propose",),
        # decode_forward(output_budgets=): each row's remaining output tokens, for the row rule "short" (a plugin
        # that does not know the key never passes the keyword: the rule is then "young")
        "decode_output_budgets": True,
    }
    decode_input_update_contract = 1

    def __init__(self, model, max_batch_size: int, max_seq_len: int, pool_frames: int):
        assert getattr(model, "pooled", False), "PrefillDecodeModel(pool_frames=): the workbench + pool form"
        # vLLM owns the blocks and hands out blocks no step has written (a decode pass that crosses 8,192 positions
        # enters one): every pool frame must hold finite rows from the build on (PrefillDecodeModel zero_pool, the
        # default: _make_pool zero-fills the pool's two tensors before this object exists)
        assert getattr(model, "zero_pool", True), "PrefillDecodeModel(zero_pool=False): vLLM hands out unwritten frames"
        self.model = model
        self.role = str(getattr(model, "role", "both"))
        assert self.role in ("both", "prefill", "decode"), f"model.role={self.role!r}"
        self.rows, self.chunk, self.grid = int(model.rows), int(model.prefill_chunk), int(model.prefill_grid)
        self.pool_frames, self.bench_frames = int(model.pool_frames), int(model.bench_frames)
        self.max_positions = int(model.max_positions)
        assert self.pool_frames >= pool_frames, f"the pool has {self.pool_frames} frames, {POOL_ENV}={pool_frames}"
        assert 1 <= max_batch_size <= self.rows, f"--max-num-seqs {max_batch_size}: a pass has {self.rows} rows"
        assert (
            max_seq_len <= self.max_positions
        ), f"--max-model-len {max_seq_len}: a conversation holds {self.max_positions}"
        assert FRAME % self.grid == 0 and self.chunk <= FRAME
        declared_grid = _configured_prefill_grid()
        if declared_grid % self.grid != 0:
            raise ValueError(
                f"HY4_VLLM engine class: get_prefill_chunk_alignment() declared {declared_grid}, which is not a "
                f"multiple of the built model's prefill_grid {self.grid}."
            )
        self.max_batch_size, self.max_seq_len = int(max_batch_size), int(max_seq_len)
        self.supports_logits = bool(getattr(getattr(model, "dm", None), "supports_logits", False))
        self.model_capabilities = dict(type(self).model_capabilities)
        # what the plugin was told before the model existed, held against the model that was built
        if self.role != "prefill":
            if not self.model_capabilities["greedy_tokens_only"] and not self.supports_logits:
                raise ValueError(
                    f"HY4_VLLM engine class: the launch declared a model with logits ({MODEL_ARGS_ENV} keep_logits) and "
                    "the model that was built has none: the plugin would admit requests for logprobs, penalties and "
                    "token filters, and they would be answered from one-hot logits"
                )
            if self.model_capabilities["greedy_tokens_only"] and self.supports_logits:
                logger.warning(
                    "HY4_VLLM engine class: the model has logits and the class declared greedy_tokens_only (no "
                    f"keep_logits in {MODEL_ARGS_ENV} when the class was imported): the plugin refuses requests this "
                    "model could serve"
                )
        self.vocab = None
        self._version = [0] * self.pool_frames  # per pool frame: bumped by every write of it
        self._bench = {}  # workbench frame -> (pool frame, version) it equals
        self._tables = [[] for _ in range(self.rows)]  # the rows' frame lists as the device's tables hold them
        self._onehot_said, self._split = set(), False  # (the kinds of one-hot step the log has named)
        self.one_hot = os.environ.get(ONE_HOT_ENV, "1") != "0"  # (host-sampled decode steps without logits: greedy)
        # verify blocks: rows of the widest block (1: the model has no drafts)
        self.max_block = int(getattr(model, "max_block", 1))
        if self.max_block > 1:
            fork_err = _hy4_fork_import_error()
            if fork_err is not None:
                raise RuntimeError(
                    f"HYV4EngineForCausalLM with draft_steps (max_block={self.max_block}) requires "
                    f"vllm_tt_plugin.hy4 (absent in this plugin installation): {fork_err}"
                )
        self._cap = (
            self.max_block - 1
        )  # drafts a conversation: the model's, cut to the launch's K at the first proposal
        # per slot: the request's first decode position, n - 1 of a prompt of n tokens: the MTP layer's first entry
        # (the draft tail runs in EVERY pass of a model with drafts, the plain first-token pass included; the prefill
        # stack does not run the layer). A block's ``start``: the fill's and the steps' range begins there.
        self._start = [None] * self.rows
        self._kept = [
            None
        ] * self.rows  # per slot: (position of the last committed token, its id, the drafts behind it)
        self._extra, self._dealt = {}, None  # row -> the rows dealt to its blocks; the live rows they were dealt for
        self._turn = 0
        self._born = [None] * self.rows  # per slot: the position of the request's first decode step
        # auto: "short" when the plugin hands the rows' output budgets (decode_output_budgets), else "young"
        self.block_rule = os.environ.get(RULE_ENV, "auto")
        assert self.block_rule in ("auto", "short", "young", "equal"), f"{RULE_ENV}={self.block_rule}"
        self._deal_cfg = None
        self._deal_log = os.environ.get(DEAL_LOG_ENV)  # a JSON line a deal (tests: what was dealt, from what)
        self.deals = {"short": 0, "young": 0, "equal": 0}
        self.blocks, self.accepted = {}, {}  # blocks by rows; by (drafts, accepted)
        self.count = {k: 0 for k in ("prefill_steps", "prefill_passes", "prefill_tokens", "decode_steps", "decode_passes", "first_token_passes", "rows_in_passes", "copy_in", "copy_out", "frames_copied", "tables", "split_steps", "logit_reads", "onehot_steps", "onehot_decode_steps", "block_passes", "tokens_committed", "drafts_cut", "drafts_not_sent", "draftless_first_steps")}  # fmt: skip
        self.busy_s = {
            "prefill": 0.0,
            "decode": 0.0,
            "copy": 0.0,
            "tables": 0.0,
            "prefill_call": 0.0,
            "decode_call": 0.0,
        }
        self._stats_path, self._stats_at, self._t0 = os.environ.get(STATS_ENV), 0.0, time.time()

    # ---- construction ------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size,
        max_seq_len,
        tt_data_parallel=1,
        optimizations=None,
        kv_role=None,
        **kwargs,
    ):
        """The plugin's factory (loader.py): the model on the mesh the PLUGIN opened and will close."""
        assert tt_data_parallel == 1, f"one model on the whole mesh; tt_data_parallel={tt_data_parallel}"
        module, _, name = os.environ.get(MODEL_ENV, DEFAULT_MODEL).partition(":")
        factory = importlib.import_module(module)
        for part in name.split("."):
            factory = getattr(factory, part)
        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        if args.get("dfly2") and args.get("draft_steps") is None:
            # (this class verifies the MTP form's blocks, drafts kept on the host between steps; the DFly2 drafter's
            # blocks, R3's source rows and the walk are the serving loop's: board_engine.BoardEngine)
            raise NotImplementedError(
                f"HY4_VLLM engine class: the DFly2 form ({MODEL_ARGS_ENV} dfly2) is served by the plugin's loop over "
                "BoardEngine (serve_vllm.sh HY4_VLLM_CLASS=sched, or the standalone server), not by this class"
            )
        frames = pool_frames_env()
        expected_role = _role_from_kv_role(kv_role)
        if "role" in args:
            role = str(args["role"])
            if kv_role in ("kv_producer", "kv_consumer") and role != expected_role:
                raise ValueError(
                    f"HY4_VLLM engine class: {MODEL_ARGS_ENV} role={role!r} conflicts with "
                    f"kv_role={kv_role!r} (expected role={expected_role!r}). "
                    "Remove 'role' from HY4_VLLM_MODEL_ARGS, or launch with kv_role='kv_both' for a combined build."
                )
        else:
            role = args["role"] = expected_role
        if kv_role in ("kv_producer", "kv_consumer"):
            args.setdefault("key_slots", "frame")
        args.setdefault("max_positions", -(-int(max_seq_len) // FRAME) * FRAME)
        args.setdefault("pool_frames", frames)
        args.setdefault("keep_logits", True)
        fork_err = _hy4_fork_import_error()
        # Absence of vllm_tt_plugin.hy4 stands in for absence of the fork's greedy_tokens_only admission gate:
        # require real logits on standard vllm-tt-plugin so logprobs and stochastic sampling never get fake scores.
        if role != "prefill" and not args["keep_logits"] and fork_err is not None:
            raise ValueError(
                "HY4_VLLM engine class: keep_logits=False requires a plugin with greedy_tokens_only admission "
                "(vllm-tt-plugin-hy4); leave keep_logits=True on standard vllm-tt-plugin so logprobs and "
                "stochastic sampling use real logits."
            )
        if args.get("draft_steps") is not None and fork_err is not None:
            raise RuntimeError(
                f"HYV4EngineForCausalLM with draft_steps={args['draft_steps']} requires "
                f"vllm_tt_plugin.hy4 (absent in this plugin installation): {fork_err}"
            )
        if role == "decode":
            # TEMPORARY (Option A preemption guard until host-RAM KV frame swap,
            # tenstorrent/tt-metal#68943, is integrated): decode-only builds have
            # no prefill stack to recompute preempted requests. Require enough
            # pool frames to hold max_batch_size sequences up to max_seq_len
            # (+1 for vLLM's null block 0), paired with TTScheduler capping
            # total KV-holding requests on kv_consumer to max_num_seqs.
            frames_per_seq = -(-int(max_seq_len) // FRAME)
            need_no_preempt = int(max_batch_size) * frames_per_seq + 1
            if frames < need_no_preempt:
                raise ValueError(
                    f"HY4_VLLM engine class [role=decode]: {POOL_ENV}={frames} is below full-capacity "
                    f"{need_no_preempt} ({max_batch_size} seqs x {frames_per_seq} frames + null block). "
                    "Decode-only builds have no prefill stack to recompute preempted requests (temporary guard until "
                    "host-RAM KV frame swap is integrated); raise HY4_VLLM_POOL_FRAMES, lower --max-num-seqs or "
                    "--max-model-len, or launch with kv_role='kv_both'."
                )
        if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH") and MODEL_ENV not in os.environ:
            if role != "decode":
                args.setdefault("stores", mock_bench(mesh_device, int(args.get("layers", 78)), args["max_positions"]))
            args["shared_layers"] = ()  # (the mock loads no shared expert tensors)
        t0 = time.perf_counter()
        model = factory(mesh_device, **args)
        try:
            logger.info(
                f"HY4_VLLM engine class [role={role}]: model built in {time.perf_counter() - t0:.0f} s: pool "
                f"{model.pool_frames} frames, workbench {model.bench_frames} frames, {model.max_positions} positions "
                f"a conversation, arguments { {k: v for k, v in args.items() if k != 'stores'} }"
            )
            return cls(model, int(max_batch_size), int(max_seq_len), frames)
        except BaseException:
            if callable(getattr(model, "close", None)):
                model.close()
            raise

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=0, max_num_seqs=1, **kwargs
    ):
        """The KV budget in tokens BEFORE the plugin's headroom (one block a sequence): the plugin's block pool then
        has exactly the pool's frames as block ids, block 0 (vLLM's null block) = pool frame 0, never used."""
        return (pool_frames_env() - int(max_num_seqs)) * FRAME

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        """Speculative admission (the plugin's docs/SPEC_DECODE_CONTRACT.md): verify blocks of a model built with
        ``draft_steps`` (HY4_VLLM_MODEL_ARGS): up to 1 + draft_steps drafts a conversation. The device accepts
        itself (``fused_sample``), drafts in the same pass (``device_propose``, no hidden handle), and a step
        without drafts is the ordinary decode call.
        The DFly2 form (``dfly2`` in the arguments and no ``draft_steps``: the drafter on the device, no MTP layer):
        up to ``dfly2_block_max`` - 1 drafts a conversation, the rest as above. With ``draft_steps`` the MTP form,
        whatever else the arguments say. That DFly2 grant is an admission answer only: this class does not build the
        form (initialize_vllm_model refuses the same arguments), so no plan of it is ever served here; the DFly2 form
        is served by the plugin's loop over BoardEngine (generator_vllm_board.HYV4BoardEngine, the standalone
        server), whose drafts are the loop's and which has no spec_plan. Its test proves the answer, not
        speculation on tencent/Hy4."""
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        steps = args.get("draft_steps")
        if steps is not None:
            # (the MTP form's blocks are admitted by the fork's scheduler: vllm_tt_plugin.hy4)
            fork_err = _hy4_fork_import_error()
            if fork_err is not None:
                return SpecReject(
                    reason=f"draft_steps requires vllm_tt_plugin.hy4 (absent in this plugin installation): {fork_err}",
                    supported_k=(),
                )
            k = min(int(requested_k), 1 + int(steps))
        elif args.get("dfly2") and dfly2_block_max(args) > 1:
            k = min(int(requested_k), dfly2_block_max(args) - 1)
        elif args.get("dfly2"):
            return SpecReject(reason=f"the DFly2 form with block_max {args['block_max']}: no drafts", supported_k=())
        else:
            return SpecReject(
                reason=f"the model is built without drafts ({MODEL_ARGS_ENV} has no draft_steps)", supported_k=()
            )
        fork_err = _hy4_fork_import_error()
        if fork_err is not None:
            return SpecReject(
                reason=f"draft_steps requires vllm_tt_plugin.hy4 (absent in this plugin installation): {fork_err}",
                supported_k=(),
            )
        return SpecPlan(
            effective_k=k,
            lanes_per_request=1,  # (a conversation's block takes the rows a pass has free: 1 .. 1 + k)
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=("fused_sample",),
            drafter_state="internal",
            supports_narrow_decode=True,
        )

    @classmethod
    def get_prefill_chunk_alignment(cls, vllm_config) -> int:
        """Multi-token prefill continuations must start on Hy4's configured prefill grid."""
        return _configured_prefill_grid()

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """One logical MLA KV layer for the packed frame-major latent + index pool (Option A)."""
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        cache_config = vllm_config.cache_config
        if int(cache_config.block_size) != FRAME:
            raise ValueError(
                f"HYV4EngineForCausalLM requires --block-size {FRAME} (one pool frame), "
                f"got {cache_config.block_size}."
            )
        model_config = vllm_config.model_config
        dtype = (
            model_config.dtype
            if cache_config.cache_dtype == "auto"
            else STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        )
        return {
            "model.hy4.kv_pool": MLAAttentionSpec(
                block_size=cache_config.block_size,
                num_kv_heads=1,
                head_size=model_config.get_head_size(),
                dtype=dtype,
            )
        }

    def allocate_kv_cache(self, shape, dtype, num_layers):
        """shape = (num_blocks, heads, block_size, head_size): the blocks are the pool's frames, already allocated
        by the model. Checked here: the block size is a frame and every block id is a frame of the pool."""
        num_blocks, block_size = int(shape[0]), int(shape[2])
        assert block_size == FRAME, f"--block-size {block_size}: a KV block must be a pool frame ({FRAME} positions)"
        assert num_blocks <= self.pool_frames, f"{num_blocks} KV blocks for a pool of {self.pool_frames} frames"
        logger.info(
            f"HY4_VLLM engine class: {num_blocks} KV blocks of {block_size} positions on a pool of {self.pool_frames} frames"
        )
        pool = getattr(self.model, "pool", None)
        if isinstance(pool, (list, tuple)) and len(pool) == 2 and isinstance(pool[0], tuple):
            return (pool[0][0], pool[1][0])
        return [None] * int(num_layers)

    def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
        """Describe the packed frame-major latent and index-key pool tensors for KV connectors (Option A)."""
        pool = getattr(self.model, "pool", None)
        if not (isinstance(pool, (list, tuple)) and len(pool) == 2 and isinstance(pool[0], tuple)):
            raise ValueError("HYV4EngineForCausalLM.get_kv_transfer_layout requires PrefillDecodeModel.pool")
        (lat_tensor, lat_store), (idx_tensor, idx_store) = pool
        for label, store in (("latent", lat_store), ("index", idx_store)):
            if store.geometry.slot_stride != 1:
                raise ValueError(
                    f"HYV4EngineForCausalLM.get_kv_transfer_layout requires a frame-major {label} pool "
                    f"(slot_stride == 1), got slot_stride={store.geometry.slot_stride} "
                    f"(slots={store.slots}, cap={store.cap}). Pass key_slots='frame' in {MODEL_ARGS_ENV} "
                    "or set HY4_KEY_SLOTS=frame for direct-DRAM KV transfer."
                )
        layer_names = [name for g in kv_cache_config.kv_cache_groups for name in g.layer_names]
        if len(layer_names) != 1:
            raise ValueError(
                f"HYV4EngineForCausalLM.get_kv_transfer_layout expects 1 logical KV layer, got {layer_names}."
            )
        chips = int(lat_tensor.device().get_num_devices())
        if int(idx_tensor.device().get_num_devices()) != chips:
            raise ValueError(
                f"Latent pool has {chips} devices, index pool has {idx_tensor.device().get_num_devices()}."
            )
        shards = tuple((i,) for i in range(chips))
        return {
            layer_names[0]: [
                (lat_tensor, lat_store.kind.frame_bytes_per_chip, shards),
                (idx_tensor, idx_store.kind.frame_bytes_per_chip, shards),
            ]
        }

    def note_kv_blocks_loaded(self, block_ids) -> None:
        """External KV connector wrote into local pool frames: bump each frame's version so any subsequent local
        prefill copies it from the pool instead of reusing stale workbench rows. ``None`` conservatively invalidates
        the whole workbench when a custom connector does not report overwritten block IDs."""
        if block_ids is None:
            self._bench.clear()
            return
        for block in block_ids:
            frame = int(block)
            if 0 < frame < self.pool_frames:
                self._version[frame] += 1

    # ---- warmup and shutdown -----------------------------------------------------------------------------------
    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, can_sample_on_device=False, **kwargs):
        """The model's constructor compiled and captured the stack's pass, the decode step and the copies."""

    def warmup_model_decode(self, kv_cache=None, enable_trace=False, max_batch_size=None, num_blocks=None, can_sample_on_device=False, **kwargs):  # fmt: skip
        """As above."""

    def release_persistent_capture(self):
        """TTModelRunner.shutdown, while the mesh is open: the model's traces, its registry on ttnn, the stack (the
        mesh itself is the plugin's to close: the model did not open it)."""
        self._write_stats(force=True)
        logger.info(f"HY4_VLLM engine class at shutdown: {json.dumps(self.stats())}")
        self.model.close()

    def release_request(self, slot):
        """The request's frames are vLLM's blocks; its drafts and its drafter's start go with it."""
        if 0 <= int(slot) < self.rows:
            self._start[int(slot)] = self._kept[int(slot)] = self._born[int(slot)] = None

    def note_state_slots_moved(self, moves):
        """The move itself was applied by the decode that carried ``slot_remap`` (_remap)."""

    def _remap(self, slot_remap) -> None:
        """Destination slot i reads what the old slot slot_remap[i] had (the whole permutation at once)."""
        if slot_remap is None:
            return
        remap = _ints(slot_remap)
        if remap == list(range(len(remap))):
            return
        assert sorted(remap) == list(range(len(remap))) and len(remap) <= self.rows, f"slot_remap {remap}"
        start, kept, born = list(self._start), list(self._kept), list(self._born)
        for slot, source in enumerate(remap):
            self._start[slot], self._kept[slot], self._born[slot] = start[source], kept[source], born[source]
        self._dealt = None  # (the rows' conversations changed places)

    # ---- the device ----------------------------------------------------------------------------------------------
    def _frames(self, page_row, need: int) -> list:
        """The conversation's pool frames from its page-table row: the allocated blocks (block 0 is vLLM's null
        block and the padding), at least ``need`` of them."""
        row = _ints(page_row)
        frames = []
        for block in row:
            if block == 0:
                break
            frames.append(block)
        assert len(frames) >= need, f"page table {row[: need + 1]}: {need} frames needed"
        assert all(0 < f < self.pool_frames for f in frames), (frames, self.pool_frames)
        return frames

    def _copy(self, name: str, pairs) -> None:
        t0 = time.perf_counter()
        getattr(self.model, name)(pairs)
        self.busy_s["copy"] += time.perf_counter() - t0
        self.count[name] += 1
        self.count["frames_copied"] += len(pairs)

    def _prefill_pass(self, frames, ids, start: int, end: int) -> None:
        """One pass of the stack for the conversation on ``frames``: tokens ids[start:end] at [start, end)."""
        assert start % self.grid == 0 and 0 < end - start <= self.chunk, (start, end)
        # the workbench must hold [0, start): copy in the frames that are not this conversation's current ones
        need = -(-start // FRAME)
        pairs = [(frames[j], j) for j in range(need) if self._bench.get(j) != (frames[j], self._version[frames[j]])]
        if pairs:
            self._copy("copy_in", pairs)
            for pool, j in pairs:
                self._bench[j] = (pool, self._version[pool])
        t0 = time.perf_counter()
        self.model.prefill_bench(ids, start, end)
        self.busy_s["prefill"] += time.perf_counter() - t0
        self.count["prefill_passes"] += 1
        self.count["prefill_tokens"] += end - start
        # ... and nothing stays only in the workbench: the frames the pass wrote go out at once
        written = list(range(start // FRAME, (end - 1) // FRAME + 1))
        for j in written:
            self._version[frames[j]] += 1
        self._copy("copy_out", [(j, frames[j]) for j in written])
        for j in written:
            self._bench[j] = (frames[j], self._version[frames[j]])

    def _passes(self, steps: dict, want_logits: bool):
        """One decode STEP: steps = {row: (frames, token, position)}. Rows whose frame lists share a frame without
        being equal cannot be in one pass (decode_model.set_tables): they are run in separate passes. Returns
        ({row: id}, {row: logits [V]} or None)."""
        if all(self._tables[row] == step[0] for row, step in steps.items()) and not self._split:
            groups = [steps]  # the tables as the last step left them: nothing to regroup, nothing to write
        else:
            groups = []  # each: {row: step}, no frame shared between two of its rows
            for row, step in steps.items():
                for group in groups:
                    if all(not (set(step[0]) & set(other[0])) for other in group.values()):
                        group[row] = step
                        break
                else:
                    groups.append({row: step})
        self._split = len(groups) > 1
        if self._split:
            self.count["split_steps"] += 1
        ids, logits = {}, ({} if want_logits else None)
        for group in groups:
            wanted = list(self._tables)
            for row in range(self.rows):
                if row in group:
                    wanted[row] = list(group[row][0])
                elif wanted[row] and (self._split or any(set(wanted[row]) & set(s[0]) for s in group.values())):
                    wanted[row] = []  # an idle row must not hold a frame of a live one under another list
            if wanted != self._tables:
                t0 = time.perf_counter()
                self.model.set_tables(wanted)
                self.busy_s["tables"] += time.perf_counter() - t0
                self.count["tables"] += 1
                self._tables = wanted
            order = sorted(group)
            t0 = time.perf_counter()
            out = self.model.decode([(row, group[row][1], group[row][2]) for row in order], want_logits)
            self.busy_s["decode"] += time.perf_counter() - t0
            self.count["decode_passes"] += 1
            self.count["rows_in_passes"] += len(order)
            got, lg = out if want_logits else (out, None)
            for k, row in enumerate(order):
                frames, _, position = group[row]
                self._version[frames[position // FRAME]] += 1  # the pass appended the row of ``position``
                ids[row] = int(got[k])
                if want_logits:
                    logits[row] = lg[row].to(torch.float32).clone()
                    self.count["logit_reads"] += 1
        return ids, logits

    # ---- verify blocks -----------------------------------------------------------------------------------------
    def _deal(self, live: list, generated: list, limits: list = None) -> None:
        """The row rule (the serving loop's: policy.deal_rows, as scheduler.Scheduler._layout calls it): every live
        conversation has its row; a further row of the pass goes where weight x expected commit is largest, as long
        as it raises the pass's weighted tokens a second (the acceptance of ``accept_hist()``, the pass's cost by its
        live rows; a pass with drafts costs nothing more: the draft tail is in every pass of a model with drafts,
        the loop's ``draft_always``; HY4_VLLM_DRAFT_PASS_S for a model whose tail only a drafting pass pays for).
        The weights (policy.block_weights):
          "short"  1 / the request's output limit: the client's per-user figure is a mean over requests, so a row is
                   worth most on the request with the fewest tokens. ``limits``: per live row, from the plugin's
                   ``output_budgets`` (the tokens left) plus the tokens the request has so far.
          "young"  1 / (128 + the tokens the request has so far): needs no limit.
          "equal"  equal blocks first.
        HY4_VLLM_BLOCK_RULE=auto (the default): "short" when every live row's limit is known, else "young".
        A conversation keeps its rows until the set of live rows changes (every row of a block carries the
        conversation's frame list: a new deal is a table write), as the loop deals where its tables change."""
        if self._dealt == live:
            return
        from models.experimental.hy4_preview.fused.serve import policy
        from models.experimental.hy4_preview.fused.serve.config import ServeConfig

        if self._deal_cfg is None:
            cfg = ServeConfig(rows=self.rows, pass_rows=True)
            hist = accept_hist(cfg)
            gains = tuple(sum(hist[k:]) / sum(hist) for k in (1, 2, 3))  # (as scheduler.Scheduler takes them)
            draft_s = 0.0 if cfg.draft_always else cfg.draft_pass_s  # (as Scheduler._layout hands it to the rule)
            self._deal_cfg = (cfg, hist, gains, float(os.environ.get(DRAFT_S_ENV, draft_s)))
        cfg, hist, gains, draft_s = self._deal_cfg
        known = limits is not None and all(v is not None for v in limits)
        rule = self.block_rule
        if rule == "auto" or (rule == "short" and not known):
            rule = "short" if known else "young"
        weights = policy.block_weights(rule, limits if known else [1] * len(live), generated, cfg.block_young)
        width = policy.deal_rows(
            len(live), self.rows, 1 + self._cap, gains, cfg.decode_cost, draft_s, self._turn, weights
        )
        if self._deal_log:
            with open(self._deal_log, "a") as f:
                f.write(json.dumps({
                    "live": live, "born": [self._born[row] for row in live], "generated": generated, "limits": limits,
                    "rule": rule, "block_max": 1 + self._cap, "rotate": self._turn, "draft_s": draft_s, "hist": hist, "width": width,
                }) + "\n")  # fmt: skip
        self._turn += 1
        self.deals[rule] += 1
        free = [row for row in range(self.rows) if row not in live]
        self._extra = {row: [free.pop(0) for _ in range(w - 1)] for row, w in zip(live, width)}
        self._dealt = list(live)

    def _block_pass(self, steps: dict, drafts: dict, left: dict = None):
        """One pass of verify blocks. steps = {row: (frames, token, position)}, drafts = {row: (ids ..)} the drafts
        sent for the row (none: a block of one row), left = {row: the output tokens the request may still take}
        (the plugin's output_budgets; None or a row missing: not known). Returns {row: (accepted, tokens)}; the
        drafts the device made behind each block's last token are kept for propose_draft_tokens. A conversation
        whose block has fewer rows than drafts verifies the first of them only (the others count as rejected), and
        no block is wider than the tokens its request may still take (as the loop cuts it)."""
        from models.experimental.hy4_preview.fused.serve.engine import Block

        live, left = sorted(steps), left or {}
        # the tokens a request has so far: the step runs its last one, at ``position``; the first sat at ``born``
        generated = [
            max(steps[row][2] + 1 - (self._born[row] if self._born[row] is not None else 0), 0) for row in live
        ]
        limits = [None if left.get(row) is None else left[row] + g for row, g in zip(live, generated)]
        self._deal(live, generated, limits)
        wanted = [[] for _ in range(self.rows)]
        for row in live:
            for r in [row] + self._extra[row]:
                wanted[r] = list(steps[row][0])
        if wanted != self._tables:
            t0 = time.perf_counter()
            self.model.set_tables(wanted)
            self.busy_s["tables"] += time.perf_counter() - t0
            self.count["tables"] += 1
            self._tables = wanted
        blocks = []
        for row in live:
            frames, token, position = steps[row]
            mine = tuple(int(t) for t in drafts.get(row, ()))
            if not mine:  # (counted: a step that could have verified drafts the device had made, and was sent none)
                kept = self._kept[row]
                if (
                    kept is not None
                    and kept[2]
                    and kept[:2] == (position, token)
                    and (left.get(row) is None or left[row] > 1)
                ):
                    self.count["drafts_not_sent"] += 1
                elif kept is None and position == self._born[row]:
                    self.count["draftless_first_steps"] += 1  # (the plugin asks for drafts after a decode step only)
            room = min(len(self._extra[row]), (len(frames) * FRAME - 1 - position))  # (rows; positions the table maps)
            if left.get(row) is not None:
                room = min(room, max(left[row] - 1, 0))  # (a block of d drafts commits up to d + 1 tokens)
            if len(mine) > room:
                self.count["drafts_cut"] += len(mine) - room
                mine = mine[:room]
            want = max(min(len(self._extra[row]), self._cap, len(frames) * FRAME - 2 - position - len(mine)), 0)
            start = self._start[row] if self._start[row] is not None else position
            blocks.append(Block((row, *self._extra[row][: len(mine)]), token, position, mine, want, start))
        t0 = time.perf_counter()
        results = self.model.decode_blocks(blocks)
        self.busy_s["decode"] += time.perf_counter() - t0
        self.count["decode_passes"] += 1
        self.count["block_passes"] += 1
        self.count["rows_in_passes"] += sum(len(b.rows) for b in blocks)
        out = {}
        for block, (accepted, tokens, made) in zip(blocks, results):
            row, frames = block.rows[0], steps[block.rows[0]][0]
            accepted, tokens, made = int(accepted), tuple(int(t) for t in tokens), tuple(int(t) for t in made)
            assert len(tokens) == accepted + 1 <= len(block.rows), (accepted, tokens, block)
            last = block.position + len(block.drafts) + len(made) + 1  # (the verify's rows, the drafter's behind them)
            for f in {frames[min(p // FRAME, len(frames) - 1)] for p in range(block.position, last + 1)}:
                self._version[f] += 1
            self._kept[row] = (block.position + accepted + 1, tokens[-1], made)
            out[row] = (accepted, tokens)
            self.count["tokens_committed"] += accepted + 1
            self.blocks[len(block.rows)] = self.blocks.get(len(block.rows), 0) + 1
            key = (len(block.drafts), accepted)
            self.accepted[key] = self.accepted.get(key, 0) + 1
        self._split = False
        return out

    def _drafting(self, steps: dict, on_device: bool) -> bool:
        """Whether this step runs as verify blocks: a model with drafts, a device-sampled step, and no two rows
        that share a frame under different lists (those run in separate plain passes)."""
        if self.max_block <= 1 or not on_device:
            return False
        seen = set()
        for frames, _, _ in steps.values():
            if seen & set(frames):
                return False
            seen |= set(frames)
        return True

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        """The drafts for the next step: what the device's drafter made in the pass that just ran, behind each
        row's last committed token (checked: the same token at the same position), nothing for the others."""
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, DraftOutput

        B, K = int(committed_tokens.shape[0]), int(num_drafts)
        if min(self.max_block - 1, K) != self._cap:  # (the launch's K: no row is dealt for a draft nobody takes)
            self._cap, self._dealt = min(self.max_block - 1, K), None
        ids = torch.full((B, K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        valid = torch.zeros(B, dtype=torch.int32)
        counts = _ints(accepted_counts, B)
        for row in range(min(B, self.rows)):
            kept, c = self._kept[row], counts[row]
            if kept is None or not kept[2] or not 1 <= c <= committed_tokens.shape[1]:
                continue
            if int(committed_positions[row, c - 1]) != kept[0] or int(committed_tokens[row, c - 1]) != kept[1]:
                continue
            n = min(len(kept[2]), K)
            ids[row, :n] = torch.tensor(kept[2][:n], dtype=torch.int32)
            valid[row] = n
        return DraftOutput(draft_token_ids=ids, num_valid=valid)

    def _host_sampled_decode(self) -> None:
        """Before a host-sampled DECODE step (the module docstring: Sampling). A model with logits serves it. One
        without answers it greedily, with one-hot logits of its argmax: what a request with a temperature gets. The
        plugin has refused at admission what needs real logits (greedy_tokens_only), so this is also the backstop
        under a plugin that does not: said once. The strict form (HY4_VLLM_ONE_HOT=0) raises instead, before
        anything of the step is run or noted."""
        if self.supports_logits:
            return
        if not self.one_hot:
            raise HostSamplingRefused(
                "HY4_VLLM engine class: a decode step was asked for logits (host sampling: a request with a "
                "temperature and top-k other than 1, or one the plugin's admission did not refuse: a penalty, "
                "logprobs, a token filter) and the model was built without keep_logits, so it has only its argmax. "
                f"{ONE_HOT_ENV}=0 refuses the step instead of answering it greedily with one-hot logits. Send "
                "temperature 0; or build the model with keep_logits "
                f"({MODEL_ARGS_ENV}: the pass's logits are read when a step needs them); or drop {ONE_HOT_ENV}=0."
            )
        self.count["onehot_decode_steps"] += 1
        self._say_one_hot(
            "decode",
            "a DECODE step is sampled on the host (a request with a temperature and top-k other than 1, or a launch "
            "without device sampling) and the model was built without keep_logits: such steps get one-hot logits of "
            "the model's argmax, so a request is answered with the GREEDY tokens whatever it asked. The plugin "
            "refuses at admission what "
            "needs real logits (greedy_tokens_only); under a plugin that does not, logprobs read from these steps "
            f"are 0 / -9999. {ONE_HOT_ENV}=0 raises instead (that ends vLLM's engine); keep_logits in "
            f"{MODEL_ARGS_ENV} serves such requests from the pass's logits",
        )

    def _say_one_hot(self, kind: str, text: str) -> None:
        """One line in the log the first time a step of this kind gets one-hot logits."""
        if kind not in self._onehot_said:
            self._onehot_said.add(kind)
            logger.warning(f"HY4_VLLM engine class: {text} (said once)")

    def _step(self, steps: dict, host_sampled: bool):
        """A decode pass for the plugin: ({row: id}, {row: logits [V] float32} or None). A host-sampled step of a
        model without logits answers with one-hot logits of the argmax (a prefill step's first token; a decode step
        unless HY4_VLLM_ONE_HOT=0, where decode_forward has refused it)."""
        if not host_sampled:
            return self._passes(steps, False)
        if self.supports_logits:
            ids, logits = self._passes(steps, True)
            self.vocab = int(next(iter(logits.values())).shape[-1])
            return ids, logits
        self.count["onehot_steps"] += 1
        ids, _ = self._passes(steps, False)
        logits = {}
        for row, token in ids.items():
            logits[row] = torch.full((self._vocab(),), -1e4, dtype=torch.float32)
            logits[row][token] = 1e4
        return ids, logits

    def _vocab(self) -> int:
        if self.vocab is None:
            self.vocab = int(os.environ.get("HY4_VLLM_VOCAB", "120832"))
        return self.vocab

    # ---- prefill -----------------------------------------------------------------------------------------------
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table=None, kv_cache=None, enable_trace=False, empty_slots=None, sampling_params=None, next_token_ids=None, **kwargs):  # fmt: skip
        """Row i: tokens[i, start_pos[i]:prompt_lens[i]] of the conversation on page_table[i]'s frames, as passes of
        the prefill stack. A row whose chunk ends its prompt (next_token_ids[i] < 0) then gets its first output
        from one decode pass of its last prompt token. Returns int32 ids [B] when the plugin samples on the device
        (``sampling_params``), else float32 logits [B, 1, V] (zeros for rows whose chunk is intermediate)."""
        unknown = set(kwargs) - _IGNORED
        if unknown:
            raise TypeError(f"prefill_forward: unsupported arguments {sorted(unknown)}")
        t_call = time.perf_counter()
        B = int(tokens.shape[0])
        starts, ends = _ints(start_pos, B), _ints(prompt_lens, B)
        final = [True] * B if next_token_ids is None else [t < 0 for t in _ints(next_token_ids, B)]
        slots = list(range(B)) if empty_slots is None else _ints(empty_slots, B)
        assert len(set(slots)) == B and all(0 <= s < self.rows for s in slots), f"empty_slots {slots}"
        firsts = {}
        for i in range(B):
            start, end = starts[i], ends[i]
            assert 0 <= start < end <= self.max_positions, f"row {i}: chunk [{start}, {end}) of {self.max_positions}"
            is_one_token_tail = final[i] and start == end - 1
            if self.role == "decode":
                if not is_one_token_tail:
                    raise RuntimeError(
                        f"HYV4EngineForCausalLM(role='decode') has no prefill stack; received prefill chunk "
                        f"[{start}, {end}) (final={final[i]}) for row {i}. Route prompts through P, set "
                        "kv_load_failure_policy='fail' so failed KV transfers do not fall back to recompute, "
                        "and ensure HY4_VLLM_POOL_FRAMES avoids preemption on D."
                    )
                frames = self._frames(page_table[i], -(-end // FRAME))
                firsts[slots[i]] = (frames, int(tokens[i, end - 1]), end - 1)
                self._start[slots[i]], self._kept[slots[i]], self._born[slots[i]] = end - 1, None, end
                self._dealt = None
                continue
            if self.role == "prefill":
                frames = self._frames(page_table[i], -(-end // FRAME))
                assert start % self.grid == 0, (
                    f"row {i}: a chunk from {start}: the prefill stack starts at multiples of {self.grid} "
                    f"(--block-size {FRAME}, tt.prefill_chunk_alignment {self.grid})"
                )
                # P-only has no decode model: always materialize the entire [start, end) range (including end - 1)
                # in the prefill stack so P's pool and prefix cache hold complete blocks for NIXL and later prompts.
                ids = tokens[i, :end].tolist()
                position = start
                while position < end:
                    stop = min(position + self.chunk, end)
                    self._prefill_pass(frames, ids, position, stop)
                    position = stop
                continue
            # role == "both":
            # D-side disaggregated prefill resumes at the last prompt token (start == end - 1, arbitrary N - 1) and
            # runs only the decode pass below without invoking the prefill stack.
            if not is_one_token_tail:
                assert start % self.grid == 0, (
                    f"row {i}: a chunk from {start}: the prefill stack starts at multiples of {self.grid} "
                    f"(--block-size {FRAME}, tt.prefill_chunk_alignment {self.grid})"
                )
            frames = self._frames(page_table[i], -(-end // FRAME))
            ids = None
            position = start
            while position < end:
                if final[i] and position == end - 1:
                    break  # only the last prompt token is left: the decode pass below runs it
                if ids is None:
                    ids = tokens[i, :end].tolist()
                stop = min(position + self.chunk, end)
                self._prefill_pass(frames, ids, position, stop)
                position = stop
            if final[i]:
                firsts[slots[i]] = (frames, int(tokens[i, end - 1]), end - 1)
                # (the drafter's entries: from the pass below on, a plain pass at end - 1: the tail runs in it too)
                self._start[slots[i]], self._kept[slots[i]], self._born[slots[i]] = end - 1, None, end
                self._dealt = None  # (a conversation joins: the rows are dealt again at the next block pass)
        self.count["prefill_steps"] += 1
        on_device = sampling_params is not None
        want_lp = on_device and _wants_logprobs(sampling_params)
        if self.role == "prefill":
            self.busy_s["prefill_call"] += time.perf_counter() - t_call
            self._write_stats()
            if on_device:
                assert all(final), "a device-sampled prefill step with an intermediate chunk"
                out_ids = torch.zeros(B, dtype=torch.int32)
                if want_lp:
                    return out_ids, torch.zeros(B, dtype=torch.float32)
                return out_ids
            return torch.zeros(B, 1, self._vocab(), dtype=torch.float32)
        if want_lp and not self.supports_logits:
            raise HostSamplingRefused(
                "HY4_VLLM engine class: device-sampled prefill requested logprobs (enable_log_probs) on a model "
                "built without keep_logits."
            )
        ids, logits = {}, None
        if firsts:
            if not on_device and not self.supports_logits:
                self._say_one_hot(
                    "prefill",
                    "a PREFILL step is sampled on the host (an intermediate chunk is in it, or a request with a "
                    "temperature) and the model was built without keep_logits: a prompt's first token of such a "
                    "step is returned as one-hot logits of the model's argmax (the greedy token)",
                )
            ids, logits = self._step(firsts, (not on_device) or want_lp)
            self.count["first_token_passes"] += 1
        self.busy_s["prefill_call"] += time.perf_counter() - t_call
        self._write_stats()
        if on_device:
            assert all(final), "a device-sampled prefill step with an intermediate chunk"
            out_ids = torch.tensor([ids[slots[i]] for i in range(B)], dtype=torch.int32)
            if want_lp:
                out_lp = torch.tensor(
                    [float(torch.log_softmax(logits[slots[i]], dim=-1)[ids[slots[i]]]) for i in range(B)],
                    dtype=torch.float32,
                )
                return out_ids, out_lp
            return out_ids
        out = torch.zeros(B, 1, self._vocab(), dtype=torch.float32)
        for i in range(B):
            if final[i]:
                out[i, 0] = logits[slots[i]]
        return out

    # ---- decode ------------------------------------------------------------------------------------------------
    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, enable_trace=False, read_from_device=True, slot_remap=None, sampling_params=None, reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False, spec_mode=None, num_valid_drafts=None, accepted_counts=None, output_budgets=None, **kwargs):  # fmt: skip
        """One step: row i runs tokens[i, 0] at start_pos[i] (-1: idle) on page_table[i]'s frames. Returns int32
        ids [B] when the plugin samples on the device, else float32 logits [B, 1, V]; idle rows are 0.
        The verify call of a speculating launch (``spec_mode``; tokens and start_pos [B, 1 + K], column 0 the last
        committed token, columns 1 .. num_valid_drafts[i] the row's drafts): one pass of verify blocks; returns a
        VerifyOutput in the ``fused_sample`` form (the tokens the device committed for each row and their count).
        ``accepted_counts`` selects nothing here: what a block wrote above its accepted rows is rewritten by the
        next block before anything reads it."""
        if "reset_batch" in kwargs:
            raise TypeError(
                "decode_forward: reset_batch belongs to the reload contract's version 0; this class declares 1"
            )
        if self.role == "prefill":
            raise RuntimeError("HYV4EngineForCausalLM(role='prefill') cannot run decode_forward (no decode model)")
        unknown = set(kwargs) - _IGNORED
        if unknown:
            raise TypeError(f"decode_forward: unsupported arguments {sorted(unknown)}")
        if not reload_inputs:
            raise ValueError("decode_forward(reload_inputs=False): every pass takes the host's tokens and positions")
        if spec_mode is not None and (spec_mode != "fused_sample" or self.max_block <= 1):
            raise ValueError(
                f"decode_forward(spec_mode={spec_mode!r}): this class verifies in the fused_sample form, with a model built with draft_steps (max_block {self.max_block})"
            )
        t_call = time.perf_counter()
        self._remap(slot_remap)
        B = int(tokens.shape[0])
        assert B <= self.rows, f"{B} decode rows for {self.rows} rows a pass"
        wide = start_pos.dim() == 2 if hasattr(start_pos, "dim") else False
        positions = _ints(start_pos[:, 0] if wide else start_pos, B)
        steps = {}
        for row, position in enumerate(positions):
            if position < 0:
                continue
            assert position < self.max_positions, f"row {row}: position {position} of {self.max_positions}"
            steps[row] = (self._frames(page_table[row], position // FRAME + 1), int(tokens[row, 0]), position)
        assert steps, "a decode without a live row"
        on_device = sampling_params is not None or spec_mode is not None
        want_lp = (sampling_params is not None) and _wants_logprobs(sampling_params)
        if want_lp and not self.supports_logits:
            raise HostSamplingRefused(
                "HY4_VLLM engine class: device-sampled decode requested logprobs (enable_log_probs) on a model "
                "built without keep_logits."
            )
        if not on_device:
            self._host_sampled_decode()
        if not want_lp and self._drafting(steps, on_device):
            given = {}
            if spec_mode is not None:
                counts = _ints(num_valid_drafts, B)
                given = {row: _ints(tokens[row, 1 : 1 + counts[row]]) for row in steps if counts[row]}
            left = None
            if output_budgets is not None:  # (the fork's decode_output_budgets: -1 = no request / no limit)
                budgets = _ints(output_budgets, B)
                left = {row: budgets[row] for row in steps if budgets[row] >= 0}
            done = self._block_pass(steps, given, left)
            self.count["decode_steps"] += 1
            self.busy_s["decode_call"] += time.perf_counter() - t_call
            self._write_stats()
            if spec_mode is None:
                out = torch.zeros(B, dtype=torch.int32)
                for row, (_, committed) in done.items():
                    out[row] = committed[0]
                return out
            from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

            ids = torch.full((B, int(tokens.shape[1])), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            ids[:, 0] = 0  # (every row commits its column 0, a padding row included)
            count = torch.ones(B, dtype=torch.int32)
            for row, (_, committed) in done.items():
                ids[row, : len(committed)] = torch.tensor(committed, dtype=torch.int32)
                count[row] = len(committed)
            return VerifyOutput(spec_mode="fused_sample", accepted_token_ids=ids, accepted_counts=count)
        for row in steps:  # (a plain pass: no drafts are taken from it; the drafter's entries go on through it,
            self._kept[row] = None  # the tail runs on every live row of every pass)
        self._dealt = None
        ids, logits = self._step(steps, (not on_device) or want_lp)
        self.count["decode_steps"] += 1
        self.busy_s["decode_call"] += time.perf_counter() - t_call
        self._write_stats()
        if spec_mode is not None:  # (a verify that could not run as blocks: one token a row, as a rejected block)
            from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

            out = torch.full((B, int(tokens.shape[1])), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            out[:, 0] = 0
            for row, token in ids.items():
                out[row, 0] = token
            return VerifyOutput(
                spec_mode="fused_sample", accepted_token_ids=out, accepted_counts=torch.ones(B, dtype=torch.int32)
            )
        if on_device:
            out = torch.zeros(B, dtype=torch.int32)
            for row, token in ids.items():
                out[row] = token
            if want_lp:
                out_lp = torch.zeros(B, dtype=torch.float32)
                for row, token in ids.items():
                    out_lp[row] = float(torch.log_softmax(logits[row], dim=-1)[token])
                return out, out_lp
            return out
        out = torch.zeros(B, 1, self._vocab(), dtype=torch.float32)
        for row in ids:
            out[row, 0] = logits[row]
        return out

    # ---- counters ------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        c, b = self.count, self.busy_s
        return {
            "t": time.time(),
            "up_s": round(time.time() - self._t0, 1),
            "count": dict(c),
            "busy_s": {k: round(v, 3) for k, v in b.items()},
            "prefill_pass_ms": round(1e3 * b["prefill"] / c["prefill_passes"], 2) if c["prefill_passes"] else None,
            "decode_pass_ms": round(1e3 * b["decode"] / c["decode_passes"], 2) if c["decode_passes"] else None,
            "rows_a_pass": round(c["rows_in_passes"] / c["decode_passes"], 2) if c["decode_passes"] else None,
            "pool_frames": self.pool_frames,
            "role": self.role,
            "logits": self.supports_logits,
            "max_block": self.max_block,
            "block_rule": self.block_rule,
            # the draft form the model runs ("rows": the range form, every live row runs the draft steps), and the
            # host's writes of the starts page (one when a row is bound to another request)
            "draft_chain": getattr(getattr(self.model, "dm", None), "draft_chain", None)
            if self.max_block > 1
            else None,
            "starts_writes": getattr(getattr(self.model, "dm", None), "starts_writes", None),
            "pool_zeroed_s": getattr(self.model, "zero_pool_s", None),  # (None: a model that says nothing of it)
            "deals": dict(self.deals),
            "blocks_by_rows": {str(k): v for k, v in sorted(self.blocks.items())},
            "accepted": {f"{k[0]}:{k[1]}": v for k, v in sorted(self.accepted.items())},
        }

    def _write_stats(self, force: bool = False) -> None:
        if not self._stats_path or (not force and time.time() - self._stats_at < 1.0):
            return
        self._stats_at = time.time()
        try:
            tmp = self._stats_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.stats(), f)
            os.replace(tmp, self._stats_path)
        except OSError:
            pass
