# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end run of the persistent-stack port through the reference's own generator (Glm53Generator over
StackBackend): B users with the same chat prompt of ISL tokens (GLM53_MK_DISTINCT=1: user u's filler starts 7 u tokens
in), prefill + OSL greedy tokens; reports TTFT (the batch's prefill wall time up to the first token), the decode step
and tok/s per user, the per-user text agreement (gated for identical requests only) and user 0's text. Prefill runs
through the backend's decode-program chunks (GLM53_STACK_PREFILL=decode, the default).
Gates: GLM53_MK_EXPECT_IDS (user 0's first ids), GLM53_MK_EXPECT_ALL_IDS (the digest of every user's plain ids),
GLM53_MK_MIN_TOKS (the plain decode floor, tok/s per user), GLM53_MK_SPEC_TIE and GLM53_MK_EXPECT_SPEC_STEP (below) are
parsed and checked before anything is built (_expect_env).

    GLM53_MESH_SHAPE=8,4 GLM53_FABRIC=1d GLM53_MK_EP=1 GLM53_STACK_DSA=1 GLM53_MK_B=4 GLM53_MK_ISL=128 GLM53_MK_OSL=128 \
        pytest .../test_mk_e2e.py -s

GLM53_MK_PREFIX=1 (needs GLM53_MK_B >= 3): the device prefix cache through the generator's serving API instead (run_prefix:
a request A whose state at GLM53_MK_PREFIX_LEN = 32,768 tokens is snapshotted into a pool entry, a request B with the
same document and another question attaching to it with A's pages shared, and B prefilled from scratch); B's greedy ids
must equal the cold run's. Logs MK_PREFIX: lines (TTFT of the attach vs the cold prefill, decode, ids, counters).
GLM53_MK_PREFIX_SPILL=1 (with GLM53_MK_PREFIX=1): the host tier's round trip in between -- A's entry 0 exported to host
(export_snapshot, the state-export staging allocated before the warm-up's captures), entry 0 clobbered with another
slot's state, the blob imported into entry 1 (import_snapshot) and B attached THERE: B == B_cold proves the restore.
GLM53_MK_PREFIX_CUT=<rows> (with GLM53_MK_PREFIX=1, GLM53_PF_KDA_SNAPSHOT=1 and GLM53_STACK_PREFIX_CUT=1 -- the TP
prefill's DSA rings at the cut): A's snapshot at P = PREFIX_LEN + rows is taken INSIDE A's last pass (snapshot_cut: the
served GLM53_STACK_PREFIX_CUT) and checked against a prefill that ENDED at P (run_prefix_cut): the two entries bitwise
(every differing tensor logged with its differing elements and first differing index), then B attached there == that
prefill's continuation (MK_PREFIX_CUT lines).

Image input (GLM53_MK_IMAGE_FEATS=<.pt> and / or GLM53_MK_IMAGE=<png>): every user's prompt is the image prompt (the
HF processor's ids: chat template + image placeholder run; from the file, else the processor on the png) and its
image positions take bf16 feature rows through the stack's extra embedding rows (GLM53_STACK_MM=1, set here).
GLM53_MK_IMAGE_TOWER: "feats" (the default with a file) = the file's HF CPU tower rows; "device" (the default without
one) = the stack's own tower (generator_vllm_stack.DeviceVisionEncoder: built and warmed by the backend's pre-capture
hook) on the file's / processor's pixel patches, its PCC vs the file's HF rows logged and gated (GLM53_MK_TOWER_PCC_MIN,
default 0.96), and a text user's ids generated before and after the tower call compared (GLM53_MK_TOWER_TEXT_CHECK,
default 1). Gate = the HF greedy reference ids (GLM53_MK_IMAGE_EXPECT, else the file's expect_ids): first token and
every id, the stack's top-5 per step (teacher-forced on the reference) logged when they differ. GLM53_MK_ISL = the
prompt's length.

Speculative decoding is the DEFAULT on the 8x4 Galaxy (tt/galaxy_defaults.py apply_spec: the served glm53_flash_1m
profile's MTP steps -- B 16: 1..8 live users through the lone 1 x 3, 4 x 3 and 8 x 1 steps; B 4: one live user, K 3):
a greedy text run decodes once, through the speculative step (GLM53_MK_SPEC_ONLY), and logs MK_ROW: decode spec | plain
(why), ISL / OSL per user, concurrency, TTFT, tok/s/u, the step. GLM53_SPEC_K=0 = plain; any explicit GLM53_SPEC_*
knob = the run's own speculation config (no defaults); GLM53_MK_SPEC_AB=1 = the plain pass first and its ids gate,
and the run FAILS when no speculative pass follows it; GLM53_MK_EXPECT_SPEC_STEP=K,G = the (K, G) step it must run.

Speculative A/B (Stage 17 M0, GLM53_SPEC_K=K with GLM53_MK_LIVE=1 and greedy): after the plain run the same prompt
decodes through the backend's MTP speculative step on the same build (Glm53Generator.generate_batch(spec_k=K)); the
ids must equal the plain ids up to the first near-tie (a mismatch fails only where the plain top-2 logit gap at that
position is >= GLM53_MK_SPEC_TIE, default 1.0); MK_SPEC logs tau (committed tokens per spec step), the spec step, the
effective tok/s/u and the plain step. On the 8x4 shard (B 4):

    GLM53_MESH_SHAPE=8,4 GLM53_MK_B=4 GLM53_MK_LIVE=1 GLM53_SPEC_K=3 GLM53_SPEC_ON_SHARD=1 GLM53_MK_ISL=128 \
        GLM53_MK_OSL=128 pytest .../test_mk_e2e.py -s

Multi-user A/B (GLM53_SPEC_MULTI=1, doc/perf/mtp_multi_user_design.md section 6: the backend's step serves G =
GLM53_SPEC_MULTI_USERS users on the group bases; GLM53_MK_LIVE = G, greedy, text): the G prompts decode through it after
the plain run; EVERY user's ids must equal its plain ids up to its first near-tie (_spec_ab with live > 1); MK_SPEC_MULTI
logs tau per user, the step and the effective tok/s/u. On the B 16 slot build at 1 M (G 4: the verify on all 16 rows):

    GLM53_MESH_SHAPE=8,4 GLM53_MK_B=16 GLM53_MK_SEQ=1048576 GLM53_MK_WEIGHT_CACHE=1 GLM53_STACK_NARROW_WIDTHS=1,2,4 \
        GLM53_STACK_NATIVE_WIDTHS=8 GLM53_SPEC_MULTI=1 GLM53_SPEC_MULTI_USERS=4 GLM53_MK_LIVE=4 GLM53_MK_DISTINCT=1 \
        GLM53_SPEC_ON_SHARD=1 GLM53_SPEC_K=3 GLM53_MK_ISL=128 GLM53_MK_OSL=128 pytest .../test_mk_e2e.py -s
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.autoports.zai_org_glm_5_3_flash.tt import galaxy_defaults as GD
from models.autoports.zai_org_glm_5_3_flash.tt import optimized_decoder as OD
from models.autoports.zai_org_glm_5_3_flash.tt.config import load_hf_text_config
from models.autoports.zai_org_glm_5_3_flash.tt.mk_sources import MkTileCacheSource, TileCache, open_weight_source
from models.demos.glm53_flash.reference.checkpoint import default_snapshot_dir
from models.demos.glm53_flash.tt.mesh import mesh_device_params

MESH = tuple(int(v) for v in os.environ.get("GLM53_MESH_SHAPE", "8,4").split(","))
B = int(os.environ.get("GLM53_MK_B", "4"))
ISL = int(os.environ.get("GLM53_MK_ISL", "128"))
OSL = int(os.environ.get("GLM53_MK_OSL", "128"))
# GLM53_MK_PREFIX=1: the prefix-cache run (run_prefix) instead of the batch; the shared boundary PREFIX_LEN is a multiple of
# the prefill chunk (8,192 with the 8x4 defaults' buckets), so the attach and the cold prefill run the same chunks past it
PREFIX = os.environ.get("GLM53_MK_PREFIX", "0") == "1"
PREFIX_LEN = int(os.environ.get("GLM53_MK_PREFIX_LEN", "32768"))
# the prompts' document runs about this many tokens past the boundary (then the question); GLM53_MK_PREFIX_TAIL = an
# AgentX-sized suffix (B's prefill after the attach = this + the question)
PREFIX_TAIL = int(os.environ.get("GLM53_MK_PREFIX_TAIL", "256"))
# GLM53_MK_PF_BENCH=N: after the e2e, N timed replays of every captured prefill key (bucket x start: position 0, full and
# half-full; each sparse window's last chunk) on slot 0 -> MK_PF_BENCH lines (device ms per chunk, per valid token, per
# row) and a fixed + per-row fit per start class (F17, doc/perf/short_prefill.md). Timing only: it runs after the gates
# and writes garbage into slot 0's state / pages.
PF_BENCH = int(os.environ.get("GLM53_MK_PF_BENCH", "0") or 0)
PREFIX_SPILL = os.environ.get("GLM53_MK_PREFIX_SPILL", "0") == "1"
# GLM53_MK_PREFIX_CUT=<rows> (with GLM53_MK_PREFIX=1, GLM53_PF_KDA_SNAPSHOT=1, GLM53_STACK_PREFIX_CUT=1, GLM53_MK_B >= 4,
# >= 2 pool entries): the in-pass prefix snapshot (the served GLM53_STACK_PREFIX_CUT) at P = PREFIX_LEN + rows instead --
# run_prefix_cut
PREFIX_CUT = int(os.environ.get("GLM53_MK_PREFIX_CUT", "0") or 0)
_ISL_SEQ = PREFIX_LEN + PREFIX_TAIL if PREFIX else ISL  # the longest prompt the cache must hold
SEQ = int(os.environ.get("GLM53_MK_SEQ", str(max(2048, 1 << (_ISL_SEQ + OSL + 64).bit_length()))))
GALAXY = tuple(MESH) == GD.GALAXY
# the validated 8x4 configuration (tt/galaxy_defaults.py: TP32 x EP32, the sequence-sharded DSA pool, the TP prefill with
# the indexer, the pooled intermediates; the trace region / buckets / sparse ladder from SEQ) is applied INSIDE the test
# (never at collection: it would set every later-imported test's environment); the mesh parameters below take the
# trace region and the fabric directly
TRACE_MB = int(os.environ.get("GLM53_MODEL_TRACE_MB", str(GD.trace_mb(SEQ)) if GALAXY else "512"))
# the reference's SERVED worker L1 (pmk_layer WORKER_L1_SERVED): 16 KB more allocatable L1 than the mk_dense note's
# 1,264,512 -- the 45-layer stack sits at that floor (the sharded pool / the attached TP prefill clashed by 1 KB,
# 2026-11-05: "static circular buffers clash with L1 buffers ... 1269248 ... 1270272")
WORKER_L1 = int(os.environ.get("GLM53_MK_WORKER_L1", "1280896"))
FILLER = (
    "The Blackhole Galaxy is a 32-chip system; its chips talk over an Ethernet fabric and each one holds its own DRAM. "
    "A decoder layer of a mixture-of-experts model routes every token to a few experts, and the shared expert sees "
    "every token. Hyper-connections keep four residual streams per token and mix them before each sublayer. "
)
QUESTION = "Summarize the text above in two sentences."
QUESTION_B = "Which parts of the system does the text above describe? Answer in one sentence."
IMAGE = os.environ.get("GLM53_MK_IMAGE", "")
IMAGE_FEATS = os.environ.get("GLM53_MK_IMAGE_FEATS", "")
IMAGE_TOWER = os.environ.get("GLM53_MK_IMAGE_TOWER", "") or ("feats" if IMAGE_FEATS else "device")
IMAGE_QUESTION = os.environ.get(
    "GLM53_MK_IMAGE_QUESTION", "What shapes and what word are in this image? Answer in one sentence."
)
# the HF greedy reference of demo/sample_prompts/shapes_hello.png + "What shapes and what word are in this image? Answer
# in one sentence." (doc/vision/multimodal.md): 'The image contains a red circle, a blue square, a green triangle, and'
SHAPES_HELLO_IDS = [785, 2168, 5610, 264, 2518, 12665, 11, 264, 6303, 9331, 11, 264, 6176, 21445, 11, 323]


def _layers() -> list[int]:
    spec = os.environ.get("GLM53_MK_LAYERS", "0-44")
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def chat_prompt(tok, isl: int, user: int = 0, question: str = QUESTION) -> list[int]:
    """a chat-rendered prompt of (about) isl tokens: filler text cut to the token budget + a question; or the text of
    GLM53_MK_PROMPT (=@file) as the whole user message (the HF greedy reference's prompt: ISL = its length).
    GLM53_MK_DISTINCT=1: user u's filler starts 7 u tokens into the text (the users route to different experts:
    every user of a batch with the same prompt picks the same experts, which flatters the EP expert phase).
    question: the question after the filler (the filler's budget is QUESTION's, so prompts that differ only in the
    question share the same filler)."""
    fixed = os.environ.get("GLM53_MK_PROMPT", "")
    if fixed.startswith("@"):
        with open(fixed[1:]) as f:
            fixed = f.read().strip()
    if fixed:
        return tok.encode_chat([{"role": "user", "content": fixed}])
    overhead = len(tok.encode_chat([{"role": "user", "content": QUESTION}]))
    budget = max(8, isl - overhead - 2)
    skip = 7 * user if os.environ.get("GLM53_MK_DISTINCT", "0") == "1" else 0
    filler_ids = tok.encode(FILLER * ((budget + skip) // 16 + 2))[skip : skip + budget]
    content = tok.decode(filler_ids) + "\n\n" + question
    ids = tok.encode_chat([{"role": "user", "content": content}])
    return ids


def prefix_prompts(tok, prefix_len: int) -> tuple[list[int], list[int]]:
    """GLM53_MK_PREFIX: two chat prompts that share their first prefix_len tokens (the filler document, which runs about
    PREFIX_TAIL tokens past the boundary) and end in different questions (QUESTION, QUESTION_B)"""
    if os.environ.get("GLM53_MK_PROMPT"):
        raise ValueError("GLM53_MK_PREFIX builds its own prompts: unset GLM53_MK_PROMPT")
    isl = prefix_len + PREFIX_TAIL
    a, b = chat_prompt(tok, isl, question=QUESTION), chat_prompt(tok, isl, question=QUESTION_B)
    common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    assert prefix_len < common < min(len(a), len(b)), f"prompts of {len(a)} / {len(b)} tokens share {common}"
    return a, b


def run_prefix(gen, kv, ids_a: list[int], ids_b: list[int], prefix_len: int, osl: int, sync) -> dict:
    """GLM53_MK_PREFIX=1: the device prefix cache (tt/generator.py prefill_forward's prefix_attach / snapshot_after) on a
    caller-owned cache (allocate_kv_cache(null_block=0), vLLM's null block 0; gen.shared_pages) with explicit page-table
    rows, P = prefix_len:
      A      ids_a in slot 0: [0, P) head-less with snapshot_after -> pool entry 0 (the KDA state + the DSA pooled keys /
             ring at P), then [P, end) -> A's first token; A is then released (its blocks stay mapped: cached);
      B      ids_b in slot 1: a NEW request attaching to entry 0 at start P (prefix_attach), A's first P / 64 blocks at
             the head of its row (shared pages, read-only), only [P, end) prefilled;
      B_cold ids_b in slot 2 from position 0 on its own blocks: P is on the chunk grid, so its chunks past P are B's.
    B and B_cold then decode osl - 1 more greedy tokens together. sync() waits for the device (the TTFT bounds).
    Returns the first tokens, the ids, the TTFTs (s), the decode wall (s) and steps."""
    from models.autoports.zai_org_glm_5_3_flash.tt.sampling import GREEDY

    bs, entry = gen.backend.block_size, 0
    assert prefix_len % gen.backend.prefill_chunk_tokens == 0, (prefix_len, gen.backend.prefill_chunk_tokens)
    gen.check_context(len(ids_b), osl)
    nxt = [1]  # block 0 is the null block

    def fresh(n_tok: int) -> list[int]:
        n = -(-n_tok // bs)
        nxt[0] += n
        return list(range(nxt[0] - n, nxt[0]))

    row_a = fresh(len(ids_a))
    row_b = row_a[: prefix_len // bs] + fresh(len(ids_b) + osl - prefix_len)  # the decode's blocks too
    row_c = fresh(len(ids_b) + osl)
    pt = lambda row: torch.tensor([row], dtype=torch.int64)  # noqa: E731
    ids = lambda v: torch.tensor([v], dtype=torch.int64)  # noqa: E731
    gen.shared_pages = True
    out = {}
    sync()
    t0 = time.perf_counter()
    gen.prefill_forward(ids(ids_a[:prefix_len]), page_table=pt(row_a), kv_cache=kv, prompt_lens=[prefix_len],
                        empty_slots=[0], start_pos=[0], sampling_params=[GREEDY], sample_rows=[False],
                        snapshot_after={0: entry})  # fmt: skip
    first = gen.prefill_forward(ids(ids_a[prefix_len:]), page_table=pt(row_a), kv_cache=kv,
                                prompt_lens=[len(ids_a) - prefix_len], empty_slots=[0], start_pos=[prefix_len],
                                sampling_params=[GREEDY])  # fmt: skip
    out["ttft_a"], out["first_a"] = time.perf_counter() - t0, int(first[0])
    gen.release_slot(kv, 0)  # A finished: its blocks are cached, the entry holds its state at P
    sync()
    if PREFIX_SPILL:  # the host tier: entry 0 -> host blob; entry 0 clobbered; the blob -> entry 1, which B attaches
        t0 = time.perf_counter()
        blob = gen.export_snapshot(kv, entry, n_tokens=prefix_len)
        out["export_s"] = time.perf_counter() - t0
        out["blob_bytes"] = _blob_nbytes(blob)
        gen.snapshot_slot(kv, 2, entry)  # (slot 2 holds no request yet: entry 0 now holds unrelated state)
        sync()
        entry = 1
        t0 = time.perf_counter()
        gen.import_snapshot(kv, entry, blob)
        sync()
        out["import_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    first = gen.prefill_forward(ids(ids_b[prefix_len:]), page_table=pt(row_b), kv_cache=kv,
                                prompt_lens=[len(ids_b) - prefix_len], empty_slots=[1], start_pos=[prefix_len],
                                sampling_params=[GREEDY], prefix_attach={0: entry})  # fmt: skip
    out["ttft_b"], first_b = time.perf_counter() - t0, int(first[0])
    sync()
    t0 = time.perf_counter()
    first = gen.prefill_forward(ids(ids_b), page_table=pt(row_c), kv_cache=kv, prompt_lens=[len(ids_b)],
                                empty_slots=[2], start_pos=[0], sampling_params=[GREEDY])  # fmt: skip
    out["ttft_cold"], first_c = time.perf_counter() - t0, int(first[0])
    toks_b, toks_c = [first_b], [first_c]
    pos = len(ids_b)
    t0 = time.perf_counter()
    for _ in range(osl - 1):
        tok = gen.decode_forward(torch.tensor([-1, -1]), torch.tensor([pos, pos]), page_table=None, kv_cache=kv,
                                 slots=[1, 2], sampling_params=[GREEDY, GREEDY])  # fmt: skip
        toks_b.append(int(tok[0]))
        toks_c.append(int(tok[1]))
        pos += 1
    out["decode_s"], out["decode_steps"] = time.perf_counter() - t0, osl - 1
    out["ids_b"], out["ids_cold"] = toks_b, toks_c
    return out


def _blob_nbytes(blob) -> int:
    if isinstance(blob, torch.Tensor):
        return int(blob.numel()) * int(blob.element_size())
    if isinstance(blob, dict):
        return sum(_blob_nbytes(v) for v in blob.values())
    if isinstance(blob, (list, tuple)):
        return sum(_blob_nbytes(v) for v in blob)
    return 0


def _blob_diff(a, b, path: str = "", bits: bool = False) -> list:
    """the paths where two export blobs differ: tensors by dtype, shape and every value (bits: every bit -- a -0.0
    against a +0.0 counts too, which an identity step's S + 0 can make of an exact -0.0); anything else by =="""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        raw = lambda t: t.reshape(-1).contiguous().view(torch.uint8) if bits else t  # noqa: E731
        same = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype
                and a.shape == b.shape and torch.equal(raw(a), raw(b)))  # fmt: skip
        return [] if same else [path or "/"]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}/keys"]
        return [d for k in a for d in _blob_diff(a[k], b[k], f"{path}/{k}", bits)]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}/len"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _blob_diff(x, y, f"{path}/{i}", bits)]
    return [] if a == b else [path or "/"]


def _blob_diff_detail(a, b, paths: list, bits: bool = False) -> list:
    """per path of _blob_diff: (path, differing elements, elements, the first differing index) of two tensors of one
    shape and dtype (bits: compared as integers of their width -- a -0.0 against a +0.0 counts); (path,) otherwise"""
    out = []
    for p in paths:
        x, y = a, b
        try:
            for k in [k for k in p.split("/") if k]:
                x, y = (x[int(k)], y[int(k)]) if isinstance(x, (list, tuple)) else (x[k], y[k])
        except (KeyError, IndexError, TypeError, ValueError):
            out.append((p,))
            continue
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.shape == y.shape
                and x.dtype == y.dtype):  # fmt: skip
            out.append((p,))
            continue
        iv = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        ne = (x.view(iv) != y.view(iv)) if bits else (x != y)
        out.append((p, int(ne.sum()), int(ne.numel()), torch.nonzero(ne)[0].tolist() if bool(ne.any()) else None))
    return out


def run_prefix_cut(gen, kv, ids_a: list[int], ids_b: list[int], prefix_len: int, cut: int, osl: int, sync) -> dict:
    """GLM53_MK_PREFIX_CUT: the snapshot at P = prefix_len + cut taken INSIDE A's last pass (prefill_forward's
    snapshot_cut: the TP prefill's bounded KDA cut scan, GLM53_PF_KDA_SNAPSHOT=1), against a prefill that ENDED at P:
      A      ids_a in slot 0: [0, prefix_len) head-less, then its tail [prefix_len, end_a) as ONE pass with snapshot_cut
             -> entry 0 = A's state at P; A released (its blocks stay cached);
      B_ref  ids_b in slot 2 on its own blocks: [0, P) head-less, its state -> entry 1 (snapshot_slot, upto P) -- a
             prefill ended at P whose last piece [prefix_len, P) replays the key (bucket, window) of A's tail pass (the
             precondition, checked) -- then [P, end_b);
      B      ids_b in slot 1: a NEW request attaching to entry 0 at P on A's first P / 64 blocks, [P, end_b) -- the same
             piece as B_ref's continuation;
      B_cold ids_b in slot 3 from position 0 (its own chunks: [prefix_len, end_b) one pass): logged, not gated.
    Gates (the caller): entry 0 == entry 1 in every value (export_snapshot at P: every KDA layer's recurrent state and
    conv rows + the DSA pooled keys of the units < P; their bits are compared and logged too), then B's greedy ids ==
    B_ref's."""
    from models.autoports.zai_org_glm_5_3_flash.tt.sampling import GREEDY

    bs, P = gen.backend.block_size, prefix_len + cut
    assert prefix_len % gen.backend.prefill_chunk_tokens == 0, (prefix_len, gen.backend.prefill_chunk_tokens)
    common = next((i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), min(len(ids_a), len(ids_b)))
    assert cut > 0 and P % 128 == 0 and P < common and P < len(ids_a), (cut, P, common, len(ids_a))
    tpp = getattr(gen.backend, "tpp", None)
    if tpp is not None:  # the identity's precondition: both pieces below P replay the same key
        key_a, key_r = tpp.plan(prefix_len, len(ids_a) - prefix_len), tpp.plan(prefix_len, cut)
        assert (
            key_a == key_r
        ), f"A's tail pass replays {key_a}, the prefill ended at P {key_r}: choose PREFIX_TAIL / CUT"
    gen.check_context(len(ids_b), osl)
    nxt = [1]  # block 0 is the null block

    def fresh(n_tok: int) -> list[int]:
        n = -(-n_tok // bs)
        nxt[0] += n
        return list(range(nxt[0] - n, nxt[0]))

    row_a = fresh(len(ids_a))
    row_b = row_a[: P // bs] + fresh(len(ids_b) + osl - P)
    row_r, row_c = fresh(len(ids_b) + osl), fresh(len(ids_b) + osl)
    pt = lambda row: torch.tensor([row], dtype=torch.int64)  # noqa: E731
    ids = lambda v: torch.tensor([v], dtype=torch.int64)  # noqa: E731
    gen.shared_pages = True
    out = {}
    sync()
    t0 = time.perf_counter()
    gen.prefill_forward(ids(ids_a[:prefix_len]), page_table=pt(row_a), kv_cache=kv, prompt_lens=[prefix_len],
                        empty_slots=[0], start_pos=[0], sampling_params=[GREEDY], sample_rows=[False])  # fmt: skip
    first = gen.prefill_forward(ids(ids_a[prefix_len:]), page_table=pt(row_a), kv_cache=kv,
                                prompt_lens=[len(ids_a) - prefix_len], empty_slots=[0], start_pos=[prefix_len],
                                sampling_params=[GREEDY], snapshot_cut={0: (0, P)})  # fmt: skip
    out["ttft_a"], out["first_a"] = time.perf_counter() - t0, int(first[0])
    gen.release_slot(kv, 0)
    sync()
    t0 = time.perf_counter()
    gen.prefill_forward(ids(ids_b[:P]), page_table=pt(row_r), kv_cache=kv, prompt_lens=[P], empty_slots=[2],
                        start_pos=[0], sampling_params=[GREEDY], sample_rows=[False])  # fmt: skip
    gen.snapshot_slot(kv, 2, 1, upto=P)
    sync()
    out["ttft_ref_p"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    blob_cut, blob_ref = gen.export_snapshot(kv, 0, n_tokens=P), gen.export_snapshot(kv, 1, n_tokens=P)
    out["export_s"], out["blob_bytes"] = time.perf_counter() - t0, _blob_nbytes(blob_cut)
    out["entry_diff"], out["entry_bits"] = _blob_diff(blob_cut, blob_ref), _blob_diff(blob_cut, blob_ref, bits=True)
    out["entry_detail"] = _blob_diff_detail(blob_cut, blob_ref, out["entry_bits"], bits=True)
    t0 = time.perf_counter()
    first = gen.prefill_forward(ids(ids_b[P:]), page_table=pt(row_r), kv_cache=kv, prompt_lens=[len(ids_b) - P],
                                empty_slots=[2], start_pos=[P], sampling_params=[GREEDY])  # fmt: skip
    out["ttft_ref"], first_r = time.perf_counter() - t0, int(first[0])
    sync()
    t0 = time.perf_counter()
    first = gen.prefill_forward(ids(ids_b[P:]), page_table=pt(row_b), kv_cache=kv, prompt_lens=[len(ids_b) - P],
                                empty_slots=[1], start_pos=[P], sampling_params=[GREEDY], prefix_attach={0: 0})  # fmt: skip
    out["ttft_b"], first_b = time.perf_counter() - t0, int(first[0])
    sync()
    t0 = time.perf_counter()
    first = gen.prefill_forward(ids(ids_b), page_table=pt(row_c), kv_cache=kv, prompt_lens=[len(ids_b)],
                                empty_slots=[3], start_pos=[0], sampling_params=[GREEDY])  # fmt: skip
    out["ttft_cold"], first_c = time.perf_counter() - t0, int(first[0])
    toks_b, toks_r, toks_c = [first_b], [first_r], [first_c]
    pos = len(ids_b)
    t0 = time.perf_counter()
    for _ in range(osl - 1):
        tok = gen.decode_forward(torch.tensor([-1, -1, -1]), torch.tensor([pos, pos, pos]), page_table=None,
                                 kv_cache=kv, slots=[1, 2, 3], sampling_params=[GREEDY] * 3)  # fmt: skip
        toks_b.append(int(tok[0]))
        toks_r.append(int(tok[1]))
        toks_c.append(int(tok[2]))
        pos += 1
    out["decode_s"], out["decode_steps"] = time.perf_counter() - t0, osl - 1
    out["ids_b"], out["ids_ref"], out["ids_cold"], out["P"] = toks_b, toks_r, toks_c, P
    return out


def image_input(snapshot) -> dict:
    """{ids, rows, feats, pixel_values, grid, expect} of one image prompt: from GLM53_MK_IMAGE_FEATS -- the file's
    prompt ids, its image positions (every image-token id, in order), their [rows, 4096] bf16 HF feature rows and the
    processor's pixel patches / grid (GLM53_MK_IMAGE, when set, must be the file's image: its sha256) -- else from the
    HF processor on GLM53_MK_IMAGE + GLM53_MK_IMAGE_QUESTION (needs a transformers with glm5_next; no HF rows)"""
    if IMAGE_FEATS:
        d = torch.load(IMAGE_FEATS, weights_only=False)
        if IMAGE:
            with open(IMAGE, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            assert d.get("image_sha256") in (None, sha), f"{IMAGE} is not the image of {IMAGE_FEATS}"
    else:
        from transformers import AutoProcessor

        from models.demos.glm53_flash.tt.multimodal import encode_prompt

        try:
            processor = AutoProcessor.from_pretrained(str(snapshot))
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"GLM53_MK_IMAGE without GLM53_MK_IMAGE_FEATS needs the GLM-5.3-Flash HF processor: {e}")
        enc = encode_prompt(processor, [{"type": "image", "image": IMAGE}, {"type": "text", "text": IMAGE_QUESTION}])
        d = dict(input_ids=enc.input_ids, rows=torch.nonzero(enc.input_ids[0] == 154854).reshape(-1),
                 pixel_values=enc.pixel_values, image_grid_thw=enc.image_grid_thw)  # fmt: skip
    ids = [int(v) for v in d["input_ids"].reshape(-1).tolist()]
    rows = d["rows"].reshape(-1).to(torch.int64)
    feats = d["feats"].to(torch.bfloat16) if d.get("feats") is not None else None
    tok_id = int(d.get("image_token_id", 154854))
    assert feats is None or tuple(feats.shape) == (int(rows.numel()), 4096), (tuple(feats.shape), int(rows.numel()))
    assert [i for i, t in enumerate(ids) if t == tok_id] == rows.tolist(), "the rows are not the prompt's image tokens"
    assert IMAGE_TOWER in ("feats", "device"), f"GLM53_MK_IMAGE_TOWER={IMAGE_TOWER}: feats | device"
    assert IMAGE_TOWER == "device" or feats is not None, "GLM53_MK_IMAGE_TOWER=feats needs the HF rows of a FEATS file"
    pv, grid = d.get("pixel_values"), d.get("image_grid_thw")
    assert IMAGE_TOWER == "feats" or pv is not None, "the device tower needs the pixel patches (pixel_values)"
    env = os.environ.get("GLM53_MK_IMAGE_EXPECT", "")
    expect = [int(v) for v in env.split(",") if v.strip()] or [int(v) for v in d.get("expect_ids", SHAPES_HELLO_IDS)]
    return dict(ids=ids, rows=rows, feats=feats, expect=expect, tower=IMAGE_TOWER,
                pixel_values=None if pv is None else torch.as_tensor(pv).float(),
                grid=None if grid is None else torch.as_tensor(grid).reshape(-1, 3).long())  # fmt: skip


def device_tower_rows(gen, enc, tok, mm_in: dict) -> torch.Tensor:
    """the stack's own tower on the prompt's pixel patches (after the warm-up captures): its PCC vs the HF rows and,
    GLM53_MK_TOWER_TEXT_CHECK=1, a text user's greedy ids generated before and after the tower call (equal: the tower
    leaves the text path's buffers and traces alone), both kept in mm_in["tower"] for the gates at the end of the test
    (tower_gates) -> its bf16 rows"""
    from models.demos.glm53_flash.tt.mm_inputs import MMItem

    assert enc.runtime is not None, "the device tower was not built by the backend's pre-capture hook"
    check = os.environ.get("GLM53_MK_TOWER_TEXT_CHECK", "1") == "1"
    text, n_chk = chat_prompt(tok, ISL), min(OSL, 16)
    before = gen.generate_batch([text], n_chk, stop_on_eos=False, enable_trace=True)[0] if check else None
    item = MMItem("image", mm_in["pixel_values"], mm_in["grid"][0])
    t0 = time.perf_counter()
    (rows,) = enc([item])
    tower_s = time.perf_counter() - t0
    assert tuple(rows.shape) == (int(mm_in["rows"].numel()), 4096), tuple(rows.shape)
    after = gen.generate_batch([text], n_chk, stop_on_eos=False, enable_trace=True)[0] if check else None
    pcc = None
    if mm_in["feats"] is not None:
        a, b = rows.float().flatten(), mm_in["feats"].float().flatten()
        pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    logger.info(f"MK_E2E_TOWER: device tower {tuple(rows.shape)} in {tower_s * 1e3:.0f} ms (warm-up {enc.warm_s:.1f} s, "
                f"{enc.fenced} fenced launches); PCC vs the HF rows {pcc}; text user {len(text)} tokens: ids before "
                f"{before} after {after} equal {before == after}")  # fmt: skip
    mm_in["tower_check"] = dict(pcc=pcc, before=before, after=after, tower_s=tower_s)
    return rows


def tower_gates(mm_in: dict) -> None:
    """the device tower's gates (after the ids are logged): PCC vs the HF rows >= GLM53_MK_TOWER_PCC_MIN (0.96; the
    default-L1 tower on one chip scored 0.988 on this image) and the text user's ids unchanged across the call"""
    t = mm_in.get("tower_check")
    if t is None:
        return
    floor = float(os.environ.get("GLM53_MK_TOWER_PCC_MIN", "0.96"))
    assert t["pcc"] is None or t["pcc"] >= floor, f"device tower PCC {t['pcc']:.5f} vs the HF features < {floor}"
    assert t["before"] == t["after"], f"a text user's ids changed across the tower call: {t['before']} -> {t['after']}"


def image_topk_report(gen, mm_in: dict, k: int = 5) -> list:
    """the stack's top-k at the image prompt's last position and after each reference token (teacher-forced on the
    reference ids), host logits route (prefill_forward / decode_forward without sampling params) in slot 0 of the
    generator's own cache -> [(step, reference id, [(id, logit)] * k)]"""
    b = gen._own_binding()
    kv, ids, exp = b.kv_cache, mm_in["ids"], mm_in["expect"]
    n = len(ids)
    row = b.identity_row(0).reshape(1, -1)
    top = lambda lg: [(int(i), round(float(v), 3)) for v, i in zip(*torch.topk(lg.reshape(-1).float(), k))]  # noqa
    out = []
    lg = gen.prefill_forward(torch.tensor([ids], dtype=torch.int64), page_table=row, kv_cache=kv, prompt_lens=[n],
                             empty_slots=[0], mm_rows={0: (mm_in["rows"], mm_in["feats"])})  # fmt: skip
    out.append((0, exp[0], top(lg)))
    for j in range(len(exp) - 1):
        lg = gen.decode_forward(torch.tensor([[exp[j]]]), torch.tensor([n + j]), page_table=row, kv_cache=kv,
                                slots=[0], sampling_params=None, read_from_device=True)  # fmt: skip
        out.append((j + 1, exp[j + 1], top(lg)))
    gen.release_slot(kv, 0)
    return out


def _head_gather_equal(backend) -> None:
    """GLM53_HEAD_GATHER_ASYNC (tt/mk_head.py MkHead.gather): the logits of the head's last launch read with the
    blocking per-chip reads (0) and behind one event (1, the default) are the same bytes"""
    import torch

    head = backend.head
    old = os.environ.get("GLM53_HEAD_GATHER_ASYNC")
    try:
        os.environ["GLM53_HEAD_GATHER_ASYNC"] = "0"
        blocking = head.gather(head.outs)
        os.environ["GLM53_HEAD_GATHER_ASYNC"] = "1"
        async_read = head.gather(head.outs)
    finally:
        if old is None:
            os.environ.pop("GLM53_HEAD_GATHER_ASYNC", None)
        else:
            os.environ["GLM53_HEAD_GATHER_ASYNC"] = old
    assert torch.equal(blocking, async_read), "GLM53_HEAD_GATHER_ASYNC 0 / 1 read different logits"
    logger.info(f"MK_HEAD_GATHER: blocking and async reads equal ({tuple(async_read.shape)})")


def _device_grammar_check(gen, backend, ids: list[int]) -> None:
    """GLM53_DEVICE_GRAMMAR (kernels/mk/topk.hpp MK_TOPK_MASK, StackBackend.set_token_mask): greedy steps of a real prompt
    in slot 0 of the generator's own cache, some masked; each step's device pick is checked against the SAME step's
    logits (the head's outputs, intact after its selection) masked on the host: the pick == the host's masked argmax
    (ties: the lower id, as the device top-K). Allowed sets: 200 seeded random ids (the mask must move the pick), one
    odd id (a word's high bf16 lane), the last 40 ids of the vocabulary (the last chip's tiles), then an unmasked step
    (the mask is cleared). GLM53_HEAD_GATHER_ASYNC 0 and 1 read the same bytes."""
    import random

    import torch

    from models.autoports.zai_org_glm_5_3_flash.tt.sampling import SamplingParams

    V = int(backend.vocab_size)
    rng = random.Random(1234)
    sets = [
        sorted(rng.sample(range(V), 200)),
        [12345],
        list(range(V - 40, V)),
        None,
    ]
    b = gen._own_binding()
    kv, n = b.kv_cache, len(ids)
    row = b.identity_row(0).reshape(1, -1)
    lg = gen.prefill_forward(torch.tensor([ids], dtype=torch.int64), page_table=row, kv_cache=kv, prompt_lens=[n],
                             empty_slots=[0])  # fmt: skip
    tok = int(lg.reshape(-1).argmax())
    head = backend.head
    try:
        for j, allowed in enumerate(sets):
            mask = None
            if allowed is not None:
                words = torch.zeros(-(-V // 32), dtype=torch.int64)
                for t in allowed:
                    words[t // 32] |= 1 << (t % 32)
                mask = {0: words}
            got = gen.decode_forward(torch.tensor([[tok]]), torch.tensor([n + j]), page_table=row, kv_cache=kv,
                                     slots=[0], sampling_params=[SamplingParams()], read_from_device=True,
                                     token_mask=mask)  # fmt: skip
            pick = int(torch.as_tensor(got).reshape(-1)[0])
            os.environ["GLM53_HEAD_GATHER_ASYNC"] = "0"
            l0 = head.gather(head.outs)[0, :V].float()
            os.environ["GLM53_HEAD_GATHER_ASYNC"] = "1"
            l1 = head.gather(head.outs)[0, :V].float()
            assert torch.equal(l0, l1), f"step {j}: GLM53_HEAD_GATHER_ASYNC 0 / 1 read different logits"
            ref = l1.clone()
            if allowed is not None:
                keep = torch.full_like(ref, float("-inf"))
                keep[torch.tensor(allowed)] = ref[torch.tensor(allowed)]
                ref = keep
            exp = int(ref.argmax())
            logger.info(f"MK_DEVICE_GRAMMAR step {j}: {len(allowed) if allowed else 'no'} allowed ids, device pick "
                        f"{pick}, host masked argmax {exp}, unmasked argmax {int(l1.argmax())}")  # fmt: skip
            assert pick == exp, f"step {j}: the device picked {pick}, the host's masked argmax is {exp}"
            if allowed is not None:
                assert pick in allowed, f"step {j}: the device picked {pick} outside the allowed ids"
            tok = pick
    finally:
        os.environ.pop("GLM53_HEAD_GATHER_ASYNC", None)
        gen.release_slot(kv, 0)


def _spec_mask_check(gen, backend, ids: list[int]) -> None:
    """GLM53_SPEC_DEVICE_MASK (tt/spec_mtp.py head_clone(mask=True): the verify head's own vocab mask; vllm-tt-plugin
    #380 supports_spec_device_mask): speculative steps of real prompts in the generator's own cache through the served
    path -- Glm53Generator.spec_step(token_mask=): the verify head's mask pages written ahead of the ONE trace replay,
    its flags page cleared behind it. A constrained column allows ONE id, so the host's masked argmax of that step's
    verify logits is that id whatever the logits are: the column's pick must equal it. (The verify's logits are not
    readable after the replay: the MTP heads write the same logits buffers; the masked argmax over larger allowed sets
    is _device_grammar_check's, the same readers and kernels/mk/topk.hpp MK_TOPK_MASK on the decode head.)
    One user in slot 0 (the single-user step, or a multi-user step with GLM53_SPEC_PARTIAL; the full prompt):
      forced:  every draft column allows only its draft, the bonus column a random id -> n = K, the picks = those ids;
      reject:  drafts 1..m allowed alone, column m a random id other than draft m + 1, the later columns unconstrained
               (per-row flags) -> n = m;
      exclude: every draft column allows every id but its own draft (a near-full mask) -> no pick equals its draft,
               n = 0;
      plain:   no mask (the knob's builds run every unmasked step on the masked program, flags 0).
    GLM53_SPEC_MULTI: users on several group bases (user u's column j = verify row u (K + 1) + j) -- slot 0 and the next
    base with GLM53_SPEC_PARTIAL, all G bases on the fixed-G step (it serves exactly G live users), each on the
    prompt's first <= 1,024 ids:
      user1:   user 1's columns forced (its drafts, a random bonus id), every other user unconstrained;
      user0:   user 0's columns forced, every other user unconstrained.
    After every step: every user's n == the host's walk over its picks and drafts (a constrained user's picks = its
    forced ids), every draft inside the vocabulary, and the verify head's flags page reads 0."""
    import random

    import torch

    from models.autoports.zai_org_glm_5_3_flash.tt.spec_mtp import read_rows

    K, G = int(gen.spec_k()), int(gen.spec_groups())
    partial = bool(G) and gen.spec_partial_groups()
    V = int(backend.vocab_size)
    nw, rng = -(-V // 32), random.Random(4321)

    def words(allowed=None, but=None):
        w = torch.full((nw,), 0xFFFFFFFF, dtype=torch.int64) if allowed is None else torch.zeros(nw, dtype=torch.int64)
        for t in allowed or ():
            w[t // 32] |= 1 << (t % 32)
        if but is not None:
            w[but // 32] &= ~(1 << (but % 32)) & 0xFFFFFFFF
        if V % 32:
            w[-1] &= (1 << (V % 32)) - 1
        return w

    b = gen._own_binding()
    kv = b.kv_cache
    head = backend.spec.heads["verify"]

    def drafts(s: int) -> list:
        st = b.spec
        d = [int(v) for v in (st["groups"][s]["drafts"] if "groups" in st else st["drafts"])][:K]
        assert all(0 <= t < V for t in d), f"slot {s}: a draft outside the vocabulary ({V} ids): {d}"
        return d

    def step(label: str, masks: dict) -> dict:
        """one replay under masks ({slot: {column: words}}) -> {slot: (drafts, picks, n)} of every entered user"""
        users = sorted(b.spec["groups"]) if "groups" in b.spec else [0]
        ds = {s: drafts(s) for s in users}
        rec = gen.spec_step(kv, token_mask=masks or None)
        recs = rec if G else {0: rec}
        out = {}
        for s, d in ds.items():
            a = [int(v) for v in recs[s]["a"][: K + 1]]
            walk = 0
            while walk < K and a[walk] == d[walk]:
                walk += 1
            out[s] = (d, a, int(recs[s]["n"]))
            logger.info(f"MK_SPEC_MASK {label} slot {s}: drafts {d}, picks {a}, n {out[s][2]} (host walk {walk}), "
                        f"constrained columns {sorted(masks.get(s, {}))}")  # fmt: skip
            assert out[s][2] == walk, f"{label} slot {s}: the device accepted {out[s][2]}, the host walk {walk}"
        flags = int(read_rows(backend.mesh, head.mask_flags).reshape(-1)[:32].abs().sum())
        assert flags == 0, f"{label}: the verify head's mask flags were not cleared after the step ({flags})"
        return out

    def forced(d: list, x: int) -> dict:
        """every draft column allows only its draft, the bonus column only x"""
        return {**{j: words([d[j]]) for j in range(K)}, K: words([x])}

    def enter(users: list, prompt: list) -> None:
        n = len(prompt)
        rows = torch.stack([b.identity_row(s) for s in users])
        lg = gen.prefill_forward(torch.tensor([prompt] * len(users), dtype=torch.int64), page_table=rows, kv_cache=kv,
                                 prompt_lens=[n] * len(users), empty_slots=list(users))  # fmt: skip
        # (each user's next input in its device row, as _spec_decode / _spec_decode_groups)
        gen._sync_tokens(b, {s: int(lg[i].reshape(-1).argmax()) for i, s in enumerate(users)})
        if G:
            gen.spec_enter(kv, slots=list(users))
        else:
            gen.spec_enter(kv)

    def leave(users: list) -> None:
        try:
            gen.spec_leave(kv)
        except Exception:  # noqa: BLE001  (the check failed mid-step: drop the speculation)
            gen.spec_abort(kv)
        for s in users:
            gen.release_slot(kv, s)

    if not G or partial:
        try:
            enter([0], list(ids))
            d, x = drafts(0), rng.randrange(V)
            d, a, nn = step("forced", {0: forced(d, x)})[0]
            assert a == d + [x] and nn == K, f"forced: picks {a}, expected {d + [x]} (n {nn}, K {K})"
            d, m = drafts(0), K // 2
            y = next(t for t in (rng.randrange(V) for _ in range(64)) if t != d[m])
            d, a, nn = step("reject", {0: {**{j: words([d[j]]) for j in range(m)}, m: words([y])}})[0]
            assert a[: m + 1] == d[:m] + [y] and nn == m, f"reject: picks {a}, expected {d[:m] + [y]} first (n {nn})"
            d = drafts(0)
            d, a, nn = step("exclude", {0: {j: words(but=d[j]) for j in range(K)}})[0]
            assert all(a[j] != d[j] for j in range(K)) and nn == 0, f"exclude: picks {a} vs drafts {d} (n {nn})"
            step("plain", {})
        finally:
            leave([0])
    else:
        logger.info("MK_SPEC_MASK: the one-user cases need GLM53_SPEC_PARTIAL (the fixed-G step serves exactly its G "
                    "users: the G-user cases below cover its rows)")  # fmt: skip
    if G:
        # (GLM53_SPEC_MULTI_ALT / GLM53_SPEC_MULTI_LONE builds hold several steps; the current one may serve slot 0 alone:
        # the G-user cases run on the first step with two or more group bases, its own K and verify head)
        prev, steps = gen.spec_current(), gen.spec_steps()
        pick = next((i for i, (_k, _g, bs) in enumerate(steps) if len(bs) >= 2), None)
        assert pick is not None, f"GLM53_SPEC_MULTI: no step with two or more group bases among {steps}"
        gen.spec_select(pick)
        K, partial, head = int(gen.spec_k()), gen.spec_partial_groups(), backend.spec.heads["verify"]
        bases = [int(s) for s in gen.spec_slots()]
        users = bases[:2] if partial else bases
        try:
            enter(users, list(ids[: min(len(ids), 1024)]))
            for label, s in (("user1", users[1]), ("user0", users[0])):
                d, x = drafts(s), rng.randrange(V)
                res = step(label, {s: forced(d, x)})
                assert (
                    res[s][1] == d + [x] and res[s][2] == K
                ), f"{label}: slot {s} picks {res[s][1]}, expected {d + [x]}"
        finally:
            leave(users)
            gen.spec_select(prev)
    logger.info(f"MK_SPEC_MASK: passed (K {K}, groups {G}, partial {partial}; spec counters {backend.spec.counters})")


def _last_logits(gen, ids: list[int]):
    """the plain model's logits of the last position of `ids` ([V] fp32): the generator-owned slot 0 through the
    backend's per-chunk prefill (the TP prefill's head on the last row) -- the top-2 gap at a spec / plain mismatch"""
    import torch

    from models.autoports.zai_org_glm_5_3_flash.tt.generator import SlotState

    b = gen._own_binding()
    gen._ensure_identity_rows(b, [0], {0: len(ids)})
    b.slots[0] = SlotState(active=True)
    try:
        return gen._prefill_user(b, 0, torch.as_tensor(list(ids), dtype=torch.int64)).reshape(-1).float()
    finally:
        b.slots[0].active = False
        b.slots[0].finished = True


def _first_mismatch(gen, tok, prompt, plain, sids):
    """(first index where the spec ids leave the plain ids or None, the plain model's top-2 gap there or None)"""
    if plain is None:  # (GLM53_MK_SPEC_ONLY without GLM53_MK_EXPECT_IDS_FILE: no reference, the gate is skipped)
        return None, None
    n = min(len(plain), len(sids))
    first = next((j for j in range(n) if plain[j] != sids[j]), None)
    if first is None and len(plain) != len(sids):
        first = n
    gap = None
    if first is not None:  # the plain model's top-2 gap at the first mismatch (its context: prompt + plain[:first])
        lg = _last_logits(gen, list(prompt) + list(plain[:first]))
        top = lg[: tok.vocab_size].topk(2)
        gap = float(top.values[0] - top.values[1])
        logger.info(f"MK_SPEC first mismatch at {first}: plain {plain[first: first + 4]} spec {sids[first: first + 4]} "
                    f"plain top-2 {top.indices.tolist()} gap {gap:.3f}")  # fmt: skip
    return first, gap


def _ref_ids(live: int):
    """GLM53_MK_EXPECT_IDS_FILE: a GLM53_MK_DUMP_IDS json of an earlier PLAIN run (same build / ISL / users) -> its
    per-user greedy ids (the spec-only pass's gate), else None (the gate is skipped and flagged)"""
    path = os.environ.get("GLM53_MK_EXPECT_IDS_FILE", "")
    if not path:
        return None
    with open(path) as f:
        d = json.load(f)
    users = d["users"]
    assert len(users) >= live, f"{path}: {len(users)} users < {live} live"
    return [list(u) for u in users[:live]]


def _spec_timing(tag: str, st: dict, tau: float, plain_ms: float) -> None:
    """F18: <tag>_TIMING -- the step loop's wall per speculative step (spec_loop_s / spec_steps: replay + record read +
    host bookkeeping) split from spec_enter (the bootstrap), spec_leave and the plain tail generate_batch decodes after
    the speculation ends (v1 multi-user: the first user to finish or to run out of context room ends it for all, the
    rest decode plainly). The MK_SPEC* "spec step" (decode_s / spec_steps) mixes all four in; the in-loop effective rate
    = tau (mean committed tokens per user per step) / the in-loop step"""
    steps = int(st.get("spec_steps", 0))
    if not steps or "spec_loop_s" not in st:
        return None
    loop_ms = st["spec_loop_s"] * 1e3
    step_ms = loop_ms / steps
    eff = tau / step_ms * 1e3 if step_ms > 0 else 0.0
    logger.info(
        f"{tag}_TIMING: in-loop spec step {step_ms:.1f} ms ({steps} steps in {loop_ms:.0f} ms), enter "
        f"{st.get('spec_enter_s', 0) * 1e3:.0f} ms, leave {st.get('spec_leave_s', 0) * 1e3:.0f} ms, plain tail "
        f"{st.get('spec_tail_steps', 0)} steps in {st.get('spec_tail_s', 0) * 1e3:.0f} ms (decode_s "
        f"{st['decode_s'] * 1e3:.0f} ms); in-loop effective {eff:.1f} tok/s/u = {eff * plain_ms / 1e3:.2f}x the plain "
        f"{plain_ms:.1f} ms/step (tau {tau:.2f})"
    )
    return dict(step_ms=step_ms, eff=eff)


def _expect_env() -> dict:
    """The run's gate values, parsed and checked before anything is built: a malformed value fails the run in seconds,
    not after its prefill and decode. GLM53_MK_EXPECT_IDS = user 0's first greedy ids (comma-separated token ids; empty
    = no pin); GLM53_MK_EXPECT_ALL_IDS = the MK_E2E_ALL_IDS digest of the plain pass (16 hex digits: _ids_sha of every
    user's greedy ids; empty = no pin); GLM53_MK_MIN_TOKS = the plain decode floor in tok/s per user (a number >= 0;
    empty or 0 = no floor);
    GLM53_MK_SPEC_TIE = the plain top-2 gap at or above which a speculative id must equal the plain one (>= 0);
    GLM53_MK_EXPECT_SPEC_STEP = "K,G": the step (K drafts, G users) the speculative pass must run (empty = any);
    GLM53_MK_SPEC_AB=1 = a plain pass, then a speculative pass that must run (not with GLM53_MK_SPEC_ONLY=1: that skips
    the plain pass)."""

    def ints(key: str) -> list[int]:
        raw = os.environ.get(key, "")
        try:
            out = [int(v) for v in raw.split(",") if v.strip()]
        except ValueError:
            raise ValueError(f"{key}={raw!r}: not a comma-separated list of integers") from None
        if any(v < 0 for v in out):
            raise ValueError(f"{key}={raw!r}: a negative value")
        return out

    def number(key: str, default: str) -> float:
        raw = os.environ.get(key, "") or default
        try:
            v = float(raw)
        except ValueError:
            raise ValueError(f"{key}={raw!r}: not a number") from None
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{key}={raw!r}: not a finite number >= 0")
        return v

    step = ints("GLM53_MK_EXPECT_SPEC_STEP")
    if step and (len(step) != 2 or min(step) < 1):
        raise ValueError(f"GLM53_MK_EXPECT_SPEC_STEP={os.environ['GLM53_MK_EXPECT_SPEC_STEP']!r}: 'K,G' with K, G >= 1")
    all_ids = os.environ.get("GLM53_MK_EXPECT_ALL_IDS", "").strip()
    if all_ids and not (len(all_ids) == 16 and all(c in "0123456789abcdef" for c in all_ids)):
        raise ValueError(f"GLM53_MK_EXPECT_ALL_IDS={all_ids!r}: not a 16-hex MK_E2E_ALL_IDS digest (sha256 of every "
                         "user's plain ids)")  # fmt: skip
    ab = os.environ.get("GLM53_MK_SPEC_AB", "0") == "1"
    if ab and os.environ.get("GLM53_MK_SPEC_ONLY") == "1":
        raise ValueError("GLM53_MK_SPEC_AB=1 runs the plain pass first: not with GLM53_MK_SPEC_ONLY=1")
    return dict(ids=ints("GLM53_MK_EXPECT_IDS"), all_ids=all_ids or None, floor=number("GLM53_MK_MIN_TOKS", "0"),
                tie=number("GLM53_MK_SPEC_TIE", "1.0"), step=tuple(step) or None, ab=ab)  # fmt: skip


def _spec_gate(r, gates: dict, why: str) -> None:
    """GLM53_MK_SPEC_AB=1 / GLM53_MK_EXPECT_SPEC_STEP: the speculative pass ran (r: its row, None = none ran -- an A/B
    row would otherwise pass on its plain pass alone) and ran the expected (K, G) step"""
    if gates["ab"] or gates["step"]:
        assert (
            r is not None and r["steps"] > 0
        ), f"GLM53_MK_SPEC_AB=1 / GLM53_MK_EXPECT_SPEC_STEP={gates['step']}: no speculative pass ran ({why})"
    if gates["step"]:
        assert (
            r["kg"] == gates["step"]
        ), f"the speculative pass ran the step (K, G) {r['kg']}, not GLM53_MK_EXPECT_SPEC_STEP {gates['step']}"


def _ids_sha(outs) -> str:
    """every user's generated ids, whole -> the 16-hex digest the MK_*_ALL_IDS lines carry"""
    return hashlib.sha256(repr([list(o) for o in outs]).encode()).hexdigest()[:16]


def _row(
    mode: str, why: str, live: int, isl: int, ttft_ms: float, toks: float, step_ms: float, extra: str = ""
) -> None:
    """MK_ROW: the one line a chain books per run -- the decode mode (spec / plain) and why, ISL / OSL per user and the
    concurrency, TTFT, decode tok/s per user (spec: the in-loop effective rate = tau / the in-loop step) and the step"""
    logger.info(
        f"MK_ROW: decode {mode} ({why}) | ISL {isl} (per user) OSL {OSL} (per user) concurrency {live} | TTFT "
        f"{ttft_ms:.0f} ms | decode {toks:.1f} tok/s/u, {step_ms:.1f} ms per step{' | ' + extra if extra else ''}"
    )


def _spec_sampled(gen, backend, mesh_device, tok, prompts, plains, plain_timing, plain_ms, K, sampling) -> None:
    """GLM53_SPEC_SAMPLED with GLM53_MK_TEMP (the served AgentX traffic: temperature 1.0 / top-p 0.95): the same prompts
    through the speculative step with the SAMPLED verify head (one user, or G on the group bases) after the plain sampled
    run; logs tau per user (committed tokens per step), the accept histogram, the effective tok/s per user against the
    plain sampled step, user 0's text; asserts the step ran, every user got OSL tokens in vocab, and tau >=
    GLM53_MK_SPEC_MIN_TAU (default 1.0: a draw never commits fewer than the bonus). GLM53_MK_SPEC_VS_GREEDY (default 1):
    then the same prompts greedy through the same step (the sampled head's greedy rows) and, per user, the sampled spec
    ids and the plain sampled ids must differ from the greedy ids (every user's verify rows draw, not only user 0's)"""
    G = len(prompts)
    souts = gen.generate_batch([list(p) for p in prompts], OSL, sampling=sampling, stop_on_eos=False,
                               enable_trace=True, spec_k=K)  # fmt: skip
    ttnn.synchronize_device(mesh_device)
    st = gen.last_batch_timing
    steps = int(st.get("spec_steps", 0))
    row = dict(steps=steps, kg=tuple(int(v) for v in tuple(st.get("spec_step") or (K, 1))[:2]))
    spec_ms = st["decode_s"] / max(1, steps) * 1e3
    eff = st["decode_steps"] / st["decode_s"] if st["decode_s"] > 0 else 0.0
    committed = st.get("spec_committed_u") or [st.get("spec_emitted", 0)] * G
    taus = [c / max(1, steps) for c in committed]
    accepts = st.get("spec_accepts_u") or [st.get("spec_accepts")] * G
    vocab = int(getattr(tok, "vocab_size", 1 << 30))
    for u in range(G):
        logger.info(f"MK_SPEC_SAMPLED user {u}: tau {taus[u]:.2f} (committed {committed[u]}, accepts n=0..K "
                    f"{accepts[u]}); {len(souts[u])} tokens; ids {souts[u][:16]}")  # fmt: skip
    logger.info(
        f"MK_SPEC_SAMPLED: G {G} K {K} temp {sampling[0].temperature} top_p {sampling[0].top_p} tau mean "
        f"{sum(taus) / max(1, G):.2f} per user {[round(t, 2) for t in taus]} ({steps} steps), spec step {spec_ms:.1f} ms, "
        f"effective {eff:.1f} tok/s/u, plain sampled {plain_ms:.1f} ms/step = {1e3 / plain_ms:.1f} tok/s/u, speedup "
        f"{eff * plain_ms / 1e3:.2f}x; TTFT spec {st['prefill_s'] * 1e3:.0f} ms vs plain "
        f"{plain_timing['prefill_s'] * 1e3:.0f} ms"
    )
    _spec_timing("MK_SPEC_SAMPLED", st, sum(taus) / max(1, G), plain_ms)
    logger.info(f"MK_SPEC_SAMPLED_TEXT user 0: {tok.decode([t for t in souts[0] if 0 <= t < vocab])!r}")
    logger.info(f"MK_SPEC backend spec counters: {backend.spec.counters}")
    assert steps > 0, "the sampled speculative path ran no step"
    assert all(len(o) == OSL for o in souts), [len(o) for o in souts]
    assert all(0 <= t < vocab for o in souts for t in o), "a sampled spec token outside the vocabulary"
    min_tau = float(os.environ.get("GLM53_MK_SPEC_MIN_TAU", "1.0") or 1.0)
    assert min(taus) >= min_tau, f"tau per user {taus} below the floor {min_tau}"
    if os.environ.get("GLM53_MK_SPEC_VS_GREEDY", "1") == "0":
        return row
    gouts = gen.generate_batch([list(p) for p in prompts], OSL, stop_on_eos=False, enable_trace=True, spec_k=K)
    ttnn.synchronize_device(mesh_device)

    def first_diff(a, b_):
        return next(
            (i for i, (x, y) in enumerate(zip(a, b_)) if x != y), None if len(a) == len(b_) else min(len(a), len(b_))
        )

    spec_d = [first_diff(souts[u], gouts[u]) for u in range(G)]
    plain_d = [first_diff(plains[u], gouts[u]) for u in range(G)]
    for u in range(G):
        logger.info(f"MK_SPEC_SAMPLED_VS_GREEDY user {u} (seed {sampling[u].seed}): sampled spec ids differ from greedy "
                    f"at {spec_d[u]}, plain sampled at {plain_d[u]}; greedy ids {gouts[u][:16]}")  # fmt: skip
    logger.info(f"MK_SPEC_SAMPLED_VS_GREEDY: spec {spec_d} plain {plain_d} (None = identical to greedy)")
    assert all(d is not None for d in plain_d), f"plain sampled users identical to greedy: {plain_d}"
    assert all(
        d is not None for d in spec_d
    ), f"sampled spec users identical to greedy (their rows did not draw): {spec_d}"
    return row


def _spec_ab_multi(
    gen, backend, mesh_device, tok, prompts, plains, plain_timing, plain_ms, K, stop, tie: float
) -> None:
    """GLM53_SPEC_MULTI: the G prompts through the backend's multi-user step (generate_batch(spec_k=K) places them on
    the group bases) after the plain run on the same build; per user the ids == its plain ids up to its first near-tie
    (the gate), tau (its committed tokens per step), the plain top-2 gap at a mismatch; MK_SPEC_MULTI lines.
    GLM53_MK_SPEC_SLOTS="0,2,4,6": the users' generator slots (generate_batch then runs the first step whose bases hold
    them: GLM53_SPEC_W8_VERIFY's 4 x 1 step, else the 8 x 1 alternate); GLM53_MK_DUMP_IDS on a spec-only run: its ids as
    a json (a later run's GLM53_MK_EXPECT_IDS_FILE). tie: GLM53_MK_SPEC_TIE (_expect_env)"""
    G = len(prompts)
    sl = [int(v) for v in os.environ.get("GLM53_MK_SPEC_SLOTS", "").split(",") if v.strip()] or None
    assert sl is None or len(sl) == G, f"GLM53_MK_SPEC_SLOTS {sl}: one slot per live user ({G})"
    souts = gen.generate_batch([list(p) for p in prompts], OSL, stop_on_eos=stop, enable_trace=True, spec_k=K,
                               slots=sl)  # fmt: skip
    ttnn.synchronize_device(mesh_device)
    st = gen.last_batch_timing
    steps = int(st["spec_steps"])
    spec_ms = st["decode_s"] / max(1, steps) * 1e3
    eff = st["decode_steps"] / st["decode_s"] if st["decode_s"] > 0 else 0.0
    res = [_first_mismatch(gen, tok, prompts[u], None if plains is None else plains[u], souts[u]) for u in range(G)]
    taus = [c / max(1, steps) for c in st.get("spec_committed_u", [0] * G)]
    for u in range(G):
        logger.info(f"MK_SPEC_MULTI user {u}: tau {taus[u]:.2f} (committed {st['spec_committed_u'][u]}, accepts "
                    f"n=0..K {st['spec_accepts_u'][u]}), ids equal {res[u][0] is None} (first mismatch {res[u][0]}, "
                    f"plain top-2 gap {res[u][1]}); spec ids {souts[u][:16]} plain "
                    f"{None if plains is None else plains[u][:16]}")  # fmt: skip
    logger.info(
        f"MK_SPEC_MULTI: G {G} K {K} tau mean {sum(taus) / max(1, G):.2f} per user {[round(t, 2) for t in taus]} "
        f"({steps} steps), spec step {spec_ms:.1f} ms, effective {eff:.1f} tok/s/u (decode {st['decode_steps']} tokens "
        f"in {st['decode_s'] * 1e3:.0f} ms), plain {plain_ms:.1f} ms/step = {1e3 / plain_ms:.1f} tok/s/u, speedup "
        f"{eff * plain_ms / 1e3:.2f}x; TTFT spec {st['prefill_s'] * 1e3:.0f} ms vs plain "
        f"{plain_timing['prefill_s'] * 1e3:.0f} ms (MTP prefill rows {st.get('spec_mtp_prefill_rows')} of "
        f"{sum(len(p) - 1 for p in prompts)}); ids equal per user "
        f"{[r[0] is None for r in res] if plains is not None else 'SKIPPED (spec-only, no reference ids)'}"
    )
    tim = _spec_timing("MK_SPEC_MULTI", st, sum(taus) / max(1, G), plain_ms)
    logger.info(f"MK_SPEC_MULTI_TEXT user 0: {tok.decode([t for t in souts[0] if 0 <= t < tok.vocab_size])!r}")
    logger.info(
        f"MK_SPEC_MULTI_STEP: (K, G) {st.get('spec_step')} of the steps {[s[:2] for s in gen.spec_steps()]} "
        f"for {G} live users (GLM53_SPEC_MULTI_ALT / _PARTIAL)"
    )
    logger.info(f"MK_SPEC backend spec counters: {backend.spec.counters}")
    sha = _ids_sha(souts)
    logger.info(f"MK_SPEC_ALL_IDS: sha256 {sha} ({G} users, {sum(len(o) for o in souts)} ids)")
    dump = os.environ.get("GLM53_MK_DUMP_IDS", "")
    if dump and os.environ.get("GLM53_MK_SPEC_ONLY", "0") == "1":  # (a plain + spec run dumps its plain ids)
        with open(dump, "w") as f:
            json.dump(dict(users=[list(o) for o in souts], live=G, isl=len(prompts[0]), osl=OSL, step_ms=spec_ms,
                           spec_step=list(st.get("spec_step") or ()), slots=sl), f)  # fmt: skip
        logger.info(f"MK_E2E_DUMP_IDS: {dump} ({G} users, the speculative ids)")
    kg = st.get("spec_step") or (K, G)
    row = dict(tau=sum(taus) / max(1, G), steps=steps, spec_ms=spec_ms, eff=eff, ttft_ms=st["prefill_s"] * 1e3, sha=sha,
               step=f"step (K, G) {tuple(kg)[:2]}", step_ms=tim["step_ms"] if tim else spec_ms,
               eff_loop=tim["eff"] if tim else eff, kg=tuple(int(v) for v in tuple(kg)[:2]))  # fmt: skip
    assert steps > 0, "the multi-user speculative path ran no step"
    min_tau = float(os.environ.get("GLM53_MK_SPEC_MIN_TAU", "0") or 0)
    if min_tau:
        assert min(taus) >= min_tau, f"tau per user {taus} below the floor {min_tau}"
    bad = [(u, f, g) for u, (f, g) in enumerate(res) if f is not None and g >= tie]
    assert not bad, (f"spec ids differ from plain where the plain top-2 gap >= {tie}: (user, index, gap) {bad}; "
                     f"{[(souts[u][: f + 4], plains[u][: f + 4]) for u, f, _ in bad]}")  # fmt: skip
    return row


def _spec_ab(gen, backend, mesh_device, tok, prompt, plain, plain_timing, plain_ms, K, stop, tie: float) -> dict:
    """Stage 17 M0: the same prompt through the speculative step (generate_batch(spec_k=K)) after the plain greedy run
    on the same build; MK_SPEC line + the gate (ids == plain up to the first near-tie; tie: GLM53_MK_SPEC_TIE)"""
    souts = gen.generate_batch([list(prompt)], OSL, stop_on_eos=stop, enable_trace=True, spec_k=K)
    ttnn.synchronize_device(mesh_device)
    st = gen.last_batch_timing
    sids = souts[0]
    steps, committed = int(st["spec_steps"]), int(st["spec_committed"])
    tau = committed / max(1, steps)
    spec_ms = st["decode_s"] / max(1, steps) * 1e3
    eff = st["decode_steps"] / st["decode_s"] if st["decode_s"] > 0 else 0.0
    first, gap = _first_mismatch(gen, tok, prompt, plain, sids)
    text = tok.decode([t for t in sids if 0 <= t < tok.vocab_size])
    logger.info(
        f"MK_SPEC: K {K} tau {tau:.2f} (committed {committed} / {steps} steps, accepts n=0..K {st['spec_accepts']}), "
        f"spec step {spec_ms:.1f} ms, effective {eff:.1f} tok/s/u (decode {st['decode_steps']} tokens in "
        f"{st['decode_s'] * 1e3:.0f} ms), plain {plain_ms:.1f} ms/step = {1e3 / plain_ms:.1f} tok/s/u, speedup "
        f"{eff * plain_ms / 1e3:.2f}x; TTFT spec {st['prefill_s'] * 1e3:.0f} ms vs plain {plain_timing['prefill_s'] * 1e3:.0f} ms "
        f"(MTP prefill rows {st.get('spec_mtp_prefill_rows')} of {len(prompt) - 1}); ids equal "
        f"{(first is None) if plain is not None else 'SKIPPED (spec-only, no reference ids)'} (first mismatch {first}, "
        f"plain top-2 gap {gap}); spec ids {sids[:24]}"
    )
    tim = _spec_timing("MK_SPEC", st, tau, plain_ms)
    logger.info(f"MK_SPEC_TEXT: {text!r}")
    logger.info(f"MK_SPEC backend spec counters: {backend.spec.counters}")
    sha = _ids_sha(souts)
    logger.info(f"MK_SPEC_ALL_IDS: sha256 {sha} (1 users, {len(sids)} ids)")
    row = dict(tau=tau, steps=steps, spec_ms=spec_ms, eff=eff, ttft_ms=st["prefill_s"] * 1e3, sha=sha,
               step=f"single-user step K {K}", step_ms=tim["step_ms"] if tim else spec_ms,
               eff_loop=tim["eff"] if tim else eff, kg=(int(K), 1))  # fmt: skip
    assert steps > 0, "the speculative path ran no step"
    # GLM53_MK_SPEC_TTFT_RATIO (e.g. 1.10): the spec request's TTFT (its prefill fills the MTP cache) within that ratio
    # of the plain request's on the same build; GLM53_MK_SPEC_MIN_TAU: a floor on tau
    ratio = float(os.environ.get("GLM53_MK_SPEC_TTFT_RATIO", "0") or 0)
    if ratio and plain_timing["prefill_s"] == plain_timing["prefill_s"]:  # (nan: spec-only, no plain prefill)
        assert (
            st["prefill_s"] <= ratio * plain_timing["prefill_s"]
        ), f"spec TTFT {st['prefill_s'] * 1e3:.0f} ms > {ratio} x plain {plain_timing['prefill_s'] * 1e3:.0f} ms"
    min_tau = float(os.environ.get("GLM53_MK_SPEC_MIN_TAU", "0") or 0)
    if min_tau:
        assert tau >= min_tau, f"tau {tau:.2f} < the floor {min_tau}"
    assert first is None or gap < tie, (
        f"spec ids differ from plain at {first} where the plain top-2 gap is {gap:.3f} >= {tie}: {sids[:first + 4]} vs "
        f"{plain[:first + 4]}"
    )
    return row


def _spec_row(r: dict, why: str, live: int, isl: int, K: int, plain_ms: float) -> None:
    """the MK_ROW of a speculative run (r: _spec_ab / _spec_ab_multi's result)"""
    pl = f"plain {plain_ms:.1f} ms/step = {1e3 / plain_ms:.1f} tok/s/u" if plain_ms == plain_ms else "plain unmeasured"
    _row("spec", why, live, isl, r["ttft_ms"], r["eff_loop"], r["step_ms"],
         f"{r['step']} K {K} tau {r['tau']:.2f} ({r['steps']} steps); end-to-end {r['eff']:.1f} tok/s/u "
         f"({r['spec_ms']:.1f} ms per step with enter / leave / plain tail); {pl}; ids {r['sha']}")  # fmt: skip


@pytest.mark.parametrize(
    "device_params",
    [
        mesh_device_params(
            *MESH,
            trace_region_size=TRACE_MB << 20,
            worker_l1_size=WORKER_L1,
            fabric=GD.KNOBS["GLM53_FABRIC"] if GALAXY else None,
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_mk_e2e(mesh_device, monkeypatch):
    from models.autoports.zai_org_glm_5_3_flash.tt.generator import Glm53Generator
    from models.autoports.zai_org_glm_5_3_flash.tt.sampling import SamplingParams
    from models.autoports.zai_org_glm_5_3_flash.tt.stack_model import StackBackend
    from models.autoports.zai_org_glm_5_3_flash.tt.tokenizer_chat import load_tokenizer

    gates = _expect_env()  # (a malformed gate value fails here, before the build)
    # every knob an explicit environment value does not already set (the prefix run's prompts take the 8,192 buckets)
    DEFAULTS = GD.apply(MESH, SEQ, _ISL_SEQ)
    # the speculative decode is the default (galaxy_defaults.apply_spec: the served profile's MTP steps on the builds they
    # were validated on); a run sets GLM53_SPEC_K=0 for plain, or any GLM53_SPEC_* knob to configure speculation itself.
    # A greedy text run then decodes ONCE, through the speculative step (GLM53_MK_SPEC_ONLY: one prefill per user -- at
    # 1 M each pass prefills ~282 s per user); GLM53_MK_SPEC_AB=1 (or an explicit GLM53_MK_SPEC_ONLY=0) adds the plain
    # pass first and its per-user ids gate
    live0 = int(os.environ.get("GLM53_MK_LIVE", str(B)))
    temp0 = float(os.environ.get("GLM53_MK_TEMP", "0") or 0)
    dev_sampler = os.environ.get("GLM53_MK_SAMPLE", "0") == "1" and int(os.environ.get("GLM53_MK_TOPK", "1")) > 1
    why_not = ("a prefix-cache run (its decode is plain)" if PREFIX else
               "a prefill key bench run" if PF_BENCH > 0 else
               "an image prompt (the MTP-cache prefill embeds token ids)" if (IMAGE_FEATS or IMAGE) else
               "sampled without the device sampler (GLM53_MK_SAMPLE=1, GLM53_MK_TOPK > 1)" if temp0 > 0 and
               not dev_sampler else "")  # fmt: skip
    spec_set, spec_mode, spec_why = GD.apply_spec(MESH, B, live0, why_not)
    # (before the build) the speculative pass runs only with GLM53_SPEC_K > 0 on the MTP drafter (the spec block after
    # the plain pass), never on an image prompt, and a prefix-cache run returns before the decode gates
    k_env = int(os.environ.get("GLM53_SPEC_K", "0") or 0)
    drafter = os.environ.get("GLM53_SPEC_KIND") or os.environ.get("GLM53_SPEC_DRAFTER", "mtp")
    no_spec = ("a prefix-cache run (GLM53_MK_PREFIX)" if PREFIX else
               "an image prompt" if (IMAGE_FEATS or IMAGE) else
               f"GLM53_SPEC_K {k_env} ({spec_why})" if k_env <= 0 else
               f"the {drafter!r} drafter, not the MTP step" if drafter != "mtp" else "")  # fmt: skip
    if (gates["ab"] or gates["step"]) and no_spec:
        raise ValueError(f"GLM53_MK_SPEC_AB=1 / GLM53_MK_EXPECT_SPEC_STEP need a speculative pass; this run has none: "
                         f"{no_spec}")  # fmt: skip
    spec_only_default = False
    if spec_mode == "spec" and spec_set and temp0 == 0 and not why_not:
        if os.environ.get("GLM53_MK_SPEC_ONLY") is None and not gates["ab"]:
            os.environ["GLM53_MK_SPEC_ONLY"] = "1"
            spec_set["GLM53_MK_SPEC_ONLY"] = "1"
            spec_only_default = True
    logger.info(f"MK_DECODE: {spec_mode} ({spec_why}); defaults set {spec_set}")
    snapshot = default_snapshot_dir()
    mm_in = image_input(snapshot) if (IMAGE_FEATS or IMAGE) else None
    if mm_in is not None:  # the embedding table's extra rows (tt/mk_head.py mm_extra_rows), before the backend is built
        monkeypatch.setenv("GLM53_STACK_MM", os.environ.get("GLM53_STACK_MM", "1"))
        assert os.environ["GLM53_STACK_MM"] == "1", "an image prompt needs GLM53_STACK_MM=1"
    cfg = load_hf_text_config(str(snapshot))
    tok = load_tokenizer(snapshot)
    if DEFAULTS:
        logger.info(f"galaxy defaults applied: {DEFAULTS}")
    # the weight source (tt/mk_sources.py): GLM53_MK_TILE_CACHE_V3 = the reference-format tile cache (MkTileCacheSource:
    # READ when COMPLETE, else BUILT by this run -- every tensor the stack asks for is dumped from the HF source as it
    # loads, ~1 h on a cold runner -- and marked COMPLETE below), else the HF source (GLM53_MK_TILE_CACHE: TileCache)
    source = open_weight_source(snapshot, cfg)
    monkeypatch.setattr(OD, "FdTileCacheSource", lambda cache_dir, manifest: source)
    layers = _layers()
    ep = os.environ.get("GLM53_MK_EP", "1") == "1"
    native = os.environ.get("GLM53_MK_NATIVE_T", "1" if B > 4 else "0") == "1"
    t0 = time.perf_counter()
    # GLM53_MK_WEIGHT_CACHE=1: the served construction's weight cache (an empty dict this run fills): the sparse_dsa
    # layers then carry fabric phases for every t <= 4 besides the chunk (the speculative step's MTP layer shares
    # them at ts = (1, K + 1)) and the narrow widths (GLM53_STACK_NARROW_WIDTHS) are honoured
    wcache = {} if os.environ.get("GLM53_MK_WEIGHT_CACHE") == "1" else None
    # GLM53_MK_TOPK=32 GLM53_MK_SAMPLE=1: the head's device sampler (the served construction, generator_vllm_stack
    # DEVICE_TOP_K); default topk 1 = greedy only
    topk = int(os.environ.get("GLM53_MK_TOPK", "1"))
    backend = StackBackend(mesh_device, max_batch=B, layers=layers, hf_config=cfg, topk=topk,
                           sample=os.environ.get("GLM53_MK_SAMPLE", "0") == "1", ep_weights=ep, native_t=native,
                           weight_cache=wcache)  # fmt: skip
    logger.info(f"StackBackend built in {time.perf_counter() - t0:.0f} s: mesh {MESH}, {len(layers)} layers, B {B}")
    if isinstance(source, MkTileCacheSource) and not source.ready:
        source.complete()
    encoder = None
    if mm_in is not None and mm_in["tower"] == "device":  # built + warmed by the pre-capture hook (gen.warmup below)
        from models.demos.glm53_flash.tt.generator_vllm_stack import DeviceVisionEncoder

        encoder = DeviceVisionEncoder(backend, snapshot)
    gen = Glm53Generator(backend, tokenizer=tok, max_batch=B, max_seq_len=SEQ)
    if PREFIX:
        _prefix_e2e(gen, tok, mesh_device, source)
        return
    t0 = time.perf_counter()
    gen.warmup(capture=True)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"generator warm-up (prefill buckets, decode, traces) {time.perf_counter() - t0:.1f} s")
    if encoder is not None:  # the stack's own tower rows replace the file's in the prompt
        mm_in["feats"] = device_tower_rows(gen, encoder, tok, mm_in)
    ids = chat_prompt(tok, ISL) if mm_in is None else mm_in["ids"]
    # GLM53_MK_LIVE=n (default B): the live users of the run on a backend built for B rows (the speculative step,
    # GLM53_SPEC_K, serves ONE live user in slot 0 of a backend whose max_batch >= K + 1)
    live = int(os.environ.get("GLM53_MK_LIVE", str(B)))
    prompts = [list(chat_prompt(tok, ISL, user=u)) if mm_in is None else list(ids) for u in range(live)]
    mm = None if mm_in is None else [(mm_in["rows"], mm_in["feats"])] * live
    if mm_in is not None:
        r_ = mm_in["rows"]
        logger.info(f"image prompt: {len(ids)} tokens, {int(r_.numel())} image rows {int(r_[0])}..{int(r_[-1])}, "
                    f"extra embedding rows {backend.mm_extra_rows}")  # fmt: skip
    logger.info(f"prompt {len(ids)} tokens (ISL target {ISL}; per user {[len(p) for p in prompts]}); OSL {OSL}; "
                f"cache {B} x {SEQ}; distinct {os.environ.get('GLM53_MK_DISTINCT', '0')}")  # fmt: skip
    # GLM53_MK_TEMP=1.0 (GLM53_MK_TOP_P, GLM53_MK_TOP_K, GLM53_MK_SEED): sampled requests (GLM's generation config is
    # temperature 1.0 / top-p 0.95, no top-k); one seed for every user, so identical prompts still decode identically
    # (GLM53_MK_SEED_STEP=1: user u seeds GLM53_MK_SEED + u, distinct RNG streams; with GLM53_MK_DISTINCT=1 prompts);
    # a sampled run decodes the whole OSL (no stop on EOS) so the step time covers OSL tokens
    temp = float(os.environ.get("GLM53_MK_TEMP", "0") or 0)
    sampling, stop = None, True
    if temp > 0:
        top_k = int(os.environ.get("GLM53_MK_TOP_K", "0") or 0)
        seed, seed_step = int(os.environ.get("GLM53_MK_SEED", "1234")), int(
            os.environ.get("GLM53_MK_SEED_STEP", "0") or 0
        )
        top_p = float(os.environ.get("GLM53_MK_TOP_P", "0.95"))
        sampling = [SamplingParams(temperature=temp, top_k=top_k or None, top_p=top_p, seed=seed + u * seed_step)
                    for u in range(live)]  # fmt: skip
        stop = False
    # one call: TTFT = prefill of every user + its first token, decode = the rest (the generator splits its wall at the
    # first predictions: last_batch_timing). A separate TTFT call and decode = (second call - TTFT) / (OSL - 1) put the
    # difference of two prefills into every step: at 1 M context ~0.05 % of a 46 min prefill is ~20 ms per step
    # GLM53_MK_SPEC_ONLY=1 (F20, with GLM53_SPEC_K, greedy text users): skip the plain pass -- at ~1 M each pass prefills
    # every user (~282 s per user), so a G-user spec row prefilled twice. Plain ms/step for the speedup: GLM53_MK_PLAIN_MS
    # (else the GLM53_MK_EXPECT_IDS_FILE json's step_ms, else unreported); the ids gate: GLM53_MK_EXPECT_IDS_FILE (a
    # GLM53_MK_DUMP_IDS json of the plain run), else SKIPPED and flagged in the MK_SPEC lines
    spec_k0 = int(os.environ.get("GLM53_SPEC_K", "0") or 0)
    has_mtp = getattr(backend, "spec", None) is not None and backend.spec.drafter == "mtp"
    if spec_only_default and has_mtp:  # (the default spec-only pass needs a step that serves every live user)
        G_ = gen.spec_groups()
        g_ = max((g for _k, g, _b in gen.spec_steps()), default=G_)
        if not ((G_ and (live == G_ or (live <= g_ and gen.spec_partial_groups()))) or (not G_ and live == 1)):
            spec_why = f"no built step serves {live} live users (G {G_}): the plain pass"
            os.environ["GLM53_MK_SPEC_ONLY"] = "0"
    if os.environ.get("GLM53_MK_SPEC_ONLY", "0") == "1" and spec_k0 > 0:
        assert sampling is None and mm_in is None, "GLM53_MK_SPEC_ONLY: greedy text users only"
        assert has_mtp, "GLM53_MK_SPEC_ONLY: the MTP step"
        ref = _ref_ids(live)
        pms = float(os.environ.get("GLM53_MK_PLAIN_MS", "0") or 0)
        if not pms and os.environ.get("GLM53_MK_EXPECT_IDS_FILE"):
            with open(os.environ["GLM53_MK_EXPECT_IDS_FILE"]) as f:
                pms = float(json.load(f).get("step_ms", 0) or 0)
        pms = pms or float("nan")
        logger.info(f"MK_SPEC_ONLY: no plain pass; plain {pms:.1f} ms/step "
                    f"({'GLM53_MK_PLAIN_MS / reference' if pms == pms else 'unreported'}); reference ids "
                    f"{'from ' + os.environ['GLM53_MK_EXPECT_IDS_FILE'] if ref is not None else 'NONE -> ids gate SKIPPED'}; "
                    f"ISL {len(ids)} OSL {OSL} live {live} B {B}")  # fmt: skip
        nan_t = {"prefill_s": float("nan")}
        G = gen.spec_groups()
        g_max = max((g for _k, g, _b in gen.spec_steps()), default=G)
        if G and (live == G or (live <= g_max and gen.spec_partial_groups())):
            r = _spec_ab_multi(gen, backend, mesh_device, tok, prompts, ref, nan_t, pms, spec_k0, stop, gates["tie"])
        elif not G and live == 1:
            r = _spec_ab(
                gen,
                backend,
                mesh_device,
                tok,
                prompts[0],
                None if ref is None else ref[0],
                nan_t,
                pms,
                spec_k0,
                stop,
                gates["tie"],
            )
        else:
            raise AssertionError(f"GLM53_MK_SPEC_ONLY: no step serves {live} live users (G {G}, partial "
                                 f"{gen.spec_partial_groups()})")  # fmt: skip
        _spec_row(r, f"{spec_why}; spec only, no plain pass", live, len(ids), spec_k0, pms)
        _spec_gate(r, gates, spec_why)
        if isinstance(source, MkTileCacheSource) and source._added:
            source.save_manifest()
        return
    outs = gen.generate_batch(prompts, OSL, sampling=sampling, stop_on_eos=stop, enable_trace=True, mm=mm)
    ttnn.synchronize_device(mesh_device)
    timing = gen.last_batch_timing
    n_gen = max(len(o) for o in outs)
    ttft_s = timing["prefill_s"]
    step_ms = timing["decode_s"] / max(1, timing["decode_steps"]) * 1e3
    same = all(o == outs[0] for o in outs)
    text = tok.decode([t for t in outs[0] if 0 <= t < tok.vocab_size])
    logger.info(
        f"MK_E2E: mesh {MESH} {len(layers)} layers B {B} live {live} spec_k {os.environ.get('GLM53_SPEC_K', '0')} "
        f"ISL {len(ids)} OSL {OSL}: TTFT {ttft_s * 1e3:.0f} ms "
        f"(all {live} users), decode {step_ms:.1f} ms/step = {1e3 / step_ms:.1f} tok/s/u, generated {n_gen}, "
        f"users agree {same}, first {outs[0][:1]} ids {outs[0][:24]}"
    )
    logger.info(f"MK_E2E_TEXT: {text!r}")
    all_sha = _ids_sha(outs)  # every user's generated ids, whole (the MK_E2E line shows user 0's first 24 only)
    logger.info(f"MK_E2E_ALL_IDS: sha256 {all_sha} ({len(outs)} users, {sum(len(o) for o in outs)} ids)")
    logger.info(f"MK_E2E counters: {gen.counters_report()}")
    dump = os.environ.get("GLM53_MK_DUMP_IDS", "")
    if dump:  # (F20: the reference of a later GLM53_MK_SPEC_ONLY row -- GLM53_MK_EXPECT_IDS_FILE)
        with open(dump, "w") as f:
            json.dump(dict(users=[list(o) for o in outs], live=live, isl=len(ids), osl=OSL, B=B, step_ms=step_ms,
                           ttft_ms=ttft_s * 1e3), f)  # fmt: skip
        logger.info(f"MK_E2E_DUMP_IDS: {dump} ({live} users)")
    assert n_gen >= 1
    if mm_in is not None and sampling is None:  # the image gate: the HF greedy reference's ids
        exp = mm_in["expect"]
        got = outs[0][: len(exp)]
        tw = mm_in.get("tower_check")
        logger.info(f"MK_E2E_IMAGE: ids {got} vs HF {exp}: first {got[:1] == exp[:1]}, all {got == exp} "
                    f"({sum(a == b_ for a, b_ in zip(got, exp))}/{len(exp)} equal); rows from the "
                    f"{'device tower (' + format(tw['tower_s'] * 1e3, '.0f') + ' ms)' if tw else 'HF CPU file'}")  # fmt: skip
        if got != exp:
            try:
                for step, ref, tk in image_topk_report(gen, mm_in):
                    logger.info(f"MK_E2E_IMAGE top-5 step {step}: HF {ref} -> {tk}")
            except Exception as e:  # noqa: BLE001  (a diagnostic never hides the gate below)
                logger.warning(f"MK_E2E_IMAGE top-5 report failed: {type(e).__name__}: {e}")
        tower_gates(mm_in)
        assert got[:1] == exp[:1], f"first token {got[:1]} != the HF reference's {exp[:1]}"
        assert got == exp, f"ids {got} != the HF reference {exp}"
    # the gates (a PASS means the numerics, not only the run; values from _expect_env): users with identical requests
    # (one prompt and one sampling config) decode identically -- distinct users (GLM53_MK_DISTINCT, GLM53_MK_SEED_STEP)
    # share no output, so each is gated against itself only (its speculative ids vs its plain ids, below);
    # GLM53_MK_EXPECT_IDS="785,1196,702,3267,..." = user 0's first ids of the validated row for this configuration
    # (user 0's prompt is the same with or without GLM53_MK_DISTINCT: its filler starts at 0); GLM53_MK_EXPECT_ALL_IDS =
    # the validated digest of every user's plain ids (with distinct users, the pin on users 1..); GLM53_MK_MIN_TOKS =
    # the plain decode floor in tok/s per user (a regression below it fails the row)
    identical = (
        live > 1
        and all(p == prompts[0] for p in prompts)
        and (sampling is None or all(s == sampling[0] for s in sampling))
    )
    expect = gates["ids"] if sampling is None else []  # (the validated ids are greedy ones)
    expect_all = gates["all_ids"] if sampling is None else None
    logger.info(f"MK_E2E_GATES: users agree {'gated (identical requests)' if identical else 'not gated'}"
                f"{'' if identical else ' (one user)' if live == 1 else ' (distinct requests)'}; user 0's first ids "
                f"{expect or 'not pinned'}; every user's ids {expect_all or 'not pinned'}; plain decode floor "
                f"{gates['floor'] or 'none'} tok/s/u; speculative pass "
                f"{'required' if gates['ab'] or gates['step'] else 'not required'}, step {gates['step'] or 'any'}, "
                f"spec == plain per user where the plain top-2 gap >= {gates['tie']}")  # fmt: skip
    if identical:
        assert same, f"identical requests, different outputs: {[o[:12] for o in outs]}"
    if expect:
        assert outs[0][: len(expect)] == expect, f"ids {outs[0][: len(expect)]} != the validated {expect}"
    if expect_all:
        assert all_sha == expect_all, (
            f"every user's plain ids: MK_E2E_ALL_IDS sha256 {all_sha} != the validated {expect_all} "
            f"(GLM53_MK_EXPECT_ALL_IDS): a user's ids moved; first ids per user {[o[:8] for o in outs]}"
        )
    if gates["floor"]:
        assert 1e3 / step_ms >= gates["floor"], f"decode {1e3 / step_ms:.1f} tok/s/u < the floor {gates['floor']}"
    spec_r = None  # the speculative pass's row (None: none ran)
    spec_k = int(os.environ.get("GLM53_SPEC_K", "0") or 0)
    if spec_k > 0 and getattr(backend, "spec", None) is not None and backend.spec.drafter == "mtp":
        G = gen.spec_groups()  # GLM53_SPEC_MULTI: the backend's step serves G users (0: one user)
        # (GLM53_SPEC_MULTI_ALT / GLM53_SPEC_PARTIAL: any live count up to the largest step's users; generate_batch
        # picks the step -- the primary while its G covers them, else the alternate -- and its first `live` bases)
        g_max = max((g for _k, g, _b in gen.spec_steps()), default=G)
        multi_ok = bool(G) and (live == G or (live <= g_max and gen.spec_partial_groups()))
        if multi_ok and sampling is None and mm_in is None:
            spec_r = _spec_ab_multi(gen, backend, mesh_device, tok, prompts, outs, timing, step_ms, spec_k, stop,
                                    gates["tie"])  # fmt: skip
            _spec_row(spec_r, f"{spec_why}; after the plain pass", live, len(ids), spec_k, step_ms)
        elif sampling is not None and gen.spec_samples() and live == max(1, G) and mm_in is None:
            # GLM53_SPEC_SAMPLED + GLM53_MK_TEMP: the sampled verify speculates on sampled requests (no ids gate: a draw
            # differs from the plain run's by construction; the distribution is the host Monte Carlo's)
            spec_r = _spec_sampled(gen, backend, mesh_device, tok, prompts, outs, timing, step_ms, spec_k, sampling)
            logger.info("MK_ROW: decode spec (sampled: see the MK_SPEC_SAMPLED line)")
        elif not G and live == 1 and sampling is None and mm_in is None:
            spec_r = _spec_ab(gen, backend, mesh_device, tok, prompts[0], outs[0], timing, step_ms, spec_k, stop,
                              gates["tie"])  # fmt: skip
            _spec_row(spec_r, f"{spec_why}; after the plain pass", live, len(ids), spec_k, step_ms)
        else:  # (an image prompt never speculates: the MTP-cache prefill embeds token ids, not the feature rows)
            logger.info(
                f"MK_SPEC: skipped (greedy text users: GLM53_MK_LIVE=1, or = GLM53_SPEC_MULTI_USERS {G} with "
                f"GLM53_SPEC_MULTI=1; no GLM53_MK_TEMP, no image; live {live})"
            )
            _row("plain", f"no speculative step serves {live} live users", live, len(ids), ttft_s * 1e3,
                 1e3 / step_ms, step_ms, f"ids {_ids_sha(outs)}")  # fmt: skip
    else:
        _row("plain", spec_why if spec_mode == "plain" else "no MTP step on this build", live, len(ids), ttft_s * 1e3,
             1e3 / step_ms, step_ms, f"ids {_ids_sha(outs)}")  # fmt: skip
    _spec_gate(spec_r, gates, spec_why)
    _head_gather_equal(backend)
    if getattr(backend.head, "mask_flags", None) is not None and mm_in is None:  # GLM53_DEVICE_GRAMMAR=1 builds
        _device_grammar_check(gen, backend, list(prompts[0]))
    if getattr(getattr(backend, "spec", None), "token_masks", False) and mm_in is None:  # GLM53_SPEC_DEVICE_MASK=1
        _spec_mask_check(gen, backend, list(prompts[0]))
    if PF_BENCH > 0:
        _pf_bench(backend, mesh_device, tok, PF_BENCH)
    if isinstance(source, TileCache) and not source.ready:
        source.complete()  # the e2e passed on the tiles it dumped: READ mode from the next run
    if isinstance(source, MkTileCacheSource) and source._added:
        source.save_manifest()
        logger.info(f"MkTileCacheSource: {source._added} tensors added to the manifest")


def _pf_bench(backend, mesh_device, tok, n_rep: int) -> None:
    """GLM53_MK_PF_BENCH: wall ms of one TP prefill chunk per captured key, device-synchronised before and after (the
    host's input writes + the trace replay; head-less where the key has a head-less trace, as a non-final chunk runs).
    Cases per bucket c: start 0 with c and c / 2 + 2 valid rows (the padded cost), and start w - c for every sparse
    window w (the window's last chunk: the most context it reads). The first replay of each case is discarded."""
    tpp = getattr(backend, "tpp", None)
    if tpp is None:
        logger.info("MK_PF_BENCH: skipped (no TP prefill attached)")
        return
    kv, align = tpp.kv, int(getattr(tpp, "start_align", 64))
    io = kv.extra["io"]
    src = torch.tensor(chat_prompt(tok, max(tpp.buckets) + 64), dtype=torch.int64)
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731
    windows = sorted(int(t) for t in (getattr(tpp, "sparse_ts", None) or []))
    res = []
    for c in sorted(int(x) for x in tpp.buckets):
        cases = [(0, c), (0, c // 2 + 2)]  # (half-full: last row c / 2 + 1 stays off every chip slice boundary)
        cases += [(w - c, c) for w in windows if w > c and (w - c) % align == 0 and w <= tpp.max_seq]
        for s, nv in cases:
            toks = torch.zeros(c, dtype=torch.int64)
            toks[:nv] = src[:nv]
            try:
                ts = []
                for i in range(n_rep + 1):
                    sync()
                    t0 = time.perf_counter()
                    backend.prefill_chunk(toks, kv_cache=kv, slot=0, chunk_start=s, n_valid=nv, logits_rows="none",
                                          io=io)  # fmt: skip
                    sync()
                    if i:
                        ts.append((time.perf_counter() - t0) * 1e3)
                ts.sort()
                med = ts[len(ts) // 2]
                res.append((c, s, nv, med))
                logger.info(f"MK_PF_BENCH: bucket {c} start {s} valid {nv}: median {med:.1f} ms (min {ts[0]:.1f}, max "
                            f"{ts[-1]:.1f}, n {len(ts)}) = {med * 1e3 / nv:.1f} us per valid token, {med * 1e3 / c:.1f} "
                            f"us per row")  # fmt: skip
            except Exception as e:  # noqa: BLE001  (one key failing must not hide the others)
                logger.warning(f"MK_PF_BENCH: bucket {c} start {s} valid {nv}: {type(e).__name__}: {e}")
    full0 = sorted((c, m) for c, s, nv, m in res if s == 0 and nv == c)
    if len(full0) >= 2:  # fixed + per-row least squares over the full chunks at position 0
        n_ = len(full0)
        mx = sum(c for c, _ in full0) / n_
        my = sum(m for _, m in full0) / n_
        sxx = sum((c - mx) ** 2 for c, _ in full0)
        r = sum((c - mx) * (m - my) for c, m in full0) / sxx if sxx else 0.0
        logger.info(f"MK_PF_BENCH fit (start 0, full chunks {[c for c, _ in full0]}): {my - r * mx:.1f} ms fixed + "
                    f"{r * 1e3:.1f} us per row")  # fmt: skip


def _prefix_e2e(gen, tok, mesh_device, source) -> None:
    """GLM53_MK_PREFIX=1: run_prefix on a serving-style cache (the plugin's pool: B x SEQ / 64 blocks + one per user,
    block 0 = vLLM's null block) warmed on that cache as the adapter does; B's greedy ids must equal B_cold's"""
    if B < 3:
        raise ValueError(f"GLM53_MK_PREFIX needs GLM53_MK_B >= 3 (slots A, B, B_cold), got {B}")
    kv = gen.allocate_kv_cache(B, SEQ, num_blocks=B * SEQ // 64 + B, null_block=0)
    entries = int(getattr(gen.backend, "snapshot_entries", 0))
    if not entries:
        raise ValueError("GLM53_MK_PREFIX needs the device snapshot pool (GLM53_PREFIX_DEVICE_ENTRIES > 0)")
    if PREFIX_SPILL or PREFIX_CUT:  # the host tier's export / import staging: before the warm-up's first capture
        assert entries >= 2, "GLM53_MK_PREFIX_SPILL / _CUT use pool entry 1"
        ensure = getattr(gen.backend, "ensure_state_export", None)
        assert callable(ensure) and ensure(kv), "GLM53_MK_PREFIX_SPILL / _CUT need the backend's KDA export staging"
    if PREFIX_CUT:
        _prefix_cut_e2e(gen, tok, mesh_device, kv, entries)
        if isinstance(source, TileCache) and not source.ready:
            source.complete()  # (as below)
        if isinstance(source, MkTileCacheSource) and source._added:
            source.save_manifest()
        return
    t0 = time.perf_counter()
    gen.warmup(kv, capture=True)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"generator warm-up on the serving cache {time.perf_counter() - t0:.1f} s")
    ids_a, ids_b = prefix_prompts(tok, PREFIX_LEN)
    n_sfx = len(ids_b) - PREFIX_LEN
    logger.info(f"MK_PREFIX: mesh {MESH} B {B} cache {SEQ}: A {len(ids_a)} / B {len(ids_b)} tokens sharing {PREFIX_LEN} "
                f"(pool entry 0 of {entries}), B's suffix {n_sfx}; prefill chunk {gen.backend.prefill_chunk_tokens}, "
                f"continuation {gen.backend.continuation_align}, in-trace state I/O {gen.backend.prefill_state_io}; "
                f"OSL {OSL}")  # fmt: skip
    r = run_prefix(gen, kv, ids_a, ids_b, PREFIX_LEN, OSL, lambda: ttnn.synchronize_device(mesh_device))
    ttnn.synchronize_device(mesh_device)
    c = gen.counters
    step_ms = r["decode_s"] / max(1, r["decode_steps"]) * 1e3
    same = r["ids_b"] == r["ids_cold"]
    diverge = next((i for i, (x, y) in enumerate(zip(r["ids_b"], r["ids_cold"])) if x != y), None)
    text = lambda v: tok.decode([t for t in v if 0 <= t < tok.vocab_size])  # noqa: E731
    logger.info(f"MK_PREFIX: TTFT A {r['ttft_a'] * 1e3:.0f} ms (cold, snapshot at {PREFIX_LEN}), B {r['ttft_b'] * 1e3:.0f} "
                f"ms (attach + {n_sfx} tokens), B_cold {r['ttft_cold'] * 1e3:.0f} ms ({len(ids_b)} tokens): "
                f"x{r['ttft_cold'] / max(r['ttft_b'], 1e-9):.1f}")  # fmt: skip
    logger.info(f"MK_PREFIX: decode {step_ms:.1f} ms/step = {1e3 / step_ms if step_ms else 0:.1f} tok/s/u "
                f"(B + B_cold, {r['decode_steps']} steps)")  # fmt: skip
    logger.info(f"MK_PREFIX: ids B == B_cold {same} (first divergence {diverge}; first tokens A {r['first_a']} B "
                f"{r['ids_b'][0]} B_cold {r['ids_cold'][0]}); B {r['ids_b'][:24]} B_cold {r['ids_cold'][:24]}")  # fmt: skip
    if PREFIX_SPILL:
        logger.info(f"MK_PREFIX_SPILL: entry 0 [0, {PREFIX_LEN}) exported in {r['export_s'] * 1e3:.0f} ms "
                    f"({r['blob_bytes'] / 2**20:.1f} MiB), entry 0 clobbered, imported into entry 1 in "
                    f"{r['import_s'] * 1e3:.0f} ms; B attached entry 1: ids B == B_cold {same}")  # fmt: skip
    logger.info(f"MK_PREFIX_TEXT B: {text(r['ids_b'])!r}")
    import hashlib as _hl

    logger.info(f"MK_PREFIX_ALL_IDS: sha256 {_hl.sha256(repr(list(r['ids_b'])).encode()).hexdigest()[:16]} "
                f"(B, {len(r['ids_b'])} ids; suffix {n_sfx} tokens)")  # fmt: skip
    if not same:
        logger.info(f"MK_PREFIX_TEXT B_cold: {text(r['ids_cold'])!r}")
    logger.info(f"MK_PREFIX counters: prefix_attaches {c['prefix_attaches']} prefix_snapshots {c['prefix_snapshots']} "
                f"snapshot_copies {c['snapshot_copies']}; {gen.counters_report()}")  # fmt: skip
    assert same, f"B attached at {PREFIX_LEN} != B_cold from token {diverge}: {r['ids_b'][:12]} vs {r['ids_cold'][:12]}"
    assert c["prefix_attaches"] == 1 and c["prefix_snapshots"] >= 1, (c["prefix_attaches"], c["prefix_snapshots"])
    if isinstance(source, TileCache) and not source.ready:
        source.complete()  # the e2e passed on the tiles it dumped: READ mode from the next run
    if isinstance(source, MkTileCacheSource) and source._added:
        source.save_manifest()
        logger.info(f"MkTileCacheSource: {source._added} tensors added to the manifest")


def _prefix_cut_e2e(gen, tok, mesh_device, kv, entries: int) -> None:
    """GLM53_MK_PREFIX_CUT: run_prefix_cut on the serving-style cache; gates: the in-pass snapshot == a prefill ended at
    P (every value of every exported tensor; the bit-level result logged), B attached == B_ref (greedy ids); B vs
    B_cold (another chunk geometry past PREFIX_LEN) is logged only"""
    if B < 4 or not getattr(gen.backend, "kda_checkpoint_in_replay", False):
        raise ValueError(
            f"GLM53_MK_PREFIX_CUT needs GLM53_MK_B >= 4 (got {B}) and GLM53_PF_KDA_SNAPSHOT=1 (the TP prefill)"
        )
    if os.environ.get("GLM53_STACK_PREFIX_CUT", "0") != "1":  # (before the warm-up: the TP prefill reads it at build)
        raise ValueError("GLM53_MK_PREFIX_CUT needs GLM53_STACK_PREFIX_CUT=1 (the TP prefill's DSA rings at the cut)")
    t0 = time.perf_counter()
    gen.warmup(kv, capture=True)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"generator warm-up on the serving cache {time.perf_counter() - t0:.1f} s")
    tpp = getattr(gen.backend, "tpp", None)
    assert tpp is None or not tpp.has_dsa() or tpp.ring_cut, "sparse_dsa layers without their ring cut scratches"
    ids_a, ids_b = prefix_prompts(tok, PREFIX_LEN)
    P = PREFIX_LEN + PREFIX_CUT
    logger.info(f"MK_PREFIX_CUT: mesh {MESH} B {B} cache {SEQ}: A {len(ids_a)} / B {len(ids_b)} tokens, A's tail pass "
                f"[{PREFIX_LEN}, {len(ids_a)}) snapshots at P {P} (pool entry 0 of {entries}); B_ref = [0, P) -> entry 1, "
                f"B attaches entry 0; B's suffix {len(ids_b) - P}; OSL {OSL}")  # fmt: skip
    r = run_prefix_cut(gen, kv, ids_a, ids_b, PREFIX_LEN, PREFIX_CUT, OSL, lambda: ttnn.synchronize_device(mesh_device))
    ttnn.synchronize_device(mesh_device)
    c = gen.counters
    same = r["ids_b"] == r["ids_ref"]
    diverge = next((i for i, (x, y) in enumerate(zip(r["ids_b"], r["ids_ref"])) if x != y), None)
    cold = next((i for i, (x, y) in enumerate(zip(r["ids_b"], r["ids_cold"])) if x != y), None)
    step_ms = r["decode_s"] / max(1, r["decode_steps"]) * 1e3
    logger.info(f"MK_PREFIX_CUT: entry at P (in-pass) == entry at P (a prefill ended at P): values "
                f"{not r['entry_diff']}, bits {not r['entry_bits']} ({r['blob_bytes'] / 2**20:.1f} MiB exported in "
                f"{r['export_s'] * 1e3:.0f} ms; differing values {r['entry_diff']}, bits {r['entry_bits']})")  # fmt: skip
    if r["entry_bits"]:  # which elements: (path, differing, elements, first differing index), bit-level
        logger.info(f"MK_PREFIX_CUT: differing tensors (path, differing elements, elements, first index): "
                    f"{r['entry_detail']}")  # fmt: skip
    logger.info(f"MK_PREFIX_CUT: TTFT A {r['ttft_a'] * 1e3:.0f} ms, B {r['ttft_b'] * 1e3:.0f} ms (attach at {P}), B_ref "
                f"{r['ttft_ref'] * 1e3:.0f} ms (continuation at {P}), B_cold {r['ttft_cold'] * 1e3:.0f} ms; decode "
                f"{step_ms:.1f} ms/step (3 users)")  # fmt: skip
    logger.info(f"MK_PREFIX_CUT: ids B == B_ref {same} (first divergence {diverge}); B vs B_cold (other geometry, not "
                f"gated): first divergence {cold}; B {r['ids_b'][:24]} B_ref {r['ids_ref'][:24]}")  # fmt: skip
    import hashlib as _hl

    logger.info(f"MK_PREFIX_ALL_IDS: sha256 {_hl.sha256(repr(list(r['ids_b'])).encode()).hexdigest()[:16]} "
                f"(B attached at the in-pass snapshot {P}, {len(r['ids_b'])} ids)")  # fmt: skip
    logger.info(f"MK_PREFIX_CUT counters: prefix_cut_snapshots {c.get('prefix_cut_snapshots')} kda_snapshot_chunks "
                f"{c.get('kda_snapshot_chunks')} prefix_attaches {c.get('prefix_attaches')}; {gen.counters_report()}")  # fmt: skip
    assert not r["entry_diff"], f"the in-pass snapshot at {P} differs from a prefill ended there: {r['entry_diff']}"
    assert (
        same
    ), f"B attached at the in-pass {P} != B_ref from token {diverge}: {r['ids_b'][:12]} vs {r['ids_ref'][:12]}"
    assert c.get("prefix_cut_snapshots") == 1 and c.get("prefix_attaches") == 1, (
        c.get("prefix_cut_snapshots"), c.get("prefix_attaches"))  # fmt: skip
