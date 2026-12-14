# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill stack on a golden's prompt, its caches scored against the golden with the producer's KV check (#68944).

The stack is the one the serving form builds (tt/prefill_bridge.py PrefillBridge, the tp32 layout, eager, one user
slot), its MoE layers on the shared routed-expert files (fused/moe/shared.py SharedLayers, HY4_SHARED_STREAMS). The
golden's prompt (its metadata's ``token_ids``) is prefilled from position 0 in passes of 4,096 tokens, both caches are
read back (PrefillBridge.read_host: de-striped, the packed rows unpacked) and every layer is scored as the producer's
read-back does it (models/demos/common/prefill/runners/prefill_producer.py ``_read_slot_kv_and_check_pcc_mla``):

  * KVPE, both halves (utils/test_utils.py ``cache_half_pccs``): nope = the 512-wide latent, pe = k_pe, compared
    directly (the golden's pe is roped interleaved, as the device writes it: Hy4Adapter.kv_pe_interleave False);
  * index keys of every full-indexer layer: the device's rows times the normalized Hadamard matrix against the golden's
    ``indexer_k_layer_L`` (device frame ``[rope 64 interleaved | nope 64]``), ``comp_pcc``;

plus what the producer does not have:

  * the device's top-2,048 picks of every full-indexer layer against the golden's ``dsa_topk_indices_layer_L``: the
    mean fraction of each row's golden set the device also picked, over rows >= index_topk (below that both pick every
    causal key; test_hy4_attention.py ``_topk_agreement``) and over the last 512 rows; the picks are captured from
    ttMLA2DTP.forward of each full layer that is not kv-only (``HY4_KV_LAST_FULL=1`` builds the last layer whole, so
    its picks are scored too).

Thresholds: the producer's gate, PCC >= 0.99 per layer and half (#65918 / #65919 "Done when"; HY4_KV_THRESHOLD).
With HY4_KV_RECORD_ONLY=1 nothing is asserted (a depth curve is recorded). The golden's checkpoint stamp must name the
checkpoint of the run (models/experimental/hy4_preview/checkpoint.py checkpoint(): $HY4_HF_MODEL, else
$PREFILL_HF_MODEL), so a preview golden is never scored against Hy4 weights.

Env: HY4_KV_GOLDEN (the golden dir; required), HY4_KV_LAYERS (6), HY4_KV_TOKENS (prefill only the first N tokens of the
prompt; default all), HY4_KV_MAX_SEQ (default: the prompt rounded up to 8,192), HY4_PDM_SHARED (layers on the shared
expert files; default every MoE layer 1 .. L - 1; "none": none), HY4_KV_THRESHOLD, HY4_KV_RECORD_ONLY,
HY4_KV_LAST_FULL, HY4_KV_REPORT (JSON path for the per-layer table), HY4_KV_DUMP (dir: the device's per-layer rows and
picks as .pt, for later analysis). Debug, off by default: HY4_ROW_TAP (dir) with HY4_ROW_TAP_ROWS ("341,1732,...") and
HY4_ROW_TAP_LAYERS ("0,16-51") saves those rows at every sublayer boundary of those layers (row_tap.py; the pass is
eager here). HY4_KV_FINAL (a .pt path; needs HY4_KV_LAST_FULL=1): the stack's final hidden state of the prompt's last row
(PrefillBridge keep_final_hidden / final_hidden: hc_head and the final norm, DFly2's hand-off, #68939) is saved there,
and with HY4_KV_FINAL_PROMPTS (decode golden .pt files, comma-separated) each golden's prompt is then prefilled from
position 0 into the same slot (after the caches were read) and its last row's final hidden state saved too. Debug, off
by default: HY4_KV_FINAL_DUMP (dir; prompts of <= 4,096 tokens) also saves each such prompt's per-layer KV rows and
full-indexer picks as <dir>/<golden stem>/{kvpe,picks}_layer{L}.pt (DFly2 reads layers 61..77) and, with
HY4_KV_FINAL_TAP_LAYERS ("0-77"), a row tap of its last row at those layers in <dir>/<golden stem>/tap. Lines
start with HY4_KVCHECK. Board only.

Image prompts (#68940): HY4_KV_IMAGE names an image golden (``hy4-golden/image/<kind>``: ``prompt.safetensors``,
``vision.safetensors``) whose prompt is HY4_KV_GOLDEN's (``<kind>/prefill``). Its image pads' rows are replaced by the
adapter's rows (the golden's ``image_embeds``, or with HY4_KV_IMAGE_VIT=1 the host ViT + adapter run here on the
golden's pixels), every chunk holding one is uploaded as layer-0 rows (``prefill_chunk(input_is_embedded=True)``),
and the rope table takes the prompt's 3-axis positions (``set_rope_positions``; tt/hy4/image_input.py). Without
HY4_KV_IMAGE nothing of this runs: a text prompt takes the ids path and the build's rope table.

Traced (#68940; debug, off by default): HY4_KV_TRACE=1 builds the stack in trace mode and runs every pass as a replay of
the one capture (no picks, no row tap, no final state); HY4_KV_TRACE_ROWS=1 builds it with the capture's rows variant
(PrefillBridge trace_rows), which an image prompt needs. HY4_KV_ROPE_WINDOWS=1: an image prompt's rope table is written
only in the chunk windows its passes read (``ImagePrompt.rope_windows``), checked against a whole-table write by reading
the table back, and put back after. HY4_KV_TRACE_REPS (0): the last pass replayed that many times more, timed, as is
and (image) through the ids variant. HY4_KV_ROPE_TIME_SEQ (0; e.g. 131072): the rope table's whole and window writes
timed on a table of that many positions. HY4_KV_THEN_TEXT (a text golden dir) with HY4_KV_THEN_TEXT_DUMP (dir): then
that golden's prompt is prefilled from 0 into the same slot (rope table put back first) and its KV rows dumped there.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests.row_tap import RowTap
from models.experimental.hy4_preview.tt import prefill_bridge as pb

GOLDEN = os.environ.get("HY4_KV_GOLDEN", "")
LAYERS = int(os.environ.get("HY4_KV_LAYERS", "6"))
THRESHOLD = float(os.environ.get("HY4_KV_THRESHOLD", "0.99"))
RECORD_ONLY = os.environ.get("HY4_KV_RECORD_ONLY", "0") == "1"
LAST_FULL = os.environ.get("HY4_KV_LAST_FULL", "0") == "1"
IMAGE = os.environ.get("HY4_KV_IMAGE", "")
IMAGE_VIT = os.environ.get("HY4_KV_IMAGE_VIT", "0") == "1"
FINAL = os.environ.get("HY4_KV_FINAL", "")
FINAL_PROMPTS = [v for v in os.environ.get("HY4_KV_FINAL_PROMPTS", "").split(",") if v]
TRACE = os.environ.get("HY4_KV_TRACE", "0") == "1"
TRACE_ROWS = os.environ.get("HY4_KV_TRACE_ROWS", "0") == "1"
ROPE_WINDOWS = os.environ.get("HY4_KV_ROPE_WINDOWS", "0") == "1"
TRACE_REPS = int(os.environ.get("HY4_KV_TRACE_REPS", "0"))
ROPE_TIME_SEQ = int(os.environ.get("HY4_KV_ROPE_TIME_SEQ", "0"))
THEN_TEXT = os.environ.get("HY4_KV_THEN_TEXT", "")
TAIL_ROWS = 512

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def golden_metadata(golden: Path) -> dict:
    meta = json.loads((golden / "metadata.json").read_text())
    frames = meta.get("frames") or {}
    assert (frames.get("kvpe") or {}).get("pe_rope") == "interleaved", f"{golden}: KVPE pe not declared interleaved"
    ik = frames.get("index_k") or {}
    assert ik.get("frame") == "device" and ik.get("hadamard") is False, f"{golden}: index keys not in the device frame"
    return meta


def run_checkpoint():
    """The run's checkpoint (checkpoint.py CheckpointInfo): $HY4_HF_MODEL, else the stack's $PREFILL_HF_MODEL."""
    from models.experimental.hy4_preview.checkpoint import checkpoint

    root = os.environ.get("HY4_HF_MODEL") or os.environ.get("PREFILL_HF_MODEL")
    assert root, "the run names no checkpoint (HY4_HF_MODEL / PREFILL_HF_MODEL)"
    return checkpoint(root)


def check_golden_checkpoint(meta: dict, ck) -> dict:
    """The golden's checkpoint stamp (reference/hy4 Hy4Checkpoint.stamp: repo_id, revision) against the run's
    checkpoint ``ck`` (checkpoint.CheckpointInfo: name, revision): one checkpoint for both. The FP8 release is the
    same model (its repo_id carries "-FP8"); the revisions are compared when both are known."""
    have = ((meta.get("stamp") or {}).get("checkpoint")) or {}
    repo = str(have.get("repo_id") or "").removesuffix("-FP8")
    diff = {"name": (repo, ck.name)} if repo != ck.name else {}
    if have.get("revision") and ck.revision and have["revision"] != ck.revision:
        diff["revision"] = (have["revision"], ck.revision)
    assert not diff, f"the golden is of another checkpoint than the run's, (golden, run): {diff}"
    ref = (meta.get("stamp") or {}).get("reference") or {}
    return {"golden_checkpoint": have, "golden_reference": ref, "run_checkpoint": ck.stamp()}


def load_image_prompt(image_dir: Path, ids: list, meta: dict):
    """The image golden's prompt as an ``ImagePrompt`` (tt/hy4/image_input.py), its positions computed here and
    checked against the golden's; ``ids`` must be its ids."""
    from safetensors.torch import load_file

    from models.demos.deepseek_v3_d_p.tt.hy4.image_input import ImagePrompt

    prompt, vis = load_file(str(image_dir / "prompt.safetensors")), load_file(str(image_dir / "vision.safetensors"))
    assert prompt["input_ids"].tolist() == ids, f"{image_dir}: not the prompt of HY4_KV_GOLDEN"
    grid = [int(v) for v in vis["grid_thw"]]
    if IMAGE_VIT:
        from models.demos.deepseek_v3_d_p.reference.hy4 import vision as V
        from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint

        w = V.vit_weights(Hy4Checkpoint(os.environ.get("HY4_HF_MODEL") or os.environ["PREFILL_HF_MODEL"]))
        image = ImagePrompt.from_pixels(ids, [vis["pixel_values"]], [grid], w)
        d = (image.image_rows - vis["image_embeds"]).norm() / vis["image_embeds"].norm()
        logger.info(f"HY4_KVCHECK image rows from the host ViT: rel diff vs the golden's image_embeds {float(d):.2e}")
    else:
        image = ImagePrompt.from_rows(ids, [grid], vis["image_embeds"])
    assert torch.equal(image.position_ids, prompt["position_ids"]), "3-axis positions differ from the golden's"
    assert image.rope_delta == int(prompt["rope_delta"]) == int(meta.get("rope_delta", image.rope_delta))
    assert torch.equal(image.image_mask.to(torch.int32), prompt["mm_token_type_ids"])
    return image


def golden_rows(golden: Path, kind: str, layer: int, n: int) -> torch.Tensor:
    from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import (
        _load_golden_index_k,
        _load_golden_kv_post,
        _load_sharded_rows,
    )

    if kind == "kvpe":
        return _load_golden_kv_post(golden, layer, n)
    if kind == "index":
        return _load_golden_index_k(golden, layer, n)
    key = f"dsa_topk_indices_layer_{layer}"
    return _load_sharded_rows(golden / "dsa" / key, key, 0, n).to(torch.int64)


def picks_to_host(indices, mesh_device, seq_len: int) -> torch.Tensor:
    """ttMLA2DTP's top-k ``[1, 1, S / (sp * tp), k]`` uint32 per chip (query rows SP-major: chip (s, t) holds block
    s * tp + t) -> ``[S, k]`` int64 positions, -1 = none (test_hy4_attention.py ``device_indices_to_host``, SP axis 0).
    """
    rows, cols = tuple(mesh_device.shape)
    shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(indices)]
    blocks = [None] * (rows * cols)
    for i, t in enumerate(shards):
        r, c = divmod(i, cols)
        blocks[r * cols + c] = t.reshape(-1, t.shape[-1])
    idx = torch.cat(blocks).to(torch.int64) & 0xFFFFFFFF
    return torch.where(idx >= seq_len, torch.full_like(idx, -1), idx)


def topk_agreement(dev: torch.Tensor, gold: torch.Tensor, start: int) -> list:
    """Per row r >= start: |golden set & device set| / |golden set| (-1 entries ignored)."""
    out = []
    for r in range(start, dev.shape[0]):
        g = gold[r][gold[r] >= 0]
        d = dev[r][dev[r] >= 0]
        out.append(float(torch.isin(g, d).sum()) / max(1, g.numel()))
    return out


def parse_layers(spec: str) -> set:
    """ "0,16-51" -> {0, 16, ..., 51}."""
    out = set()
    for part in (p for p in spec.split(",") if p):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def rope_readback(model, mesh_device) -> dict:
    """The model's whole-cache rope table as the chips hold it: cos / sin of the TP column 0 chips, SP chips in order
    (each its local rows), concatenated on the rows."""
    cols = tuple(mesh_device.shape)[1]
    out = {}
    for name in ("cos_matrix", "sin_matrix"):
        shards = ttnn.get_device_tensors(model.indexed_rope[name])
        out[name] = torch.cat([ttnn.to_torch(shards[r * cols]) for r in range(len(shards) // cols)], dim=2)
    return out


def window_rows(model, sp: int, windows) -> torch.Tensor:
    """Row mask of :func:`rope_readback`'s tables: the local rows of chunk windows ``windows`` on every SP chip."""
    a = model._indexed_rope_args
    local = model.rope_table_rows // sp
    cl = a["chunk_size_global"] // sp
    mask = torch.zeros(local * sp, dtype=torch.bool)
    for c in range(sp):
        for w in windows:
            mask[c * local + w * cl : c * local + (w + 1) * cl] = True
    return mask


def tables_equal(a: dict, b: dict, rows=None) -> bool:
    return all(
        torch.equal(
            (a[k] if rows is None else a[k][..., rows, :]).view(torch.int16),
            (b[k] if rows is None else b[k][..., rows, :]).view(torch.int16),
        )
        for k in ("cos_matrix", "sin_matrix")
    )


def rope_write_timing(model, mesh_device, image, seq: int) -> dict:
    """The whole-table and the window write of an image prompt's rope table, timed on a scratch table of ``seq``
    cache positions (+ one chunk of tail slack, as the stack's) with the model's RotarySetup: the host's table
    (computed once a write) and the upload + device write, each after a device sync, 3 times."""
    from models.demos.deepseek_v3_d_p.tt.mla.rope import indexed_cos_sin_host, indexed_cos_sin_windows_host

    rs, a = model.rope_setup, dict(model._indexed_rope_args)
    a["cache_seq_len_global"] = seq
    rows = seq + (a["chunk_size_global"] if a["tail_slack"] else 0)
    shard = [None, None]
    shard[rs.sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=shard, mesh_shape=mesh_device.shape)
    zeros = torch.zeros(1, 1, rows, rs.hf_config.qk_rope_head_dim)
    table = {
        k: ttnn.from_torch(zeros, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=mapper)
        for k in ("cos_matrix", "sin_matrix")
    }
    positions = image.rope_positions(rows)
    windows = image.rope_windows(a["chunk_size_global"])
    out = {"seq": seq, "table_rows": rows, "windows": windows, "whole": [], "window": []}
    for _ in range(3):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        host = indexed_cos_sin_host(rs.hf_config, rs.sp_factor, positions=positions, **a)
        t1 = time.perf_counter()
        for k, h in zip(("cos_matrix", "sin_matrix"), host):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=mapper), table[k]
            )
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        out["whole"].append(
            {"host_ms": 1e3 * (t1 - t0), "upload_write_ms": 1e3 * (t2 - t1), "bytes": 2 * rows * zeros.shape[-1] * 2}
        )
        t0 = time.perf_counter()
        blocks = indexed_cos_sin_windows_host(rs.hf_config, windows=windows, positions=positions, **a)
        t1 = time.perf_counter()
        for w, block in zip(windows, blocks):
            for k, h in zip(("cos_matrix", "sin_matrix"), block):
                src = ttnn.from_torch(
                    h, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=mapper
                )
                ttnn.fill_cache(table[k], src, 0, update_idx=w * (a["chunk_size_global"] // rs.sp_factor))
                ttnn.deallocate(src)
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        out["window"].append(
            {
                "host_ms": 1e3 * (t1 - t0),
                "upload_write_ms": 1e3 * (t2 - t1),
                "bytes": 2 * len(windows) * a["chunk_size_global"] * zeros.shape[-1] * 2,
            }
        )
    for k in table:
        ttnn.deallocate(table[k])
    return out


class PickCapture:
    """Wraps ttMLA2DTP.forward: every full-indexer layer that runs its own indexer (not kv-only) returns its top-k as
    well, which is copied to the host here and dropped; the caller gets what it asked for."""

    def __init__(self, mesh_device, seq_len: int, start: int):
        self.mesh_device, self.seq_len, self.start = mesh_device, seq_len, start
        self.picks = {}

    def __enter__(self):
        from models.demos.deepseek_v3_d_p.tt.mla.mla_2d import ttMLA2DTP

        self.cls, self.orig = ttMLA2DTP, ttMLA2DTP.forward
        cap = self

        def forward(mla, *args, **kwargs):
            own = (
                kwargs.get("indexer_indices") is None
                and not (mla.kv_only or kwargs.get("force_kv_only", False))
                and not mla._indexer_reuse
            )
            if not own:
                return cap.orig(mla, *args, **kwargs)
            want = kwargs.get("return_indexer_indices", False)
            kwargs["return_indexer_indices"] = True
            result = cap.orig(mla, *args, **kwargs)
            *rest, indices = result
            host = picks_to_host(indices, cap.mesh_device, cap.seq_len)
            cap.picks.setdefault(int(mla.layer_idx), []).append((cap.start, host))
            if want:
                return result
            return rest[0] if len(rest) == 1 else tuple(rest)

        ttMLA2DTP.forward = forward
        return self

    def __exit__(self, *exc):
        self.cls.forward = self.orig
        return False


@galaxy
@pytest.mark.timeout(0)
def test_prefill_golden_kv(mesh_device):
    if is_mock():
        pytest.skip("the prefill stack does not run on the mock")
    if not GOLDEN or not (Path(GOLDEN) / "metadata.json").is_file():
        pytest.skip("HY4_KV_GOLDEN names no golden")
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import normalized_hadamard_matrix
    from models.demos.deepseek_v3_d_p.utils.test_utils import cache_half_pccs
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    golden = Path(GOLDEN)
    meta = golden_metadata(golden)
    ck = run_checkpoint()
    stamps = check_golden_checkpoint(meta, ck)
    ids = [int(t) for t in meta["token_ids"]]
    n = int(os.environ.get("HY4_KV_TOKENS", str(len(ids))))
    ids = ids[:n]
    max_seq = int(os.environ.get("HY4_KV_MAX_SEQ", str(-(-n // (2 * pb.CHUNK)) * 2 * pb.CHUNK)))
    topk = int(meta["index_topk"])
    shared_env = os.environ.get("HY4_PDM_SHARED", "")
    shared_layers = (
        [] if shared_env == "none" else ([int(v) for v in shared_env.split(",") if v] or list(range(1, LAYERS)))
    )
    eps = float(ck.latent_eps)  # (PrefillBridge.build asserts the stack runs at it)
    label = (
        f"[{LAYERS} layers, {n} tokens of {golden}, max_seq {max_seq}, shared {len(shared_layers)} layers, "
        f"low-rank eps {eps:g}]"
    )
    logger.info(f"HY4_KVCHECK {label} run checkpoint {stamps['run_checkpoint']}")
    logger.info(f"HY4_KVCHECK code {Path(__file__).resolve()} ttnn {Path(ttnn.__file__).resolve()}")
    image = embed_rows = None
    if TRACE:
        assert not (FINAL or os.environ.get("HY4_ROW_TAP")), "HY4_KV_TRACE: no final state, no row tap (eager only)"
        assert not IMAGE or TRACE_ROWS, "HY4_KV_TRACE with HY4_KV_IMAGE needs HY4_KV_TRACE_ROWS=1"
    if IMAGE:
        # the decode prompts are text: they would need the build's rope table back, which the image prompt rewrites
        assert not FINAL_PROMPTS, "HY4_KV_FINAL_PROMPTS do not run after an image prompt (HY4_KV_IMAGE)"
        from models.demos.deepseek_v3_d_p.tt.hy4.image_input import EmbeddingRows

        image = load_image_prompt(Path(IMAGE), ids, meta)
        embed_rows = EmbeddingRows(os.environ.get("HY4_HF_MODEL") or os.environ["PREFILL_HF_MODEL"])
        logger.info(
            f"HY4_KVCHECK image prompt {IMAGE}: {int(image.image_mask.sum())} image rows "
            f"{'(host ViT)' if IMAGE_VIT else '(golden image_embeds)'}, rope delta {image.rope_delta}"
        )
    # debug (off unless HY4_ROW_TAP is set): a few rows at every sublayer boundary of some layers (row_tap.py)
    tap_dir = os.environ.get("HY4_ROW_TAP", "")
    tap_rows = [int(v) for v in os.environ.get("HY4_ROW_TAP_ROWS", "").split(",") if v]
    tap_layers = parse_layers(os.environ.get("HY4_ROW_TAP_LAYERS", ""))
    if tap_dir:
        logger.info(f"HY4_KVCHECK row tap: rows {tap_rows} layers {sorted(tap_layers)} -> {tap_dir}")
    t_all = time.perf_counter()
    shared = None
    if shared_layers:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        t0 = time.perf_counter()
        shared = SharedLayers(mesh_device, shared_layers)
        shared.register()
        logger.info(
            f"HY4_KVCHECK shared experts of {len(shared_layers)} layers loaded in {time.perf_counter() - t0:.0f} s"
        )
    bridge = pb.PrefillBridge(
        mesh_device,
        num_layers=LAYERS,
        num_users=1,
        max_seq_len=max_seq,
        layout="tp32",
        kv_only_last_layer=not LAST_FULL,
        keep_final_hidden=bool(FINAL),
        use_trace=TRACE,
        trace_rows=TRACE and TRACE_ROWS,
    )
    finals = {}
    report = {"label": label, "golden": str(golden), "layers": [], **stamps, "low_rank_norm_eps": eps}
    if image is not None:
        report["image"] = {"dir": IMAGE, "host_vit": IMAGE_VIT, "rope_delta": image.rope_delta}
    try:
        t0 = time.perf_counter()
        bridge.build()
        report["build_s"] = time.perf_counter() - t0
        logger.info(f"HY4_KVCHECK built in {report['build_s']:.0f} s; DRAM a chip {pb.dram(mesh_device)}")
        rt, model = bridge.runtime, bridge.runtime.model
        sp = rt.config.sp_factor
        if TRACE:
            t0 = time.perf_counter()
            bridge.capture()
            report["capture_s"] = time.perf_counter() - t0
            c = rt._controller
            logger.info(
                f"HY4_KVCHECK captured in {report['capture_s']:.0f} s: {c.num_segments} segments, "
                f"{c.trace_bytes() / 2**20:.2f} MB a chip; rows variant {'on' if rt._trace_rows is not None else 'off'}"
            )
        build_table = None
        if image is not None:
            rows = model.rope_table_rows
            positions = image.rope_positions(rows)
            if ROPE_WINDOWS:
                windows = image.rope_windows(pb.CHUNK)
                build_table = rope_readback(model, mesh_device)
                t0 = time.perf_counter()
                rt.set_rope_positions(positions)
                ttnn.synchronize_device(mesh_device)
                t_whole = time.perf_counter() - t0
                whole = rope_readback(model, mesh_device)
                rt.set_rope_positions(None)
                ttnn.synchronize_device(mesh_device)
                back = tables_equal(rope_readback(model, mesh_device), build_table)
                t0 = time.perf_counter()
                rt.set_rope_positions(positions, windows=windows)
                ttnn.synchronize_device(mesh_device)
                t_win = time.perf_counter() - t0
                got, inside = rope_readback(model, mesh_device), window_rows(model, sp, windows)
                check = {
                    "windows": windows,
                    "whole_write_s": t_whole,
                    "window_write_s": t_win,
                    "whole_then_restore_equals_build": back,
                    "windows_equal_whole_write": tables_equal(got, whole, inside),
                    "outside_equal_build": tables_equal(got, build_table, ~inside),
                    "whole_write_changed_outside": not tables_equal(whole, build_table, ~inside),
                }
                report["rope_windows"] = check
                logger.info(f"HY4_KVCHECK rope table ({rows} rows) written in windows {windows} only: {check}")
                assert back and check["windows_equal_whole_write"] and check["outside_equal_build"], check
            else:
                rt.set_rope_positions(positions)
                logger.info(f"HY4_KVCHECK rope table ({rows} rows) rewritten with the prompt's 3-axis positions")

        def chunk_input(p_ids, p_image, start, end):
            chunk = p_ids[start:end] + [pb.PAD_ID] * (pb.CHUNK - (end - start))
            if p_image is not None and p_image.has_image_rows(start, end):
                rows = p_image.chunk_rows(start, end, embed_rows, pb.CHUNK, pad_id=pb.PAD_ID)
                return rt.make_chunk_input_embedded(rows, chunk_start=start), {"input_is_embedded": True}
            return rt.make_chunk_input(chunk), {}

        def run_pass(tt_in, start, end, extra):
            """One pass; with TRACE a replay (the chunk's metadata record staged). Returns its seconds."""
            md = rt._meta_words_dev((0, start, end)) if TRACE else None
            ttnn.synchronize_device(mesh_device)
            t = time.perf_counter()
            rt.prefill_chunk(
                tt_in,
                bridge.kv_caches,
                slot_id=0,
                actual_start=start,
                actual_end=end,
                **({"metadata_msg": md} if TRACE else {}),
                **extra,
            )
            ttnn.synchronize_device(mesh_device)
            t = time.perf_counter() - t
            if md is not None:
                ttnn.deallocate(md)
            return t

        # the prompt in passes of 4,096 from position 0, each pass's picks captured (eager)
        t0 = time.perf_counter()
        picks, pass_s = {}, []
        with bridge.ccl():
            for start in range(0, n, pb.CHUNK):
                end = min(start + pb.CHUNK, n)
                here = [r - start for r in tap_rows if start <= r < end]
                tap = (
                    RowTap(mesh_device, here, tap_layers, tap_dir, start=start) if (tap_dir and here) else nullcontext()
                )
                tt_in, extra = chunk_input(ids, image, start, end)
                if extra:
                    logger.info(f"HY4_KVCHECK chunk at {start}: layer-0 rows from the host (image rows)")
                with nullcontext() if TRACE else PickCapture(mesh_device, end, start) as cap, tap:
                    pass_s.append(run_pass(tt_in, start, end, extra))
                for layer, got in cap.picks.items() if cap is not None else ():
                    picks.setdefault(layer, []).extend(got)
                if FINAL and end == n:
                    finals[golden.name] = {**bridge.final_hidden(n - 1 - start), "position": n - 1, "tokens": n}
        report["prefill_s"] = time.perf_counter() - t0
        report["pass_s"] = pass_s
        bridge.lengths[0] = n
        t0 = time.perf_counter()
        host = bridge.read_host()
        report["read_s"] = time.perf_counter() - t0
        logger.info(
            f"HY4_KVCHECK prefilled {n} tokens in {report['prefill_s']:.1f} s "
            f"({'traced' if TRACE else 'eager, picks to host included'}; passes "
            f"{', '.join(f'{1e3 * v:.1f}' for v in pass_s)} ms); caches read in {report['read_s']:.1f} s"
        )
        if TRACE and TRACE_REPS:
            # the last pass again (it writes the rows it wrote), as it ran and through the ids variant
            start = (n - 1) // pb.CHUNK * pb.CHUNK
            timing = {}
            with bridge.ccl():
                for how in ("as_run", "ids") if image is not None else ("as_run",):
                    got = []
                    for _ in range(TRACE_REPS):
                        if how == "ids":
                            chunk = ids[start:n] + [pb.PAD_ID] * (pb.CHUNK - (n - start))
                            tt_in, extra = rt.make_chunk_input(chunk), {}
                        else:
                            tt_in, extra = chunk_input(ids, image, start, n)
                        got.append(run_pass(tt_in, start, n, extra))
                    timing[how] = {"min_ms": 1e3 * min(got), "median_ms": 1e3 * statistics.median(got)}
                    timing[how]["variant"] = "rows" if (how == "as_run" and image is not None) else "ids"
            report["pass_timing"] = timing
            logger.info(f"HY4_KVCHECK traced pass [{start}, {n}) x {TRACE_REPS}: {timing}")
        if ROPE_TIME_SEQ and image is not None:
            report["rope_write_timing"] = rope_write_timing(model, mesh_device, image, ROPE_TIME_SEQ)
            logger.info(f"HY4_KVCHECK rope write timing: {report['rope_write_timing']}")
        if THEN_TEXT:
            # the rope table put back (only the windows written), then a text prompt from 0 into the same slot
            rt.set_rope_positions(None)
            ttnn.synchronize_device(mesh_device)
            if build_table is not None:
                restored = tables_equal(rope_readback(model, mesh_device), build_table)
                report["rope_restored_equals_build"] = restored
                logger.info(f"HY4_KVCHECK rope table put back: equal to the build's {restored}")
                assert restored
            t_meta = golden_metadata(Path(THEN_TEXT))
            t_ids = [int(t) for t in t_meta["token_ids"]]
            assert len(t_ids) <= max_seq, (len(t_ids), max_seq)
            t_s = []
            with bridge.ccl():
                for start in range(0, len(t_ids), pb.CHUNK):
                    end = min(start + pb.CHUNK, len(t_ids))
                    tt_in, extra = chunk_input(t_ids, None, start, end)
                    t_s.append(run_pass(tt_in, start, end, extra))
            t_host = bridge.read_host()
            t_dump = Path(os.environ["HY4_KV_THEN_TEXT_DUMP"])
            t_dump.mkdir(parents=True, exist_ok=True)
            for layer in range(LAYERS):
                torch.save(t_host.latent(0, layer, len(t_ids)).to(torch.bfloat16), t_dump / f"kvpe_layer{layer}.pt")
            report["then_text"] = {"golden": THEN_TEXT, "tokens": len(t_ids), "pass_s": t_s, "dump": str(t_dump)}
            logger.info(f"HY4_KVCHECK then text {THEN_TEXT}: {len(t_ids)} tokens, KV rows -> {t_dump}")
        for path in FINAL_PROMPTS:
            g = torch.load(path, map_location="cpu", weights_only=False)
            check_golden_checkpoint(g["meta"])
            p_ids = [int(t) for t in g["input_ids"][: int(g["meta"]["prompt_len"])]]
            t0 = time.perf_counter()
            final_dump = os.environ.get("HY4_KV_FINAL_DUMP", "")
            if final_dump:  # debug: the prompt's KV rows, picks and a row tap of its last row (one chunk)
                assert len(p_ids) <= pb.CHUNK, "HY4_KV_FINAL_DUMP takes prompts of one chunk"
                pdir = Path(final_dump) / Path(path).stem
                pdir.mkdir(parents=True, exist_ok=True)
                p_layers = parse_layers(os.environ.get("HY4_KV_FINAL_TAP_LAYERS", ""))
                p_tap = RowTap(mesh_device, [len(p_ids) - 1], p_layers, pdir / "tap") if p_layers else nullcontext()
                with PickCapture(mesh_device, len(p_ids), 0) as p_cap, p_tap:
                    m = bridge.prefill(p_ids, user=0)
                p_host = bridge.read_host()
                for layer in range(LAYERS):
                    torch.save(p_host.latent(0, layer, m).to(torch.bfloat16), pdir / f"kvpe_layer{layer}.pt")
                for layer, got in p_cap.picks.items():
                    torch.save(got[0][1][:m, :topk].to(torch.int32), pdir / f"picks_layer{layer}.pt")
                logger.info(f"HY4_KVCHECK {Path(path).name}: KV rows and picks of {m} tokens -> {pdir}")
            else:
                m = bridge.prefill(p_ids, user=0)
            finals[Path(path).name] = {
                **bridge.final_hidden((m - 1) % pb.CHUNK),
                "position": m - 1,
                "tokens": m,
                "prefill_s": time.perf_counter() - t0,
            }
            logger.info(f"HY4_KVCHECK final hidden of {Path(path).name}: {m} tokens prefilled")
        if FINAL:
            Path(FINAL).parent.mkdir(parents=True, exist_ok=True)
            torch.save(finals, FINAL)
            logger.info(f"HY4_KVCHECK final hidden states of {sorted(finals)} -> {FINAL}")
    finally:
        bridge.close()
        if shared is not None:
            shared.close()

    kv_lora = 512
    hadamard = normalized_hadamard_matrix(128).float()
    dump = os.environ.get("HY4_KV_DUMP")
    if dump:
        Path(dump).mkdir(parents=True, exist_ok=True)
    failures = []
    for layer in range(LAYERS):
        row = {"layer": layer, "full": host.is_full(layer)}
        dev_kv = host.latent(0, layer, n)
        g_kv = golden_rows(golden, "kvpe", layer, n)
        row["kvpe_nope"], row["kvpe_pe"] = (
            float(v) for v in cache_half_pccs(g_kv, dev_kv, kv_lora, pe_interleave=False)
        )
        if row["full"]:
            dev_ik = (host.index_key(0, layer, n).float() @ hadamard).to(torch.bfloat16)
            _, pcc = comp_pcc(golden_rows(golden, "index", layer, n), dev_ik)
            row["index"] = float(pcc)
            if layer in picks:
                dev_p = torch.full((n, topk), -1, dtype=torch.int64)
                for start, got in picks[layer]:
                    rows = min(pb.CHUNK, n - start)
                    dev_p[start : start + rows, : got.shape[1]] = got[:rows, :topk]
                gold_p = golden_rows(golden, "topk", layer, n)
                if n > topk:
                    agree = topk_agreement(dev_p, gold_p, topk)
                    row["topk_agree_mean"] = statistics.fmean(agree)
                    row["topk_agree_min"] = min(agree)
                    row["topk_agree_tail_mean"] = statistics.fmean(agree[-TAIL_ROWS:])
                    row["topk_rows"] = len(agree)
                if dump:
                    torch.save(dev_p.to(torch.int32), Path(dump) / f"picks_layer{layer}.pt")
        if dump:
            torch.save(dev_kv.to(torch.bfloat16), Path(dump) / f"kvpe_layer{layer}.pt")
        for key in ("kvpe_nope", "kvpe_pe", "index"):
            if key in row and row[key] < THRESHOLD:
                failures.append((layer, key, row[key]))
        report["layers"].append(row)
        logger.info(
            f"HY4_KVCHECK layer {layer:2d} {'full ' if row['full'] else 'shared'} nope {row['kvpe_nope']:.6f} "
            f"pe {row['kvpe_pe']:.6f}"
            + (f" index {row['index']:.6f}" if "index" in row else "")
            + (
                f" top-k agree {100 * row['topk_agree_mean']:.2f} % (min row {100 * row['topk_agree_min']:.1f} %, "
                f"last {TAIL_ROWS} rows {100 * row['topk_agree_tail_mean']:.2f} %)"
                if "topk_agree_mean" in row
                else ""
            )
        )

    def summary(key):
        vals = [(r[key], r["layer"]) for r in report["layers"] if key in r]
        if not vals:
            return None
        v = sorted(x for x, _ in vals)
        worst = min(vals)
        return {"min": worst[0], "worst_layer": worst[1], "median": statistics.median(v), "n": len(v)}

    report["summary"] = {k: summary(k) for k in ("kvpe_nope", "kvpe_pe", "index", "topk_agree_mean")}
    report["threshold"] = THRESHOLD
    report["below_threshold"] = failures
    report["wall_s"] = time.perf_counter() - t_all
    for k, s in report["summary"].items():
        if s:
            logger.info(
                f"HY4_KVCHECK {label} {k}: min {s['min']:.6f} (layer {s['worst_layer']}), median {s['median']:.6f} over {s['n']} layers"
            )
    path = os.environ.get("HY4_KV_REPORT")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=1))
    msg = "; ".join(f"layer {la} {k} {v:.6f}" for la, k, v in failures)
    if failures and not RECORD_ONLY:
        raise AssertionError(f"HY4_KVCHECK below {THRESHOLD}: {msg}")
    logger.info(f"HY4_KVCHECK {label} done: {len(failures)} values below {THRESHOLD}" + (f" ({msg})" if msg else ""))
