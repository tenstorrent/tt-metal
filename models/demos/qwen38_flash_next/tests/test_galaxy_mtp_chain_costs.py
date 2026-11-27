# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where one chained-MTP draft depth's device time goes: traced device time of each part of ONE depth of the chain
(Qwen38FlashNextModel.mtp_chain_device with device positions and device feedback, as a SlotVerifyTrace's chain trace
replays it), on the real checkpoint's MTP head after a prefill of the e2e bench's prompts, on the Galaxy (8, 4).

On 48 layers (2026-11-27) a depth costs 4.40 ms of wall time (k = 3 minus k = 2 chain_wait_read_ms); code reading puts
its device time at ~3.6-4.1 ms (phase99 CHAIN_DEPTH.md). This test measures the split, to pick the next drafter cuts:

  pack       the depth's position pack built on device from row 0 of the chain state (build_pack_device)
  unpack     the pack unpacked into the pass's inputs (_decode_pass / _unpack_decode)
  select     the input residual: concat [chain rows; chain residual] + the exact one-hot select matmul
  fuse       Qwen38MtpHead.fuse: embedding + all_gather, norms, fc_embedding, fc_hidden, the streams' sum
  fc_embedding, fc_hidden   the two fuse matmuls alone (inside fuse)
  layer      the head's decoder layer (attention type: HC, QSA attention, 512-expert MoE)
  layer.attention, layer.moe   its attention block (_attend_slots) and its MoE alone (inside layer); HC / norms by
             difference
  mixer      the MTP hyper-connection mixer + the copy of the layer output into the chain residual
  lm_head    the LM head matmul (lm_head_logits, fp32 out)
  greedy     per-chip candidates (_greedy_device: untilize, argmax, gather)
  merge      the row merge of the candidates (_resolve_greedy_device: 2 all_gathers, argmax, gather, casts)
  tail       the chain state's shift (_advance_chain_state), the select switch, the ids fed back, the drafts stack push
  depth      the whole depth (mtp_chain_device(feedback=True, device_positions=True)), with a copy restoring the chain
             state first (each replay then builds the same depth's pack, not a shifted zero row)
  restore    that restoring copy alone (subtracted from depth)

Each part is captured in its own trace after one eager warm-up call (no program compiles during a capture) and replayed
back to back; state tensors (KV cache, block sum, chain residual, token ids) are overwritten in place: the timing is
valid, the values are not. Host reads (wall time, not traced, median after a sync): the drafts stack of 2 depths
(chain_drafts_host, one read) and one depth's ids (_greedy_ids_host) for comparison.

Prints `CHAIN_COST part=<name> ms=<x>` lines and `CHAIN_COST summary ...` (the sum of the depth's parts vs the whole
depth).

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_mtp_chain_costs.py -s | grep CHAIN_COST
"""

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import (
    REAL_ISL,
    REAL_MAX_SEQ_LEN,
    REPLAYS,
    time_traced,
)
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

CHAIN_K = 3  # e2e48_scan's widest k: drafts 2 and 3 chained
CHAIN_DEPTHS = CHAIN_K - 1
E2E_MS_PER_DEPTH = 4.40  # 48 layers, k = 3 minus k = 2 chain_wait_read_ms (out/hw_20261127-003947 e2e48_scan.json)
# The parts that make up one depth (mtp_chain_device in order); the others are inside one of these.
DEPTH_PARTS = ("pack", "unpack", "select", "fuse", "layer", "mixer", "lm_head", "greedy", "merge", "tail")


def time_host(mesh, fn, reps=REPLAYS):
    """Median wall ms of fn() (a host read), the device idle before each call."""
    times = []
    for _ in range(reps):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        fn()
        times.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(times)


def _real_checkpoint_with_mtp(mesh_device, n_layers, k):
    """The first n_layers of the real checkpoint with its MTP head, the chain tensors for k drafts prepared as a
    SlotVerifyTrace's (before the prefill, as its warm-up does), then a prefill of the e2e bench's prompts (32 users,
    ISL 1024, perf/bench.py long_text_tokens) -> (model, gen, first output tokens int64 [rows, cols])."""
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.perf import bench
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    gen = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=n_layers, max_seq_len=REAL_MAX_SEQ_LEN)
    model = gen.model
    args = model.args
    model.load_mtp(args.checkpoint(), cache_dir=args.weight_cache_path() / "mtp")
    model.prepare_gdn_scan(k)
    assert model.prepare_mtp_chain(k) is not None, "no MTP chain (needs the head, k >= 2 and slot users)"
    model.ensure_mtp_depth_slots(k - 1)
    tokenizer = AutoTokenizer.from_pretrained(args.CKPT_DIR)
    ids = bench.long_text_tokens(tokenizer, model.rows * model.cols, REAL_ISL)
    logits = gen.prefill_forward([row for row in ids])
    first = torch.zeros(model.rows, model.cols, dtype=torch.long)
    for i, s in enumerate(gen.slots):
        first[divmod(s, model.cols)] = int(logits[i].argmax())
    return model, gen, first


def _free_chain(model):
    """The chain tensors prepare_mtp_chain / ensure_mtp_depth_slots allocated (as SlotVerifyTrace.release frees the
    per-depth ones, plus the chains and their residual)."""
    for chain in model.mtp_chains.values():
        chain.free()
    model.mtp_chains = {}
    for t in model.mtp_depth_ids:
        ttnn.deallocate(t)
    model.mtp_depth_ids = []
    for name in ("mtp_chain_state", "_chain_state_zero", "mtp_drafts_stack", "mtp_chain_residual"):
        if getattr(model, name, None) is not None:
            ttnn.deallocate(getattr(model, name))
            setattr(model, name, None)
    if model._pack_ops is not None:
        model._pack_ops.free()
        model._pack_ops = None


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("n_layers", [4])
def test_mtp_chain_depth_costs(mesh_device, n_layers):
    """Traced device time of each part of one chain depth (k = 3, depth 2) vs the whole depth; only the head is timed,
    so a few main layers suffice (their residual feeds the head's first pair: MoE routing can differ from 48 layers',
    the programs do not)."""
    from models.demos.qwen38_flash_next.tt.decode_pack_device import build_pack_device
    from models.demos.qwen38_flash_next.tt.model import COMPUTE_EXACT
    from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs

    model, _gen, first = _real_checkpoint_with_mtp(mesh_device, n_layers, CHAIN_K)
    assert model.spec_device_feedback, "the chain's device feedback (and its token ids tensor) is off"
    mtp, chain = model.mtp, model.mtp_chains[CHAIN_K]
    rows, cols = model.rows, model.cols
    active = model.slots.live.clone()
    assert active.all(), f"{int(active.sum())} of {rows * cols} users live after the prefill"

    # As after a prefill (from_verify=False): the head's first draft writes the chain residual, which chain.select
    # (constructed as the residual select) picks at depth 2; depth d runs at the users' position + d - 2.
    drafts1 = model.mtp_first_draft(first, active)
    base = model.slots.position.clone()
    positions = torch.stack([base + d for d in range(CHAIN_DEPTHS)])
    takes = active[None].expand(CHAIN_DEPTHS, rows, cols).clone()
    model.write_chain_state(positions, takes)

    # The chain's fixed decode inputs, written once (a SlotVerifyTrace's chain_inputs; the n-gram row stays zero).
    inputs = SlotDecodeInputs()
    model.decode_position_inputs(active, inputs=inputs, positions=base)
    model.decode_token_inputs(drafts1, active, inputs, ngram=model._zero_ngram())

    owned = []  # persistent intermediates: every part's input, made once eagerly
    model.settle_mtp_block_sum()
    chain.save_block_sum()
    saved_state = ttnn.clone(model.mtp_chain_state)
    owned.append(saved_state)
    ms = {}
    try:
        state = model.mtp_chain_state

        def pack():
            row = ttnn.slice(state, (0, 0, 0, 0), (1, 1, 1, state.shape[-1]))
            build_pack_device(model.pack_ops(), row, model.pack_layout(), inputs.packed)
            if row.buffer_address() != state.buffer_address():
                ttnn.deallocate(row)
            return []

        ms["pack"] = time_traced(mesh_device, pack)

        def unpack():
            made = []
            model._decode_pass(inputs, made)
            return made

        ms["unpack"] = time_traced(mesh_device, unpack)
        step = model._decode_pass(inputs, owned)  # the pass every later part reads

        def select():
            source = ttnn.concat([chain.rows, chain.residual], dim=2)
            h = ttnn.matmul(chain.select, source, compute_kernel_config=COMPUTE_EXACT)
            ttnn.deallocate(source)
            return [h]

        ms["select"] = time_traced(mesh_device, select)
        (h,) = select()
        owned.append(h)

        shape_only = torch.zeros(rows, cols, dtype=torch.long)  # the embedding takes the ids from device
        ms["fuse"] = time_traced(mesh_device, lambda: [mtp.fuse(h, shape_only, ids=step.ids_device)])
        fused = mtp.fuse(h, shape_only, ids=step.ids_device)
        owned.append(fused)

        H, hc = model.args.dim, model.args.hc_count
        fc_in = {}
        for name, n in (("fc_embedding", cols), ("fc_hidden", cols * hc)):
            fc_in[name] = ttnn.from_torch(
                torch.randn(1, 1, n, H),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            owned.append(fc_in[name])
            ms[name] = time_traced(mesh_device, lambda name=name: [ttnn.linear(fc_in[name], getattr(mtp, name))])

        layer = mtp.layer
        ms["layer"] = time_traced(mesh_device, lambda: [layer.forward(fused, mode=step.mode, slots=step)])
        x, gains = layer.attn_hc.forward_pre(fused)
        ttnn.deallocate(gains)
        owned.append(x)
        # The block frees its input: each call gets a copy.
        ms["layer.attention"] = time_traced(mesh_device, lambda: [layer._attend_slots(ttnn.clone(x), step)])
        ms["layer.moe"] = time_traced(mesh_device, lambda: [layer.moe.forward(x)])
        layer_out = layer.forward(fused, mode=step.mode, slots=step)
        owned.append(layer_out)

        def mixer():
            mixed = mtp.mixer.mix(layer_out)
            ttnn.copy(layer_out, chain.residual)
            return [mixed]

        ms["mixer"] = time_traced(mesh_device, mixer)
        (mixed,) = mixer()
        owned.append(mixed)

        ms["lm_head"] = time_traced(mesh_device, lambda: [model.lm_head_logits(mixed)])
        logits = model.lm_head_logits(mixed)
        owned.append(logits)

        ms["greedy"] = time_traced(mesh_device, lambda: list(model._greedy_device(logits)))
        idx, val, rm = model._greedy_device(logits)
        owned += [idx, val, rm]

        ms["merge"] = time_traced(mesh_device, lambda: [model._resolve_greedy_device(idx, val)])
        ids = model._resolve_greedy_device(idx, val)
        owned.append(ids)

        def tail():  # mtp_chain_device after the greedy candidates, with device positions and feedback
            model._advance_chain_state()
            ttnn.copy(chain.select_residual, chain.select)
            ttnn.copy(ids, inputs.token_ids.tensor)
            model._push_drafts(ids)
            return []

        ms["tail"] = time_traced(mesh_device, tail)

        def restore():
            ttnn.copy(saved_state, state)
            return []

        ms["restore"] = time_traced(mesh_device, restore)

        def depth():
            restore()
            return list(model.mtp_chain_device(inputs, chain, feedback=True, device_positions=True))

        ms["depth"] = time_traced(mesh_device, depth)
        inputs.token_ids.invalidate()  # the replays wrote their ids

        # Host reads, not traced: the drafts stack of every depth (one read) vs one depth's ids.
        ttnn.copy(ids, model.mtp_depth_ids[0])
        read_stack = time_host(mesh_device, lambda: model.chain_drafts_host(CHAIN_DEPTHS))
        read_ids = time_host(mesh_device, lambda: model._greedy_ids_host(model.mtp_depth_ids[0]))
    finally:
        chain.restore_block_sum()
        ttnn.synchronize_device(mesh_device)
        for t in owned:
            ttnn.deallocate(t)
        inputs.free()
        _free_chain(model)

    for name, v in ms.items():
        print(f"CHAIN_COST part={name} ms={v:.4f} [traced]", flush=True)
    hc_rest = ms["layer"] - ms["layer.attention"] - ms["layer.moe"]
    print(f"CHAIN_COST part=layer.hc_rest ms={hc_rest:.4f} [layer - attention - moe]", flush=True)
    print(f"CHAIN_COST part=read_stack ms={read_stack:.4f} [host wall, {CHAIN_DEPTHS} depths, one read]", flush=True)
    print(f"CHAIN_COST part=read_ids ms={read_ids:.4f} [host wall, one depth]", flush=True)
    parts = sum(ms[p] for p in DEPTH_PARTS)
    whole = ms["depth"] - ms["restore"]
    print(
        f"CHAIN_COST summary n_layers={n_layers} k={CHAIN_K}: sum of parts {parts:.3f} ms vs whole depth {whole:.3f} ms "
        f"(gap {whole - parts:+.3f}: between ops) [traced]; host read stack {read_stack:.3f} / one depth "
        f"{read_ids:.3f} ms; e2e per depth {E2E_MS_PER_DEPTH:.2f} ms (48 layers, wall)",
        flush=True,
    )
    for name, v in ms.items():
        assert v > 0, f"part {name}: {v} ms"
