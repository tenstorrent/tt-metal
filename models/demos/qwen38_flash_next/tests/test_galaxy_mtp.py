# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MTP head on the Galaxy (tt/mtp.py) against the CPU reference (tests/mtp_reference.py, the confirmed
"per_stream" reading), random weights on the bounded stack of test_galaxy_slots.

- test_fuse_matches_reference: the MTP residual from a final residual and the next tokens (norms, projections, the
  embedding term on every stream).
- test_checkpoint_has_mtp_view: the MTP view of a checkpoint holds the 31 head tensors with their head-relative names.
- test_mtp_generation_runs_and_matches_greedy, test_traced_mtp_matches_eager: the whole MTP path, eager and traced.
- test_sampled_mtp_draft_1_from_the_heads_distribution: sampled requests whose draft 1 is drawn from the head's
  candidates (TEN-146 spec_sampled_drafts), eager and traced.
- test_row_split_fills_the_mtp_heads_prompt_context: a row-split prefill leaves the head's KV / QSA state over the
  prompt on the user's chip as a slot prefill's MTP pass does (eager and traced split steps), its logits unchanged.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tests.mtp_reference import MTP_PREFIX, MtpHead
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

FUSE_PCC = 0.999


def _mtp_state(cfg, seed=0):
    """Random MTP weights in checkpoint names (mtp.*), from the CPU head's initialization plus noise."""
    torch.manual_seed(seed)
    head = MtpHead(cfg, "per_stream")
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.02)
    out = {}
    for name, t in head.state_dict().items():
        if name.startswith("rotary_emb."):
            continue
        key = "layers.0." + name[len("layer.") :] if name.startswith("layer.") else name
        out[MTP_PREFIX + key] = t.to(torch.bfloat16)
    return head.eval(), out


def test_checkpoint_has_mtp_view():
    from models.demos.qwen38_flash_next.tests import hf_reference as ref

    _, sd = _mtp_state(ref.text_config(num_experts=8))
    view = StateDictCheckpoint({**sd, "model.language_model.embed_tokens.weight": torch.zeros(4, 4)}).mtp()
    assert len(view) == len(sd) == 31
    assert "fc_hidden.weight" in view and "layers.0.self_attn.q_proj.weight" in view
    assert torch.equal(view["fc_hidden.weight"], sd["mtp.fc_hidden.weight"])


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_fuse_matches_reference(mesh_device):
    model, hf_model, cfg = _model(mesh_device)
    ref_head, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    rows, n, H = model.rows, 32, cfg.hidden_size
    g = torch.Generator().manual_seed(7)
    h = torch.randn(rows, n, 4 * H, generator=g).to(torch.bfloat16)
    tokens = torch.randint(10, 2000, (rows, n), generator=g)
    h_dev = ttnn.from_torch(
        h[:, None],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, None), mesh_shape=tuple(mesh_device.shape)),
    )  # [1, 1, n, 4H] per chip, mesh row r's rows
    x = model.mtp.fuse(h_dev, tokens)
    chips = ttnn.get_device_tensors(x)
    embed = (
        hf_model.model.language_model.embed_tokens.weight
        if hasattr(hf_model.model, "language_model")
        else (hf_model.model.embed_tokens.weight)
    )
    for r in range(rows):
        got = ttnn.to_torch(chips[r * model.cols]).float()[0, 0]
        want = ref_head.fuse(h[r : r + 1].float(), embed[tokens[r]][None].float())[0]
        p = pcc(got, want)
        # The fuse arithmetic (QWEN38_MTP_FUSE_HIFI4, Task 143) shows in both numbers against the fp32 CPU fuse.
        print(
            f"mesh row {r}: fuse PCC {p:.6f} max |err| {float((got - want).abs().max()):.5f} "
            f"({'default' if model.mtp.fuse_compute is None else 'hifi4'})"
        )
        assert p >= FUSE_PCC, f"mesh row {r}: fuse PCC {p:.6f} < {FUSE_PCC}"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_mtp_generation_runs_and_matches_greedy(mesh_device):
    """The whole MTP path on random weights: the prefill pass of the head, its first draft, verify steps with its
    drafts and their commit. The output equals generate()'s for most users (the one-pass step's dense blocks see more
    rows per call, so a near-tie may round differently, as in test_galaxy_speculative), in no more steps."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import NEW_TOKENS, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(53))
    plain = gen.generate(prompts, NEW_TOKENS, stop_at_eos=False)
    spec = gen.generate_speculative(prompts, NEW_TOKENS, 1, stop_at_eos=False, drafter="mtp")
    same = (spec.tokens == plain.tokens).all(dim=1)
    print(f"plain {plain.decode_steps} steps, MTP {spec.decode_steps} verify steps, identical users {same.tolist()}")
    assert spec.tokens.shape == plain.tokens.shape
    assert bool(same.float().mean() >= 2 / 3), "MTP speculative tokens differ from greedy for most users"
    assert spec.decode_steps <= plain.decode_steps


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_traced_mtp_matches_eager(mesh_device):
    """MTP drafts on the traces (verify, MTP and commit trace per QSA width, tt/spec_trace.py) give the eager MTP path's
    tokens bit for bit, with one MTP replay per verify step and nothing captured after the warm-up."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import NEW_TOKENS, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(59))
    eager = gen.generate_speculative(prompts, NEW_TOKENS, 1, stop_at_eos=False, drafter="mtp")
    gen.trace, gen.spec_tokens = True, 1
    traced = gen.generate_speculative(prompts, NEW_TOKENS, 1, stop_at_eos=False, drafter="mtp")
    verify = gen._verify_traces[1]
    print(f"verify replays {verify.replays}, commits {verify.commits}, split {verify.split_summary()}")
    assert torch.equal(traced.tokens, eager.tokens), "traced MTP tokens differ from eager"
    assert traced.decode_steps == eager.decode_steps == sum(verify.replays.values())
    widths = set(verify.traces)
    gen.generate_speculative(prompts, NEW_TOKENS, 1, stop_at_eos=False, drafter="mtp")  # no new capture
    assert set(verify.traces) == widths
    gen.release_trace()


CHAIN_K = 3  # drafts per step of the chained-draft tests (plan S5)
CHAIN_AGREE = 2 / 3  # share of users whose device draft at a depth is the CPU chain's (random weights: near-ties)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_chained_drafts_match_the_cpu_chain(mesh_device):
    """Chained drafts on device (tt/mtp.py MtpChain, NOT run yet) against the CPU chain (tests/mtp_reference.
    chained_draft_logits) on the same pairs: the device's own final residuals of the prompt (captured from the head's
    prefill pass) and, after the first output token, the device's drafts as the transcript (depth d's input token is
    draft d - 1 on both sides). Per depth 1..k the device draft is the CPU logits' argmax for most users. Then the
    head's block sum is the one from before the chain (put back)."""
    from models.demos.qwen38_flash_next.tests.mtp_reference import chained_draft_logits
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    k = CHAIN_K
    model, hf_model, cfg = _model(mesh_device)
    ref_head, sd = _mtp_state(cfg)
    for param in ref_head.parameters():  # the device's bf16 weights, fp32 math
        param.data = param.data.to(torch.bfloat16).float()
    model.load_mtp(StateDictCheckpoint(sd))
    model.prepare_mtp_chain(k)  # before the first draft: it writes the chain residual
    residuals = {}  # slot -> {position: final residual [4H]} from the head's prefill passes
    prefill_pass = model._mtp_prefill_pass

    def capture(h, prompts, lengths, new, begin, n, *args):
        chips = ttnn.get_device_tensors(h)
        for s in prompts:
            r, c = model.slots.chip(s)
            rows = ttnn.to_torch(chips[r * model.cols]).float()[0, 0]  # [cols * n, 4H]: user c's in segment c
            for t in range(max(0, min(n, int(lengths[r, c]) - begin))):
                residuals.setdefault(s, {})[begin + t] = rows[c * n + t]
        return prefill_pass(h, prompts, lengths, new, begin, n, *args)

    model._mtp_prefill_pass = capture
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(61))
    first = gen.prefill_forward(prompts).argmax(dim=-1)
    del model._mtp_prefill_pass
    cell = [model.slots.chip(s) for s in gen.slots]
    grid_first = torch.zeros(model.rows, model.cols, dtype=torch.long)
    live = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    for i, rc in enumerate(cell):
        grid_first[rc], live[rc] = first[i], True
    acc = model.mtp.layer.attention.indexer._acc
    first_drafts = model.mtp_first_draft(grid_first, live)
    acc_before = ttnn.to_torch(ttnn.get_device_tensors(acc)[0]).float()
    ones = torch.ones(model.rows, model.cols, dtype=torch.long)
    drafts = model.mtp_chain_drafts(first_drafts, ones, live, ones * k, k, from_verify=False)
    assert torch.equal(ttnn.to_torch(ttnn.get_device_tensors(acc)[0]).float(), acc_before), "block sum not put back"

    embed = (
        hf_model.model.language_model.embed_tokens.weight
        if hasattr(hf_model.model, "language_model")
        else hf_model.model.embed_tokens.weight
    ).float()
    lm_head = hf_model.lm_head.weight.float()
    agree = torch.zeros(k)
    for i, s in enumerate(gen.slots):
        p = torch.as_tensor(prompts[i]).flatten()
        L, d = p.numel(), drafts[cell[i]]
        hidden4 = torch.stack([residuals[s][t] for t in range(L)])
        hidden4 = torch.cat([hidden4, torch.zeros(k, hidden4.shape[-1])])  # past the start: cropped away
        tokens = torch.cat([p, first[i : i + 1], d[: k - 1]])  # depth d's input: draft d - 1 (device's)
        logits = chained_draft_logits(ref_head, hidden4[: tokens.numel() - 1], tokens, embed, lm_head, [L - 1], k)
        cpu = logits[0].argmax(dim=-1)
        print(f"user {i}: device drafts {d.tolist()}, CPU chain {cpu.tolist()}")
        agree += (cpu == d).float()
    share = agree / len(gen.slots)
    print(f"CHAIN k={k}: agreement per depth {share.tolist()}")
    assert bool((share >= CHAIN_AGREE).all()), f"device chain differs from the CPU chain: {share.tolist()}"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_chained_mtp_generation_traced_matches_eager_and_greedy(mesh_device):
    """generate_speculative with k = CHAIN_K chained MTP drafts (NOT run yet): eager equals greedy generate() for most
    users in fewer steps; traced (a chain trace per QSA width, replayed per depth) equals eager bit for bit."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import NEW_TOKENS, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    k = CHAIN_K
    model, _, cfg = _model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(67))
    plain = gen.generate(prompts, NEW_TOKENS, stop_at_eos=False)
    eager = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp")
    same = (eager.tokens == plain.tokens).all(dim=1)
    print(f"plain {plain.decode_steps} steps, chained MTP k={k} {eager.decode_steps}, identical {same.tolist()}")
    print(f"chained MTP stats {gen.last_spec_stats}")
    assert bool(same.float().mean() >= 2 / 3), "chained MTP tokens differ from greedy for most users"
    assert eager.decode_steps <= plain.decode_steps
    gen.trace, gen.spec_tokens = True, k
    traced = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp")
    assert torch.equal(traced.tokens, eager.tokens), "traced chained MTP tokens differ from eager"
    assert traced.decode_steps == eager.decode_steps
    gen.release_trace()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_sampled_mtp_draft_1_from_the_heads_distribution(mesh_device):
    """Sampled requests with chained MTP drafts and spec_sampled_drafts (TEN-146, NOT run yet): the sampled MTP head
    keeps its candidates per verify row (mtp_verify_device candidates=True) and each sampled user's draft 1 is drawn
    from them (tt/spec_sampling.py SampledDrafts). Checks: (1) the candidates' best id per row is the head's draft
    (the argmax) on every row; (2) draft 1s are drawn and verified with their q (last_spec_stats["sampled_drafts"]);
    (3) a seeded rerun gives the same tokens; (4) the greedy user in the sampled batch keeps its greedy speculative
    tokens; (5) traced (the sampled variant with the head's candidates) equals eager bit for bit, nothing captured
    after the warm-up; (6) the point-mass run (switch off) for the acceptance comparison (printed, random weights)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import NEW_TOKENS, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
    from models.demos.qwen38_flash_next.tt.sampling import UserParams, merge_candidates

    k = CHAIN_K
    model, _, cfg = _model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    model.spec_gumbel = False  # Task 146's sampled verify (the Gumbel-coupled one: test_galaxy_gumbel_spec)
    assert model.spec_sampled_drafts, "spec_sampled_drafts is on by default"
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(71))
    n = len(prompts)
    sampled = UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=4321)  # the generation_config's settings
    params = [sampled] * (n - 1) + [UserParams()]  # the last user greedy

    seen = []  # (drafts, DraftCandidates) of every eager sampled step
    unwrapped = model._mtp_verify_drafts

    def spy(h, vpass, picks, candidates=False):
        out = unwrapped(h, vpass, picks, candidates=candidates)
        if candidates:
            seen.append(out)
        return out

    model._mtp_verify_drafts = spy
    eager = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp", sampling=params)
    stats = dict(gen.last_spec_stats)
    model._mtp_verify_drafts = unwrapped
    assert seen, "no sampled step kept the head's candidates"
    agree = total = 0
    for drafts, held in seen:
        ids, vals = held.candidates()  # [rows, cols, n, chips, K]
        best = merge_candidates(ids.flatten(-2), vals.flatten(-2))[0][..., 0]
        agree, total = agree + int((best == drafts).sum()), total + drafts.numel()
    print(f"sampled MTP k={k}: candidates' best == draft on {agree}/{total} rows; stats {stats}")
    assert agree == total, "the head's candidates disagree with its argmax drafts"
    assert stats["sampled_drafts"]["drawn"] > 0 and stats["sampled_drafts"]["used"] > 0
    again = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp", sampling=params)
    assert torch.equal(again.tokens, eager.tokens), "a seeded rerun differs"
    greedy = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp")
    assert torch.equal(eager.tokens[-1], greedy.tokens[-1]), "the greedy user's tokens changed in a sampled batch"
    model.spec_sampled_drafts = False
    point_mass = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp", sampling=params)
    print(
        f"tokens/step mean user: draft 1 from q {stats['tokens_per_step_mean']:.3f} (by depth "
        f"{stats['acceptance_by_depth']}), point mass {gen.last_spec_stats['tokens_per_step_mean']:.3f} (by depth "
        f"{gen.last_spec_stats['acceptance_by_depth']}); steps {eager.decode_steps} vs {point_mass.decode_steps}"
    )
    model.spec_sampled_drafts = True
    gen.trace, gen.spec_tokens, gen.spec_sampled = True, k, True
    traced = gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp", sampling=params)
    assert torch.equal(traced.tokens, eager.tokens), "traced sampled MTP tokens differ from eager"
    assert gen.last_spec_stats["sampled_drafts"] == stats["sampled_drafts"]
    verify = gen._verify_traces[k]
    widths = set(verify.traces)
    gen.generate_speculative(prompts, NEW_TOKENS, k, stop_at_eos=False, drafter="mtp", sampling=params)
    assert set(verify.traces) == widths, "a capture after the warm-up"
    gen.release_trace()


SPLIT_HEAD_PCC = 0.99  # the head's caches after a row split vs after a slot prefill (bf16, different chunking)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_row_split_fills_the_mtp_heads_prompt_context(mesh_device):
    """Task 146: prefill_slot_split runs the MTP head over the prompt in every split step (Qwen38FlashNextModel.
    _split_runs_mtp), so the user's chip holds the head's KV rows and indexer blocks of the prompt as after a slot
    prefill with the head's prompt pass (_mtp_prefill_pass). On the split stack of test_slot_split_prefill (budget 1024,
    a 2109-token prompt: dense and sparse steps, ending inside a QSA block), one user in slot 6:
    - reference: the head's state after prefill_slots(P) at positions 0 .. n - 2 (the slot prefill leaves the last
      prompt position to the first draft);
    - another prompt Q prefilled into the slot overwrites it; then the split of P (eager, then a trace replay of its
      steps, after another Q) must give the reference back (PCC >= SPLIT_HEAD_PCC on every KV group and the indexer's
      complete blocks), with no program compiled after the warm-up;
    - control, mtp_split_prompt off (split traces released): the split of P after Q leaves the head's state at Q's;
    - the split's logits are the same with and without the head (it writes only its own caches)."""
    from models.demos.qwen38_flash_next.tests.test_slot_split_prefill import _model as split_model

    model, _, cfg = split_model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    rows, cols = mesh_device.shape
    slot, n = 6, 2109
    r, c = divmod(slot, cols)
    g = torch.Generator().manual_seed(61)
    prompt = torch.randint(0, cfg.vocab_size, (n,), generator=g)
    other = torch.randint(0, cfg.vocab_size, (n + 64,), generator=g)  # Q: covers every position P's state uses
    print(f"warm-up: prefill {model.warm_up_prefill()}")  # the head's split programs too (it is loaded)
    attention = model.mtp.layer.attention
    ratio = attention.indexer.cfg.compress_ratio

    def head_state():
        """The head's KV rows 0 .. n - 2 of every KV group and its complete indexer blocks before n - 1, on chip (r,
        c) -> [tensors]."""
        chip = r * cols + c

        def chip_host(t):
            # fp8_e4m3 (the KV rows' default) has no to_torch: widen to bf16 on device first, as test_galaxy_verify_drift
            wide = ttnn.typecast(t, ttnn.bfloat16) if t.dtype == ttnn.fp8_e4m3 else t
            try:
                return ttnn.to_torch(ttnn.get_device_tensors(wide)[chip]).float()
            finally:
                if wide is not t:
                    ttnn.deallocate(wide)

        out = [chip_host(cache.rows)[0, 0, : n - 1] for cache in attention.kv_caches]
        blocks = chip_host(attention.indexer._block_cache)
        return out + [blocks[0, 0, : (n - 1) // ratio]]

    def compare(got, want, what):
        scores = [pcc(a, b) for a, b in zip(got, want)]
        print(f"{what}: PCC per KV group / indexer blocks {[f'{p:.5f}' for p in scores]}")
        return scores

    def free():
        model.slots.free(slot)

    model.prefill_slots({slot: prompt})
    reference = head_state()
    free()
    model.prefill_slots({slot: other})
    q_state = head_state()
    free()
    assert min(compare(q_state, reference, "Q vs reference (must differ)")) < SPLIT_HEAD_PCC

    programs = mesh_device.num_program_cache_entries()
    logits_on = model.prefill_slot_split(slot, prompt)  # eager steps, then their capture (every key is warm)
    assert min(compare(head_state(), reference, "row split (eager) vs slot prefill")) >= SPLIT_HEAD_PCC
    free()
    model.prefill_slots({slot: other})
    free()
    replays = model.split_trace.replays if model.split_trace is not None else 0
    model.prefill_slot_split(slot, prompt)  # the captured steps replay
    if model.split_trace is not None:
        assert model.split_trace.replays > replays, "the second split should replay its captured steps"
    assert min(compare(head_state(), reference, "row split (traced) vs slot prefill")) >= SPLIT_HEAD_PCC
    assert mesh_device.num_program_cache_entries() == programs, "a program compiled after the warm-up"
    free()

    if model.split_trace is not None:  # captured with the head: a split without it needs its own traces
        model.split_trace.release()
    model.mtp_split_prompt = False
    model.prefill_slots({slot: other})
    free()
    logits_off = model.prefill_slot_split(slot, prompt)
    for got, want in zip(head_state(), q_state):
        assert torch.equal(got, want), "without the head in the split, its caches must keep Q's state"
    assert torch.equal(logits_on, logits_off), "the head in the split changed the split's logits"
    free()
