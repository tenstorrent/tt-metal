# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MTP head on the Galaxy (tt/mtp.py) against the CPU reference (tests/mtp_reference.py, the confirmed
"per_stream" reading), random weights on the bounded stack of test_galaxy_slots.

- test_fuse_matches_reference: the MTP residual from a final residual and the next tokens (norms, projections, the
  embedding term on every stream).
- test_checkpoint_has_mtp_view: the MTP view of a checkpoint holds the 31 head tensors with their head-relative names.
- test_mtp_generation_runs_and_matches_greedy, test_traced_mtp_matches_eager: the whole MTP path, eager and traced.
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
        print(f"mesh row {r}: fuse PCC {p:.6f}")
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
