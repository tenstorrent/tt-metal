# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill time and accuracy against prompt length on one Wormhole Galaxy, real weights and real text.

    GLM53_LENGTHS_DIR=/some/dir pytest models/experimental/glm53/tests/prefill/test_prefill_lengths.py -s

One Galaxy does not hold all 78 layers, so a full-model run is two: GLM53_PREFILL_LAYERS=38, then
GLM53_PREFILL_FIRST_LAYER=38 GLM53_PREFILL_LAYERS=40. The first writes every prompt's hidden states to GLM53_LENGTHS_DIR
and the second reads them. Each run writes its times to ``times_<first layer>.json`` there.

A chunk is GLM53_PREFILL_CHUNK (default 5120) tokens; the last one is padded. A chunk's time runs from its input being on the device to the
device going idle: no token upload, final norm, LM head or transfer between the halves.
"""

import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger
from safetensors import safe_open

import ttnn
from models.common.utility_functions import is_wormhole_b0
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from models.experimental.glm53.reference.checkpoint import default_snapshot_dir

OUT = os.environ.get("GLM53_LENGTHS_DIR")
LAYERS = int(os.environ.get("GLM53_PREFILL_LAYERS", 38))
FIRST = int(os.environ.get("GLM53_PREFILL_FIRST_LAYER", 0))
LENGTHS = [int(n) for n in os.environ.get("GLM53_LENGTHS", "1024,2048,4096,8192,16384,32768,65536").split(",")]
REPEATS = int(os.environ.get("GLM53_LENGTHS_REPEATS", 3))
CHUNK = int(os.environ.get("GLM53_PREFILL_CHUNK", 5120))
LINKS = int(os.environ.get("GLM53_PREFILL_LINKS", 2))  # fabric links a direction; dispatch has cores for 2 of 4
CACHE_LEN = 122880  # whole chunks, and a multiple of 12 banks x 32 rows x 32 chips
MESH = (8, 4)
REPO = Path(__file__).resolve().parents[5]
TEXTS = [  # the first is the text of tools/make_prefill_reference.py
    "tech_reports/LLMs/llms.md",
    "tech_reports/TT-Distributed/TT-Distributed-Architecture-1219.md",
    "tech_reports/EthernetMultichip/BasicEthernetGuide.md",
]


def prompt(tokens):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(default_snapshot_dir())
    ids = [i for t in TEXTS for i in tokenizer((REPO / t).read_text())["input_ids"]]
    assert len(ids) >= tokens, f"the texts hold {len(ids)} tokens"
    return ids[:tokens]


def score(hidden, ids):
    """Per position: greedy next token, and the log-probability of the text's own next token (on the host)."""
    snapshot = default_snapshot_dir()
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        with safe_open(snapshot / index[name], "pt") as f:
            return f.get_tensor(name).float()

    norm, head = tensor("model.norm.weight"), tensor("lm_head.weight").t()
    want = torch.tensor(ids[1:] + [0])
    picks, logprobs = [], []
    for h, w in zip(hidden.split(2048), want.split(2048)):
        logp = (rms_norm(h.float(), norm, 1e-5) @ head).log_softmax(-1)
        picks.append(logp.argmax(-1))
        logprobs.append(logp.gather(1, w[:, None])[:, 0])
    return torch.cat(picks), torch.cat(logprobs)


@pytest.mark.skipif(not is_wormhole_b0(), reason="the glm_5_3_wh adapter")
@pytest.mark.skipif(not OUT, reason="GLM53_LENGTHS_DIR is not set")
@pytest.mark.timeout(0)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        torus_xy_device_params(
            fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE,
            worker_l1_size=WH_WORKER_L1_SIZE,
            l1_small_size=GLM53Config.L1_SMALL_SIZE,
        )
    ],
    indirect=True,
)
def test_prefill_lengths(mesh_device):
    out_dir = Path(OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = prompt(max(LENGTHS))
    adapter = get_adapter("glm_5_3_wh")
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = CACHE_LEN
    hf_config.mla_ccl_num_links = LINKS
    params = PrefillRunParams(
        mesh_shape=MESH,
        num_layers=LAYERS,
        first_layer_idx=FIRST,
        is_first_rank=FIRST == 0,
        is_last_rank=True,
        max_seq_len=CACHE_LEN,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=LINKS,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path(MESH),
        tp_shard_kv=True,
        overlap_shared_expert_with_dispatch=False,
    )
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 3), mesh_shape=MESH)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(2, 3), mesh_shape=MESH)
    last_layer = FIRST + LAYERS - 1

    def run(length, hidden_in, capture=None):
        """Every chunk of one prompt; returns its times in ms."""
        times = []

        def tap(layer, h):
            if layer == last_layer:
                capture.append(ttnn.to_torch(h, mesh_composer=composer)[0, 0].to(torch.bfloat16))

        runtime._on_layer_hidden = tap if capture is not None else None
        for start in range(0, length, CHUNK):
            end = min(start + CHUNK, length)
            x = runtime.make_chunk_input(ids[start:end] + [0] * (start + CHUNK - end))
            if FIRST:
                rows = torch.zeros(CHUNK, hidden_in.shape[-1], dtype=torch.bfloat16)
                rows[: end - start] = hidden_in[start:end]
                host = ttnn.from_torch(
                    rows[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                )
                ttnn.copy_host_to_device_tensor(host, x)
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            runtime.prefill_chunk(x, caches, slot_id=0, actual_start=start, actual_end=end)
            ttnn.synchronize_device(mesh_device)
            times.append((time.perf_counter() - t0) * 1000)
        return times

    results, final = {}, {}
    for length in sorted(LENGTHS, reverse=True):
        hidden_in = torch.load(out_dir / f"hidden_{FIRST - 1}_{length}.pt") if FIRST else None
        programs = mesh_device.num_program_cache_entries()
        captured = []
        run(length, hidden_in, captured)  # also compiles
        compiled = mesh_device.num_program_cache_entries() - programs
        final[length] = torch.cat(captured)[:length]
        assert torch.isfinite(final[length].float()).all(), f"{length} tokens: non-finite output"
        torch.save(final[length].clone(), out_dir / f"hidden_{last_layer}_{length}.pt")
        programs = mesh_device.num_program_cache_entries()
        runs = [run(length, hidden_in) for _ in range(REPEATS)]
        assert mesh_device.num_program_cache_entries() == programs, "a timed pass compiled programs"
        chunks = [statistics.median(c) for c in zip(*runs)]
        totals = [sum(r) for r in runs]
        results[length] = {"chunks_ms": chunks, "totals_ms": totals, "programs_compiled": compiled}
        logger.info(
            f"LENGTH {length}: {sum(chunks):.0f} ms over {len(chunks)} chunks (runs {min(totals):.0f}-{max(totals):.0f}), "
            f"chunks {[round(c) for c in chunks]}, {compiled} programs compiled"
        )
        (out_dir / f"times_{FIRST:02d}.json").write_text(json.dumps(results, indent=1))

    # A prompt is causal: a shorter one must reproduce the longest one's rows.
    longest = final[max(LENGTHS)].float()
    for length, h in sorted(final.items()):
        a, b = h.float(), longest[:length]
        error = (a - b).norm(dim=-1) / b.norm(dim=-1)
        logger.info(
            f"PREFIX {length}: row error median {error.median():.4f} max {error.max():.4f} last {error[-1]:.4f}"
        )

    if last_layer == GLM53Config.NUM_LAYERS - 1:
        picks, logprobs = score(final[max(LENGTHS)], ids)
        right = (picks[:-1] == torch.tensor(ids[1:])).float()
        for start in range(0, max(LENGTHS) - 1, CHUNK):
            s = slice(start, start + CHUNK)
            logger.info(
                f"TEXT {start}-{min(start + CHUNK, max(LENGTHS))}: next-token accuracy {right[s].mean():.4f} "
                f"loss {-logprobs[:-1][s].mean():.4f}"
            )
        for length, h in sorted(final.items()):
            got, _ = score(h, ids[:length])
            same = (got == picks[:length]).float().mean()
            logger.info(
                f"TOKENS {length}: {same:.4f} agree with the longest run, last {got[-1]} vs {picks[length - 1]}"
            )
