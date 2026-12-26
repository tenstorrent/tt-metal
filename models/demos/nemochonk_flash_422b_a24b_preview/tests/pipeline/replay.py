# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""F1 and F4 checks outside the throughput interval, including all live rows and layer state."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import margin_hits, within_tolerance
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.prediction_cache import prediction_tiles, score_projections
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import metrics
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table, value_projections
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import input_row
from models.demos.nemochonk_flash_422b_a24b_preview.tt.endpoints import ValidationHead
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def validation_params(rank, *, use_trace=False):
    """Use the serving profile but retain the last residual for the vocabulary head."""
    from models.demos.common.prefill.runners import prefill_runner as runner

    return PrefillRunParams(
        mesh_shape=runner.GLOBAL_MESH_SHAPE,
        num_layers=26,
        first_layer_idx=26 * rank,
        is_first_rank=rank == 0,
        is_last_rank=rank == 1,
        max_seq_len=runner.MAX_SEQ_LEN,
        chunk_size=runner.CHUNK_SIZE,
        num_users=runner.NUM_USERS,
        capacity_factor=runner.CAPACITY_FACTOR,
        num_links=2,
        gate_mode_name=runner.ADAPTER.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=runner.ADAPTER.weight_cache_path(tuple(runner.GLOBAL_MESH_SHAPE), runner.SP_AXIS),
        tp_shard_kv=runner.TP_SHARD_KV,
        forward_chunks=runner.FORWARD_CHUNKS,
        use_trace=use_trace,
        sp_axis=runner.SP_AXIS,
        tp_axis=runner.TP_AXIS,
    )


def full_head(mesh, ref):
    """Construct the same full-vocabulary device projection for replay and free generation."""
    gamma_read, gamma, weights = ref.head_weights()
    return ValidationHead(mesh, gamma_read, gamma, ref.eps, weights), weights.shape[0]


@dataclass(frozen=True)
class ReplayCase:
    root: Path
    tokens: list[int]
    stored: Path | None = None
    tail: int | None = None
    held_out: bool = False

    @property
    def slot(self):
        return 8 if self.held_out else 7

    @property
    def trace_slot(self):
        return self.slot + 6

    def requests(self, prepare, *, width=1):
        return [
            prepare(chunks, rows, index=i)
            for i, (chunks, rows) in enumerate(prompt_forwards(self.tokens, self.trace_slot, width))
        ]


def prompt_forwards(tokens, slot, width, *, allow_partial=False):
    """Keep archived reference replays chunk-aligned unless explicitly testing a short request."""
    if width not in (1, 4) or not tokens or (len(tokens) % CHUNK and not allow_partial):
        raise ValueError("Expected one or four lanes and complete prompt chunks")
    for begin in range(0, len(tokens), width * CHUNK):
        starts = range(begin, min(begin + width * CHUNK, len(tokens)), CHUNK)
        chunks = pad_chunks([PrefillChunk(slot, start, min(start + CHUNK, len(tokens))) for start in starts], width)
        rows = [input_row(tokens[c.actual_start : c.actual_end] if not c.is_empty else [], CHUNK) for c in chunks]
        yield chunks, rows


TAIL_LENGTH = 50_000
TAIL_SEED = 51_200
TAIL_EAGER_SLOT, TAIL_REPLAY_SLOT = 9, 10


def checked_tail_replay(runtime, run):
    """Check both stages against the mode selected when the worker compiled."""
    if not runtime._use_tail_trace:
        return run()
    controller = (runtime._tail_traces or {}).get(False)
    if controller is None:
        # The worker can fall back to eager on low trace space. Drain both
        # streams before reporting the missing coverage to avoid stranding a peer.
        planes = run()
        calls = 0
    else:
        with patch.object(controller, "replay", wraps=controller.replay) as observed:
            planes = run()
            calls = observed.call_count
    counts = tuple(ttnn.distributed_context_allgather_int(calls))
    if counts != (1, 1):
        raise RuntimeError(f"Expected one short F1 replay per stage at 50,000 tokens, saw {counts}")
    return planes


def run_exact_tail(runtime, case, prepare, run_stream, *, replaying):
    """Compare a cold eager slot with a traced slot already populated beyond the new end."""
    if not case.held_out or len(case.tokens) < TAIL_SEED:
        raise ValueError("Exact tail requires the long held-out prompt")
    width = runtime.config.forward_chunks
    slot = TAIL_REPLAY_SLOT if replaying else TAIL_EAGER_SLOT
    assert slot not in runtime._prefixes
    for length in (TAIL_SEED, TAIL_LENGTH) if replaying else (TAIL_LENGTH,):
        # Each run must drain before reusing any persistent input address for the shorter prompt.
        batches = prompt_forwards(case.tokens[:length], slot, width, allow_partial=True)
        run_stream([prepare(chunks, rows, index=i) for i, (chunks, rows) in enumerate(batches)])
        assert runtime._prefixes[slot] == length


def held_out_case(primary, root, stored, cfg, *, digests=None):
    """Reuse the resident model on a distinct prompt with the last layer table retained."""
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import checkpoint_replay

    root = Path(root)
    stored = Path(stored) if stored else None
    original, weights = checkpoint_replay(root, stored, cfg, layer_tail_chunks=1)
    if stored is not None and (not digests or weights != digests):
        raise ValueError("Held-out replay used different routed weights")
    tokens, size = original["tokens"], original["chunk_size"]
    first = json.loads((primary.root / "manifest.json").read_text())
    if not first.get("inputs") or first["inputs"] != original["inputs"]:
        raise ValueError("Held-out replay uses different checkpoint inputs")
    if size != CHUNK or not tokens or len(tokens) % CHUNK or tokens == primary.tokens:
        raise ValueError("Expected a distinct held-out prompt with complete 2,560-token chunks")
    return ReplayCase(root, tokens, stored, tail=1, held_out=True)


def check_real_prompt(
    mesh, runtime, state, root, tokens, forward, *, slot=7, stored_root=None, layer_tail_chunks=None, held_out=False
):
    """Compare one continuous request to the independent per-chunk CPU replay."""

    def run(chunks, inputs, observe, on_write=None):
        saved = runtime._on_layer_hidden
        runtime._on_layer_hidden = observe
        try:
            if on_write is None:
                forward(chunks, inputs)
            else:
                # Only the eager check observes each write. A trace uses the original completion transport.
                sink = SimpleNamespace(layers_completed=on_write)
                with patch.object(runtime, "_layer_completion_sink", sink):
                    forward(chunks, inputs)
        finally:
            runtime._on_layer_hidden = saved

    assert runtime.config.is_last_rank == (runtime.model.stage.layout.layers[-1] == 51)
    return check_prompt_layers(
        mesh,
        runtime.model,
        runtime.ref,
        state,
        root,
        tokens,
        run,
        slot=slot,
        width=runtime.config.forward_chunks,
        stored_root=stored_root,
        layer_tail_chunks=layer_tail_chunks,
        held_out=held_out,
    )


def head_tiles(streams, *, full):
    """Take the same shard-local rows before the model releases the final residual."""
    return [ttnn.slice(streams, [0, 0, row, 0], [1, 1, row + 32, 4224]) for row in range(0 if full else 608, 640, 32)]


def read_logits(terminal, head, composer, vocab, *, ref, hidden, start, labels=None, capture=None):
    """Score local 32-token tiles on four SP rows without materializing a full chunk of logits."""

    def project(tile):
        return ttnn.to_torch(head(tile), mesh_composer=composer).reshape(-1, vocab)

    last = project(terminal.pop())
    if hidden is None:
        return last[-32:], None
    if len(hidden) != CHUNK:
        raise ValueError("Expected a full chunk of CPU final norms")

    def projections():
        # Mesh row i contains consecutive tokens [640*i, 640*(i+1)).
        # Each read returns 32 tokens from each row, concatenated in SP order.
        positions = prediction_tiles(CHUNK)
        if len(terminal) != len(positions) - 1:
            raise ValueError("Missing validation head tiles")
        for ids, tile in zip(positions[:-1], terminal, strict=True):
            yield ids.flatten(), project(tile)
        yield positions[-1].flatten(), last

    return last[-32:], score_projections(ref, hidden, start, projections(), labels=labels, capture=capture)


def check_prompt_layers(
    mesh,
    model,
    ref,
    state,
    root,
    tokens,
    run,
    *,
    slot=7,
    stored_root=None,
    layer_tail_chunks=None,
    held_out=False,
    width=1,
):
    """Share layer, live state, routing and logit checks between standalone and distributed runs."""
    root = Path(root)
    prefix = "Flash"
    if held_out:
        prefix += " held-out"
    references = [("replay", root)]
    if stored_root is not None:
        references.append(("packed", Path(stored_root)))
    if not tokens or len(tokens) % CHUNK:
        raise ValueError("The full-chunk replay needs complete 2,560-token chunks")
    layer_start = 0 if layer_tail_chunks is None else len(tokens) - layer_tail_chunks * CHUNK
    # The final norm is retained for all chunks even when per-layer state is kept only at the end.
    full = os.getenv("M5_REPLAY_ALL_POSITIONS") == "1"
    output = os.environ.get("M5_CAPTURE_BOUNDARY")
    inspect_values = width == 1 and bool(output)
    print(
        f"{prefix} replay coverage tokens={len(tokens)} layer_start={layer_start} stride={CHUNK} "
        f"all={int(full)} windows={int(layer_tail_chunks is not None)} stored={int(stored_root is not None)} "
        f"value_controls={int(inspect_values)}"
    )
    high_margin = 0
    high_matches = 0
    last_rank = model.stage.layout.layers[-1] == 51
    layout = model.stage.layout
    read = live_table(mesh, model.stage, state, ref.cfg)
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    failures = []
    labels = None
    capture = None
    # Both stages already read the residual and live state outside trace timing.
    # Each DSA layer follows another layer on the same stage.
    value_layers = layout.dsa if inspect_values else ()
    pending_values = {}
    if last_rank:
        if output:
            capture = Path(output)
            if held_out:
                capture /= "held-out"
            capture.mkdir(mode=0o700, parents=True, exist_ok=True)
        if full and (folder := os.getenv("M5_REFERENCE_TOP1")):
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.prediction_cache import ReferenceTop1

            labels = ReferenceTop1(folder, ref)
        head, vocab = full_head(mesh, ref)

    # Verify both ranks have every requested boundary before either enters D2D.
    for begin in range(0, len(tokens), CHUNK):
        expected = load_file(root / f"{begin}-embed.safetensors")["embed"]
        torch.testing.assert_close(
            ref.embed_weight()[tokens[begin : begin + CHUNK]].float(), expected.float(), rtol=0, atol=0
        )

    def score(start, label, i, name, actual, expected):
        result = metrics(actual, expected)
        pcc, err = result["pcc"], result["nrmse"]
        print(f"{prefix} {label} start={start} layer={i} field={name} PCC={pcc:.7f} NRMSE={err:.7f}")
        if not within_tolerance(pcc, err):
            failures.append((label, start, i, name, pcc, err))

    def score_state(i, start, end):
        if start < layer_start:
            return
        live = read(i, slot, end)
        for label, directory in references:
            with safe_open(str(directory / f"{start}-L{i}.safetensors"), framework="pt") as record:
                for key, tensor in live.items():
                    score(start, label, i, key, tensor, record.get_tensor("post." + key))

    def on_write(i, stop, user, start, end):
        # The next lane can overwrite this same slot's recurrent state. Check it
        # synchronously before advancing, even when four lanes belong to one user.
        assert stop == i + 1 and user == slot and end == start + CHUNK
        writes.append((i, start))
        score_state(i, start, end)

    def observe(i, streams):
        from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import routing_ids

        observed.append(i)
        if active[-1].actual_start < layer_start and i != 51:
            return
        layer = model.layers[i - layout.layers[0]]
        routes = routing_ids(layer, width) if layer.ffn == "moe" else None
        for lane, chunk in enumerate(active):
            start = chunk.actual_start
            if i != 51 and start < layer_start:
                continue
            part = streams
            if width > 1:
                row = lane * (CHUNK // 4)
                part = ttnn.slice(streams, [0, 0, row, 0], [1, 1, row + CHUNK // 4, 4224])
            if i == 51:
                terminal[start] = head_tiles(part, full=full)
            if start >= layer_start:
                score_layer(i, start, part, None if routes is None else routes[lane])

    def score_layer(i, start, part, routes):
        layer = model.layers[i - layout.layers[0]]
        live = read(i, slot, start + CHUNK) if width == 1 else {}
        values = ttnn.to_torch(part, mesh_composer=composer)
        rows = values.reshape(CHUNK, 4, 3, 1408).transpose(1, 2).reshape(-1, 5632)
        if i + 1 in value_layers:
            pending_values[i + 1, start] = value_projections(ref, i + 1, rows)
        if routes is not None:
            ids = layer.feed_forward.checkpoint_ids[routes]
        for label, directory in references:
            with safe_open(str(directory / f"{start}-L{i}.safetensors"), framework="pt") as record:
                target = record.get_tensor("out")
                score(start, label, i, "out", rows, target)
                for key, tensor in live.items():
                    score(start, label, i, key, tensor, record.get_tensor("post." + key))
                if label == "replay" and i in value_layers:
                    controls = pending_values.pop((i, start))
                    target_v = record.get_tensor("post.value")[start:]
                    actual_v = live["value"][start:]
                    local = {k: metrics(v, target_v) for k, v in controls.items()}
                    local["observed"] = metrics(actual_v, target_v)
                    local["observed_vs_packed"] = metrics(actual_v, controls["packed"])
                    print(f"{prefix} DSA value start={start} layer={i} {json.dumps(local, allow_nan=False)}")
                if routes is not None:
                    hits = int((record.get_tensor("router").gather(1, ids) > 0).sum())
                    print(f"{prefix} {label} picks start={start} layer={i} matched={hits} picks={ids.numel()}")
            if i >= 49 and label == "replay":
                diff = (rows.float() - target.float()).reshape(CHUNK, -1).norm(dim=1)
                scale = target.float().reshape(CHUNK, -1).norm(dim=1)
                relative = diff / scale.clamp_min(1e-12)
                worst = diff.square().topk(8)
                print(
                    f"{prefix} tail start={start} layer={i} median={relative.median().item():.7f} p99={relative.quantile(.99).item():.7f} top8_share={(worst.values.sum()/diff.square().sum().clamp_min(1e-24)).item():.7f} positions={worst.indices.tolist()}"
                )
                if capture is not None:
                    save_file({"out": rows.cpu().contiguous()}, capture / f"{start}-L{i}.safetensors")

    for chunks, inputs in prompt_forwards(tokens, slot, width):
        active = [c for c in chunks if not c.is_empty]
        observed, writes, terminal = [], [], {}
        if width == 1:
            run(chunks, inputs, observe)
        else:
            run(chunks, inputs, observe, on_write)
            assert writes == [(i, c.actual_start) for i in layout.layers for c in active]
        assert observed == list(layout.layers), (active, observed, layout.layers)
        assert not pending_values
        if not last_rank:
            continue
        for chunk in active:
            start = chunk.actual_start
            hidden = None
            if full or layer_tail_chunks is not None:
                hidden = load_file(root / f"{start}-final_norm.safetensors")["final_norm"]
            last_tile, report = read_logits(
                terminal.pop(start),
                head,
                composer,
                vocab,
                ref=ref,
                hidden=hidden if full else None,
                start=start,
                labels=labels,
                capture=capture / f"{start}-choices.safetensors" if capture is not None and full else None,
            )
            if report is not None:
                print(f"{prefix} all predictions start={start} {json.dumps(report, allow_nan=False)}", flush=True)
                if report["matched"] != report["eligible"] or report["eligible"] == 0:
                    failures.append(("replay", start, 51, "all_high_margin", report["matched"], report["eligible"]))
            logits = last_tile[-1:]
            for label, directory in references:
                expected = load_file(directory / f"{start}-logits.safetensors")["logits"]
                score(start, label, 51, "logits", logits, expected)
                actual_id, expected_id = int(logits.argmax()), int(expected.argmax())
                best = expected.flatten().float().topk(2).values
                print(
                    f"{prefix} {label} last start={start} top1={actual_id} reference={expected_id} "
                    f"gap={float(best[0] - best[1]):.6f}"
                )
                if actual_id != expected_id:
                    failures.append((label, start, 51, "top1", actual_id, expected_id))
            if layer_tail_chunks is not None:
                # Fix the probes before inspecting any predictions. Use the
                # checkpoint FP32 CPU head on the recorded final norm.
                target = ref.logits(hidden[-32:])
                score(start, "replay", 51, "window", last_tile, target)
                correct, eligible = margin_hits(last_tile, target)
                high_margin += eligible
                high_matches += correct
                print(f"{prefix} window start={start} eligible={eligible} matched={correct}")
    if last_rank and layer_tail_chunks is not None:
        print(f"{prefix} high_margin matched={high_matches} eligible={high_margin} required=8")
        if high_margin < 8 or high_matches != high_margin:
            failures.append(("replay", start, 51, "high_margin", high_matches, high_margin))
    return [("held-out", *failure) for failure in failures] if held_out else failures


def _compare_live_state(runtime, state, first, second, length):
    """Check every live owner and layer on two disjoint executions."""
    layout = runtime.model.stage.layout
    read = live_table(runtime.mesh_device, runtime.model.stage, state, runtime.ref.cfg)
    fields = 0
    for layer in runtime.model.layers:
        a = read(layer.layer, first, length)
        b = read(layer.layer, second, length)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        fields += len(a)
    return layout.layers[0], fields


def compare_replayed_state(runtime, state, first, second, length, *, held_out=False):
    start, fields = _compare_live_state(runtime, state, first, second, length)
    prefix = "Flash held-out" if held_out else "Flash"
    print(f"{prefix} trace state start_layer={start} fields={fields} length={length} exact=True")


def live_tail_planes(composed, width):
    """Undo SP packing on the receiving rank. Every chunk in the last forward starts on a full stripe."""
    if width not in (1, 4) or composed.dtype != torch.bfloat16 or composed.shape != (1, 3, width * CHUNK, 5632):
        raise ValueError("Expected three BF16 Flash socket planes")
    live = (TAIL_LENGTH - 1) % (width * CHUNK) + 1
    ordered = composed.reshape(3, 4, width, CHUNK // 4, 5632).transpose(1, 2).reshape(3, -1, 5632)
    return ordered[:, :live, :].contiguous()


def check_exact_tail(runtime, state, seam_rows):
    """Include both stages' recurrent state and all KV pages through the padded migration boundary."""
    assert runtime._prefixes[TAIL_EAGER_SLOT] == runtime._prefixes[TAIL_REPLAY_SLOT] == TAIL_LENGTH
    start, fields = _compare_live_state(runtime, state, TAIL_EAGER_SLOT, TAIL_REPLAY_SLOT, TAIL_LENGTH)
    assert fields == 58
    assert seam_rows == (TAIL_LENGTH - 1) % (runtime.config.forward_chunks * CHUNK) + 1
    print(
        f"Flash exact tail start_layer={start} F={runtime.config.forward_chunks} fields={fields} "
        f"seed={TAIL_SEED} length={TAIL_LENGTH} seam_rows={seam_rows} exact=True",
        flush=True,
    )
