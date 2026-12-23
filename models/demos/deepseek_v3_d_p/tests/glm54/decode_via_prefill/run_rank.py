# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the SC4 prefill pipeline and replace the serving loop with greedy generation."""

import gc
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from prompts import prompt, questions, stop, tok

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

job = Path(os.environ["GLM54_RUN_DIR"])
orig = job / "reference"
ck = Path(os.environ["GLM54_HF_MODEL"])
cache = Path(os.environ["PREFILL_TTNN_CACHE"]) / "glm_5_4_bh_32dev/8x4"
logrank = os.getenv("OMPI_COMM_WORLD_RANK", socket.gethostname())


def audit(kind, **kw):
    row = dict(event=kind, host=socket.gethostname(), rank=logrank, **kw)
    with (job / f"evidence-{logrank}.jsonl").open("a") as f:
        print(json.dumps(row, ensure_ascii=False), file=f)
    if kind not in ("gate_forward", "layer", "moe", "file", "tail"):
        print("PROOF", json.dumps(row, ensure_ascii=False), flush=True)


import importlib

syn = importlib.import_module("models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates")


def forbidden(*args, **kwargs):
    audit("SYNTHETIC_FORBIDDEN")
    raise RuntimeError("Synthetic gate weights prohibited")


syn.synthetic_gates = syn.synthetic_gate_weights = forbidden
# Install the guard before the adapter can import either factory.
from models.demos.common.prefill.runners import prefill_runner as r  # isort: skip

adapter = r.ADAPTER
assert adapter.name == "glm_5_4" and Path(adapter.hf_model_path) == ck and not r.USE_TRACE
assert r.NUM_LAYERS == 106 and r.CHUNK_SIZE == 5120 and not r.MTP_LEVELS
# Keep the last FFN and residual so the final rank can produce logits.
params = r.PrefillRunParams


def full(**kw):
    kw["kv_only_last_layer"] = False
    return params(**kw)


r.PrefillRunParams = full
getcache = adapter.weight_cache_path


def checked(*a, **kw):
    path = getcache(*a, **kw)
    assert path == cache
    audit(
        "checkpoint",
        path=str(ck),
        cache=str(path),
        manifest_sha256=hashlib.sha256((path / "source.json").read_bytes()).hexdigest(),
        guard=True,
    )
    return path


adapter.weight_cache_path = checked
gates = adapter.loop_gate_weights


def gates_checked(hf_config):
    weights = gates(hf_config)
    assert len(weights) == 2 and hf_config.loop_gate_eps == torch.finfo(torch.float32).eps
    for i, g in enumerate(weights):
        assert g["norm_weight"].dtype == torch.bfloat16 and torch.all(g["norm_weight"] == 1)
        hashes = {}
        for key in ("weight", "bias"):
            data = g["proj_" + key].contiguous().view(torch.uint8).numpy().tobytes()
            assert data == (orig / f"loop_region_gate_1_{i}.{key}").read_bytes()
            hashes[key] = hashlib.sha256(data).hexdigest()
        audit("gate_source", gate=i + 1, hf_byte_match=True, sha256=hashes, eps=hf_config.loop_gate_eps)
    return weights


adapter.loop_gate_weights = gates_checked
moe = adapter.moe_block_nonrouted_weights


def moe_checked(layer_idx, *a, **kw):
    w = moe(layer_idx, *a, **kw)
    audit("moe", layer=layer_idx, router_shape=list(w["router_weight"].shape))
    return w


adapter.moe_block_nonrouted_weights = moe_checked
import loguru


def record(msg):
    m = msg.record["message"]
    if "Loaded cache for " in m:
        path = m.split("Loaded cache for ")[1].split(" of shape")[0]
        audit("file", path=path)


loguru.logger.add(record, level="DEBUG", filter=lambda s: "Loaded cache for " in s["message"])

barrier = ttnn.distributed_context_barrier


def digest(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()


def serve(runtime, kv, mesh, cfg, layout, rank, is_first_rank):
    audit("compiled", stage=rank, layers=len(runtime.model.layers), mesh=list(mesh.shape))
    assert (
        layout.num_ranks == 4
        and tuple(mesh.shape) == (8, 4)
        and runtime.model.num_layer_passes == [26, 28, 28, 24][rank]
    )
    assert not runtime.model.kv_only_last_layer and cfg.model_type == "glm_loop_text"
    assert not runtime.receives_indexer_indices and not runtime.forwards_indexer_indices
    model = runtime.model
    assert list(model.loop_gates) == ([rank] if rank in (1, 2) else [])
    buffers = r.SocketBuffers(metadata=None)

    def host(t):
        return ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=(-2, -1), mesh_shape=(8, 4))
        ).reshape(5120, -1)

    if rank in (1, 2):
        gate = model.loop_gates[rank]
        real_beta = gate.beta

        def direct(k):
            p = orig / f"loop_region_gate_1_{rank-1}.{k}"
            return torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.bfloat16).float()

        w = direct("weight").view(1, -1)
        b = direct("bias")

        def measured(x):
            beta = real_beta(x)
            # Read the actual beta that the forward consumes, including its TP copies.
            x_cpu = host(x)[:n].float()
            got = host(beta)[:n].float()
            want = F.linear(F.rms_norm(x_cpu, (cfg.hidden_size,)), w, b).sigmoid()
            error = float((got - want).abs().max())
            assert got.shape == (n, 4) and torch.isfinite(got).all() and torch.isfinite(want).all()
            audit(
                "gate_forward",
                gate=rank,
                question=question_idx,
                token=step,
                n=n,
                max_abs=error,
                actual=float(got[-1, 0]),
                reference=float(want[-1, 0]),
                copies_equal=bool(torch.equal(got, got[:, 0:1].expand_as(got))),
            )
            if step == 0:
                torch.save(
                    dict(x=x_cpu.clone(), tt_beta=got.clone(), cpu_beta=want.clone()),
                    job / f"gate{rank}-q{question_idx}.pt",
                )
                print("BETA", rank, question_idx, n, error, flush=True)
            return beta

        gate.beta = measured
    if rank == 3:
        # The cached final norm runs on TT, the checkpoint LM head on host.
        tail = adapter._checkpoint.tensors({"norm": "model.language_model.norm.weight", "head": "lm_head.weight"})
        audit(
            "output_source",
            head_shape=list(tail["head"].shape),
            head_sha256=digest(tail["head"]),
            norm_sha256=digest(tail["norm"]),
            eps=cfg.rms_norm_eps,
        )
        head = tail["head"].float()
        gain = tail["norm"].float()
        assert head.shape == (cfg.vocab_size, cfg.hidden_size)
        final_norm = TtDistributedRmsNorm(
            mesh_device=mesh,
            emb_dim=cfg.hidden_size,
            epsilon=cfg.rms_norm_eps,
            cluster_axis=1,
            num_links=2,
            topology=model.tp_topology,
            weight_cache_path=cache,
            cache_name_prefix="norm",
            use_fused=True,
        )
        layers = model._run_layers

        def capture(*a, **kw):
            h, idx = layers(*a, **kw)
            y = final_norm(h)
            # Release rank 0's timer only after the last device has finished.
            # The host copies, CPU projection and greedy choice follow this barrier.
            ttnn.synchronize_device(mesh)
            barrier()
            last = host(y)[n - 1].float().clone()
            ttnn.deallocate(y)
            raw = host(h)[n - 1].float().clone()
            check = F.rms_norm(raw, (cfg.hidden_size,), weight=gain, eps=cfg.rms_norm_eps)
            logit = F.linear(last, head)
            alt = F.linear(check, head)
            assert torch.isfinite(logit).all() and torch.isfinite(alt).all()
            vals, inds = logit.topk(5)
            scores.update(
                id=int(inds[0]),
                top=inds.tolist(),
                logits=vals.tolist(),
                cpu_norm_id=int(alt.argmax()),
                norm_rel_l2=float((last - check).norm() / check.norm()),
            )
            if step == 0:
                torch.save(dict(hidden=raw, normed=last, logits=logit), job / f"last-q{question_idx}.pt")
            return h, idx

        model._run_layers = capture

    class Count:
        def layers_completed(self, a, z, slot, start, end):
            completed.extend(range(a, z))

    runtime.set_layer_completion_sink(Count())
    barrier()
    mesh.clear_loaded_sub_device_manager()
    receiver, sender = r.build_d2d_pipeline_endpoints(
        mesh,
        layout,
        rank,
        5120,
        cfg.hidden_size,
        inbound_tail=tuple(runtime.loop_handoff_segments()) if runtime.receives_loop_handoff else (),
        outbound_tail=tuple(runtime.loop_handoff_segments()) if runtime.sends_loop_handoff else (),
    )
    inbound, outbound = r.D2DBoundary(receiver), r.D2DBoundary(sender)
    barrier()
    audit(
        "start",
        stage=rank,
        gate_ids=list(model.loop_gates),
        handoff_in=runtime.receives_loop_handoff,
        handoff_out=runtime.sends_loop_handoff,
    )
    count = 0
    # Recompute the entire prefix at offset zero. Position n-1 is the final real token.
    for question_idx, q in enumerate(questions):
        generation_start = time.perf_counter()
        text, ids = prompt(q)
        output = []
        if rank == 0:
            audit("prompt", question=question_idx, text=text, ids=ids)
        for step in range(80):
            # A single monotonic clock on rank 0 spans all stages and handoffs.
            barrier()
            start = time.perf_counter()
            n = len(ids)
            assert n <= 640  # Keep these short prompts in the first sequence-parallel shard.
            scores = {}
            completed = []
            meta = r._meta_from_words([0, 0, n])
            r._lease_grant_receive(inbound)
            if is_first_rank:
                inp = runtime.make_chunk_input(ids + [0] * (5120 - n))
                extras = None
            else:
                inp, extras, received = r._d2d_recv(receiver, buffers)
                assert (received["slot_id"], received["actual_start"], received["actual_end"]) == (0, 0, n)
                ttnn.deallocate(buffers.metadata)
                buffers.metadata = None
            r._lease_reclaim(inbound, outbound)
            out = runtime.prefill_chunk(
                inp,
                kv,
                slot_id=0,
                actual_start=0,
                actual_end=n,
                request_id=count,
                loop_handoff=extras if runtime.receives_loop_handoff else None,
            )
            if sender is not None:
                r._d2d_send(sender, out, rank, meta)
                sender.release_fabric_links()
            if rank != 3:
                barrier()  # Matches the barrier in capture() on the last stage.
            if rank == 0:
                elapsed = time.perf_counter() - start
                audit("prefill", request=count, seconds=elapsed, chunk_size=5120, valid_tokens=n)
            event = job / f"step-{count:04d}.json"
            if rank == 3:
                assert scores
                scores.update(question=question_idx, step=step, position=n - 1, step_s=time.perf_counter() - start)
                event.write_text(json.dumps(scores))
            audit("layer", request=count, ack_ids=completed)
            barrier()
            # Rank 3 publishes the greedy ID on shared storage before the barrier.
            result = json.loads(event.read_text())
            next_id = result["id"]
            count += 1
            if rank == 0:
                print(
                    "TOKEN",
                    question_idx,
                    step,
                    next_id,
                    repr(tok.decode([next_id], skip_special_tokens=False)),
                    round(time.perf_counter() - start, 3),
                    flush=True,
                )
            if next_id in stop:
                break
            ids.append(next_id)
            output.append(next_id)
        if rank == 0:
            answer = tok.decode(output, skip_special_tokens=False)
            result = dict(
                question=question_idx,
                prompt=q,
                answer=answer,
                ids=output,
                ended=next_id in stop,
                generation_s=time.perf_counter() - generation_start,
            )
            (job / f"answer-{question_idx}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            audit("answer", **result)
    r._lease_reclaim(r.D2DBoundary(), outbound)
    ttnn.synchronize_device(mesh)
    barrier()
    receiver = sender = inbound = outbound = None
    if rank == 3:
        model._run_layers = layers
    if rank in (1, 2):
        gate.beta = real_beta
    gc.collect()
    audit("done", forwards=count)


if __name__ == "__main__":
    r._serve_request = serve
    r.main()
    audit("clean_shutdown")
