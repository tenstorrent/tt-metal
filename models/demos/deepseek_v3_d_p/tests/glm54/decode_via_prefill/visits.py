# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy generation on the ping-pong stages, through the runner's own streamed visit loop.

Every token is one stream epoch over the whole prefix. Rank 0 replaces the producer: it admits the prefix's chunks,
then an end record. The last stage projects the prefix's final position and publishes the token on shared storage.
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from prompts import MAX_STEPS, prompt, questions, stop, tok

import ttnn
from models.demos.common.prefill.runners import prefill_runner as r
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

SHARED_FILE_TIMEOUT_S = 300


def publish(path: Path, value: dict) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(partial, path)


def wait_for(path: Path) -> dict:
    deadline = time.monotonic() + SHARED_FILE_TIMEOUT_S
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} did not appear")
        time.sleep(0.005)
    return json.loads(path.read_text())


class Questions:
    """Rank 0's stream source: the records of one epoch per generated token, then the shutdown record."""

    def __init__(self, job: Path, audit):
        self.job, self.audit = job, audit
        self.pending = iter(())
        self.request = -1
        self.question = 0
        self.ids = None

    def _records(self):
        """The next epoch's (start, end) chunks, then None for its end record."""
        if self.ids is None:
            text, self.ids = prompt(questions[self.question])
            self.output, self.began = [], time.perf_counter()
            self.audit("prompt", question=self.question, text=text, ids=self.ids)
        self.request += 1
        n = len(self.ids)
        publish(
            self.job / f"request-{self.request:04d}.json",
            dict(question=self.question, step=len(self.output), tokens=n),
        )
        self.submitted = time.perf_counter()
        yield from ((a, min(a + r.CHUNK_SIZE, n)) for a in range(0, n, r.CHUNK_SIZE))
        yield None

    def _finish_step(self) -> None:
        """Take the token of the epoch that just drained and append it, or close the question."""
        token = wait_for(self.job / f"step-{self.request:04d}.json")["id"]
        seconds = time.perf_counter() - self.submitted
        self.audit(
            "prefill", request=self.request, seconds=seconds, chunk_size=r.CHUNK_SIZE, valid_tokens=len(self.ids)
        )
        print("TOKEN", self.question, len(self.output), token, repr(tok.decode([token])), round(seconds, 3), flush=True)
        ended = token in stop
        if not ended:
            self.ids.append(token)
            self.output.append(token)
            if len(self.output) < MAX_STEPS:
                return
        result = dict(
            question=self.question,
            prompt=questions[self.question],
            answer=tok.decode(self.output, skip_special_tokens=False),
            ids=self.output,
            ended=ended,
            generation_s=time.perf_counter() - self.began,
        )
        publish(self.job / f"answer-{self.question}.json", result)
        self.audit("answer", **result)
        self.question += 1
        self.ids = None

    def next(self):
        """(words, status, chunk) of the next stream record."""
        for record in self.pending:
            if record is None:
                return [0, 0, 0], r._STREAM_END, None
            return [0, *record], 0, record
        if self.request >= 0:
            self._finish_step()
        if self.question == len(questions):
            return [r.SHUTDOWN_METADATA_WORD] * 3, r._STREAM_END | r._STREAM_SHUTDOWN, None
        self.pending = self._records()
        return self.next()


def install(job: Path, cache: Path, audit, digest) -> None:
    """Attach the generation to the runner's visit loop. Its transport, schedule and compute stay as served."""
    init, run_epoch, serve = r._VisitIO.__init__, r._VisitIO._stream_epoch, r._VisitIO.run
    source = Questions(job, audit) if int(os.environ["OMPI_COMM_WORLD_RANK"]) == 0 else None

    def created(self, plan, layout, rank, runtime, *args, **kwargs):
        init(self, plan, layout, rank, runtime, *args, **kwargs)
        self.test_leader = layout.is_leader(rank)
        self.test_host_rows = layout.host_rows(rank, r.GLOBAL_MESH_SHAPE[0])

    def read_stream(self, before_read=None):
        if before_read is not None:
            before_read()
        words, status, chunk = source.next()
        meta = dict(r._meta_from_words(words), status=status, provided_levels=0)
        if chunk is not None:
            start, end = chunk
            ids = source.ids[start:end]
            tokens = self.runtime.make_chunk_input(ids + [0] * (r.CHUNK_SIZE - len(ids)))
            ttnn.copy(tokens, self.host.tokens)
            ttnn.deallocate(tokens)
        return meta, [self.host.tokens]

    def run(self, runtime, caches):
        self.runtime = runtime
        plan, completed, visits, current = self.plan, [], [], {}
        assert plan.interval and plan.host_return and not runtime.config.use_trace and not r.MTP_LEVELS
        terminal = len(plan.visits) - 1

        class Count:
            def layers_completed(self, first, last, slot, start, end):
                completed.append([first, last, start, end])

        runtime.set_layer_completion_sink(Count())
        visit = runtime.run_visit

        def run_visit(index, lane, inputs, kv, slot, start, end, **kwargs):
            visits.append([index, start, end])
            current.update(start=start, end=end, request=self.epoch)
            return visit(index, lane, inputs, kv, slot, start, end, **kwargs)

        runtime.run_visit = run_visit
        if plan.visits[terminal].stage == self.stage:
            _project_output(self, runtime._visits[terminal].model, runtime.hf_config, job, cache, current, audit, digest)

        def epoch(*args):
            request = self.epoch
            more = run_epoch(self, *args)
            if visits:
                audit("layer", request=request, completed=list(completed), visits=list(visits))
            completed.clear()
            visits.clear()
            return more

        self._stream_epoch = epoch
        audit(
            "start",
            stage=self.stage,
            leader=self.test_leader,
            gate_ids=sorted({k for view in runtime._visits.values() for k in view.model.loop_gates}),
            plan=[[v.stage, v.start, v.stop] for v in plan.visits],
            host_visit=plan.host_visit,
        )
        extents = serve(self, runtime, caches)
        # The views and the model hold this test's closures, which would outlive the services they reference.
        del self._stream_epoch, runtime.run_visit
        audit("done", forwards=self.epoch - 1)
        return extents

    r._VisitIO.__init__, r._VisitIO.run = created, run
    if source is not None:
        r._VisitIO._read_stream = read_stream


def _project_output(io, model, cfg, job, cache, current, audit, digest) -> None:
    """Project the prefix's last position after the terminal visit. The host that holds its row publishes the token."""
    assert not model.kv_only_last_layer
    mesh = io.mesh
    tail = r.ADAPTER._checkpoint.tensors({"norm": "model.language_model.norm.weight", "head": "lm_head.weight"})
    audit(
        "output_source",
        head_shape=list(tail["head"].shape),
        head_sha256=digest(tail["head"]),
        norm_sha256=digest(tail["norm"]),
        eps=cfg.rms_norm_eps,
    )
    head, gain = tail["head"].float(), tail["norm"].float()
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
    layers, columns = model._run_layers, int(mesh.shape[1])
    rows = r.CHUNK_SIZE // int(mesh.shape[0])

    def host_row(t, position) -> torch.Tensor:
        chips = ttnn.get_device_tensors(t)[position // rows * columns :][:columns]
        return torch.cat([ttnn.to_torch(c.cpu()).reshape(rows, -1)[position % rows] for c in chips]).float()

    def project(*args, **kwargs):
        hidden, _ = layers(*args, **kwargs)
        # The compile-time warm-up runs before any request.
        request = wait_for(job / f"request-{current['request']:04d}.json") if current else None
        if request and current["end"] == request["tokens"]:
            normed = final_norm(hidden)
            position = request["tokens"] - 1 - current["start"]
            if io.test_host_rows[0] <= position // rows < io.test_host_rows[1]:
                last, raw = host_row(normed, position), host_row(hidden, position)
                check = F.rms_norm(raw, (cfg.hidden_size,), weight=gain, eps=cfg.rms_norm_eps)
                logits, alternative = F.linear(last, head), F.linear(check, head)
                assert torch.isfinite(logits).all() and torch.isfinite(alternative).all()
                values, top = logits.topk(5)
                if request["step"] == 0:
                    torch.save(
                        dict(hidden=raw, normed=last, logits=logits), job / f"last-q{request['question']}.pt"
                    )
                publish(
                    job / f"step-{current['request']:04d}.json",
                    dict(
                        id=int(top[0]),
                        top=top.tolist(),
                        logits=values.tolist(),
                        cpu_norm_id=int(alternative.argmax()),
                        norm_rel_l2=float((last - check).norm() / check.norm()),
                        question=request["question"],
                        step=request["step"],
                        position=request["tokens"] - 1,
                    ),
                )
            ttnn.deallocate(normed)
        # The served terminal visit has no output.
        ttnn.deallocate(hidden)
        return None, None

    model._run_layers = project
