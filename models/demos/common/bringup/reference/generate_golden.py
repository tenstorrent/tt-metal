# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Goldens step: run the CPU reference once over one ladder rung and store every boundary (format in golden.py).

    python -m models.demos.common.bringup.reference.generate_golden --spec S --rung s4096

The reference runs every layer up to the last selected one, because a layer's input depends on all layers before it;
layers after it are skipped (F40), and with them the model-level outputs (final norm, top-32, logits), which the ladder
only compares when the stack ends at the model's last layer. With a layer subset in the spec, only the selected layers'
boundaries and state are stored, and every chunk also stores the
block input of the first layer of each contiguous run of selected layers, so the device can restart there.
Boundaries are stored for every chunk if the rung sets ``full_dumps``, else only for the last chunk. A rung's
``step_dump_layers`` (F159) limits the per-step boundaries to those layers; the other selected layers store only their
``out`` at the dumped chunks (F161; a run start also keeps its ``in``) (a full model: the step tests run on the representative layers, the ladder and
the contract read every layer's ``out`` and state). ``outs_every_chunk`` (F160) also stores every layer's ``out`` on the
chunks that are not dumped (per-chunk layer errors over a long rung without per-step dumps).
Rungs with ``golden: <other>`` reuse that rung's golden and are skipped here.
GL.1 (owner 2026-12-16, long-history goldens): a rung that owns its golden may set ``layers`` (the golden then holds
those layers only, the reference runs 0..max of them) and ``text`` (a reference/texts.py text, e.g. ``agentic_cc``,
instead of the canonical prompt; refused when it would repeat), and ``layer0_input: dumped``: layer 0's block input and
the model's ``embed`` (the embedding of the tokens, which the ladder computes itself and drift never feeds) stored only
at the dumped chunks, not on every chunk (a 64-chunk 8192 rung: 43 + 11 GB).
GL.4 (owner 2026-12-16, the packed 4x2k long golden): a rung with ``text`` may set ``text_offset``: its tokens are the
text's [offset, offset + seq) (each request of a packed check its own slice); refused when the slice runs past the
text; the manifest records it and the golden dir carries ``_o<offset>`` (golden.rung_dirname).

State: each layer stores its own names (``spec.state_names``). Tensors in ``state.fixed`` (recurrent state, conv tail)
do not grow along the sequence, so the state at a chunk start cannot be sliced from the final one: they are also stored
as the state before every dumped chunk (``kv_cache/layer_{i}_at_{start}``) and, on the serving-contract rung, after
``seq - tests.contract_tail_pad`` tokens (one extra partial chunk from the last chunk's snapshot).

Records golden_layers, golden_chunks, golden_hash_ok, cpu_seconds, text_top5_acc_last_chunk.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict

import torch
from safetensors.torch import save_file

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.core.metrics import cpu_threads
from models.demos.common.bringup.reference.golden import (
    LOGITS_TAIL,
    TARGET_NUMERICS,
    TOPK,
    content_hash,
    load_spec,
    official_dir,
    reference_at,
    rung_dir,
    store_dtype,
    text_tokens,
    write_manifest,
)


def run_starts(selected: list[int]) -> list[int]:
    """First layer of each contiguous run: [0, 1, 5, 6, 9] -> [0, 5, 9]."""
    return [layer for k, layer in enumerate(selected) if k == 0 or selected[k - 1] != layer - 1]


def golden_layers(spec, rung: dict) -> list[int]:
    """The layers a rung's own golden holds: its ``layers`` (GL.1), else the spec's subset."""
    from models.demos.common.bringup.core.spec import parse_layers

    if "layers" in rung and not rung.get("golden"):
        return sorted(parse_layers(rung["layers"], spec.num_layers))
    return spec.layers()


def rung_tokens(spec, rung: dict, seq: int) -> tuple[torch.Tensor, dict | None]:
    """The rung's token ids: its ``text`` (reference/texts.py, GL.1) or the canonical prompt (text_tokens). A text
    shorter than the rung is refused: a golden never runs a repeated text. GL.4: ``text_offset`` takes the text's
    [offset, offset + seq), refused when that runs past the text."""
    which = rung.get("text")
    off = rung.get("text_offset")
    if not which:
        if off is not None:
            raise SystemExit(f"rung {rung['name']}: text_offset needs a text (the canonical prompt has no offset)")
        return text_tokens(spec, seq), None
    from models.demos.common.bringup.reference import texts

    off = int(off or 0)
    if off < 0:
        raise SystemExit(f"rung {rung['name']}: text_offset {off} < 0")
    ids, info = texts.tokens(spec, off + seq, which)
    if info["repeats"] > 1:
        raise SystemExit(
            f"rung {rung['name']}: text {which!r} has {info['n']} tokens < "
            + (f"offset {off} + seq {seq} = {off + seq}" if off else f"seq {seq}")
            + "; never a repeated text"
        )
    info["offset"] = off
    return ids[off : off + seq].contiguous(), info


def reuse(spec, rung: dict, out, numerics: str) -> None:
    """An existing golden (this run's, e.g. made under another rung name, or a prior bring-up's: same checkpoint and
    reference): check that it is for the same rung and layers and is intact, and record the gate's metrics instead of
    regenerating it. A mismatch stops: delete it to regenerate."""
    from models.demos.common.bringup.reference.golden import Golden

    m = json.loads((out / "manifest.json").read_text())
    want = {
        "seq": rung["seq"],
        "chunk": rung["chunk"],
        "layers": golden_layers(spec, rung),
        "model": spec.data["hf_id"],
        "text_offset": rung.get("text_offset"),  # GL.4 (None on a rung without one, as a golden made before it)
    }
    want["numerics"] = numerics  # F128: a golden made before F128 has none: it is the official one (move it)
    m.setdefault("numerics", "official")
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
    if bad:
        raise SystemExit(
            f"{out}: the existing golden does not match this rung (got, want): {bad}; delete it to regenerate"
        )
    metrics.record("golden_layers", len(m["layers"]))
    metrics.record("golden_chunks", m["n_chunks"])
    metrics.record("golden_hash_ok", int(Golden(out).verify()))
    metrics.record("golden_reused", 1)
    print(f"reused the existing golden {out} (content_hash {m.get('content_hash')})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec")
    ap.add_argument("--rung", required=True)
    ap.add_argument(
        "--numerics",
        choices=("native", "official"),
        help="native (full precision, the target) | official (the margin's source); F128",
    )
    ap.add_argument(
        "--set",
        action="store_true",
        help="F128 / F134: the target golden and the drift of every rung reading it (a G task)",
    )
    a = ap.parse_args(argv)
    if a.set:
        from models.demos.common.bringup.reference import drift

        spec_args = ["--spec", a.spec] if a.spec else []
        main(spec_args + ["--rung", a.rung])
        spec = load_spec(a.spec)
        if spec.rung(a.rung).get("golden"):
            return
        # F134: the margin of every rung that reads this golden, the official reference fed as the device is
        n = 0
        for r in drift.readers(spec, a.rung):
            drift.main(spec_args + ["--rung", r])
            n += len(json.loads(drift.drift_path(rung_dir(spec, spec.rung(r)), r).read_text()))
        metrics.record("drift_metrics", n)
        m = drift.margin(json.loads(drift.drift_path(rung_dir(spec, spec.rung(a.rung)), a.rung).read_text()))
        for k, v in m.items():
            metrics.record(k, v)
        for d in {rung_dir(spec, spec.rung(r)) for r in drift.readers(spec, a.rung)}:  # F260: after the drift files
            for x in (d, d.with_name(d.name + "-official")):
                if x.is_dir():
                    write_manifest(x)
        if not m["drift_layers_above_res"]:  # F136: no silent zero margin
            raise SystemExit(
                f"no margin source: the reference at numerics official, {spec.get('reference.shipped_dtype')} "
                f"{'gives the full-precision golden exactly' if m['official_identical'] else 'moves no layer beyond one rounding'}"
                " (it ignores numerics or dtype, or reference.no_rounding); every limit would be one rounding of the "
                "target. Make the reference run at its shipped precision (the reference role), or the owner sets "
                "reference.margin_source: hf_official (F136)"
            )
        return
    torch.set_num_threads(cpu_threads())
    spec = load_spec(a.spec)
    rung = spec.rung(a.rung)
    if rung.get("golden"):
        print(f"rung {a.rung} reuses the golden of rung {rung['golden']}; nothing to generate")
        return
    seq, chunk = rung["seq"], rung["chunk"]
    numerics = a.numerics or TARGET_NUMERICS
    target = numerics == TARGET_NUMERICS
    out = rung_dir(spec, rung) if target else official_dir(spec, rung)
    if (out / "manifest.json").exists():  # goldens are generated once; one that matches the rung is reused (F75)
        return reuse(spec, rung, out, numerics)
    tmp = out.with_name(out.name + ".partial")
    (tmp / "kv_cache").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    selected = golden_layers(spec, rung)
    full_stack = max(selected) == spec.num_layers - 1
    run_layers = None if full_stack else list(range(max(selected) + 1))
    # F128: the target computes in fp32; the margin's source at the shipped code's own dtype and roundings
    dtype = torch.float32 if numerics == "native" else getattr(torch, str(spec.get("reference.shipped_dtype")))
    ref = reference_at(spec, numerics, layers=run_layers, dtype=dtype)
    starts = set(run_starts(selected))
    # F128: the full-precision golden keeps fp32 (no bf16 rounding of the target); the official one is only a margin
    keep_fp32 = True if numerics == "native" else tuple(spec.get("golden.keep_fp32", []))
    from models.demos.common.bringup.reference import prompt

    prompt_rec = prompt.load(spec)
    if prompt_rec is None:
        raise SystemExit(f"no canonical prompt at {prompt.prompt_path(spec)}; the intake step (R.1) builds it")
    tokens, text_info = rung_tokens(spec, rung, seq)
    n_chunks = seq // chunk
    dumped = list(range(n_chunks)) if rung.get("full_dumps") else [n_chunks - 1]
    step_layers = rung.get("step_dump_layers")  # F159: per-step boundaries only for these layers
    step_layers = set(selected) if step_layers is None else set(step_layers)
    outs_every_chunk = bool(rung.get("outs_every_chunk"))  # F160
    l0_every = rung.get("layer0_input", "every_chunk") != "dumped"  # GL.1
    print(f"reference loaded in {time.time() - t0:.0f}s; seq={seq} chunk={chunk}; storing layers {selected}")

    # F65: a layer that reads other layers' state needs them in the golden, and their fixed-size state as of the end
    # of every dumped chunk (its tests load it there)
    sources = {}
    for i in selected:
        for j in spec.state_sources(i):
            if j not in selected or j >= i:
                raise SystemExit(f"layer {i} reads layer {j}'s state: select layer {j} too (and it must come first)")
            sources[j] = True
    state = ref.new_state(seq)
    fixed = spec.state_fixed
    tail_at = None
    if fixed:
        from models.demos.common.bringup.testing.contract import contract_rung

        if contract_rung(spec) == a.rung:
            tail_at = seq - int(spec.get("tests.contract_tail_pad"))

    def snapshot(at: int) -> None:
        for i in selected:
            names = [n for n in spec.state_names(i) if n in fixed]
            if names:
                st = ref.state_tensors(state, i, at)
                save_file(
                    {f"{n}_cache_layer_{i}": store_dtype(st[n].clone(), keep_fp32, n) for n in names},
                    str(tmp / "kv_cache" / f"layer_{i}_at_{at}.safetensors"),
                )

    snapshots, before_last = [], None
    chunk_times, top1, top5 = [], [], []
    for c in range(n_chunks):
        per_layer, model_t = defaultdict(dict), {}
        dump = c in dumped
        if fixed and dump and c * chunk not in snapshots:
            snapshot(c * chunk)
            snapshots.append(c * chunk)
        if tail_at is not None and c == n_chunks - 1:
            before_last = copy.deepcopy(state)

        def rec(name, t, per_layer=per_layer, model_t=model_t, dump=dump):
            if name.startswith("L"):
                li, key = name[1:].split(".", 1)
                li = int(li)
                # F161: a layer without step dumps keeps only its out (its in is the previous layer's out, bit for bit)
                keep = dump and (li in step_layers or key == "out") or (outs_every_chunk and key == "out")
                # a run start's input every chunk (the device restarts there); layer 0's is the embedding (GL.1)
                if li in selected and (keep or (key == "in" and li in starts and (li or dump or l0_every))):
                    per_layer[li][key] = store_dtype(t.detach().clone(), keep_fp32, key)
            elif name != "logits" and (full_stack or name != "final_norm") and (name != "embed" or dump or l0_every):
                model_t[name] = store_dtype(t.detach().clone(), keep_fp32, name)

        s = c * chunk
        tc = time.time()
        _, logits = ref.forward_chunk(tokens[s : s + chunk], s, state, rec, logits_last_n=chunk if full_stack else 0)
        chunk_times.append(time.time() - tc)
        end = s + chunk
        if fixed and dump and sources and end < seq and end not in snapshots:
            snapshot(end)
            snapshots.append(end)
        model_t["tokens"] = tokens[s : s + chunk].to(torch.int32).contiguous()
        if full_stack:
            logits = logits.float()
            vals, ids = torch.topk(logits, TOPK, dim=-1)
            model_t.update(
                top32_values=vals.contiguous(),
                top32_ids=ids.to(torch.int32).contiguous(),
                logits_tail=logits[-LOGITS_TAIL:].contiguous(),
            )
            nxt = tokens[s + 1 : s + chunk + 1]
            top1.append((ids[: nxt.shape[0], 0] == nxt).float().mean().item())
            top5.append((ids[: nxt.shape[0], :5] == nxt[:, None]).any(-1).float().mean().item())
        cdir = tmp / f"chunk_{c:02d}"
        cdir.mkdir(exist_ok=True)
        save_file(model_t, str(cdir / "model.safetensors"))
        for li, tensors in per_layer.items():
            save_file(tensors, str(cdir / f"layer_{li:02d}.safetensors"))
        print(
            f"chunk {c + 1}/{n_chunks} [{s},{s + chunk}) {chunk_times[-1]:.0f}s "
            + (f"top1={top1[-1]:.3f} top5={top5[-1]:.3f} " if full_stack else "")
            + f"layers stored={len(per_layer)}",
            flush=True,
        )

    for i in selected:
        st = ref.state_tensors(state, i, seq)
        save_file(
            {f"{n}_cache_layer_{i}": store_dtype(st[n], keep_fp32, n) for n in spec.state_names(i)},
            str(tmp / "kv_cache" / f"layer_{i}.safetensors"),
        )
    if before_last is not None:  # the contract's last chunk ends early: fixed state after seq - tail tokens
        s = (n_chunks - 1) * chunk
        state = before_last
        ref.forward_chunk(tokens[s:tail_at], s, state, lambda n, t: None, logits_last_n=0)
        snapshot(tail_at)
        snapshots.append(tail_at)

    (tmp / "metadata.json").write_text(
        json.dumps(
            {
                "model": spec.data["hf_id"],
                "token_ids": tokens.tolist(),
                "num_layers": len(selected),
                "layers": selected,
                "state_tensors": list(spec.get("state.tensors") or []),
                "state_by_layer": {str(i): spec.state_names(i) for i in selected},
                "state_fixed": fixed,
                "state_snapshots": snapshots,
                "kv_cache_format": spec.get("state.format", "separate_k_v"),
                "k_rope_layout": spec.get("state.k_rope_layout"),
                "seq_len": seq,
            }
        )
    )
    manifest = {
        "model": spec.data["hf_id"],
        "rung": a.rung,
        "seq": seq,
        "chunk": chunk,
        "n_chunks": n_chunks,
        "layers": selected,
        "subset": selected != list(range(spec.num_layers)),
        **({"text_name": text_info["name"], "text_sha256": text_info["sha256"]} if text_info else {}),
        **({"text_offset": text_info["offset"]} if text_info and rung.get("text_offset") is not None else {}),
        "run_starts": sorted(starts),
        "full_dumps": bool(rung.get("full_dumps")),
        "dumped_chunks": dumped,
        "step_dump_layers": sorted(step_layers),
        "outs_every_chunk": outs_every_chunk,
        "layer0_input": "every_chunk" if l0_every else "dumped",
        "compute_dtype": str(dtype).split(".")[-1],
        "numerics": numerics,
        "text": text_info["source"] if text_info else prompt_rec["source"],
        "prompt_wrap": prompt_rec["wrap"],
        "prompt_sha256": prompt_rec["sha256"],
        "chunk_times_s": [round(t, 1) for t in chunk_times],
        "text_top1_acc": top1,
        "text_top5_acc": top5,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest["content_hash"] = content_hash(tmp)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    tmp.rename(out)  # atomic: an interrupted run never leaves a half-written golden under the real name
    write_manifest(out)  # F260: mirror.json beside the shared copy; `reference.golden sync` copies it to the mirror

    from models.demos.common.bringup.reference.golden import Golden

    metrics.record("golden_layers", len(selected))
    metrics.record("golden_chunks", n_chunks)
    metrics.record("golden_hash_ok", int(Golden(out).verify()))
    metrics.record("cpu_seconds", round(time.time() - t0, 1))
    if top5:
        metrics.record("text_top5_acc_last_chunk", top5[-1])
    print(f"done in {time.time() - t0:.0f}s -> {out}\ncontent_hash {manifest['content_hash']}")


if __name__ == "__main__":
    main()
