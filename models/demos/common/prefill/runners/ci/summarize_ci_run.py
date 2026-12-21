# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
import argparse
import json
import math
import os
import re
import statistics
import sys
from typing import NamedTuple

_KV = re.compile(r"slot\s+(\d+)\s+layer\s+(\d+)\s+KV PCC:\s+nope=([-\d.]+)\s+pe=([-\d.]+)")
_GQA = re.compile(r"layer\s+(\d+):\s+K=([-\d.]+)\s+V=([-\d.]+)")
_INDEX = re.compile(r"slot\s+(\d+)\s+layer\s+(\d+)\s+\(index rank\s+(\d+)\)\s+index PCC:\s+([-\d.]+)")
_CHUNK_RETIRE = re.compile(
    r"\[producer\] CHUNK_RETIRE slot=(\d+) start=(\d+) end=(\d+) first=([\d.]+) retire=([\d.]+) warmup=([01])"
    r"(?: acks=(\d+))?(?: layers=(\S+))?"
)
_FIRST_PUSH = re.compile(r"\[producer\] first_push=(\S*)")
# One entry of a CHUNK_RETIRE line's layers= field: layers [a, b) acked t ms after the chunk's first ack.
_LAYER_ACK = re.compile(r"(\d+)-(\d+)@([\d.]+)")
# A runner rank's start-up line: its pipeline stage (when logged) and the layers [lo, hi) that stage owns. A stage can
# span several ranks (a [RING,RING] seam stage runs on two hosts, one rank each), all logging the same layers.
_RANK_LAYERS = re.compile(r"\[pp rank (\d+)/(\d+)\] (?:stage=(\d+)/(\d+) )?.*?layers=\[(\d+), (\d+)\)")
# A looped model's rank also logs its loop passes and the ids its layers ack under, as runs in run order
# (pass_schedule.PassSchedule.ack_ranges): "loop_passes=(2,) layers=[26, 54) acks=[104, 132)".
_RANK_LOOP = re.compile(r"loop_passes=\(([\d, ]*)\) layers=\[\d+, \d+\)(?: acks=(\[\d+, \d+\)(?:\+\[\d+, \d+\))*))?")
_ACK_RUN = re.compile(r"\[(\d+), (\d+)\)")
# A stage whose acks are closer than this apart (median gap) acked as a batch, not layer by layer: the producer
# drains a batch in well under a millisecond, while a layer takes several.
_MIN_LAYER_ACK_GAP_S = 0.5e-3
# Each runner rank's start-up line (prefill_runner.py). A looped model's rank also logs the pass positions [plo, phi)
# it runs, which can exceed its layers (a layer run in several loop passes).
_RANK_SETUP = re.compile(
    r"\[pp rank (?P<rank>\d+)/(?P<ranks>\d+)\] (?:stage=(?P<stage>\d+)/(?P<stages>\d+) host_rank=\d+ )?"
    r"mesh=\((?P<rows>\d+), (?P<cols>\d+)\) "
    r"(?:passes=\[(?P<plo>\d+), (?P<phi>\d+)\) loop_passes=\([\d, ]*\) )?"
    r"layers=\[(?P<lo>\d+), (?P<hi>\d+)\) .*?chunk_size=(?P<chunk>\d+) forward_chunks=(?P<cpf>\d+) "
    r"max_seq_len=\d+ num_users=(?P<users>\d+) "
    r"sp=(?P<sp>\d+) tp=(?P<tp>\d+) sp_axis=(?P<axis>\d+) traced=(?P<traced>[01])"
)

# The runner's PREFILL_D2D_TIMING line (prefill_runner._D2DStageClock): rank-clock seconds of three device points per
# chunk. slot=- marks the shutdown sentinel, whose post ends the last chunk.
_D2D_TIMING = re.compile(
    r"\[pp rank (\d+)\] D2D_TIMING c=(\d+) slot=(-|\d+) start=(-|\d+) post=([\d.]+) recv=([\d.]+) free=([\d.]+)"
)
# The rank's stage, as the runner prints it at startup: its pipeline stage and host within it, then a looped model's
# pass positions, then its layers.
_RANK_STAGE = re.compile(
    r"\[pp rank (\d+)/\d+\] (?:stage=\d+/\d+ host_rank=\d+ )?mesh=.*? "
    r"((?:passes=\[\d+, \d+\) loop_passes=\([\d, ]*\) )?layers=\[\d+, \d+\))"
)

# The runner's line when a rank has built its stage and entered its request loop.
_RANK_READY = re.compile(r"\[pp rank (\d+)\] setup complete, entering request loop")

# The last rank's output check on a perf-only leg (deepseek_v3_d_p/tt/runners/output_check.py).
_OUTPUT_CHECK = re.compile(r"\[pp rank (\d+)\] OUTPUT_FINITE_CHECK (ok|FAIL)")

# Count retire intervals in forwards because a packed forward retires all its chunks together.
_TPUT_WINDOW = 8
_PACKED_START_WINDOW = 6


def _log_files(root):
    # Every file under the root, whatever its name: OpenMPI's --output-filename writes rank.N/{stdout,stderr} on some
    # builds and flat <prefix>.<job>@1.N.{out,err} files on others (the SC4 runners).
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            yield os.path.join(dirpath, name)


def _iter_lines(root):
    for path in _log_files(root):
        try:
            with open(path, errors="replace") as fh:
                for line in fh:
                    yield line
        except OSError:
            continue


def ready_ranks(root):
    """(rank-log files under root, distinct runner ranks that logged entering their request loop)."""
    files = sum(1 for _ in _log_files(root))
    ranks = {m.group(1) for line in _iter_lines(root) if (m := _RANK_READY.search(line))}
    return files, len(ranks)


def output_check_verdicts(root):
    """{runner rank: 'ok' or 'FAIL'} of every output-check verdict line under root (a FAIL wins over an ok)."""
    verdicts = {}
    for line in _iter_lines(root):
        if m := _OUTPUT_CHECK.search(line):
            rank = int(m.group(1))
            verdicts[rank] = "FAIL" if "FAIL" in (verdicts.get(rank), m.group(2)) else "ok"
    return verdicts


def _pcc_matrix(root):
    layers = {}
    have_index = False
    have_mla = False
    have_gqa = False
    for line in _iter_lines(root):
        m = _KV.search(line)
        if m:
            layer, nope, pe = int(m.group(2)), float(m.group(3)), float(m.group(4))
            cell = layers.setdefault(layer, {})
            cell["nope"] = min(nope, cell.get("nope", nope))
            cell["pe"] = min(pe, cell.get("pe", pe))
            have_mla = True
            continue
        m = _GQA.search(line)
        if m:
            layer, key, value = int(m.group(1)), float(m.group(2)), float(m.group(3))
            cell = layers.setdefault(layer, {})
            cell["k"] = min(key, cell.get("k", key))
            cell["v"] = min(value, cell.get("v", value))
            have_gqa = True
            continue
        m = _INDEX.search(line)
        if m:
            layer, idx = int(m.group(2)), float(m.group(4))
            cell = layers.setdefault(layer, {})
            cell["index"] = min(idx, cell.get("index", idx))
            have_index = True

    print("==================== per-layer x per-cache KV PCC vs golden ====================")
    if not layers:
        print("no per-layer PCC lines found in ranklogs (producer verify may not have run)")
        return
    columns = [("nope", "kvpe.nope"), ("pe", "kvpe.pe")] if have_mla or not have_gqa else []
    if have_gqa:
        columns += [("k", "K"), ("v", "V")]
    header = f"{'layer':>5}" + "".join(f"  {label:>10}" for _, label in columns)
    print(header + (f"  {'index':>10}" if have_index else ""))
    worst = 1.0
    for layer in sorted(layers):
        cell = layers[layer]
        row = f"{layer:>5}" + "".join(f"  {cell.get(key, float('nan')):>10.5f}" for key, _ in columns)
        if have_index:
            row += f"  {cell.get('index', float('nan')):>10.5f}" if "index" in cell else f"  {'-':>10}"
        print(row)
        worst = min([worst] + [v for v in cell.values()])
    print(f"{'min':>5}  (worst cell across all layers/caches) -> {worst:.6f}")


def _publish(lines, name):
    title = f"disaggregated prefill perf -- {name or 'run'}"
    print(title)
    print("\n".join(lines))
    root = os.environ.get("PREFILL_SUMMARIES")
    if not root or not name:
        return
    # perf/*.md is concatenated into the job summary by the workflow's publish step.
    try:
        out = os.path.join(root, "perf")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{name}.md"), "w") as fh:
            fh.write(f"### {title}\n\n```text\n" + "\n".join(lines) + "\n```\n")
    except OSError as exc:
        print(f"perf summary not persisted ({exc})")


def _publish_json(rec, name):
    if not rec or not name:
        return
    root = os.environ.get("PREFILL_SUMMARIES")
    if not root:
        print("perf metrics not persisted (PREFILL_SUMMARIES unset)")
        return
    # The config is the scale-out suffix plus any layout (sc1, sc4, sc4_8x4), so "kimi_k3_sc4_8x4" is kimi_k3 at
    # sc4_8x4; splitting at the last underscore made it kimi_k3_sc4 at 8x4, which no baseline or summary row names.
    m = re.fullmatch(r"(.+)_(sc\d+(?:_[0-9a-z]+)?)", name)
    model, config = m.groups() if m else (name.rpartition("_")[0], name.rpartition("_")[2])
    rec = {"name": name, "model": model or name, "config": config or "unknown", **rec}
    try:
        out = os.path.join(root, "perf_json")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"{name}.json")
        with open(path, "w") as fh:
            json.dump(_json_safe(rec), fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        print(f"perf metrics -> {path}")
    except OSError as exc:
        print(f"perf metrics not persisted ({exc})")


def _json_safe(value):
    """value with NaN as None: JSON has no NaN, and its readers take null as missing."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


class Retirement(NamedTuple):
    """One CHUNK_RETIRE in log order. Layer spans carry absolute producer-clock seconds."""

    slot: int
    start: int
    end: int
    first: float
    retire: float
    warmup: bool
    acks: int
    layers: list[tuple[int, int, float]]

    def span(self):
        return self.first, self.retire, self.acks, self.layers


class ProducerLog(NamedTuple):
    records: list[Retirement]
    first_push: float | None

    @property
    def ttfs_ms(self):
        """First full chunk, including submission. Older logs have no measured push."""
        if self.first_push is None:
            return None
        first = next(r for r in self.records if not r.warmup)
        return (first.retire - self.first_push) * 1000


def _matching_push(records, pushes):
    # first_push carries no slot or interval. Only associate it with one contiguous measured request.
    if len(pushes) != 1:
        return None
    try:
        push = float(pushes[0])
    except ValueError:
        return None
    first = None
    end = 0
    for r in records:
        if r.warmup:
            if first is not None or r.retire > push:
                return None
            continue
        if first is None:
            first = r
            if not 0 <= push <= r.first <= r.retire or push == r.retire:
                return None
        if r.slot != first.slot or r.start != end or r.end <= r.start:
            return None
        end = r.end
    return push if first is not None else None


def parse_producer_log(path):
    """Read a single producer stream once. Keep warmups and ACK order for model-specific checks."""
    records, pushes = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            pushes.extend(_FIRST_PUSH.findall(line))
            if not (m := _CHUNK_RETIRE.search(line)):
                continue
            slot, start, end, first, retire, warmup, acks, field = m.groups()
            first = float(first)
            layers = []
            for entry in field.split(",") if field else ():
                if not (ack := _LAYER_ACK.fullmatch(entry)):
                    layers = []
                    break
                a, b, ms = ack.groups()
                layers.append((int(a), int(b), first + float(ms) / 1000.0))
            records.append(
                Retirement(int(slot), int(start), int(end), first, float(retire), warmup == "1", int(acks or 0), layers)
            )
    return ProducerLog(records, _matching_push(records, pushes))


def _spans_from_logs(root, real_chunks):
    """Measured chunks in first-ACK order, including legacy logs without first_push."""
    spans = []
    for path in _log_files(root):
        try:
            spans.extend(r.span() for r in parse_producer_log(path).records if not r.warmup)
        except OSError:
            continue
    spans.sort()
    return spans[-real_chunks:] if real_chunks > 0 else spans


def ci_probe_chunks(chunk_size: int, *windows: int) -> list[int]:
    """Shared indices across CI configurations. Windows are counts of full chunks."""
    if chunk_size <= 0 or not windows or min(windows) <= 0:
        raise ValueError("Expected a positive chunk size and request windows in chunks")
    probes = {offset // chunk_size for offset in (0, 50000, 100000, 256000)}
    for count in windows:
        probes.update((count // 2 - 1, count - 1))
    return sorted(i for i in probes if 0 <= i < max(windows))


def _probes(n, chunk_size, probe_chunks, offsets, *, skip_first_chunk=False):
    """[(label, chunk)]: the launcher's probe chunks within the n measured ones, else the chunks holding `offsets`."""
    if probe_chunks is None:
        picked = {max(0, min(n - 1, tok // chunk_size)) for tok in offsets}
    else:
        picked = {d for d in probe_chunks if 0 <= d < n}
    if skip_first_chunk:
        picked.discard(0)
    picked = sorted(picked)
    toks = [(d + 1) * chunk_size for d in picked]
    labels = [f"@{round(t / 1048576)}M" if t >= 1048576 else f"@{round(t / 1024)}k" for t in toks]
    if len(set(labels)) != len(labels):
        labels = [f"@{t}" for t in toks]
    return list(zip(labels, picked))


def _stage_records(root, real_chunks, chunk_size):
    """{rank: [(post, recv, free)]} for the measured request's chunks plus the shutdown record that ends the last,
    and {rank: its stage text}. A rank's records are its last real_chunks chunks, which must be the request's chunks
    in order (start = index x chunk_size); a rank that does not show that is left out, with a note."""
    raw, stages, notes = {}, {}, []
    for line in _iter_lines(root):
        m = _D2D_TIMING.search(line)
        if m:
            rank, c = int(m.group(1)), int(m.group(2))
            start = None if m.group(4) == "-" else int(m.group(4))
            raw.setdefault(rank, {})[c] = (start, float(m.group(5)), float(m.group(6)), float(m.group(7)))
            continue
        m = _RANK_STAGE.search(line)
        if m:
            stages[int(m.group(1))] = m.group(2)
    records = {}
    for rank, by_c in sorted(raw.items()):
        rows = [by_c[c] for c in sorted(by_c)]
        if not rows or rows[-1][0] is not None:
            notes.append(f"rank {rank}: no shutdown record, so its last chunk has no end; left out")
            continue
        measured = rows[-1 - real_chunks : -1] if real_chunks > 0 else rows[:-1]
        if [r[0] for r in measured] != [i * chunk_size for i in range(len(measured))] or (
            real_chunks > 0 and len(measured) != real_chunks
        ):
            notes.append(f"rank {rank}: its last {real_chunks} chunks are not the request's in order; left out")
            continue
        records[rank] = [r[1:] for r in measured] + [rows[-1][1:]]
    return records, stages, notes


def _median(values):
    s = sorted(v for v in values if v is not None)
    if not s:
        return None
    return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])


def _stage_metrics(records, stages, notes, chunk_size, probe_chunks=None):
    """Per-stage chunk times and per-boundary D2D transfer times from the runners' D2D_TIMING lines.

    Every quantity is a difference of one rank's own stamps, so no cross-host clock enters. For chunk i on rank r
    (post/recv/free as prefill_runner._D2DStageClock defines them; i+1 is the next chunk, or the shutdown record):
      fwd   = post(i+1) - free(i)    the stage's forward and send hand-off: its compute per chunk
      cycle = post(i+1) - post(i)    the rank's period: fwd plus the receive and the lease fence
      recv  = recv(i) - post(i)      receive side: waiting for the upstream send, then the transfer (rank > 0)
      send  = free(i+1) - post(i+1)  send side: waiting for the downstream grant, then the transfer, then the fence;
                                     it also holds the next chunk's receive (rank < last)
    A boundary's transfer for chunk i is min(sender's send, receiver's recv): each side is the transfer plus a wait
    for the other side, and at most one side waits, so the smaller is the transfer (an upper bound if both waited).
    Each probe is the median over the chunks d-4..d+4."""
    if not records:
        return [], {}
    n = min(len(rows) - 1 for rows in records.values())
    ranks = sorted(records)
    last = max(ranks)

    def per_chunk(rank):
        rows = records[rank]
        out = []
        for i in range(n):
            (post, recv, free), (post_next, _, free_next) = rows[i], rows[i + 1]
            out.append(
                {
                    "fwd": (post_next - free) * 1000.0,
                    "cycle": (post_next - post) * 1000.0,
                    "recv": (recv - post) * 1000.0 if rank > 0 else None,
                    "send": (free_next - post_next) * 1000.0 if rank < last else None,
                }
            )
        return out

    chunks = {rank: per_chunk(rank) for rank in ranks}
    window = _TPUT_WINDOW // 2
    probes = _probes(n, chunk_size, probe_chunks, (0, 50000, n * chunk_size // 2, (n - 1) * chunk_size))
    rec = {"stage": {}, "d2d_stage_ms": {}, "boundary_ms": {}}
    out = [
        "==================== per-stage chunk time and D2D boundary transfer (runner D2D_TIMING) ===================="
    ]
    out.append(
        "each value is one rank's own clock (no cross-host clock); median over chunks d-4..d+4 of the measured request"
    )
    out.append("fwd = stage compute per chunk (lease fence passed -> its forward and send hand-off done)")
    out.append("cycle = the rank's period; recv / send = receive / send side of its inbound / outbound boundary")
    for note in notes:
        out.append(f"note: {note}")
    for rank in ranks:
        rec["stage"][str(rank)] = stages.get(rank, "")
        out.append(f"rank {rank}: {stages.get(rank, '(stage line not found)')}")
    out.append(
        f"{'rank':>4}  {'probe':>8}  {'chunk':>5}  {'fwd ms':>9}  {'cycle ms':>9}  {'recv ms':>9}  {'send ms':>9}"
    )
    fmt = lambda v: f"{v:>9.3f}" if v is not None else f"{'-':>9}"  # noqa: E731
    for rank in ranks:
        cells = rec["d2d_stage_ms"].setdefault(str(rank), {})
        for label, d in probes:
            span = chunks[rank][max(0, d - window) : d + window + 1]
            cell = {key: _median(c[key] for c in span) for key in ("fwd", "cycle", "recv", "send")}
            cells[label] = {k: v for k, v in cell.items() if v is not None}
            out.append(
                f"{rank:>4}  {label:>8}  {d:>5}  {fmt(cell['fwd'])}  {fmt(cell['cycle'])}  {fmt(cell['recv'])}  "
                f"{fmt(cell['send'])}"
            )
    out.append("boundary transfer per chunk = min(sender's send, receiver's recv); median over chunks d-4..d+4")
    out.append(f"{'boundary':>8}  {'probe':>8}  {'chunk':>5}  {'send ms':>9}  {'recv ms':>9}  {'transfer':>9}")
    for src in ranks:
        dst = src + 1
        if dst not in chunks:
            continue
        cells = rec["boundary_ms"].setdefault(f"{src}->{dst}", {})
        for label, d in probes:
            lo, hi = max(0, d - window), d + window + 1
            send = [c["send"] for c in chunks[src][lo:hi]]
            recv = [c["recv"] for c in chunks[dst][lo:hi]]
            cell = {
                "send": _median(send),
                "recv": _median(recv),
                "transfer": _median(min(s, r) for s, r in zip(send, recv)),
            }
            cells[label] = cell
            out.append(
                f"{src:>3}->{dst:<3}  {label:>8}  {d:>5}  {fmt(cell['send'])}  {fmt(cell['recv'])}  "
                f"{fmt(cell['transfer'])}"
            )
    return out, rec


class Stage(NamedTuple):
    """One pipeline stage: the ack-id runs [(lo, hi), ...] its layers ack under, in run order, and how the per-stage
    table names it. A plain stage acks under its layers, one run; a looped stage's later pass acks past the model's
    layers (pass_schedule.loop_ack_id), and one rank over several passes has several runs."""

    runs: tuple
    label: str

    @property
    def size(self):
        """Layer passes the stage runs (its ack ids)."""
        return sum(hi - lo for lo, hi in self.runs)

    def owns(self, ack_id):
        return any(lo <= ack_id < hi for lo, hi in self.runs)

    def run_of(self, ack_id):
        return next(((lo, hi) for lo, hi in self.runs if lo <= ack_id < hi), None)


def _stage_ranges(root):
    """Each pipeline stage (Stage: its ack-id runs and label), in stage order, once per stage; [] unless every runner
    rank logged its layers, and a looped rank its ack ids (acks=, which runners before it did not log).

    A stage run by several ranks (a [RING,RING] seam stage: two hosts, one rank each) is one stage: its ranks log the
    same layers, and timing it once per rank would count its work twice. The rank line's stage= groups them; without
    it, ranks in a row with the same ack ids are one stage (two stages never ack under the same ids)."""
    ranks, num_ranks = {}, 0
    for line in _iter_lines(root):
        m = _RANK_LAYERS.search(line)
        if m:
            stage = (int(m[3]), int(m[4])) if m[3] is not None else None
            lo, hi = int(m[5]), int(m[6])
            runs, label = ((lo, hi),), f"[{lo}, {hi})"
            if " passes=[" in line:
                loop = _RANK_LOOP.search(line)
                if not loop or loop[2] is None:
                    return []  # (a looped rank with no ack ids: its loop passes ack under ids its layers do not show)
                runs = tuple((int(a), int(b)) for a, b in _ACK_RUN.findall(loop[2]))
                passes = [p.strip() for p in loop[1].split(",") if p.strip()]
                if passes:
                    label += f" loop {'+'.join(passes)}"
            ranks[int(m[1])] = (stage, Stage(runs, label))
            num_ranks = int(m[2])
    if sorted(ranks) != list(range(num_ranks)):
        return []
    tagged = [stage is not None for stage, _ in ranks.values()]
    if any(tagged) and not all(tagged):
        return []  # (some rank lines name their stage and some do not: no stage split to trust)
    if all(tagged):
        seen, declared = {}, {stage[1] for stage, _ in ranks.values()}
        for stage, owned in ranks.values():
            if seen.setdefault(stage[0], owned) != owned:
                return []  # (a stage's ranks disagree on its layers)
        if len(declared) != 1 or sorted(seen) != list(range(declared.pop())):
            return []  # (the ranks disagree on the stage count, or a declared stage has no rank)
        return [seen[k] for k in sorted(seen)]
    out = []
    for r in range(num_ranks):
        _stage, owned = ranks[r]
        if not out or out[-1] != owned:
            out.append(owned)
    return out


def _tail(acks, stages):
    """The auxiliary tail's acks: those no stage owns (an MTP level / DFlash tail, past the trunk's ids)."""
    return [(a, b, t) for a, b, t in acks if not any(stage.owns(a) for stage in stages)]


def _stage_timing(acks, stages):
    """One forward's (working ms, last ack) per stage; None when its acks do not split at the stage boundaries.

    Working ms is the stage's first to last layer ack, scaled to all its layers (the first ack's layers count at the
    others' average). Both acks come from the stage's own layers, so a queue in front of it or a busy stage after it
    does not move them. NaN when the acks do not show when the stage started: acked as a batch, or in one ack.

    A stage's layers are its ack ids (Stage.runs), which for a looped stage are not its layer indices; its first
    layer is its first run's first id. The last stage's time also covers its auxiliary tail: acks no stage owns (an
    MTP level, which acks once per decode level; a DFlash tail), from the trunk's last ack to the tail's last ack,
    counted once whatever the number of tail acks. Its ms a layer in the per-stage table therefore divides trunk plus
    tail by the trunk layers."""
    out = []
    for stage in stages:
        own = [(a, b, t) for a, b, t in acks if stage.owns(a)]
        start, end = stage.runs[0][0], stage.runs[-1][1]
        firsts = [(b - a, t) for a, b, t in own if a == start]
        if not firsts or any(b > stage.run_of(a)[1] for a, b, _t in own) or not any(b == end for _a, b, _t in own):
            return None
        first_layers, first = firsts[0]
        n = stage.size
        times = sorted(t for _a, _b, t in own)
        gaps = [b - a for a, b in zip(times, times[1:])]
        spread = n > first_layers and statistics.median(gaps) >= _MIN_LAYER_ACK_GAP_S
        work = (times[-1] - first) * n / (n - first_layers) * 1000.0 if spread else math.nan
        out.append((work, times[-1]))
    # The auxiliary tail (see above) is the last stage's work too: trunk's last ack -> tail's last ack, once.
    tail = [t for _a, _b, t in _tail(acks, stages)]
    if out and tail and max(tail) > out[-1][1]:
        work, last = out[-1]
        out[-1] = (work + (max(tail) - last) * 1000.0, max(tail))
    return out


def _stage_times(spans, stages, cpf):
    """Per forward, keyed by its last chunk: ([working ms per stage, per chunk], queued ms, latency ms), and whether
    any forward splits by stage.

    A packed forward's stage time is divided by its real chunk count. queued sums, over stages k >= 1, how long stage
    k was still busy with the previous forward after stage k-1 finished this one; a queue before stage 0 is not seen.
    latency is the forward's first to last layer ack, over all its chunks; it needs no stages, so a run with no stage
    split (_stage_ranges) has it too. A forward that does not split has NaN stage times and queued, as has the
    next forward's queued."""
    ends = [i for i in range(len(spans)) if (i + 1) % cpf == 0 or i == len(spans) - 1]
    timing = {i: _stage_timing(spans[i][3], stages) for i in ends} if stages else {}
    split = any(timing.values())
    out, prev = {}, None
    for j, i in enumerate(ends):
        t = timing.get(i)
        first = min(span[0] for span in spans[(ends[j - 1] + 1 if j else 0) : i + 1])
        latency = (spans[i][1] - first) * 1000.0
        if t is None:
            out[i] = ([math.nan] * len(stages), math.nan, latency)
        else:
            if j == 0:
                queued = 0.0
            elif prev is None:
                queued = math.nan
            else:
                queued = sum(max(0.0, prev[k][1] - t[k - 1][1]) for k in range(1, len(stages))) * 1000.0
            chunks = i - (ends[j - 1] if j else -1)
            out[i] = ([work / chunks for work, _last in t], queued, latency)
        prev = t
    return out, split


def _finite_median(xs):
    """Median of the finite values; NaN unless they are most of xs, so one unsplit forward does not lose a probe."""
    finite = [x for x in xs if math.isfinite(x)]
    return statistics.median(finite) if 2 * len(finite) > len(xs) else math.nan


def _setup_from_logs(root):
    """What ran, from the runner ranks' start-up lines: stages x stage mesh, the SP axis, each stage's layers, slots,
    chunking and packing, tracing. Empty when no rank printed one."""
    ranks = {}
    for line in _iter_lines(root):
        m = _RANK_SETUP.search(line)
        if m:
            ranks[int(m["rank"])] = m.groupdict()
    if not ranks:
        return ""
    g = ranks[min(ranks)]
    # (once per stage: a stage's ranks own the same layers; a log without stage= groups ranks by their layers. A
    # looped stage counts the pass positions it runs.)
    per_stage = {}
    for _, r in sorted(ranks.items()):
        lo, hi = (int(r["plo"]), int(r["phi"])) if r["plo"] is not None else (int(r["lo"]), int(r["hi"]))
        key = int(r["stage"]) if r["stage"] is not None else (lo, hi)
        per_stage.setdefault(key, hi - lo)
    counts = list(per_stage.values())
    num_stages = int(g["stages"]) if g.get("stages") is not None else len(per_stage)
    on_ranks = f" on {g['ranks']} ranks" if str(num_stages) != g["ranks"] else ""  # (seam stages: more ranks)
    stages = (
        f"{num_stages} stage{'s' if num_stages != 1 else ''}{on_ranks} x [{g['rows']},{g['cols']}]"
        f" (SP{g['sp']} on mesh axis {g['axis']}, TP{g['tp']})"
    )
    layers = f"{sum(counts)} layers" + (f" as {'+'.join(map(str, counts))}" if len(counts) > 1 else "")
    if len(ranks) < int(g["ranks"]):
        layers += f" ({len(ranks)} of {g['ranks']} ranks reported)"
    cpf = int(g["cpf"])
    packing = f"{cpf} per forward (packed)" if cpf > 1 else "1 per forward"
    tracing = "traced" if g["traced"] == "1" else "eager"
    return ", ".join([stages, layers, f"{g['users']} slots", f"{g['chunk']}-token chunks, {packing}", tracing])


def _perf_metrics(spans, chunk_size, pipeline_ranks, probe_chunks=None, chunks_per_forward=1, setup="", stages=()):
    n = len(spans)
    if n == 0 or chunk_size <= 0:
        return [], {}
    max_seq = n * chunk_size
    t0 = spans[0][0]
    end = [span[1] for span in spans]
    whole_chunk_acks = all(span[2] == 1 for span in spans)
    rec = {
        "setup": setup,
        "chunk_size": chunk_size,
        "num_chunks": n,
        "max_seq": max_seq,
        "pipeline_ranks": pipeline_ranks,
        "chunks_per_forward": chunks_per_forward,
        "chunk_index": {},
        "chunk_time_ms": {},
        "stage_ms": {},
        "queued_ms": {},
        "latency_ms": {},
        "ttft_s": {},
        "throughput_tok_s": {},
    }

    def probes(offsets, *, skip_first_chunk=False):
        return _probes(n, chunk_size, probe_chunks, offsets, skip_first_chunk=skip_first_chunk)

    out = ["==================== perf metrics (measured request, warmup excluded) ===================="]
    if setup:
        out.append(f"run: {setup}")
    cpf = max(1, chunks_per_forward)
    packing = f"packed, {cpf} chunks per forward" if cpf > 1 else "unpacked, one chunk per forward"
    out.append(f"max_seq={max_seq} tok ({n} chunks x {chunk_size}; {packing})")
    out.append("labels are tokens prefilled through that chunk, in units of 1024 (M past 1Mi); probes snap to chunks")
    out.append("all times are the producer's clock, from the runner's layer acks")
    if whole_chunk_acks:
        out.append("chunk_time, ttft: n/a (the runner acks each chunk in one message)")
    else:
        _chunk_time(out, rec, spans, stages, cpf, probes((0, 50000, max_seq // 2, max_seq - chunk_size)))
        out.append("ttft = the request's first layer ack -> the chunk's last layer ack")
        for lbl, d in probes((50000, max_seq // 2, max_seq), skip_first_chunk=True):
            rec["chunk_index"][lbl] = d
            rec["ttft_s"][lbl] = end[d] - t0
            out.append(f"  ttft       {lbl:>14} (chunk {d:>3}): {rec['ttft_s'][lbl]:>12.3f} s")

    out.append(f"throughput = tokens / wall time across up to {_TPUT_WINDOW} forward retire intervals")
    # A forward end is the last chunk that retires with that forward, including a short final forward.
    forward_ends = [min(start + cpf, n) - 1 for start in range(0, n, cpf)]
    last = len(forward_ends) - 1

    def rate(left, right):
        lo, hi = forward_ends[left], forward_ends[right]
        # Count only tokens retired in (end[lo], end[hi]], excluding the starting forward.
        if end[hi] <= end[lo]:
            return None
        return (hi - lo) * chunk_size / (end[hi] - end[lo])

    tps_probes = probes((0, 50000, max_seq // 2, max_seq))
    # An early probe such as @50k can shift back to the same window as the first chunk.
    # Decide from the actual probe positions so this also works with other packing sizes.
    shared_start = any(0 < d and d // cpf <= _TPUT_WINDOW // 2 for _, d in tps_probes)
    for lbl, d in tps_probes:
        at = d // cpf
        left = max(0, at - _TPUT_WINDOW // 2)
        if cpf > 1:
            width = _PACKED_START_WINDOW if d == 0 and shared_start else _TPUT_WINDOW
            left = min(left, max(0, last - width))
            right = min(last, left + width)
        else:
            right = min(last, at + _TPUT_WINDOW // 2)
        tput = rate(left, right)
        if tput is None:
            out.append(f"  throughput {lbl:>14} (chunk {d:>3}): {'-':>12}")
            continue
        window = f" (forwards {left + 1}-{right}, zero-based)" if cpf > 1 else ""
        out.append(f"  throughput {lbl:>14} (chunk {d:>3}): {tput:>12,.1f} tok/s{window}")
        rec["chunk_index"][lbl] = d
        rec["throughput_tok_s"][lbl] = tput

    if cpf > 1 and not whole_chunk_acks:
        # Use the first layer ack of the last forward as the observed start of drain. Only
        # compare full windows here. The gated tail probe above still includes the entire request tail.
        cutoff = spans[last * cpf][0]
        before_drain = max((i for i, chunk in enumerate(forward_ends) if end[chunk] <= cutoff), default=-1)
        if before_drain >= _TPUT_WINDOW:
            sustained = rate(before_drain - _TPUT_WINDOW, before_drain)
            if sustained is not None:
                rec["pre_drain_throughput_tok_s"] = sustained
                out.append(
                    f"  pre-drain throughput (through chunk {forward_ends[before_drain]}): {sustained:,.1f} tok/s"
                )
    return out, rec


def _chunk_time(out, rec, spans, stages, cpf, probe_list):
    """chunk_time per probe: the stages' working times summed, median over the probe's forward and 4 either side.

    A pipeline holds about one forward in front of its slowest stage. A chunk's first to last layer ack (latency)
    counts that wait only when the slowest stage is past the first, and with near-equal stages which one is slowest
    changes from run to run. Summed stage work leaves the wait out, along with hand-offs between stages."""
    per_forward, split = _stage_times(spans, stages, cpf)
    fwd = sorted(per_forward)

    def windowed(at):
        window = fwd[max(0, at - _TPUT_WINDOW // 2) : at + _TPUT_WINDOW // 2 + 1]
        stage = [_finite_median([per_forward[i][0][k] for i in window]) for k in range(len(stages))]
        total = _finite_median([sum(per_forward[i][0]) for i in window]) if split else math.nan
        queued = _finite_median([per_forward[i][1] for i in window])
        return total, stage, queued, _finite_median([per_forward[i][2] for i in window])

    smoothed = [windowed(at) for at in range(len(fwd))]  # chunk c is in forward c // cpf
    rec["chunk_time_curve_ms"] = [smoothed[c // cpf][0] for c in range(len(spans))]
    rec["latency_curve_ms"] = [smoothed[c // cpf][3] for c in range(len(spans))]
    measured = split and any(math.isfinite(sum(stage)) for stage, _queued, _latency in per_forward.values())
    if not split:
        out.append(
            "chunk_time: n/a (no per-stage layer acks, or a runner rank did not log its layers, or a looped rank its "
            "ack ids)"
        )
    elif not measured:
        out.append(
            "chunk_time: n/a (every forward has a stage whose acks do not show when it started: acked as a batch or "
            "in one ack)"
        )
    else:
        out.append(
            "chunk_time = sum over stages of each stage's first to last layer ack, scaled to all its layers (queues "
            f"and hand-offs excluded); median of the probe's forward and {_TPUT_WINDOW // 2} either side; n/a where "
            "half of them have such a stage or do not split by stage"
        )
        out.append("  stages: per stage; queued: waits between stages (not before stage 0); latency: first to last ack")
        if cpf > 1:
            out.append("  packed: chunk_time and stages per chunk; queued and latency per forward")
    if not measured:
        out.append(
            f"latency = a forward's first to last layer ack; median of the probe's forward and {_TPUT_WINDOW // 2} "
            "either side"
        )

    def ms(x, fmt=".0f"):
        return f"{x:{fmt}}" if math.isfinite(x) else "n/a"

    for lbl, d in probe_list:
        total, stage, queued, latency = smoothed[d // cpf]
        rec["chunk_index"][lbl] = d
        rec["chunk_time_ms"][lbl], rec["stage_ms"][lbl] = total, stage
        rec["queued_ms"][lbl], rec["latency_ms"][lbl] = queued, latency
        if measured:
            timed = [k for k in range(len(stage)) if math.isfinite(stage[k])]
            out.append(
                f"  chunk_time {lbl:>14} (chunk {d:>3}): {ms(total, '.3f'):>12} ms   stages "
                f"{' '.join(ms(x) for x in stage)} (slowest {max(timed, key=stage.__getitem__) if timed else '-'}), "
                f"queued {ms(queued)}, latency {ms(latency)}"
            )
        else:
            out.append(f"  latency    {lbl:>14} (chunk {d:>3}): {ms(latency, '.3f'):>12} ms")
    rec["stages"] = [[list(run) for run in stage.runs] for stage in stages]
    if measured and probe_list:
        # (the balance view: each stage's time a chunk at every probe; ms a layer and share at the deepest probe)
        deep = probe_list[-1][0]
        out.append(f"per stage (ms a chunk; ms/layer and share of chunk_time at {deep}):")
        width = max(10, *(len(stage.label) for stage in stages))
        out.append(
            f"  {'stage':>5} {'layers':>{width}} {'n':>3} "
            + " ".join(f"{lbl:>9}" for lbl, _d in probe_list)
            + f" {'ms/layer':>9} {'share':>6}"
        )
        for k, stage in enumerate(stages):
            vals = [rec["stage_ms"][lbl][k] for lbl, _d in probe_list]
            last, total, n = vals[-1], rec["chunk_time_ms"][deep], stage.size
            share = f"{100 * last / total:5.1f}%" if math.isfinite(last) and math.isfinite(total) and total else "n/a"
            out.append(
                f"  {k:>5} {stage.label:>{width}} {n:>3} "
                + " ".join(f"{ms(v, '.1f'):>9}" for v in vals)
                + f" {ms(last / n if n else math.nan, '.2f'):>9} {share:>6}"
            )
        tail = [a for span in spans for a, _b, _t in _tail(span[3], stages)]
        if tail:
            out.append(
                f"  (stage {len(stages) - 1} includes its auxiliary tail, the acks past layer {min(tail)}: an MTP "
                "level / DFlash tail; its ms/layer divides that by its trunk layers)"
            )


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ranklogs", help="mpirun --output-filename root (runner + producer)")
    source.add_argument(
        "--probe-windows",
        type=int,
        nargs="+",
        metavar="CHUNKS",
        help="print the shared CI probe indices for these request lengths in chunks and exit",
    )
    ap.add_argument("--real-chunks", type=int, default=0, help="chunks in the measured request (0 => all)")
    ap.add_argument("--chunk-size", type=int, default=0, help="tokens per chunk (0 => skip perf)")
    ap.add_argument("--pipeline-ranks", type=int, default=1, help="runner pipeline ranks (scaling ideal)")
    ap.add_argument(
        "--chunks-per-forward",
        type=int,
        default=1,
        help="chunks packed into one forward (PREFILL_FORWARD_TOKENS_BUDGET // chunk size); they retire together",
    )
    ap.add_argument(
        "--probe-chunks",
        default=None,
        help="comma-separated chunk indices to probe, shared across configs (default: derived from this request)",
    )
    ap.add_argument(
        "--summary-name", default=None, help="<model>_<config>; names the metrics sidecar the scaling job reads"
    )
    ap.add_argument(
        "--ready-ranks",
        action="store_true",
        help="print '<rank-log files> <ranks in their request loop>' and exit (the launcher's readiness check)",
    )
    ap.add_argument(
        "--output-check",
        type=int,
        default=None,
        metavar="RANK",
        help="gate a perf-only leg: exit 0 only if runner rank RANK logged an ok output check (no other verdict)",
    )
    args = ap.parse_args()
    if args.probe_windows:
        try:
            print(*ci_probe_chunks(args.chunk_size, *args.probe_windows), sep=",")
        except ValueError as exc:
            ap.error(str(exc))
        return
    if args.output_check is not None:
        verdicts = output_check_verdicts(args.ranklogs)
        verdict = verdicts.get(args.output_check)
        print(
            f"OUTPUT GATE {'PASS' if verdict == 'ok' else 'FAIL'}: rank {args.output_check} output check "
            f"{verdict or 'missing'} (finite KV rows of its last cache layer; all verdicts {verdicts})"
        )
        sys.exit(0 if verdict == "ok" else 1)
    if args.ready_ranks:
        print(*ready_ranks(args.ranklogs))
        return
    if not os.path.isdir(args.ranklogs):
        print(f"ranklogs dir {args.ranklogs} not found; nothing to summarize")
        return
    _pcc_matrix(args.ranklogs)
    probe_chunks = None
    if args.probe_chunks:
        probe_chunks = {int(tok) for tok in args.probe_chunks.split(",") if tok.strip()}
    spans = _spans_from_logs(args.ranklogs, args.real_chunks)
    lines, rec = [], {}
    if spans:
        lines, rec = _perf_metrics(
            spans,
            args.chunk_size,
            args.pipeline_ranks,
            probe_chunks,
            args.chunks_per_forward,
            _setup_from_logs(args.ranklogs),
            _stage_ranges(args.ranklogs),
        )
    else:
        print("no producer CHUNK_RETIRE lines found (the producer's completion drain did not run)")
    if args.chunk_size > 0:
        stage_lines, stage_rec = _stage_metrics(
            *_stage_records(args.ranklogs, args.real_chunks, args.chunk_size), args.chunk_size, probe_chunks
        )
        lines += stage_lines
        rec.update(stage_rec)
    if lines:
        _publish(lines, args.summary_name)
    if rec and args.real_chunks > 0:
        rec["expected_chunks"] = args.real_chunks
    _publish_json(rec, args.summary_name)


if __name__ == "__main__":
    main()
