#!/usr/bin/env python3
# FastH3 task 1876: sub1876.py DUMP_DIR OUT_DIR [--layout text:a:b,audio:c:d,video:e:f] [--points points.json] [--bf16]
# Reads a blocks-f1 folder in either format (the authors' recorder blk1876.py / blk1843.py: packed points in the
# authors' row order with the index lists in inputs.pt; or our device dump: packed [1, seq, C] in the order
# text | audio | video, layout from --layout, --points or ../points.json) and writes per point a small file
#   {"video": [n, C], "audio": [m, C], "text": [t, C]}
# holding only these rows of each stream (k = the row's number inside its stream):
#   video: k % 136 == 0 or (k < 1008 and k % 16 == 0) or (k >= nv - 1008 and k % 16 == 0)
#   audio: k % 8 == 0;  text: k % 16 == 0;  the points v and va in full.
# Plus rows.json (stream lengths, the index lists, each point's source shape and dtype). Points already written are
# skipped (resumable); never more than one point in memory. CPU only; the loader is cmpblk1843.py's.
import argparse
import json
import os
from pathlib import Path

import torch

STREAMS = ("text", "video", "audio")
STREAM_OF = {"proj_in": "video", "v": "video", "audio_proj_in": "audio", "va": "audio",
             "context_embedder": "text", "token_refiner": "text"}
FULL = ("v", "va")


def load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001 (a file of ours that the weights-only reader turns down)
        return torch.load(path, map_location="cpu", weights_only=False)


def as_sel(idx):
    """Row numbers as a slice when they are one run, else as they are."""
    idx = torch.as_tensor(idx).reshape(-1).long()
    if idx.numel() and torch.equal(idx, torch.arange(int(idx[0]), int(idx[0]) + idx.numel())):
        return slice(int(idx[0]), int(idx[0]) + idx.numel())
    return idx


def sel_len(sel):
    return sel.stop - sel.start if isinstance(sel, slice) else int(sel.numel())


def pick(count, stream):
    if stream == "video":
        return [k for k in range(count) if k % 136 == 0 or (k < 1008 and k % 16 == 0) or (k >= count - 1008 and k % 16 == 0)]
    return [k for k in range(count) if k % (8 if stream == "audio" else 16) == 0]


def layout_of(folder, layout_arg, points):
    """(packed positions of each stream's rows, stream row counts, where it came from)."""
    inputs = {}
    if (folder / "inputs.pt").exists():
        try:
            value = load(folder / "inputs.pt")
            inputs = value if isinstance(value, dict) else {}
        except Exception as exc:  # noqa: BLE001
            print(f"SUB1876_NOTE inputs.pt not read: {type(exc).__name__}: {str(exc)[:200]}")
    counts = {}
    for key, stream in (("hidden_states", "video"), ("audio_hidden_states", "audio"), ("encoder_hidden_states", "text")):
        v = inputs.get(key)
        if torch.is_tensor(v) and v.dim() >= 2:
            counts[stream] = int(v.reshape(-1, v.shape[-1]).shape[0])
    idx, src = {}, None
    if layout_arg:
        # a stream may be several runs joined by "+": video:1272:2280+2636:34892 (the condition rows, then the target rows)
        idx = {}
        for part in layout_arg.split(","):
            s, spans = part.split(":", 1)
            runs = [torch.arange(int(lo), int(hi)) for lo, hi in (r.split(":") for r in spans.split("+"))]
            idx[s] = as_sel(torch.cat(runs))
        src = "the command line"
    if not idx and points is None and (folder.parent / "points.json").exists():
        points = folder.parent / "points.json"
    if not idx and points is not None:
        lay = json.loads(Path(points).read_text())["layout"]
        idx = {s: as_sel(torch.arange(int(lay[s][0]), int(lay[s][1]))) for s in STREAMS}
        src = str(points)
    if not idx and all(inputs.get(f"{s}_indices") is not None for s in STREAMS):
        idx = {s: as_sel(inputs[f"{s}_indices"]) for s in STREAMS}
        src = "the index lists of inputs.pt"
    if not idx:
        raise SystemExit("SUB1876 no layout: give --layout text:a:b,audio:c:d,video:e:f or --points points.json")
    counts.update({s: sel_len(v) for s, v in idx.items()})
    return idx, counts, src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dump_dir")
    p.add_argument("out_dir")
    p.add_argument("--layout", help="text:lo:hi,audio:lo:hi,video:lo:hi (row ranges of the packed points)")
    p.add_argument("--points", help="the device dump's points.json (its layout)")
    p.add_argument("--bf16", action="store_true", help="store the kept rows as bfloat16")
    a = p.parse_args()
    src_dir, dst = Path(a.dump_dir), Path(a.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    idx, counts, src = layout_of(src_dir, a.layout, a.points)
    n = sum(sel_len(v) for v in idx.values())
    rows = {s: pick(counts[s], s) for s in STREAMS if s in counts}
    doc_path = dst / "rows.json"
    doc = json.loads(doc_path.read_text()) if doc_path.exists() else {}
    doc.update({"task": 1876, "source": str(src_dir), "layout_from": src, "packed_rows": n, "stream_rows": counts,
                "packed_range": {s: ([v.start, v.stop] if isinstance(v, slice) else "scattered") for s, v in idx.items()},
                "rule": {"video": "k % 136 == 0 or (k < 1008 and k % 16 == 0) or (k >= nv - 1008 and k % 16 == 0)",
                         "audio": "k % 8 == 0", "text": "k % 16 == 0", "v, va": "in full"},
                "rows": rows, "stored_as": "bfloat16" if a.bf16 else "the source dtype"})
    doc.setdefault("points", {})
    done = skipped = 0
    for path in sorted(src_dir.glob("*.pt")):
        name = path.name[:-3]
        if name == "inputs" or name.endswith(".tmp"):
            continue
        target = dst / f"{name}.pt"
        if target.exists() and name in doc["points"]:
            skipped += 1
            continue
        t = load(path)
        if isinstance(t, (tuple, list)) and t and torch.is_tensor(t[0]):
            t = t[0]
        if not torch.is_tensor(t) or t.dim() < 2:
            doc["points"][name] = {"skipped": "no tensor of rows"}
            continue
        t = t.detach()
        rec = {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
        t2 = t.reshape(-1, t.shape[-1])
        nrows = t2.shape[0]
        keep = {}
        if name in FULL:
            keep[STREAM_OF[name]] = t2.clone()
            rec["rows"] = "all"
        elif nrows >= n and name not in STREAM_OF:
            for s in STREAMS:
                sel, r = idx[s], torch.tensor(rows[s], dtype=torch.long)
                keep[s] = t2[(sel.start + r) if isinstance(sel, slice) else sel[r]].clone()
            rec["rows"] = "packed: the listed rows of each stream"
        else:
            s = STREAM_OF.get(name) or next((k for k, c in counts.items() if c == nrows), None)
            if s is None or nrows < counts[s]:
                if t.numel() <= (1 << 18):  # small and of no stream (temb): kept whole
                    keep["full"] = t.clone()
                    rec["rows"] = "kept whole, no stream"
                else:
                    doc["points"][name] = dict(rec, skipped=f"{nrows} rows fit no stream ({counts}) and not the packed length {n}")
                    del t, t2
                    continue
            else:
                keep[s] = t2[torch.tensor(rows[s], dtype=torch.long)].clone()
                rec["rows"] = f"stream {s}: its listed rows"
        if a.bf16:
            keep = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in keep.items()}
        rec["kept"] = {k: list(v.shape) for k, v in keep.items()}
        torch.save(keep, str(target) + ".tmp")
        os.replace(str(target) + ".tmp", target)
        doc["points"][name] = rec
        done += 1
        del t, t2, keep
        Path(str(doc_path) + ".tmp").write_text(json.dumps(doc) + "\n")
        os.replace(str(doc_path) + ".tmp", doc_path)
    Path(str(doc_path) + ".tmp").write_text(json.dumps(doc) + "\n")
    os.replace(str(doc_path) + ".tmp", doc_path)
    print(f"SUB1876 {src_dir} -> {dst}: {done} points written, {skipped} already there; layout from {src}; "
          f"stream rows {counts}; kept rows { {s: len(r) for s, r in rows.items()} }")


if __name__ == "__main__":
    main()
