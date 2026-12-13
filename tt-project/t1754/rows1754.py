#!/usr/bin/env python3
"""Task 1754: the rows of one drive1754.py job (reference clips with the prompt-encode reuse on and off in one process).
Usage: rows1754.py <results.jsonl> [<baseline results.jsonl>]
Prints one line per clip, then (i) bytes across the switch, (ii) bytes against the baseline job, (iii) unload rows and
memory lines of run.log (looked for beside results.jsonl), (iv) seconds of each reuse-on clip beside its reuse-off twins.
Exit 0 when (i) and (ii) hold, else 1 (also 1 with no clip row, or with a baseline that no clip could be compared to).
A field a row does not have reads as False or None (a baseline row has no no_reuse and no new_prompt)."""
import ast
import json
import re
import sys
from pathlib import Path

OOM = re.compile(r"Out of Memory|\bOOM\b|bad_alloc")  # rows1725.py's out-of-memory count
TROUBLE = re.compile(  # rows1725.py's memory trouble or a lost trace
    r"Out of Memory|OOM|bad_alloc|adaLN tile-row map not used|trace.*(released|recaptur|invalid)", re.I
)
RUNG = re.compile(r"fallback|falls back|lower rung", re.I)  # job1725u.sh's "DRAM fallback or rung lines"
VAE = "conv3d blocking [fallback]"  # the VAE's own warning, which RUNG also counts
KEYS = ("frames_sha256", "audio_sha256")


def load(path):
    recs, bad = [], 0
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except ValueError:
                bad += 1
    return recs, [r for r in recs if r.get("name") and "total_s" in r], bad


def num(v, digits=3):
    return "-" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{v:.{digits}f}"


def enc(r):
    return (r.get("sections") or {}).get("encoder")


def misses(r):
    """The sum over the call's sections, with the sections that missed; the driver writes the dict as its str()."""
    v = r.get("program_cache_misses")
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v[:40]
    if isinstance(v, dict):
        hit = {k: x for k, x in v.items() if isinstance(x, (int, float)) and x}
        return str(sum(hit.values())) + ("" if not hit else ":" + ",".join(f"{k}={x}" for k, x in hit.items()))
    return "-" if v is None else str(v)


def prompt_lines(r):
    return [str(x) for x in (r.get("log") or []) if "prompt encode" in str(x)]


def differ(a, b):
    """The first of KEYS that a and b do not share; a clip without a picture hash shares nothing."""
    if a.get("frames_sha256") is None or b.get("frames_sha256") is None:
        return "frames_sha256 missing"
    return next((k for k in KEYS if a.get(k) != b.get(k)), None)


def group_key(r):
    return (r.get("arm"), r.get("seed"), bool(r.get("new_prompt")))


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    recs, clips, bad = load(path)
    plan = next((r.get("plan") for r in recs if r.get("event") == "model_load"), None)
    end = next((r for r in reversed(recs) if r.get("event") == "end"), {})
    failed = [r.get("name") for r in recs if r.get("event") == "clip_failed"]
    tree = next((str(r["tree"])[:12] for r in recs if r.get("tree")), "?")
    print(
        f"{path}: tree {tree}, {len(clips)} clip rows of {len(plan) if plan else '?'} planned, end "
        f"{end.get('status', 'no end row')}{' (' + str(end.get('reason'))[:160] + ')' if end.get('reason') else ''}"
        + (f", clip_failed {failed}" if failed else "")
        + (f", {bad} line(s) not read" if bad else "")
    )
    width = max([len(r["name"]) for r in clips] + [4])
    print(
        f"{'clip':{width}} w no_reuse new_prompt total_s encoder req_prompt misses frames     audio      prompt encode lines"
    )
    for r in clips:
        t = ((r.get("timers") or {}).get("_encode_request_prompt") or {}).get("s")
        print(
            f"{r['name']:{width}} {'w' if r.get('warm_up') else '-'} {str(bool(r.get('no_reuse'))):8} "
            f"{str(bool(r.get('new_prompt'))):10} {num(r.get('total_s')):>7} {num(enc(r)):>7} {num(t):>10} {misses(r):>6} "
            f"{str(r.get('frames_sha256'))[:10]:10} {str(r.get('audio_sha256'))[:10]:10} "
            + " | ".join(x[:110] for x in prompt_lines(r))
        )

    ok = bool(clips)
    if not clips:
        print("BYTES on-vs-off: no clip row, nothing compared")
    # (i) every clip of one (arm, seed, new_prompt) has the same picture and sound, whatever the switch
    groups = {}
    for r in clips:
        groups.setdefault(group_key(r), []).append(r)
    first = next(((r, g[0], differ(r, g[0])) for g in groups.values() for r in g[1:] if differ(r, g[0])), None)
    both = sum(1 for g in groups.values() if len({bool(r.get("no_reuse")) for r in g}) == 2)
    if first:
        ok = False
        print(f"BYTES on-vs-off: DIFFER at {first[0]['name']} ({first[2]}) against {first[1]['name']}")
    elif clips:
        cover = (
            f"{both} with clips on both sides of the switch"
            if both
            else "none has a reuse-off clip: only repeats compared"
        )
        print(f"BYTES on-vs-off: equal, {len(groups)} groups ({cover})")
        lone = [
            f"{k[0]}-s{k[1]}{' new prompt' if k[2] else ''}"
            for k, g in groups.items()
            if both and len({bool(r.get("no_reuse")) for r in g}) < 2
        ]
        if lone:
            print(f"NOTE: no clip on the other side of the switch for {', '.join(lone)}")

    # (ii) base-prompt clips against the baseline job's clip of the same arm and seed
    if len(sys.argv) == 3:
        brecs, bclips, _ = load(sys.argv[2])
        label = next((str(r["tree"])[:12] for r in brecs if r.get("tree")), "the baseline")
        base = {}
        for b in bclips:
            base.setdefault((b.get("arm"), b.get("seed")), b)
        first, n, none = None, 0, []
        for r in clips:
            if r.get("new_prompt"):
                continue
            b = base.get((r.get("arm"), r.get("seed")))
            if b is None:
                none.append(r["name"])
                continue
            n += 1
            if first is None and differ(r, b):
                first = (r, b, differ(r, b))
        if first:
            ok = False
            print(f"BYTES vs {label}: DIFFER at {first[0]['name']} ({first[2]}) against its {first[1]['name']}")
        elif n == 0:
            ok = False
            print(f"BYTES vs {label}: nothing compared ({len(bclips)} baseline clips, none of an arm and seed here)")
        else:
            off = sum(1 for r in clips if not r.get("new_prompt") and r.get("no_reuse"))
            print(
                f"BYTES vs {label}: equal, {n} base-prompt clips ({off} of them reuse-off)"
                + (f"; no baseline clip for {none}" if none else "")
            )

    # (iii) the encoder's unload after the clips, and memory lines of the job's log
    unloads = [r for r in recs if r.get("event") == "unload"]
    line = f"unload rows ok: {sum(1 for r in unloads if r.get('ok') is True)} of {len(unloads)}"
    log = path.parent / "run.log"
    if log.exists():
        text = log.read_text(errors="replace").splitlines()
        rung = [l for l in text if RUNG.search(l)]
        line += (
            f"; run.log: {sum(bool(OOM.search(l)) for l in text)} out-of-memory lines, "
            f"{sum(bool(TROUBLE.search(l)) for l in text)} memory-or-lost-trace lines, {len(rung)} fallback/rung lines "
            f"({sum(VAE in l for l in rung)} of them the VAE's '{VAE}')"
        )
    else:
        line += "; run.log: not beside the rows"
    print(line)

    # (iv) seconds: each reuse-on clip beside the mean of the reuse-off clips of its arm, seed and prompt
    print(
        "SECONDS reuse-on clip | mean of its reuse-off twins | on minus off (REUSED: its log says 'prompt encode reused')"
    )
    for key, g in groups.items():
        offs = [r for r in g if r.get("no_reuse") and not r.get("warm_up")]
        e_off, t_off = mean(enc(r) for r in offs), mean(r.get("total_s") for r in offs)
        for r in g:
            if r.get("no_reuse"):
                continue
            d = lambda a, b: "-" if a is None or b is None else f"{a - b:+.3f}"  # noqa: E731
            print(
                f"  {key[0]}-s{key[1]}{' new prompt' if key[2] else ''}: {r['name']}{' (warm-up)' if r.get('warm_up') else ''} "
                f"encoder {num(enc(r))} total {num(r.get('total_s'))} | off x{len(offs)} encoder {num(e_off)} total {num(t_off)} | "
                f"encoder {d(enc(r), e_off)} total {d(r.get('total_s'), t_off)}"
                + (" REUSED" if any("prompt encode reused" in x for x in prompt_lines(r)) else "")
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
