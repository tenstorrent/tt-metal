#!/usr/bin/env python3
"""Task 1717 tip job verdict. Usage: tipverdict1717.py <out dir of the tip arm> <broker job id>.
Writes /home/smarton/fasth3/data/tipjobs/<landed sha>.md; exit 0: pass, 1: fail (bytes, device close or kernel)."""
import datetime, glob, json, os, pathlib, re, sys, time

os.environ["TZ"] = "America/Los_Angeles"  # the rows are read by people: PST
time.tzset()

SHA = "a03c58046a9251c7cee886445dae86053f7c009f"
Q = pathlib.Path("/home/smarton/fasth3/data/t1717")
B = "/home/smarton/fasth3/data/builds/7521c0d87053"
tip, job = pathlib.Path(sys.argv[1]), sys.argv[2]
ref = Q / "out/j1212-200001/after"
KEYS = ("frames_sha256", "audio_sha256", "latent_sha256", "noise_sha256")


def rows(p):
    clips, ev = {}, {}
    for line in open(p / "results.jsonl"):
        r = json.loads(line)
        if r.get("event"):
            ev[r["event"]] = r
        elif r["name"] not in clips:
            clips[r["name"]] = r
    return clips, ev


def short(v):
    return "/".join(str(x)[:12] for x in v.values()) if isinstance(v, dict) else str(v)[:12]


out, ok = [], True
tc, te = rows(tip)
rc_, _ = rows(ref)
out.append(f"# Tip job of task 1717 on ltx-rt {SHA}")
out.append("")
out.append(
    f"- blx04 broker job {job}, out folder {tip}. Written {datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}."
)
out.append(
    "- Tree: `git archive a03c58046a92` into /home/smarton/fasth3/data/t1717/tree-a03c58046a92 (Python from there), over "
    f"build {B} (`fasth3-build --tree`, the build key of the tip; built 19:59 PST 12-12 by another FastH3 task). "
    "Since the pair's base 2e1ce1686eb7 the tip changed, outside the pipeline and its tests, only "
    "tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp; the build's copy has the tip's sha256 (50fb67016b60)."
)
out.append(
    "- Kernel cache: the default one of the box (/home/smarton/.cache/tt-metal-cache), nothing copied into it or cleared; "
    "the device compiles a kernel when no cached one matches its sources (tt_metal/jit_build: .build_state and the "
    "dependency hashes). The rows below name the dispatch kernel files compiled since this chain started."
)
# clips against job 658's after arm
out.append("")
out.append("| clip | padded rows | total s | steps s | frames | sound | latent | noise | job 658 after arm, total s |")
out.append("|---|---|---|---|---|---|---|---|---|")
for name in ("anc-s42", "a5-s42"):
    a, b = tc.get(name), rc_.get(name)
    if not a or not b:
        ok = False
        out.append(f"| {name} | missing in {'the tip job' if not a else 'job 658'} | | | | | | | |")
        continue
    cells = []
    for k in KEYS:
        same = a.get(k) == b.get(k) and a.get(k)
        ok = ok and bool(same)
        cells.append(f"{short(a.get(k))} {'equal' if same else 'DIFFERS from ' + short(b.get(k))}")
    out.append(
        f"| {name} | {(a.get('seq_len') or {}).get('padded') if isinstance(a.get('seq_len'), dict) else a.get('seq_len')} | {a.get('total_s')} | {a.get('steps_s')} | "
        + " | ".join(cells)
        + f" | {b.get('total_s')} |"
    )
w = te.get("warm_rungs", {})
out.append("")
out.append(
    f"- warmup(rungs=...): asked {w.get('asked')}, ran {w.get('ran')}, {w.get('s')} s; model create {te.get('model_load', {}).get('create_s')} s."
)
misses = {n: r.get("program_cache_misses") for n, r in tc.items()}
out.append(f"- program misses per clip: {misses}")
# the exit at device close
end = te.get("end", {})
try:
    prc = int((tip / "pytest_rc").read_text())
    t_exit = datetime.datetime.strptime((tip / "exit_at").read_text().strip()[:19], "%Y-%m-%dT%H:%M:%S")
    t_end = datetime.datetime.strptime(end["at"][:19], "%Y-%m-%dT%H:%M:%S")
    close_s = (t_exit - t_end).total_seconds()
except Exception as e:  # noqa: BLE001
    prc, close_s = None, None
    out.append(f"- exit stamp unreadable: {type(e).__name__}: {e}")
log = (tip / "run.log").read_text(errors="replace").splitlines()
bad = [
    l
    for l in log[-400:]
    if re.search(
        r"Segmentation fault|core dumped|Aborted|terminate called|TT_FATAL|TT_THROW|Traceback|Timeout waiting|timed out",
        l,
    )
]
passed = any(re.search(r"\b1 passed\b", l) for l in log[-30:])
close_ok = (
    end.get("status") == "done"
    and prc == 0
    and passed
    and not bad
    and close_s is not None
    and close_s < 60
    and (tip / "done").exists()
)
ok = ok and close_ok
out.append(
    f"- Device close: driver end status {end.get('status')}, pytest exit {prc}, '1 passed' line {'yes' if passed else 'NO'}, "
    f"{close_s} s from the driver's end row to the process exit, {len(bad)} fault lines in the log's last 400 lines: "
    f"{'clean' if close_ok else 'NOT CLEAN'}."
)
for l in bad[:5]:
    out.append(f"  - {l[:260]}")
out.append("- Last lines of the run log:")
for l in log[-8:]:
    out.append(f"  - `{l[:220]}`")
# which dispatch kernel was compiled: the cache keeps, beside each .o, a .dephash file with every source path and its hash
mark = os.path.getmtime(Q / "tmp/tip-chain-start")
C = "/home/smarton/.cache/tt-metal-cache"
SRC = B + "/tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp"
OLD = "9675452834955182765"  # the hash of the pair base's source (build a29b7b89691c), in job 658's kernel folder
found = []
for f in glob.glob(f"{C}/*/kernels/cq_dispatch_subordinate/*/*/*.o.dephash") + glob.glob(
    f"{C}/*/*/kernels/cq_dispatch_subordinate/*/*/*.o.dephash"
):
    try:
        m = re.search(re.escape('"' + SRC + '"') + r"\s+(\d+)", open(f, errors="replace").read())
    except OSError:
        continue
    if not m:
        continue
    root = os.path.dirname(f)
    elfs = sorted(os.path.join(root, g) for g in os.listdir(root) if g.endswith(".elf"))
    t_build = min((os.path.getmtime(e) for e in elfs if not e.endswith(".xip.elf")), default=0)
    t_use = max((os.path.getmtime(e) for e in elfs), default=0)
    found.append((root, m.group(1), t_build, t_use))
ts = lambda t: datetime.datetime.fromtimestamp(t).astimezone().strftime("%m-%d %H:%M:%S %Z")
kern_ok = any(h != OLD and u >= mark for _, h, _, u in found)
ok = ok and kern_ok
jit = [l for l in log if "JIT cache stats" in l]
out.append(
    f"- Dispatch kernel: {len(found)} cached cq_dispatch_subordinate kernel(s) name the tip build's source {SRC} in their "
    f"dependency file; the chain started {ts(mark)}: {'the changed kernel was really built and loaded' if kern_ok else 'NOT SHOWN'}."
)
for root, h, tb, tu in found[:4]:
    out.append(f"  - {root}: source hash {h} (the pair base's is {OLD}), compiled {ts(tb)}, last loaded {ts(tu)}")
for l in jit[-1:]:
    out.append(f"  - this job: `{l[l.find('JIT cache stats'):][:200]}`")
out.append("")
out.append(
    f"VERDICT_TIP {'PASS' if ok else 'FAIL'} {SHA[:12]}: clips {'equal by bytes with job 658' if all('DIFFERS' not in l and 'missing' not in l for l in out if l.startswith('| a')) else 'NOT equal'}, device close {'clean' if close_ok else 'not clean'}, dispatch kernel {'built from the tip' if kern_ok else 'not shown'}"
)
dst = pathlib.Path(os.environ.get("TIP_DST", "/home/smarton/fasth3/data/tipjobs"))
dst.mkdir(parents=True, exist_ok=True)
tmp = dst / f".{SHA}.md.tmp"
tmp.write_text("\n".join(out) + "\n")
os.replace(tmp, dst / f"{SHA}.md")
print("\n".join(out))
sys.exit(0 if ok else 1)
