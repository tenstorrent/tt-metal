#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device regions: one machine split into disjoint chip sets that runs use independently.

A regions file (JSON) names the regions of one machine. scripts/tt-device-lock.sh reads it through this helper
when TT_DEVICE_REGIONS points at it and TT_VISIBLE_DEVICES is unset: every run_safe_pytest.sh / tt-probe.sh /
eval_test_runner.sh call then leases ONE free region, runs on it, and frees it on exit, so concurrent callers
(parallel agents, golden shards) spread over the machine instead of queueing for the whole of it.

    {
      "description": "LoudBox as two 1x4 rings",          # optional, free text
      "mesh_graph_desc": "lb_1x4_ring.textproto",          # optional default for every region
      "reset": "boards",                                   # optional default: boards | host (see below)
      "machine_reset": "tt-smi -glx_reset",               # optional: whole-machine recovery at safe points (below)
      "env": {"SOME_VAR": "1"},                            # optional env for every region
      "regions": [
        {"name": "lb0", "devices": [0, 1, 2, 3], "mesh_shape": [1, 4]},
        {"name": "lb1", "devices": [4, 5, 6, 7], "mesh_shape": [1, 4],
         "mesh_graph_desc": "...", "env": {"OTHER": "x"}}  # per-region values override the defaults
      ]
    }

Per region the leasing run exports:
    TT_VISIBLE_DEVICES            the region's devices (UMD ids, as tt-smi -ls lists them)
    TT_DEVICE_REGION_NAME         its name
    TT_DEVICE_REGION_MESH_SHAPE   "RxC" from mesh_shape (rows x cols of the mesh the region opens as)
    TT_MESH_GRAPH_DESC_PATH       mesh_graph_desc as an absolute path: an absolute path as given, else relative to
                                  the regions file, else relative to the checkout root
    plus every "env" entry.
host (optional, per region or as a file default): the machine the region is on. A file whose regions name hosts can
span several machines (e.g. four LoudBoxes, each two 1x4 rings): on a Slurm login node scripts/exabox/xrun picks a
free region on a host where you have a running job, holds it (a login-node lock) and runs the step in that job,
pinned to the region (TT_DEVICE_REGION); on the node, `shell` / `count` see only that host's regions, so leasing,
resets and quarantines stay per machine. Hosts come and go with your jobs: `available` lists the regions usable now.
reset: "boards" resets only the region's boards (tt-smi -r <ids>; LoudBox / QuietBox p150 cards). "host" means the
boards only reset as a whole: a reset waits until every other region is idle and resets the host. "none" (a Galaxy:
agents must not reset it; recovery is the site's recover-hosts): never reset; a clean run releases the region as it
is, and a hang quarantines it (leasing skips it while its dirty flag exists).
machine_reset (opt-in, a machine the infra may recover itself, e.g. a Galaxy whose owner allows "tt-smi -glx_reset"):
the command that resets the WHOLE machine as soon as a region is lost: the run that lost it runs it at its end, once
it has given its locks back (run_safe_pytest.sh, tt-probe.sh, eval_test_runner.sh), and leasing runs it when it finds
a quarantine nobody reset (a run killed halfway). New leases hold off, it waits for every running region job, resets,
checks every chip came back, and clears the quarantine flags; one reset at a time, a failed one is not retried for
30 min (tt-device-lock.sh tt_device_machine_reset). Never mid-test.

Commands:
    tt_regions.py check <file>                   validate; print the regions
    tt_regions.py shell <file> [name[,name...]]  one tab-separated line per region for tt-device-lock.sh:
                                                 name, devices (csv), reset, shell export statements
    tt_regions.py count <file> [names]           number of regions (what a caller can run in parallel)
    (shell and count see only this machine's regions when the file names hosts: TT_REGIONS_HOST overrides the
    machine's name)
    tt_regions.py hosts <file>                   the hosts the file names, one per line
    tt_regions.py available <file> [names]       regions usable now, one per line: name, host, job (tab separated):
                                                 those on a host where you have a running Slurm job (squeue, cached
                                                 30 s); a file without hosts lists every region, host and job empty
    tt_regions.py merge --out F <file>...        one multi-host file from per-host files (each file's defaults
                                                 moved into its regions; region names must stay unique)
    tt_regions.py machine-reset <file>           the machine_reset command (empty when the file has none)
    tt_regions.py gen --shape RxC [--mesh-graph-desc P] [--system-mesh-graph-desc P] [--fabric F] [--out F]
                                                 carve the whole machine into RxC submeshes on the device and
                                                 write a regions file (needs ttnn and an idle machine; the
                                                 device-id map of a Galaxy differs per host, so derive it)
"""
import argparse
import json
import os
import shlex
import sys
from pathlib import Path

RESET_SCOPES = ("boards", "host", "none")


class RegionsError(Exception):
    pass


def _repo_root():
    return Path(__file__).resolve().parent.parent


def _resolve_path(value, base_dir):
    p = Path(os.path.expandvars(value))
    if p.is_absolute():
        return p
    for root in (base_dir, Path.cwd(), _repo_root()):
        if (root / p).exists():
            return (root / p).resolve()
    raise RegionsError(f"mesh_graph_desc {value!r} not found (relative to {base_dir}, the cwd or the checkout)")


def load(path, names=None):
    """Regions of `path` as dicts (name, devices, mesh_shape, reset, env), restricted to `names` when given."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise RegionsError(f"cannot read regions file {path}: {e}")
    if not isinstance(doc, dict) or not isinstance(doc.get("regions"), list) or not doc["regions"]:
        raise RegionsError(f"{path}: expected an object with a non-empty 'regions' list")
    base_dir = path.resolve().parent
    default_env = doc.get("env") or {}
    regions, seen = [], set()
    for i, r in enumerate(doc["regions"]):
        where = f"{path}: regions[{i}]"
        name = r.get("name")
        if not isinstance(name, str) or not name or any(c in name for c in " \t,/"):
            raise RegionsError(f"{where}: 'name' must be a non-empty string without spaces, commas or slashes")
        if name in seen:
            raise RegionsError(f"{where}: duplicate region name {name!r}")
        seen.add(name)
        devices = r.get("devices")
        if (
            not isinstance(devices, list)
            or not devices
            or not all(isinstance(d, int) and d >= 0 for d in devices)
            or len(set(devices)) != len(devices)
        ):
            raise RegionsError(f"{where}: 'devices' must be a non-empty list of distinct device ids")
        shape = r.get("mesh_shape", doc.get("mesh_shape", [1, len(devices)]))
        if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(x, int) and x > 0 for x in shape)):
            raise RegionsError(f"{where}: 'mesh_shape' must be [rows, cols]")
        if shape[0] * shape[1] != len(devices):
            raise RegionsError(f"{where}: mesh_shape {shape} does not hold {len(devices)} devices")
        reset = r.get("reset", doc.get("reset", "boards"))
        if reset not in RESET_SCOPES:
            raise RegionsError(f"{where}: 'reset' must be one of {RESET_SCOPES}")
        env = {**default_env, **(r.get("env") or {})}
        if not all(isinstance(k, str) and k.isidentifier() for k in env):
            raise RegionsError(f"{where}: env keys must be shell variable names")
        env = {k: str(v) for k, v in env.items()}
        host = r.get("host", doc.get("host"))
        if host is not None and (not isinstance(host, str) or not host or any(c in host for c in " \t,/")):
            raise RegionsError(f"{where}: 'host' must be a host name")
        if host:
            env["TT_DEVICE_REGION_HOST"] = host
        mgd = r.get("mesh_graph_desc", doc.get("mesh_graph_desc"))
        if mgd:
            env["TT_MESH_GRAPH_DESC_PATH"] = str(_resolve_path(mgd, base_dir))
        env["TT_VISIBLE_DEVICES"] = ",".join(map(str, devices))
        env["TT_DEVICE_REGION_NAME"] = name
        env["TT_DEVICE_REGION_MESH_SHAPE"] = f"{shape[0]}x{shape[1]}"
        regions.append({"name": name, "devices": devices, "mesh_shape": shape, "reset": reset, "env": env,
                        "host": host or None})
    if names:
        wanted = [n for n in names.split(",") if n]
        unknown = [n for n in wanted if n not in seen]
        if unknown:
            raise RegionsError(f"{path}: no region named {', '.join(unknown)} (have {', '.join(sorted(seen))})")
        regions = [r for r in regions if r["name"] in wanted]
    return regions


def lock_dir():
    """scripts/tt-device-lock.sh's TT_DEVICE_LOCK_DIR rule: /tmp, or /tmp/tt-device-$USER on a machine where another
    user left a tt-device file there that we cannot read."""
    if os.environ.get("TT_DEVICE_LOCK_DIR"):
        return os.environ["TT_DEVICE_LOCK_DIR"]
    import glob

    for f in ["/tmp/tt-device.lock", *glob.glob("/tmp/tt-device.lock.chip*"), "/tmp/tt-device.reset-pending.lock"]:
        if os.path.exists(f) and not os.access(f, os.R_OK):
            d = f"/tmp/tt-device-{os.environ.get('USER') or os.getlogin()}"
            os.makedirs(d, exist_ok=True)
            return d
    return "/tmp"


def _short(host):
    return host.split(".")[0]


def this_host():
    """The machine's name for host matching (TT_REGIONS_HOST overrides it, e.g. in tests)."""
    return os.environ.get("TT_REGIONS_HOST") or os.uname().nodename


def on_this_host(regions):
    """The regions of this machine: all of them when the file names no host (a single-machine file)."""
    if not any(r["host"] for r in regions):
        return regions
    me = this_host()
    return [r for r in regions if r["host"] and (r["host"] == me or _short(r["host"]) == _short(me))]


def running_jobs():
    """{host: job id} of your running Slurm jobs outside the build partition ($XRUN_BUILD_PARTITION, default
    cpu_only); the first job per host. squeue is asked at most every 30 s (a per-user cache under /tmp): many
    waiting callers poll it. TT_REGIONS_JOBS="host=job,..." replaces the lookup (tests)."""
    fixed = os.environ.get("TT_REGIONS_JOBS")
    if fixed is not None:
        return dict(kv.split("=", 1) for kv in fixed.split(",") if "=" in kv)
    import subprocess
    import time

    cache = Path(f"/tmp/xrun-{os.environ.get('USER', 'user')}/squeue_jobs.json")
    try:
        if time.time() - cache.stat().st_mtime < 30:
            return json.loads(cache.read_text())
    except (OSError, ValueError):
        pass
    build = os.environ.get("XRUN_BUILD_PARTITION", "cpu_only")
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-t", "RUNNING", "-o", "%i %N %P"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    jobs = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] != build and "," not in parts[1] and "[" not in parts[1]:
            jobs.setdefault(parts[1], parts[0])
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps(jobs))
        tmp.replace(cache)
    except OSError:
        pass
    return jobs


def available(path, names=None):
    """[(region, host, job)] usable now: on a host with a running job of yours (every region when no host is named)."""
    regions = load(path, names)
    if not any(r["host"] for r in regions):
        return [(r, "", "") for r in regions]
    jobs = running_jobs()
    by_short = {_short(h): j for h, j in jobs.items()}
    out = []
    for r in regions:
        if not r["host"]:
            continue
        job = jobs.get(r["host"]) or by_short.get(_short(r["host"]))
        if job:
            out.append((r, r["host"], job))
    return out


def overlaps(regions):
    out = []
    for i, a in enumerate(regions):
        for b in regions[i + 1 :]:
            if a.get("host") != b.get("host"):
                continue  # other machines: device ids are per host
            common = sorted(set(a["devices"]) & set(b["devices"]))
            if common:
                out.append((a["name"], b["name"], common))
    return out


def machine_reset_of(path):
    """The regions file's machine_reset command, or None."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise RegionsError(f"cannot read regions file {path}: {e}")
    cmd = doc.get("machine_reset") if isinstance(doc, dict) else None
    if cmd is None:
        return None
    if not isinstance(cmd, str) or not cmd.strip():
        raise RegionsError(f"{path}: 'machine_reset' must be a non-empty command string")
    return cmd.strip()


def cmd_machine_reset(args):
    cmd = machine_reset_of(args.file)
    if cmd:
        print(cmd)
    return 0


def cmd_check(args):
    regions = load(args.file, args.names)
    mr = machine_reset_of(args.file)
    if mr:
        print(f"machine_reset: {mr} (at the start of a golden run, when a region is quarantined)")
    for r in regions:
        mgd = r["env"].get("TT_MESH_GRAPH_DESC_PATH", "(system default)")
        print(
            f"{r['name']}: devices {r['devices']} mesh {r['env']['TT_DEVICE_REGION_MESH_SHAPE']} reset {r['reset']} mgd {mgd}"
        )
    for a, b, common in overlaps(regions):
        print(f"note: {a} and {b} share devices {common}: they never run at the same time")
    return 0


def cmd_shell(args):
    for r in on_this_host(load(args.file, args.names)):
        exports = "export " + " ".join(f"{k}={shlex.quote(v)}" for k, v in r["env"].items())
        print("\t".join([r["name"], ",".join(map(str, r["devices"])), r["reset"], exports]))
    return 0


def cmd_count(args):
    print(len(on_this_host(load(args.file, args.names))))
    return 0


def cmd_hosts(args):
    seen = []
    for r in load(args.file):
        if r["host"] and r["host"] not in seen:
            seen.append(r["host"])
    print("\n".join(seen))
    return 0


def cmd_available(args):
    for r, host, job in available(args.file, args.names):
        print("\t".join([r["name"], host, job]))
    return 0


def cmd_merge(args):
    """Per-host files -> one file: each input's defaults go into its regions; machine_reset must agree."""
    out_regions, resets, names = [], set(), set()
    for f in args.files:
        doc = json.loads(Path(f).read_text())
        base_dir = Path(f).resolve().parent
        if doc.get("machine_reset"):
            resets.add(doc["machine_reset"])
        for r in doc.get("regions", []):
            merged = dict(r)
            for key in ("host", "reset", "mesh_graph_desc", "mesh_shape"):
                if key not in merged and key in doc:
                    merged[key] = doc[key]
            if "mesh_graph_desc" in merged:
                merged["mesh_graph_desc"] = str(_resolve_path(merged["mesh_graph_desc"], base_dir))
            env = {**(doc.get("env") or {}), **(r.get("env") or {})}
            if env:
                merged["env"] = env
            if not merged.get("host"):
                raise RegionsError(f"{f}: region {r.get('name')!r} names no host (gen --stamp-host, or add \"host\")")
            if merged["name"] in names:
                raise RegionsError(f"{f}: region name {merged['name']!r} is already taken (gen --stamp-host prefixes "
                                   f"names with the host)")
            names.add(merged["name"])
            out_regions.append(merged)
    if len(resets) > 1:
        raise RegionsError(f"the files name different machine_reset commands: {sorted(resets)}")
    doc = {"description": args.description or f"{len(out_regions)} regions on "
           f"{len({r['host'] for r in out_regions})} hosts, merged from {', '.join(Path(f).name for f in args.files)}",
           "regions": out_regions}
    if resets:
        doc["machine_reset"] = resets.pop()
    text = json.dumps(doc, indent=2) + "\n"
    Path(args.out).write_text(text)
    load(args.out)  # validate
    print(f"wrote {args.out}: {len(out_regions)} regions", file=sys.stderr)
    return 0


def cmd_gen(args):
    rows, cols = (int(x) for x in args.shape.lower().split("x"))
    if os.environ.get("TT_VISIBLE_DEVICES"):
        raise RegionsError("gen carves the whole machine: unset TT_VISIBLE_DEVICES")
    if args.system_mesh_graph_desc:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(_resolve_path(args.system_mesh_graph_desc, Path.cwd()))
    # gen opens every chip: hold the whole-host device lock (scripts/tt-device-lock.sh) exclusively, so it waits
    # for running tests and resets instead of opening the machine under them. Read-only open: flock needs no write
    # access, and the file may belong to another user (then O_CREAT is refused in sticky /tmp: open it as it is).
    import fcntl

    lock_path = os.path.join(lock_dir(), "tt-device.lock")
    try:
        lock_fd = os.open(lock_path, os.O_RDONLY)
    except FileNotFoundError:
        lock_fd = os.open(lock_path, os.O_RDONLY | os.O_CREAT, 0o666)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"tt_regions: waiting for the device lock {lock_path}", file=sys.stderr)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
    import ttnn

    if args.fabric != "DISABLED":
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, args.fabric))
    # Older ttnn builds expose the descriptor only under ttnn._ttnn.multi_device, and a MeshShape that is not
    # iterable (the fused-CCL golden suites read it the same way: _ccl/topology.system_mesh_shape).
    descriptor = getattr(ttnn, "SystemMeshDescriptor", None) or ttnn._ttnn.multi_device.SystemMeshDescriptor
    shape = descriptor().shape()
    system_shape = tuple(shape[i] for i in range(shape.dims()))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*system_shape))
    try:
        subs = [[int(d) for d in sm.get_device_ids()] for sm in mesh.create_submeshes(ttnn.MeshShape(rows, cols))]
    finally:
        ttnn.close_mesh_device(mesh)
        if args.fabric != "DISABLED":
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    n_devices = system_shape[0] * system_shape[1]
    # A Galaxy is never reset by an agent (only the site's recover-hosts recovers it; UMD cannot reset part of it):
    # "none" quarantines a row that hung instead. p150 cards reset one by one.
    reset = args.reset or ("none" if n_devices > 8 else "boards")
    prefix = f"{_short(os.uname().nodename).split('-')[-1]}-{args.prefix}" if args.stamp_host else args.prefix
    doc = {
        "description": f"{len(subs)} x {rows}x{cols} carved from the {system_shape[0]}x{system_shape[1]} system mesh "
        f"of {os.uname().nodename} by scripts/tt_regions.py gen (device ids are per host: regenerate per machine)",
        "reset": reset,
        "regions": [
            {"name": f"{prefix}{i}", "devices": ids, "mesh_shape": [rows, cols]} for i, ids in enumerate(subs)
        ],
    }
    if args.stamp_host:
        doc["host"] = os.uname().nodename
    if args.mesh_graph_desc:
        doc["mesh_graph_desc"] = str(_resolve_path(args.mesh_graph_desc, Path.cwd()))
    if args.machine_reset:
        doc["machine_reset"] = args.machine_reset
    text = json.dumps(doc, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("shell", cmd_shell), ("count", cmd_count)):
        s = sub.add_parser(name)
        s.add_argument("file")
        s.add_argument("names", nargs="?", default="")
        s.set_defaults(fn=fn)
    m = sub.add_parser("machine-reset")
    m.add_argument("file")
    m.set_defaults(fn=cmd_machine_reset)
    h = sub.add_parser("hosts")
    h.add_argument("file")
    h.set_defaults(fn=cmd_hosts)
    a = sub.add_parser("available")
    a.add_argument("file")
    a.add_argument("names", nargs="?", default="")
    a.set_defaults(fn=cmd_available)
    mg = sub.add_parser("merge")
    mg.add_argument("--out", required=True)
    mg.add_argument("--description")
    mg.add_argument("files", nargs="+")
    mg.set_defaults(fn=cmd_merge)
    g = sub.add_parser("gen")
    g.add_argument("--shape", required=True, help="submesh shape RxC, e.g. 1x4")
    g.add_argument("--mesh-graph-desc", help="descriptor each region opens with (e.g. a 1x4 ring)")
    g.add_argument("--system-mesh-graph-desc", help="descriptor that opens the whole machine for carving")
    g.add_argument(
        "--fabric",
        default="DISABLED",
        help="ttnn.FabricConfig to open the whole machine with while carving (match the system "
        "descriptor, e.g. FABRIC_2D_TORUS_XY for a Galaxy torus)",
    )
    g.add_argument(
        "--reset",
        default=None,
        choices=RESET_SCOPES,
        help="default: none for more than 8 chips (a Galaxy: no agent reset), else boards",
    )
    g.add_argument(
        "--machine-reset",
        help="whole-machine reset command the infra runs as soon as a region is lost "
        "(e.g. 'tt-smi -glx_reset'); omitted = never",
    )
    g.add_argument("--prefix", default="r")
    g.add_argument("--stamp-host", action="store_true",
                   help="name this host in the file and prefix region names with it (files to merge into one "
                   "multi-host file)")
    g.add_argument("--out")
    g.set_defaults(fn=cmd_gen)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except RegionsError as e:
        print(f"tt_regions: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
