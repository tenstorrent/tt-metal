"""Stacks of every kernel variant the real programs of a commit use, compiled and linked on the host as tt-metal does it (no boards).

  python tools/stack_build.py [-c COMMIT] [-o FOLDER] [-j JOBS] [-m MARGIN] [-b BAIL] [PROGRAM ...]

PROGRAM: one (one user), sixteen (HY41_SPARSE=1), sixteen2 (the default), verify, drafter (the second program of the verify pass; not among the defaults), prefill, load (L1 image, ring copies); default all.
-b: the decode programs and the verify pass as the tests build them, with waits that give up (e.g. 300000000); the server has none.
The programs' own code hands out sources, defines, compile-time arguments, RISCs and NoCs, against a stand-in for ttnn (tests/p_l1.py's
for prefill, 128, 512 and 2048 tokens, all layers). Compile and link options are those of tt-metal's build for this host, with LTO.
Taken from the newest build of the same kernel in the cache, as only the device's build writes it: the file with the circular buffers'
formats (chlkc_descriptors.h) and, for compute kernels, the three threads' files. It has to have been built once.
Also the size of the decode programs and the verify pass on every core against tt-metal's kernel config buffer: the binaries of the core's
five RISCs and the largest arguments and circular buffers of any core, as finalize_kernel_bins (dispatch.cpp) lays them out."""
import glob, hashlib, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stack_check as S

M = "models/autoports/tencent_hy4_1_flash"
CK = os.environ.get("TT_METAL_HOME") or S.ROOT
CACHE = os.environ.get("TT_METAL_CACHE", os.path.dirname(CK) + "/.cache/tt-metal-cache")
KEY = "4527693756219303764"  # this host's build of the kernels
FLAGS = "-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 -flto-partition=one -ffast-math -fno-finite-math-only -fsigned-zeros -fno-associative-math -fno-exceptions -fno-rtti -fno-use-cxa-atexit -g".split()
WARN = "-w --param=min-pagesize=0".split()
DEFS = "-DIS_NOT_POW2_NUM_L1_BANKS=1 -DLOG_BASE_2_OF_NUM_DRAM_BANKS=3 -DNUM_DRAM_BANKS=8 -DNUM_L1_BANKS=110 -DPCIE_NOC_X=19 -DPCIE_NOC_Y=24 -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 -DL1_ECC_HALT -DPROGRAMMABLE_CORE_TYPE=0 -DARCH_BLACKHOLE -DDISPATCH_MESSAGE_ADDR=4290184248 -DKERNEL_BUILD".split()
H, L = "tt_metal/hw", "tt_metal/tt-llk"
INC = ["", "ttnn", "ttnn/cpp", H + "/inc", L + "/common", L + "/tools/include", "tt_metal/hostdevcommon/api", "tt_metal/api"]
INC2 = [H + "/ckernels/blackhole/metal/common", H + "/ckernels/blackhole/metal/llk_io", H + "/inc/internal/tt-1xx", H + "/inc/internal/tt-1xx/blackhole", H + "/inc/internal/tt-1xx/blackhole/blackhole_defines", H + "/inc/internal/tt-1xx/blackhole/noc", L + "/tt_llk_blackhole/common/inc", L + "/tt_llk_blackhole/llk_lib", L + "/tt_llk_blackhole/llk_lib/hal"]
LLK = [H + "/ckernels/blackhole/metal/llk_api", H + "/ckernels/blackhole/metal/llk_api/llk_sfpu"]
CONFIG = 70704  # bytes of the kernel config buffer of a worker core
FIXED = 96  # in it beside what sizes() counts: the same difference to tt-metal's figure in three programs that did not fit (72816, 71520, 79408 B)
FABRIC = {"ROUTING_MODE": "145", "FABRIC_1D_PKT_HDR_EXTENSION_WORDS": "0"}  # set by setup_fabric_connection


# ---- in a process of its own, with the commit's tree in front: which kernels
def variants(bail, names):
    from unittest.mock import MagicMock

    class Any:
        def __init__(self, **k):
            self.__dict__.update(k)

    got, cbs = [], []

    def record(prog, src, defs, ct, cfg):
        got.append(dict(prog=prog, src=os.path.basename(src), defs=[[str(a), str(b)] for a, b in defs], ct=[int(x) for x in ct], **cfg))

    class Args(dict):
        def __missing__(self, x):
            self[x] = {}
            return self[x]

    def fake(prog):
        t = MagicMock()
        t.DataMovementProcessor = Any(RISCV_0="brisc", RISCV_1="ncrisc")
        t.NOC = Any(NOC_0=0, NOC_1=1)
        t.DataMovementConfigDescriptor = lambda processor, noc: dict(risc=processor, noc=noc)
        t.MathFidelity = Any(LoFi="LoFi", HiFi2="HiFi2", HiFi3="HiFi3", HiFi4="HiFi4")

        class Compute(dict):
            def __setattr__(self, k, v):
                pass

        t.ComputeConfigDescriptor = lambda **k: Compute(risc="trisc", noc=0, fid=str(k["math_fidelity"]), full=bool(k.get("dst_full_sync_en", False)))

        class K:
            SourceType = MagicMock()

            def __init__(self, kernel_source, compile_time_args, defines, config, **k):
                self.runtime_args = k["runtime_args"]
                record(prog, kernel_source, defines, compile_time_args, config)
                got[-1]["opt"] = k.get("opt_level")
                got[-1]["cores"] = [[x, y, len(a)] for x, c in self.runtime_args.items() for y, a in c.items()]
                got[-1]["common"] = len(k["common_runtime_args"])

        t.KernelDescriptor, t.RuntimeArgs = K, Args
        t._ttnn.operations.experimental.fabric_mux.KernelBuildOptLevel = Any(**{o: "-" + o for o in ("O0", "O1", "O2", "O3", "Os", "Ofast", "Oz")})
        t.Tile = lambda shape: Any(get_tile_size=lambda d: 1024)
        t.CBFormatDescriptor = lambda buffer_index, **k: cbs.append(buffer_index)
        return t

    import importlib, inspect

    want = lambda n: n in names
    if want("one") or want("sixteen") or want("sixteen2") or want("verify") or want("drafter") or want("load"):
        sys.modules["ttnn"] = fake("one")
        A = lambda: MagicMock(buffer_address=lambda: 0)

        def make(cls, mod, two=0, draft=False):
            sys.modules["ttnn"] = mod.ttnn
            d = object.__new__(cls)
            D = importlib.import_module("models.autoports.tencent_hy4_1_flash.tt.decode.program")
            items = D.half_layers(range(42), start=True, head=True)
            d.__dict__.update(r=mod.Roles(), m=MagicMock(), items=items, slots=inspect.signature(cls.__init__).parameters["slots"].default, fly=3, rings=16, defs=[], host_page=0, l1=A(), mbox=A(), logits=A(), ropet=A(), consts=A(), ring=A(), lists=A(), pool=[A() for _ in range(4)], pool_stride=[0, 0], sparse=max(two, 1))
            d.dsa, d.swa = [l for k, l in items if k == D.DSA], [l for k, l in items if k == D.SWA]
            if hasattr(mod, "defines"):
                d.defs = mod.defines(two, items)
            elif hasattr(mod, "V"):
                d.defs = [("HAS_DSA", str(two or 1))]
            cls.xy = lambda self, c: 0
            cbs.clear()
            d.program(0, len(items), *([True] if draft else []))

        for n, name, cls, two in (("one", "decode", "Decode", 0), ("sixteen", "decode16", "Decode16", 1), ("sixteen2", "decode16", "Decode16", 2), ("verify", "spec", "Program", 0), ("drafter", "spec", "Program", 0)):
            if want(n):
                mod = importlib.import_module(f"models.autoports.tencent_hy4_1_flash.tt.{name}.program")
                mod.ttnn = fake(n)
                before = len(got)
                make(getattr(mod, cls), mod, two, n == "drafter")
                for g in got[before:]:
                    g["cbs"] = max(cbs) + 1
                for g in got[before:]:  # as their __init__ does
                    if n in ("verify", "drafter"):
                        g["defs"].insert(0, ["HAS_DSA", "1"])
                    if n == "drafter":
                        g["defs"].append(["DFLY", "1"])
                    if bail != "0":
                        g["defs"] += [["DEC_BAIL", bail]] + [["U_BAIL", bail]] * (n != "one")
        if want("load"):
            record("load", "l1_load.cpp", [], [], LOAD["l1_load.cpp"])
            record("load", "ring_copy.cpp", [], [], LOAD["ring_copy.cpp"])
    if want("prefill"):
        for k in [k for k in sys.modules if k == "ttnn" or k.startswith("models.autoports")]:
            del sys.modules[k]
        P = importlib.import_module("models.autoports.tencent_hy4_1_flash.tests.p_l1")
        D = P.install()
        D.dm = lambda r, n: dict(risc=("brisc", "ncrisc")[r], noc=n)
        D.compute = lambda fid, full=False, dst32=(): dict(risc="trisc", noc=0, fid=fid, full=bool(full))
        for T in (128, 512, 2048):
            c, _ = P.build(D, T, 0x15A000, list(range(42)))
            for l, name, p, _ in c.progs:
                for q in p if isinstance(p, list) else [p]:
                    for k in q.kernels:
                        assert isinstance(k.config, dict), (k.src, k.config)
                        record(f"prefill {T}", k.src, k.d.items(), [], k.config)
    print("VARIANTS" + json.dumps(got))


LOAD = {}


# ---- compile and link
def build(v, tree, out):
    k = v["src"][:-4]
    h = hashlib.sha1(json.dumps([v[x] for x in ("src", "defs", "ct", "risc", "noc")] + [v.get("fid"), v.get("full"), v.get("opt")]).encode()).hexdigest()[:16]
    d = f"{out}/tt-metal-cache{KEY}/kernels/{k}/{h}"
    v["dir"] = d
    like = v["like"]
    os.makedirs(d, exist_ok=True)
    json.dump({x: v[x] for x in v if x not in ("dir",)}, open(d + "/variant.json", "w"))
    for f in glob.glob(like + "/*.*"):
        t = re.sub(r'(#include ")/[^"]*/([\w]+\.cpp")', lambda m: f"{m[1]}{tree}/{M}/tt/kernels/{m[2]}", open(f).read())
        if f.endswith("defines_generated.h"):
            t = "#define NOC_MODE 0\n" + "".join(f"#define {a} {b}\n" for a, b in v["defs"])
        open(f"{d}/{os.path.basename(f)}", "w").write(t)
    kd = f"{tree}/{M}/tt/kernels"
    risc = ["trisc0", "trisc1", "trisc2"] if v["risc"] == "trisc" else [v["risc"]]
    ct = [f"-DKERNEL_COMPILE_TIME_ARGS={','.join(map(str, v['ct']))}"] if v["ct"] else []
    err = []
    for r in risc:
        w = f"{d}/{r}"
        os.makedirs(w, exist_ok=True)
        if r.startswith("trisc"):
            n = int(r[-1])
            own = [f"-DPROCESSOR_INDEX={n + 2}", "-DUCK_CHLKC_" + ("UNPACK", "MATH", "PACK")[n], f"-DCOMPILE_FOR_TRISC={n}"]
            cpu, opt, fw, objs = ["-mcpu=tt-bh-tensix"], "-O3", "trisck", []
            inc = INC + ["runtime/sfpi/include"] + INC2 + LLK
        else:
            b = r == "brisc"
            own = [f"-DPROCESSOR_INDEX={int(not b)}", "-DCOMPILE_FOR_" + r.upper(), f"-DNOC_INDEX={v['noc']}", "-DNOC_MODE=0"] + [f"-D{a}={x}" for a, x in {**FABRIC, **dict(v["defs"])}.items()]
            cpu, opt, fw, objs = ["-mcpu=tt-bh", "-fno-tree-loop-distribute-patterns"], "-O2", r + "k", ["noc.o"] if b else []
            inc = INC + INC2
        gpp = S.BIN + "g++"
        opt = v.get("opt") or opt
        cc = [gpp, opt, *FLAGS, *WARN, *cpu, "-I.", "-I..", *[f"-I{CK}/{i}" for i in inc], f"-I{CK}/{H}/firmware/src/tt-1xx", f"-I{kd}", *DEFS, *own, *ct, f'-DFULL_KERNEL_NAME="{k}/{h}/"', "-c", "-o", f"{fw}.o", f"{CK}/{H}/firmware/src/tt-1xx/{fw}.cc"]
        ld = [gpp, opt, f"-Wl,--just-symbols={CK}/tt_metal/pre-compiled/{KEY}/{r}/{r}_weakened.elf", *FLAGS, "-Wl,-z,max-page-size=16", "-Wl,-z,common-page-size=16", "-nostartfiles", *cpu, "-Wno-stringop-overflow", f"-T{CK}/runtime/hw/toolchain/blackhole/kernel_{r}.ld", "-Wl,--emit-relocs", *[f"{CK}/runtime/hw/lib/blackhole/{o}" for o in objs + ["substitutes.o"]], f"{fw}.o", "-o", f"{r}.elf"]
        for c in (cc, ld):
            p = subprocess.run(c, cwd=w, capture_output=True, text=True)
            if p.returncode:
                err.append(f"{k} {r} {v['defs']}: " + "; ".join([x for x in p.stderr.splitlines() if "error" in x][:3] or [p.stderr[-300:]]))
                break
    return err


def main():
    a, opt = sys.argv[1:], {"-c": "HEAD", "-o": None, "-j": "8", "-m": "128", "-b": "0"}
    names = []
    while a:
        x = a.pop(0)
        if x in opt:
            opt[x] = a.pop(0)
        else:
            names.append(x)
    names = names or ["one", "sixteen", "sixteen2", "verify", "prefill", "load"]
    com = subprocess.run(["git", "-C", CK, "rev-parse", "--short", opt["-c"]], capture_output=True, text=True, check=True).stdout.strip()
    out = os.path.abspath(opt["-o"] or f"{os.environ.get('TMPDIR', '/tmp')}/stacks_{com}")
    tree = out + "/tree"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(tree)
    subprocess.run(f"git -C {CK} archive {com} {M} models/autoports/__init__.py | tar -x -C {tree}", shell=True, check=True)
    kd = f"{tree}/{M}/tt/kernels"
    for f in glob.glob(kd + "/*"):
        t = open(f).read().replace(f'"{M}/tt/kernels/', f'"{kd}/')
        open(f, "w").write(t)
    me = subprocess.run([sys.executable, os.path.abspath(__file__), "--variants", opt["-b"], *names], env={**os.environ, "PYTHONPATH": f"{tree}:{CK}"}, cwd=tree, capture_output=True, text=True)
    line = next((l for l in me.stdout.splitlines() if l.startswith("VARIANTS")), None)
    if not line:
        sys.exit("the programs could not be built:\n" + me.stderr[-3000:])
    vs, seen, placed = [], {}, []  # placed: what lies on which cores
    for v in json.loads(line[8:]):
        place = {x: v.pop(x) for x in ("cores", "common", "cbs") if x in v}
        key = json.dumps({x: v[x] for x in v if x != "prog"})
        if place:
            placed.append((v["prog"], key, place))
        if key in seen:
            if v["prog"] not in seen[key]["progs"]:
                seen[key]["progs"].append(v["prog"])
            continue
        v["progs"] = [v["prog"]]
        seen[key] = v
        vs.append(v)
    missing = []
    for v in vs:
        k = v["src"][:-4]
        dirs = sorted((d for d in glob.glob(f"{CACHE}/tt-metal-cache{KEY}/kernels/{k}/*") if os.path.exists(d + "/chlkc_descriptors.h") and os.path.isdir(d + "/" + (v["risc"] if v["risc"] != "trisc" else "trisc0"))), key=os.path.getmtime)
        if v["risc"] == "trisc":  # the build with the same defines, if there is one: its buffers' formats are the right ones
            have = lambda d: {(a, b.strip()) for a, b in (l.split(None, 2)[1:] for l in open(d + "/defines_generated.h") if l.startswith("#define ")) if a != "NOC_MODE"}
            plain = lambda x: {(a, b) for a, b in x if a not in ("DEC_BAIL", "U_BAIL")}  # in tests only
            same = [d for d in dirs if plain(have(d)) == plain(v["defs"])]
            v["exact"] = bool(same)
            dirs = same or dirs
        if not dirs:
            missing.append(f"{k} on {v['risc']}")
            continue
        v["like"] = dirs[-1]
    vs = [v for v in vs if "like" in v]
    print(f"{com}: {len(vs)} variants of {len({v['src'] for v in vs})} kernels ({', '.join(names)}); compute kernels whose buffer formats come from a build with other defines: {sum(not v.get('exact', True) for v in vs)}", flush=True)
    for t in sorted(set(missing)):
        print("NOT CHECKED, never built on this host:", t)
    os.nice(10)
    with ThreadPoolExecutor(int(opt["-j"])) as ex:
        errs = [e for r in ex.map(lambda v: build(v, tree, out), vs) for e in r]
    for e in errs[:20]:
        print("NOT CHECKED, does not compile:", e[:600])
    fs = list(S.files([out]))
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(S.check, fs))
    bad = S.report(rows, int(opt["-m"]), False)
    big = sizes(placed, seen)
    sys.exit(2 if errs or missing else int(bad or big))


def sizes(placed, seen):
    """per program: the fullest core's binaries, and whether they fit the kernel config buffer beside the arguments"""
    up = lambda n: n + 15 & ~15
    big = False
    for prog in dict.fromkeys(p for p, _, _ in placed):
        cores = {}
        for p, key, place in placed:
            v = seen[key]
            if p != prog or "dir" not in v:
                continue
            text = 0
            for e in glob.glob(v["dir"] + "/*/*.elf"):
                n = subprocess.run([S.BIN + "size", e], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()
                text += up(int(n[0]) + int(n[1]))
            for x, y, n in place["cores"]:
                c = cores.setdefault((x, y), [0, 0, 0, [], place["cbs"]])
                c[0] += text; c[1] += 4 * n; c[2] += 4 * place["common"]; c[3].append(v["src"][:-4])
        head = up(max(c[1] for c in cores.values())) + up(max(c[2] for c in cores.values())) + 16 * max(c[4] for c in cores.values()) + FIXED
        kinds = {}
        for c in cores.values():
            kinds[tuple(c[3])] = max(kinds.get(tuple(c[3]), 0), c[0])
        print(f"\n{prog}: arguments and circular buffers up to {head} B, then the binaries; buffer {CONFIG} B")
        for k, n in sorted(kinds.items(), key=lambda x: -x[1])[:4]:
            left = CONFIG - head - n
            big |= left < 0
            print(f"  {n:6d} B, left {left:6d}{'  DOES NOT FIT' if left < 0 else ''}: {' '.join(k)}")
    return big


if __name__ == "__main__":
    if sys.argv[1:2] == ["--variants"]:
        LOAD.update({"l1_load.cpp": dict(risc="brisc", noc=0), "ring_copy.cpp": dict(risc="brisc", noc=0)})
        variants(sys.argv[2], sys.argv[3:])
    else:
        main()
