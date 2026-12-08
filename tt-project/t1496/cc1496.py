#!/usr/bin/env python3
"""Task 1496 CPU compile proof: rebuild the JIT's compile and link commands for the kernels of the dense attention
op with the streaming-profiler flags, once against tree B (stock) and once against the patched root S (t1496).

Generated files come from task 1491's profiled kernel cache (read-only) and are copied to
/home/smarton/fasth3/data/t1496/cc/<name>/<stock|t1496>/ with every B path replaced by the root in use.
Compile-time args and the -O level are read back from the cached ELF's debug info. No device is touched.

Usage (through the CPU wrapper):  fasth3-cpu python3 cc1496.py [job name ...]
"""
import json
import os
import re
import shutil
import subprocess
import sys

PROJ = "/home/smarton/fasth3/tt-metal"
B = PROJ + "/tt-project/worktrees/t1442-build"
S = "/home/smarton/fasth3/data/t1496/root"
CACHE = "/home/smarton/fasth3/data/t1491/jit_prof/tt-metal-cache3108237439576864866"
CC = "/home/smarton/fasth3/data/t1496/cc"

SD = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels"
AG = "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels"
NP = "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels"
KDEF = ["DHT_GRANULARITY=4", "EXP_APPROX_MODE=0", "GROUPED_KV_SOURCE_COUNT=1", "REDUCE_GRANULARITY=4",
        "SDPA_MIN_BLOCKED_PACK_TILES=2", "SLIDING_HALO_SLOT_COUNT=0", "SLIDING_LOCAL_FIRST=0",
        "SLIDING_MAX_SOURCE_RANGES=1", "STATS_GRANULARITY=8", "SUB_EXP_GRANULARITY=8"]
FAB = ["FABRIC_1D_PKT_HDR_EXTENSION_WORDS=0", "ROUTING_MODE=145"]

# name: (cache entry, processor, profiler TU id, kernel -D list (data movement only), kernel folder)
JOBS = {
    "sdpa_trisc0": ("ring_joint_sdpa/14130677447620183316", "trisc0", 115, [], SD + "/compute"),
    "sdpa_trisc1": ("ring_joint_sdpa/14130677447620183316", "trisc1", 116, [], SD + "/compute"),
    "sdpa_trisc2": ("ring_joint_sdpa/14130677447620183316", "trisc2", 117, [], SD + "/compute"),
    "reader": ("ring_joint_reader/7698061596860094743", "ncrisc", 118, KDEF + ["NOC_INDEX=0", "NOC_MODE=0"],
               SD + "/dataflow"),
    "writer": ("ring_joint_writer/8011612989382884201", "brisc", 114, KDEF + ["NOC_INDEX=1", "NOC_MODE=0"],
               SD + "/dataflow"),
    "ag_reader": ("ring_attention_all_gather_reader/16016088088262681398", "brisc", 112,
                  FAB + ["NOC_INDEX=1", "NOC_MODE=0"], AG),
    "ag_writer": ("ring_attention_all_gather_writer/15100388891601514168", "ncrisc", 113,
                  FAB + ["NOC_INDEX=0", "NOC_MODE=0"], AG),
    "other_local_copy_reader": ("local_copy_reader/13001125303603743860", "ncrisc", 220,
                                ["NOC_INDEX=0", "NOC_MODE=0"], NP),
}


def kd(compute_entry, noc):
    """The op gives all three kernels one define map: read it from the compute entry's defines_generated.h."""
    with open(os.path.join(CACHE, "kernels", compute_entry, "defines_generated.h")) as f:
        d = ["%s=%s" % (m[0], m[1]) for m in re.findall(r"#define (\w+) (\S+)", f.read()) if m[0] != "NOC_MODE"]
    return d + ["NOC_INDEX=%d" % noc, "NOC_MODE=0"]


# The other two shapes in the same cache (362 frames; the small 9-tile call) and the second all-gather variants.
for tag, c, r, w in (("362", "16212619545081872368", "5888997091136367360", "17145428490343578176"),
                     ("small", "923189541164807516", "3332650915032425021", "4697350837805179597")):
    for i in range(3):
        JOBS["sdpa%s_trisc%d" % (tag, i)] = ("ring_joint_sdpa/" + c, "trisc%d" % i, 115 + i, [], SD + "/compute")
    JOBS["reader" + tag] = ("ring_joint_reader/" + r, "ncrisc", 118, kd("ring_joint_sdpa/" + c, 0), SD + "/dataflow")
    JOBS["writer" + tag] = ("ring_joint_writer/" + w, "brisc", 114, kd("ring_joint_sdpa/" + c, 1), SD + "/dataflow")
JOBS["ag_reader2"] = ("ring_attention_all_gather_reader/6319334266696128224", "brisc", 112,
                      FAB + ["NOC_INDEX=1", "NOC_MODE=0"], AG)
JOBS["ag_writer2"] = ("ring_attention_all_gather_writer/15759858727557372192", "ncrisc", 113,
                      FAB + ["NOC_INDEX=0", "NOC_MODE=0"], AG)

PROC = {
    "trisc0": (["-DPROCESSOR_INDEX=2", "-DUCK_CHLKC_UNPACK", "-DCOMPILE_FOR_TRISC=0"], "trisck"),
    "trisc1": (["-DPROCESSOR_INDEX=3", "-DUCK_CHLKC_MATH", "-DCOMPILE_FOR_TRISC=1"], "trisck"),
    "trisc2": (["-DPROCESSOR_INDEX=4", "-DUCK_CHLKC_PACK", "-DCOMPILE_FOR_TRISC=2"], "trisck"),
    "ncrisc": (["-DPROCESSOR_INDEX=1", "-DCOMPILE_FOR_NCRISC"], "ncrisck"),
    "brisc": (["-DPROCESSOR_INDEX=0", "-DCOMPILE_FOR_BRISC"], "brisck"),
}
COMMON = ("-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 -flto-partition=one -ffast-math "
          "-fno-finite-math-only -fsigned-zeros -fno-associative-math -fno-exceptions -fno-rtti -fno-use-cxa-atexit "
          "-g").split()
CFLAGS = ("-MMD -Wall -Werror -Wno-error=deprecated-declarations -Wno-error=multistatement-macros "
          "-Wno-error=parentheses -Wno-error=unused-but-set-variable -Wno-unused-variable -Wno-unused-function "
          "--param=min-pagesize=0").split()
DEVDEF = ("-DIS_NOT_POW2_NUM_L1_BANKS=1 -DLOG_BASE_2_OF_NUM_DRAM_BANKS=3 -DNUM_DRAM_BANKS=8 -DNUM_L1_BANKS=120 "
          "-DPCIE_NOC_X=19 -DPCIE_NOC_Y=24 -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 -DPROFILE_KERNEL=1 "
          "-DPROFILE_STREAMING=1 -DPROFILE_INLINE_ENABLED=1 -DL1_ECC_HALT").split()
INC = ["", "ttnn", "ttnn/cpp", "tt_metal/hw/inc", "tt_metal/tt-llk/common", "tt_metal/tt-llk/tools/include",
       "tt_metal/hostdevcommon/api", "tt_metal/api/", "@runtime/sfpi/include",
       "tt_metal/hw/ckernels/blackhole/metal/common", "tt_metal/hw/ckernels/blackhole/metal/llk_io",
       "tt_metal/hw/inc/internal/tt-1xx", "tt_metal/hw/inc/internal/tt-1xx/blackhole",
       "tt_metal/hw/inc/internal/tt-1xx/blackhole/blackhole_defines", "tt_metal/hw/inc/internal/tt-1xx/blackhole/noc",
       "tt_metal/tt-llk/tt_llk_blackhole/common/inc", "tt_metal/tt-llk/tt_llk_blackhole/llk_lib",
       "tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal", "@tt_metal/hw/ckernels/blackhole/metal/llk_api",
       "@tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu", "tt_metal/hw/firmware/src/tt-1xx"]  # @ = compute only


def elf_info(elf):
    out = subprocess.run(["readelf", "--debug-dump=info", "-W", elf], capture_output=True, text=True,
                         errors="replace").stdout
    prod = re.search(r"DW_AT_producer\s*:.*?: (GNU C\+\+.*)", out)
    opt = re.findall(r" (-O\S+)", prod.group(1))[-1]
    args = None
    for m in re.finditer(r"DW_AT_name\s*:.*kernel_compile_time_args\s*\n((?:.*\n){1,10})", out):
        b = re.search(r"DW_AT_const_value\s*:\s*(?:\(\w+\)\s*)?(\d+) byte block: ([0-9a-f ]+)", m.group(1))
        if b:
            by = bytes(int(x, 16) for x in b.group(2).split())
            args = [int.from_bytes(by[i:i + 4], "little") for i in range(0, len(by), 4)]
            break
    return opt, args


def sizes(elf):
    out = subprocess.run(["size", "-A", elf], capture_output=True, text=True).stdout
    return {l.split()[0]: int(l.split()[1]) for l in out.splitlines() if l.startswith(".") and len(l.split()) >= 3}


def run(cmd, cwd, log):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    with open(log, "w") as f:
        f.write("cd %s && %s\n\n" % (cwd, " ".join(cmd)))
        f.write(r.stdout + r.stderr)
        f.write("\nrc %d\n" % r.returncode)
    return r.returncode


def build(name, variant, root, extra=()):
    entry, proc, tu, kdef, kdir = JOBS[name]
    src_dir = os.path.join(CACHE, "kernels", entry)
    gen = os.path.join(CC, name, variant)
    out = os.path.join(gen, proc)
    if os.path.isdir(gen):
        shutil.rmtree(gen)
    os.makedirs(out)
    for fn in os.listdir(src_dir):
        p = os.path.join(src_dir, fn)
        if os.path.isfile(p):
            with open(p) as f:
                text = f.read()
            with open(os.path.join(gen, fn), "w") as f:
                f.write(text.replace(B + "/", root + "/"))
    cached = os.path.join(src_dir, proc, proc + ".elf")
    opt, args = elf_info(cached)
    pdef, stem = PROC[proc]
    compute = proc.startswith("trisc")
    mcpu = ["-mcpu=tt-bh-tensix"] if compute else ["-mcpu=tt-bh", "-fno-tree-loop-distribute-patterns"]
    gpp = root + "/runtime/sfpi/compiler/bin/riscv-tt-elf-g++"
    inc = ["-I.", "-I.."]
    for i in INC:
        if i.startswith("@"):
            if not compute:
                continue
            i = i[1:]
        inc.append("-I%s/%s" % (root, i))
    inc.append("-I%s/%s" % (root, kdir))
    defs = DEVDEF + pdef + ["-DPROGRAMMABLE_CORE_TYPE=0", "-DARCH_BLACKHOLE", "-DDISPATCH_MESSAGE_ADDR=4290184248",
                            "-DKERNEL_BUILD"] + ["-D" + d for d in kdef]
    defs += ['-DFULL_KERNEL_NAME="%s/"' % entry]
    if args:
        defs += ["-DKERNEL_COMPILE_TIME_ARGS=" + ",".join(str(a) for a in args)]
    if os.path.exists(os.path.join(gen, "named_ct_arg_map_generated.h")):
        defs += ["-include", "named_ct_arg_map_generated.h"]
    defs += ["-DTT_PROFILER_TU_ID=%d" % tu] + list(extra)
    obj = os.path.join(out, stem + ".o")
    cc = [gpp, "-" + opt.lstrip("-")] + COMMON + CFLAGS + mcpu + inc + defs + [
        "-c", "-o", obj, "%s/tt_metal/hw/firmware/src/tt-1xx/%s.cc" % (root, stem), "-MF", os.path.join(out, stem + ".d")]
    res = {"name": name, "variant": variant, "opt": opt, "nargs": len(args or []), "cached_text": sizes(cached).get(".text"),
           "compile_log": os.path.join(out, stem + ".o.log"), "link_log": os.path.join(out, proc + ".elf.log")}
    res["compile_rc"] = run(cc, out, res["compile_log"])
    if res["compile_rc"] != 0:
        return res
    with open(res["compile_log"]) as f:
        res["zones"] = sorted(set(re.findall(r"KERNEL_PROFILER[^\n']*", f.read())))
    weak = "%s/firmware/%s/%s_weakened.elf" % (CACHE, proc, proc)
    libs = ["%s/runtime/hw/lib/blackhole/substitutes.o" % root]
    if proc == "brisc":
        libs.insert(0, "%s/runtime/hw/lib/blackhole/noc.o" % root)
    elf = os.path.join(out, proc + ".elf")
    ld = [gpp, "-" + opt.lstrip("-"), "-Wl,--just-symbols=" + weak] + COMMON + mcpu + [
        "-Wl,-z,max-page-size=16", "-Wl,-z,common-page-size=16", "-nostartfiles", "-Wno-stringop-overflow",
        "-T%s/runtime/hw/toolchain/blackhole/kernel_%s.ld" % (root, proc), "-Wl,--emit-relocs"] + libs + [obj, "-o", elf]
    res["link_rc"] = run(ld, out, res["link_log"])
    if res["link_rc"] == 0:
        s = sizes(elf)
        res.update(text=s.get(".text"), data=s.get(".data"), bss=s.get(".bss"))
        sym = subprocess.run(["nm", "-C", elf], capture_output=True, text=True).stdout
        res["t1496_syms"] = sorted(set(re.findall(r"t1496::\w+", sym)))
    return res


def main():
    names = [a for a in sys.argv[1:] if a in JOBS] or list(JOBS)
    for a in sys.argv[1:]:  # --drop=-DX removes a device define (to test which set matches the cached ELF)
        if a.startswith("--drop=") and a[7:] in DEVDEF:
            DEVDEF.remove(a[7:])
    variants = [("stock", B), ("t1496", S)]
    if "--stock-only" in sys.argv:
        variants = variants[:1]
    if "--noprof" in sys.argv:  # the patched root without any profiler define: every macro must vanish
        variants = [("t1496_noprof", S)]
        for d in ("-DPROFILE_KERNEL=1", "-DPROFILE_STREAMING=1", "-DPROFILE_INLINE_ENABLED=1"):
            DEVDEF.remove(d)
    rows = []
    for n in names:
        for v, root in variants:
            r = build(n, v, root)
            rows.append(r)
            print(json.dumps({k: r[k] for k in r if k not in ("compile_log", "link_log")}), flush=True)
    with open(os.path.join(CC, "result.json" if not sys.argv[1:] else "result_part%s.json" % ("_noprof" if "--noprof" in sys.argv else "")), "w") as f:
        json.dump(rows, f, indent=1)
    sys.exit(fit(rows))


# The kernel config buffer of a Tensix core holds the runtime args, semaphores and circular buffer configs of a program
# and the text + data of its five kernels (check_kernel_config_fits, program.cpp). blx04 job 081 threw there: the small
# SDPA program was 75,872 B against 70,688 B. FIT_OTHER is that job's own 2,096 + 128 + 320 B; the large programs may
# carry more runtime args, hence the margin.
FIT_LIMIT, FIT_OTHER, FIT_MARGIN = 70688, 2544, 1500


def fit(rows):
    bad = 0
    for tag in ("", "362", "small"):
        names = ["sdpa%s_trisc%d" % (tag, i) for i in range(3)] + ["reader" + tag, "writer" + tag]
        for v in sorted(set(r["variant"] for r in rows)):
            part = [r for r in rows if r["variant"] == v and r["name"] in names and r.get("text") is not None]
            if len(part) != 5:
                continue
            kern = sum(r["text"] + (r.get("data") or 0) for r in part)
            room = FIT_LIMIT - FIT_OTHER - kern
            ok = room >= FIT_MARGIN
            bad += not ok
            print(json.dumps({"fit": tag or "243", "variant": v, "text_data": kern, "room": room, "ok": ok}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    main()
