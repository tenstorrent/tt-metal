# LLK 2.0 regen tooling

Scripts the LLK 2.0 regen run reuses. Each prints its usage line when called without arguments (or with `-h`).

| Script | What it does |
|---|---|
| `elf_text_hash.py` | Hash the executable sections of every kernel ELF in a JIT cache; compare two hash lists. |
| `jit_root.sh` | Make a commit (exported) or another worktree a JIT runtime root for the base build. |
| `test_infra_smoke.py` | Small 1.0 ttnn ops (add, matmul, SDPA, sum, exp, gelu) against torch. |

## Environment

```bash
source /localdev/pmilenkovic/cache_env.sh
export CCACHE_BASEDIR=/localdev/pmilenkovic/llk2-regen-work CCACHE_NOHASHDIR=1 REGEN_DATA=/localdev/pmilenkovic/llk2-regen-data
export TT_METAL_SFPI_PATH=$REGEN_DATA/<run>/compilers/sfpi-8.5.0   # stock SFPI 8.5.0, sha256-checked
export TT_METAL_CACHE=/localdev/pmilenkovic/cache/tt-metal-<piece>   # one per compiler and per piece
source <worktree>/python_env/bin/activate
```

`TT_METAL_SFPI_PATH` selects the SFPI root for the CMake build (runtime objects) and for the JIT, ahead of
`runtime/sfpi` and `/opt/tenstorrent/sfpi`; when it is set but has no compiler, the JIT fails instead of falling
back. The JIT build key hashes the compiler's `--version` output, but a wrapper with extra flags reports the same
version, so keep one `TT_METAL_CACHE` per compiler configuration.

## Another worktree of the run branch

A worktree that changes host code (switch, hooks, program factories) needs its own build:

```bash
git -C <base> worktree add <wt> <branch-or-commit>
cd <wt> && git submodule update --init --recursive          # ~12 s
cp -al <base>/.cpmcache <wt>/.cpmcache                       # hardlinked CPM sources: no 3.6 GB download
CMAKE_BUILD_PARALLEL_LEVEL=16 ./build_metal.sh -c --release  # with the environment above
```

Measured on 2026-12-11 (`wt-buildcheck` at 7565c2b041, ccache warm from the base build, load 25-80 from other
agents' builds): worktree add 6 s, submodules 12 s, `.cpmcache` link 8 s, build 1308 s (22 min). The base's own
rebuild took 787 s at load 20-35. The worktree build is not much faster than a cold one because the CPM
directories of protobuf and capnproto are named by a hash that includes their PATCHES' absolute paths, so the
worktree gets new directories, its `-isystem` paths differ, and every TU that sees them misses ccache
(`evidence/infra-base/wt-buildcheck-ccache-debug/`: same TU, different hash input only in those two paths).
Budget about 20 minutes per host-code worktree build and serialize them by load. The shared ccache limit is now
40 GB (`ccache -M 40G`); the default 5 GB would evict the base's objects.
Without a python env of its own the worktree can use the base's `python_env` only for JIT-only changes (below).

A worktree that changes only JIT-compiled files (compute/dataflow kernels, `tt_metal/tt-llk/**` headers, llk2
headers) does not need a build. Use the base build's libraries and python env, and make the worktree the JIT's
runtime root and the current directory:

```bash
tools/llk2_regen/jit_root.sh <base> --worktree <wt>            # links <wt>/runtime -> <base>/runtime
cd <wt>                                                         # the kernel path resolver tries the cwd first
source <base>/python_env/bin/activate
TT_METAL_RUNTIME_ROOT=<wt> TT_METAL_CACHE=<own cache> pytest <tests>
```

The base's `runtime/` holds the LTO runtime objects and `runtime/sfpi`; everything else the JIT reads comes from the
worktree. Kernel `.cpp` files resolve against the cwd first, then `TT_METAL_KERNEL_PATH`, then the root;
`-I` include paths are under the root. Python (`ttnn/ttnn/*.py`) and all host code still come from the base
build, so a change there needs a build. Checked on the board: a root whose `sdpa.cpp` starts with `#error` fails
only `test_sdpa` with that error (`evidence/infra-base/board-jit-root-negative-control.log`), and a root at an
older commit compiled every kernel header from that root (`jit-root-S1-deps.txt`).

## Byte-identical check of 1.0 kernel images

Same build, same compiler, two JIT roots (old and new commit), one cache each, the same 1.0 workload:

```bash
tools/llk2_regen/jit_root.sh <base> <old commit> <dir-old>   # export: tt_metal/, ttnn/, links to the base's rest
cd <dir-old> && TT_METAL_RUNTIME_ROOT=<dir-old> TT_METAL_CACHE=<cache-old> pytest tools/llk2_regen/test_infra_smoke.py
# ... the same for the new commit (or the base itself), through bin/regen board run
python3 tools/llk2_regen/elf_text_hash.py hash <cache-old> > old.tsv
python3 tools/llk2_regen/elf_text_hash.py hash <cache-new> > new.tsv
python3 tools/llk2_regen/elf_text_hash.py compare old.tsv new.tsv    # exit 0: every ELF's text is identical
```

Firmware the base build pre-compiled (`tt_metal/pre-compiled/<build key>/`) is not in the new cache; hash that
directory (as `firmware/`) to compare firmware too. The JIT build key does not depend on device headers, so the
kernel hash directories match between the two caches.
