# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0


# The build of the Blackhole LLK tests written in Rust, for tt-lab's make.py (https://github.com/tenstorrent/tt-lab).
# build.sh runs it and puts the results where the tests' C++ sources include them.
def rules(ctx):
    # The tests: crate roots in tests/sources/rust, each compiled once per TRISC. The SFPU test's math thread is
    # compiled once per ported operation instead: one build with every operation in it would not fit a TRISC's
    # 16 KB of code. The operations are the files of tests/sources/rust/sfpu_ops, which build.sh lists in SFPU_OPS.
    tests = ["eltwise_unary_datacopy_test", "eltwise_unary_sfpu_test"]
    tests_dir = "../../tests/sources/rust"
    triscs = ["unpack", "math", "pack"]
    sfpu_test = "eltwise_unary_sfpu_test"
    sfpu_ops = [op for op in ctx.env.get("SFPU_OPS", "").split(",") if op]

    # tt-lab's checkout at TT_LAB_PATH. The kernels take their instruction encodings from its src/fw/isa.rs, the file
    # of the commit below: one that differs is refused, since the kernels were checked against that one. To move to
    # another commit, read what changed in isa.rs and put the new file's digest here.
    tt_lab = ctx.env.get("TT_LAB_PATH", ctx.path.expanduser("~/tt-lab"))
    tt_lab_commit = "a253259647201d11520d7a7bc26c9d6787940ae4"
    isa_sha256 = "b293886be9c074b56adbd40e2a72421a6ecd7aa2ee39ec29efdcca8859069864"
    isa = "_out/tt_lab/isa.rs"
    ctx.rule(
        isa,
        f"{tt_lab}/src/fw/isa.rs",
        cmd=[
            "/bin/sh",
            "-c",
            f'echo "{isa_sha256}  $0" | sha256sum -c --quiet - >/dev/null 2>&1 || '
            f'{{ echo "$0 is not the isa.rs of tt-lab commit {tt_lab_commit} (rules.py)"; exit 1; }}; '
            f'cp "$0" {isa}',
            f"{tt_lab}/src/fw/isa.rs",
        ],
    )

    # The Rust toolchain at RUST_PATH, as tt-lab's README installs it, no cargo: one rustc call per crate. The TRISC
    # target (a JSON file) and its core, compiled from rust-src, need -Z options a stable rustc keeps for Rust's own
    # builds; RUSTC_BOOTSTRAP=1 lets it take them. The source uses no unstable features.
    rust_path = ctx.env.get("RUST_PATH", ctx.path.expanduser("~/rust-1.100.1"))
    rustc_env = ["/usr/bin/env", "RUSTC_BOOTSTRAP=1"]
    rustc = f"{rust_path}/bin/rustc"
    library = f"{rust_path}/lib/rustlib/src/rust/library"
    rust_target = "riscv32im-tt-bh-trisc-none-elf.json"
    # For size: a TRISC has 16 KB of code. With the inliner's threshold of -O2, though: isa.rs's encoders are written
    # to be inlined (tt-lab builds at opt-level=2), and at -Os's threshold the ones called from several places stay
    # out of line, where a field check cannot be dropped for a value its caller keeps in range. Inlined, they fold
    # to a word or a few instructions, and the code is smaller for it. No location detail: a panic's file and line
    # would be strings in the image.
    rust_opts = [
        "--edition=2024",
        "--target",
        rust_target,
        "-Zunstable-options",
        "-C",
        "opt-level=s",
        "-C",
        "llvm-args=-inline-threshold=225",
        "-C",
        "panic=abort",
        "-C",
        "codegen-units=1",
        "-C",
        "debuginfo=0",
        "-C",
        "embed-bitcode=no",
        "-Zlocation-detail=none",
        "-L",
        "dependency=_out/core",
    ]

    def cfgs(names):
        return [a for c in names for a in ("--cfg", c)]

    # One rustc call building OUTPUT (`emit`: a library, or assembly), its dep-info as OUTPUT.d cut to its first rule,
    # the one make.py reads. `env`: NAME=value settings the crate reads with env!().
    def rust(output, inputs, args, emit, env=()):
        argv = [
            *rustc_env,
            *env,
            rustc,
            *args,
            "--out-dir",
            output.rsplit("/", 1)[0],
            f"--emit=dep-info={output}.d,{emit}={output}",
        ]
        ctx.rule(
            output,
            inputs,
            depfile=f"{output}.d",
            cmd=[
                "/bin/sh",
                "-c",
                " ".join(ctx.shlex.quote(a) for a in argv)
                + f" && sed -i 1q {output}.d",
            ],
        )

    # core and compiler_builtins for the TRISC target, from rust-src.
    std_opts = [
        *rust_opts,
        "--crate-type",
        "lib",
        "-Zforce-unstable-if-unmarked",
        "--cap-lints",
        "allow",
    ]
    core = "_out/core/libcore.rlib"
    rust(
        core,
        rust_target,
        ["--crate-name", "core", *std_opts, f"{library}/core/src/lib.rs"],
        "link",
    )
    builtins = "_out/compiler_builtins/libcompiler_builtins.rlib"
    rust(
        builtins,
        [rust_target, core],
        [
            "--crate-name",
            "compiler_builtins",
            *std_opts,
            *cfgs(
                [
                    'feature="compiler-builtins"',
                    'feature="mem"',
                    'feature="unmangled-names"',
                    "intrinsics_enabled",
                    "optimizations_enabled",
                    "f16_enabled",
                    "f128_enabled",
                ]
            ),
            "--extern",
            f"core={core}",
            f"{library}/compiler-builtins/compiler-builtins/src/lib.rs",
        ],
        "link",
    )

    # The config register fields, from the hardware's own header: one `Field` per ADDR32/SHAMT/MASK triple.
    cfg_defines_h = "../../../hw/inc/internal/tt-1xx/blackhole/cfg_defines.h"
    cfg_defines = "_out/gen/cfg_defines.rs"
    ctx.rule(
        cfg_defines,
        ["cfg_defines.awk", cfg_defines_h],
        cmd=[
            "/bin/sh",
            "-c",
            f"awk -f cfg_defines.awk {cfg_defines_h} > {cfg_defines}",
        ],
    )

    # One compile per test and TRISC: the crate picks the thread's code by cfg(trisc). As a static library only the
    # functions the C++ side names are roots, so only what that thread reaches is emitted. The assembly then becomes
    # a C++ asm block (asm_to_inc.sh), which the test's .cpp includes. A math build of the SFPU test is of one
    # operation: the crate includes the operation's file of sfpu_ops, named by LLK_RS_SFPU_OP.
    incs = []

    def crate_inc(name, trisc, op):
        crate = f"{tests_dir}/{name}.rs"
        build = f"{trisc}_{op}" if op else trisc
        asm = f"_out/tests/{name}/{build}/{name}_{build}.s"
        rust(
            asm,
            [
                crate,
                rust_target,
                core,
                builtins,
                isa,
                cfg_defines,
                *([f"{tests_dir}/sfpu_ops/{op}.rs"] if op else []),
            ],
            [
                *rust_opts,
                "--crate-name",
                f"{name}_{build}",
                "--crate-type",
                "staticlib",
                *cfgs([f'trisc="{trisc}"']),
                "-D",
                "warnings",
                "--extern",
                f"noprelude:core={core}",
                "--extern",
                f"noprelude,nounused:compiler_builtins={builtins}",
                crate,
            ],
            "asm",
            env=[f"LLK_RS_SFPU_OP={op}"] if op else [],
        )
        inc = f"_out/tests/{name}_{build}.inc"
        what = f"{trisc}, operation {op}" if op else trisc
        ctx.rule(
            inc,
            [asm, "asm_to_inc.sh"],
            cmd=["/bin/sh", "asm_to_inc.sh", asm, f"{name}.rs", what, inc],
        )
        incs.append(inc)

    for name in tests:
        for trisc in triscs:
            if name == sfpu_test and trisc == "math":
                for op in sfpu_ops:
                    crate_inc(name, trisc, op)
            else:
                crate_inc(name, trisc, None)

    # With what the SFPU test's .cpp picks the math build of its variant's operation: one block per SfpuType.
    sfpu_types_h = "../../../hw/ckernels/blackhole/metal/llk_api/llk_sfpu_types.h"
    for out in ["ops", "math"]:
        inc = f"_out/tests/{sfpu_test}_{out}.inc"
        ctx.rule(
            inc,
            ["sfpu_ops.awk", sfpu_types_h],
            cmd=[
                "/bin/sh",
                "-c",
                f"awk -v out={out} -f sfpu_ops.awk {sfpu_types_h} > {inc}",
            ],
        )
        incs.append(inc)
    ctx.rule(":build", incs)

    # The Rust's formatting: the toolchain's rustfmt with tt-lab's rustfmt.toml, from the crate roots (rustfmt follows
    # their modules, isa.rs included) and the operations' files, which the SFPU test includes. The depfile lists the
    # files it read.
    roots = (
        " ".join(f"{tests_dir}/{name}.rs" for name in tests)
        + f" {tests_dir}/sfpu_ops/*.rs"
    )
    ctx.rule(
        "_out/rustfmt.stamp",
        [f"{tt_lab}/rustfmt.toml", isa, *[f"{tests_dir}/{name}.rs" for name in tests]],
        depfile="_out/rustfmt.d",
        cmd=[
            "/bin/sh",
            "-c",
            f"{ctx.shlex.quote(f'{rust_path}/bin/rustfmt')} --check --config-path "
            f"{ctx.shlex.quote(f'{tt_lab}/rustfmt.toml')} {roots} && touch _out/rustfmt.stamp && "
            f"{{ printf '_out/rustfmt.stamp:'; printf ' %s' src/*.rs src/*/*.rs {tests_dir}/*.rs "
            f"{tests_dir}/*/*.rs; echo; }} > _out/rustfmt.d",
        ],
    )
    ctx.rule(":check", ["_out/rustfmt.stamp"])
