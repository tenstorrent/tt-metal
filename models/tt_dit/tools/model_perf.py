# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Run one perf spec, optionally against a reference, and report pass, fail or error.

    python -m models.tt_dit.tools.model_perf --test_config <test_config.json>
    python -m models.tt_dit.tools.model_perf --test_config <test_config.json> \\
        --reference_config <reference_config.json> --reference_perf_spec <reference_perf_spec.json>
    python -m models.tt_dit.tools.model_perf --score_run <output_dir>
    # two runs made separately, compared without a device; the reference may also be the cached one
    python -m models.tt_dit.tools.model_perf --test_run <output_dir> --reference_run <output_dir> \\
        --reference_perf_spec <reference_perf_spec.json>

Run from the repo root. The mesh opened is the test config's `machine_spec.mesh_shape`. Every run
writes `<output_dir>/result.json` with each metric's value, bounds and status.

Exit codes: 0 every hard bound passed; 1 a hard bound failed or a bounded metric is missing;
2 error (bad config, wrong machine, reference not cached, or the run crashed).

VBench and CLIP metrics score on a Blackhole device (VBENCH_SCORER=cpu|tt overrides). A multi-host run
cannot score in its own processes: it exits 0 with verdict "pending", and `--score_run <output_dir>`,
run on the first host after every rank has exited, scores the clips and gives the final exit code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models.tt_dit.perf import cache, harness
from models.tt_dit.perf.spec import ReferenceBasedModelPerfSpec, ReferenceFreeModelPerfSpec, SpecError, load_perf_spec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test_config", type=Path, help="ReferenceFreeModelPerfSpec as JSON")
    parser.add_argument(
        "--score_run", type=Path, metavar="OUTPUT_DIR", help="score a run's pending VBench/CLIP metrics"
    )
    parser.add_argument("--test_run", type=Path, metavar="OUTPUT_DIR", help="compare a saved run; no device")
    parser.add_argument("--reference_config", type=Path, help="the reference side, as JSON; read from the cache")
    parser.add_argument("--reference_run", type=Path, metavar="OUTPUT_DIR", help="the reference side as a saved run")
    parser.add_argument(
        "--reference_perf_spec", type=Path, help="comparison bounds; without it, only with --generate_baseline"
    )
    parser.add_argument(
        "--rerun_reference", action="store_true", help="run the reference and replace its cached output"
    )
    parser.add_argument("--generate_baseline", action="store_true", help="write proposed perf_specs instead of gating")
    parser.add_argument(
        "--output_dir", type=Path, help="default: runs/<test id>/<timestamp>/, or <test_run>/vs_<reference>/"
    )
    args = parser.parse_args(argv)
    if sum(x is not None for x in (args.test_config, args.score_run, args.test_run)) != 1:
        parser.error("give exactly one of --test_config, --test_run and --score_run")
    if args.score_run is not None and any(
        (args.reference_config, args.reference_perf_spec, args.rerun_reference, args.generate_baseline, args.output_dir)
    ):
        parser.error("--score_run takes no other options")
    if args.reference_config is not None and args.reference_run is not None:
        parser.error("give the reference as --reference_config or --reference_run, not both")
    has_reference = args.reference_config is not None or args.reference_run is not None
    if args.reference_perf_spec is not None and not has_reference:
        parser.error("--reference_perf_spec needs a reference (--reference_config or --reference_run)")
    if has_reference and args.reference_perf_spec is None and not args.generate_baseline:
        parser.error("a reference needs --reference_perf_spec, unless --generate_baseline proposes one")
    if args.reference_run is not None and args.test_run is None:
        parser.error("--reference_run needs --test_run")
    if args.test_run is not None and not has_reference:
        parser.error("--test_run needs a reference to compare against")
    if args.rerun_reference and (args.reference_config is None or args.test_config is None):
        parser.error("--rerun_reference needs --test_config and --reference_config")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.score_run is not None:
        result = harness.finish_scoring(args.score_run)
        print(result.summary())
        return result.exit_code
    try:
        result = _compare(args) if args.test_run is not None else _run(args)
    except (OSError, SpecError) as e:
        print(f"error: {e}", file=sys.stderr)
        return harness.EXIT_CODES["error"]
    print(result.summary())
    if result.output_dir is not None:
        print(f"result: {result.output_dir / 'result.json'}")
    return result.exit_code


def _run(args: argparse.Namespace) -> harness.RunResult:
    test = ReferenceFreeModelPerfSpec.from_json(args.test_config)
    reference = None
    if args.reference_config is not None:
        reference = ReferenceBasedModelPerfSpec.from_json(args.reference_config, test, args.reference_perf_spec)
    return harness.run(
        test,
        reference,
        rerun_reference=args.rerun_reference,
        generate_baseline=args.generate_baseline,
        output_dir=args.output_dir,
    )


def _compare(args: argparse.Namespace) -> harness.RunResult:
    reference_dir = args.reference_run
    if reference_dir is None:
        reference_dir = cache.entry_dir(ReferenceFreeModelPerfSpec.from_json(args.reference_config))
    return harness.compare_results(
        reference_dir,
        args.test_run,
        load_perf_spec(args.reference_perf_spec) if args.reference_perf_spec is not None else {},
        generate_baseline=args.generate_baseline,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
