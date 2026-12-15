# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Run one perf spec, optionally against a reference, and report pass, fail or error.

    python -m models.tt_dit.tools.model_perf --test_config <test_config.json>
    python -m models.tt_dit.tools.model_perf --test_config <test_config.json> \\
        --reference_config <reference_config.json> --reference_perf_spec <reference_perf_spec.json>
    python -m models.tt_dit.tools.model_perf --score_run <output_dir>
    python -m models.tt_dit.tools.model_perf --rescore_run <output_dir> [--test_config ...] \\
        [--reference_config ... --reference_perf_spec ...]

Run from the repo root. The mesh opened is the test config's `machine_spec.mesh_shape`. Every run
writes `<output_dir>/result.json` with each metric's value, bounds and status.

Exit codes: 0 every hard bound passed; 1 a hard bound failed or a bounded metric is missing;
2 error (bad config, wrong machine, reference not cached, or the run crashed).

VBench and CLIP metrics score on a Blackhole device (VBENCH_SCORER=cpu|tt overrides). A multi-host run
cannot score in its own processes: it exits 0 with verdict "pending", and `--score_run <output_dir>`,
run on the first host after every rank has exited, scores the clips and gives the final exit code.

`--rescore_run <output_dir>` adds the metrics a finished run lacks (any but times) from its saved clips,
with the specs as they are now; only VBench/CLIP metrics need the scorer's device. `--overwrite`
recomputes the ones it has too. The configs
default to the ones result.json names, and the reference perf_spec to the reference_perf_spec.json
beside the reference config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models.tt_dit.perf import harness
from models.tt_dit.perf.spec import ReferenceFreeModelPerfSpec, SpecError, load_perf_spec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test_config", type=Path, help="ReferenceFreeModelPerfSpec as JSON")
    parser.add_argument(
        "--score_run", type=Path, metavar="OUTPUT_DIR", help="score a run's pending VBench/CLIP metrics"
    )
    parser.add_argument(
        "--rescore_run", type=Path, metavar="OUTPUT_DIR", help="recompute a run's host metrics from its saved clips"
    )
    parser.add_argument("--overwrite", action="store_true", help="with --rescore_run: recompute existing metrics")
    parser.add_argument("--reference_config", type=Path, help="the reference side, as JSON; read from the cache")
    parser.add_argument("--reference_perf_spec", type=Path, help="comparison bounds; required with --reference_config")
    parser.add_argument(
        "--rerun_reference", action="store_true", help="run the reference and replace its cached output"
    )
    parser.add_argument("--generate_baseline", action="store_true", help="write proposed perf_specs instead of gating")
    parser.add_argument("--output_dir", type=Path, help="default: runs/<test id>/<timestamp>/")
    args = parser.parse_args(argv)
    if args.rescore_run is not None:
        if args.score_run is not None or args.rerun_reference or args.generate_baseline or args.output_dir:
            parser.error("--rescore_run takes only --test_config, --reference_config and --reference_perf_spec")
        return args
    if args.overwrite:
        parser.error("--overwrite goes with --rescore_run")
    if (args.test_config is None) == (args.score_run is None):
        parser.error("give exactly one of --test_config and --score_run")
    if args.score_run is not None and any(
        (args.reference_config, args.reference_perf_spec, args.rerun_reference, args.generate_baseline, args.output_dir)
    ):
        parser.error("--score_run takes no other options")
    if (args.reference_config is None) != (args.reference_perf_spec is None):
        parser.error("--reference_config and --reference_perf_spec go together")
    if args.rerun_reference and args.reference_config is None:
        parser.error("--rerun_reference needs --reference_config")
    return args


def _rescore(args: argparse.Namespace) -> int:
    import json

    try:
        recorded = json.loads((args.rescore_run / "result.json").read_text())
        test_path = args.test_config or Path(recorded["test_config"])
        reference_path = args.reference_config or (
            Path(recorded["reference_config"]) if recorded.get("reference_config") else None
        )
        spec_path = args.reference_perf_spec
        if reference_path is not None and spec_path is None:
            spec_path = reference_path.parent / "reference_perf_spec.json"
        test = ReferenceFreeModelPerfSpec.from_json(test_path)
        reference = ReferenceFreeModelPerfSpec.from_json(reference_path) if reference_path else None
        reference_perf_spec = load_perf_spec(spec_path) if spec_path else None
    except (OSError, KeyError, ValueError, SpecError) as e:
        print(f"error: {e}", file=sys.stderr)
        return harness.EXIT_CODES["error"]
    result = harness.rescore(args.rescore_run, test, reference, reference_perf_spec, overwrite=args.overwrite)
    print(result.summary())
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rescore_run is not None:
        return _rescore(args)
    if args.score_run is not None:
        result = harness.finish_scoring(args.score_run)
        print(result.summary())
        return result.exit_code
    try:
        test = ReferenceFreeModelPerfSpec.from_json(args.test_config)
        reference = ReferenceFreeModelPerfSpec.from_json(args.reference_config) if args.reference_config else None
        reference_perf_spec = load_perf_spec(args.reference_perf_spec) if args.reference_perf_spec else None
    except (OSError, SpecError) as e:
        print(f"error: {e}", file=sys.stderr)
        return harness.EXIT_CODES["error"]
    result = harness.run(
        test,
        reference,
        reference_perf_spec,
        rerun_reference=args.rerun_reference,
        generate_baseline=args.generate_baseline,
        output_dir=args.output_dir,
    )
    print(result.summary())
    if result.output_dir is not None:
        print(f"result: {result.output_dir / 'result.json'}")
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
