# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""
Step information analysis script for tt-train logs.
Parses step loss and step time.
"""

import argparse
import re
from typing import Dict, List, Optional
import numpy as np


def find_step_summaries(content: str) -> List[Dict[str, int | float | None]]:
    """Parse tt-train log content and extract step number, loss, and step time per step.

    Uses regex to find "Step: N", "Loss: X.Y", and "Time: X.Y ms" in order.
    All three match lists must have the same length (one entry per step).

    Args:
        content: Raw log file text.

    Returns:
        List of dicts, each with keys "step", "loss", "step_time" (int/float).

    Raises:
        ValueError: If the counts of step/loss/step_time matches differ.
    """
    step_pattern = r"Step:\s*(\d+)"
    number_pattern = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
    loss_pattern = rf"Loss:\s*({number_pattern})"
    step_time_pattern = rf"Time:\s+({number_pattern})\s*ms"
    mfu_pattern = rf"MFU:\s+({number_pattern})\s*%"
    tps_pattern = rf"TPS:\s+({number_pattern})"

    step_matches = re.findall(step_pattern, content, re.DOTALL)
    loss_matches = re.findall(loss_pattern, content, re.DOTALL)
    step_time_matches = re.findall(step_time_pattern, content, re.DOTALL)
    mfu_matches = re.findall(mfu_pattern, content, re.DOTALL)
    tps_matches = re.findall(tps_pattern, content, re.DOTALL)

    step_len, loss_len, step_time_len, mfu_len, tps_len = (
        len(step_matches),
        len(loss_matches),
        len(step_time_matches),
        len(mfu_matches),
        len(tps_matches),
    )
    # Make MFU and TPS optional for now
    if not mfu_len:
        mfu_matches = step_len * [None]
        mfu_len = len(mfu_matches)
    if not tps_len:
        tps_matches = step_len * [None]
        tps_len = len(tps_matches)
    if not (step_len == loss_len == step_time_len == mfu_len == tps_len):
        raise ValueError(
            f"Length of pattern matches not equal. step: {step_len}, loss: {loss_len}, step_time: {step_time_len}, mfu: {mfu_len}, tps: {tps_len}"
        )

    step_summary = []
    for step, loss, step_time, mfu, tps in zip(step_matches, loss_matches, step_time_matches, mfu_matches, tps_matches):
        mfu = float(mfu) if mfu is not None else None
        tps = float(tps) if tps is not None else None
        step_summary.append(
            {"step": int(step), "loss": float(loss), "step_time": float(step_time), "mfu": mfu, "tps": tps}
        )

    return step_summary


def analyze_step_summary(summary: List[Dict[str, int | float | None]]) -> Dict[str, float | None]:
    """Compute and print step metrics from a list of step records.

    Metrics: last loss, and average step time (excluding the first two steps
    to avoid warmup). Prints a short summary to stdout.

    Args:
        summary: List of step dicts from find_step_summaries (keys: step, loss, step_time).

    Returns:
        Dict with "last_loss" and "average_iteration_time_ms".
    """
    # Step information is only useful if more than 2 steps are recorded.
    num_steps = len(summary)
    if num_steps < 3:
        raise Exception(f"Number of steps recorded is less than 3.")

    # A single last loss value can be unreliable. A slightly better approach might be to take an average from an
    # N-size window of last steps. However, this size can't be too small or too large. Based on past training data,
    # most running with 5k steps, a window size of 36 produces an average that's roughly stable. Note that this
    # choice is still considered arbitrary and may be subject to change.
    window_size = 36
    last_loss_msg = f""
    # Use this window size when the max steps are over 10x. This is also an arbitrary choice.
    if num_steps >= window_size * 10:
        last_losses = [x["loss"] for x in summary[-window_size:]]
        last_loss = np.mean(last_losses)
        last_loss_msg = f"Average loss for last {window_size} steps"
    else:
        last_loss = summary[-1]["loss"]
        last_loss_msg = "Last loss"

    step_times = [step_info["step_time"] for step_info in summary]
    # Exclude first two steps to avoid warmup/cold-start bias in timing.
    average_step_time = np.mean(step_times[2:])

    # Use for insight
    step_time_1st = step_times[0]
    step_time_2nd = step_times[1]

    # More refined step time information
    step_time_p50 = np.percentile(step_times, 50)
    step_time_p95 = np.percentile(step_times, 95)
    step_time_p99 = np.percentile(step_times, 99)

    # Get last MFU value
    mfu = summary[-1]["mfu"]
    mfu_fmt = str(f"{mfu:,.2f}%") if mfu is not None else str("None")

    # Get last TPS value
    tps = summary[-1]["tps"]
    tps_fmt = int(tps) if tps is not None else str("None")

    print("\n--- Step Information ---")
    print(f"  Total steps:   {num_steps}")
    print(f"  {last_loss_msg}:   {last_loss:,.2f}")
    print(f"  Average iteration time excluding first two steps:   {average_step_time:,.2f} ms")
    print(f"  First and second step time:   {step_time_1st:,.2f} ms, {step_time_2nd:,.2f} ms")
    print(f"  Median step time:   {step_time_p50:,.2f} ms")
    print(f"  Step time at P95:   {step_time_p95:,.2f} ms")
    print(f"  Step time at P99:   {step_time_p99:,.2f} ms")
    print(f"  MFU:                {mfu_fmt}")
    print(f"  TPS:                {tps_fmt}")

    breakdown = {
        "last_loss": last_loss,
        "average_iteration_time_ms": average_step_time,
        "step_time_1st": step_time_1st,
        "step_time_2nd": step_time_2nd,
        "step_time_p50": step_time_p50,
        "step_time_p95": step_time_p95,
        "step_time_p99": step_time_p99,
        "mfu": mfu,
        "tps": tps,
    }

    return breakdown


def main(raw_args: Optional[List[str]] = None) -> Optional[Dict[str, float]]:
    parser = argparse.ArgumentParser(
        description="Analyze step loss and step time from tt-train logs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--logs",
        required=True,
        help="Path to log file containing step information",
    )

    args = parser.parse_args(raw_args)

    with open(args.logs, "r") as f:
        content = f.read()

    summaries = find_step_summaries(content)

    if not summaries:
        raise ValueError("No step information found in the log file")

    print(f"Found {len(summaries)} step information summary/summaries")

    breakdown = analyze_step_summary(summaries)

    print(f"\n{'='*80}")
    print("Analysis complete")
    print(f"{'='*80}\n")

    return breakdown if breakdown else None


if __name__ == "__main__":
    main()
