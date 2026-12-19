# SPDX-License-Identifier: Apache-2.0
"""The same model and memory profiles for inference and validation."""

from dataclasses import dataclass

from ..tt.cache_size import CacheSize, ExtendedConversationPool, conversation_pool


@dataclass(frozen=True)
class Profile:
    name: str
    users: int
    context: int
    kv: int
    snapshots: int = 0

    @property
    def arena(self):
        if self.snapshots:
            return conversation_pool(self.kv, self.users, self.context)
        return CacheSize(self.kv, self.users, bf16_million=self.name == "million")

    def geometry(self):
        return ["--users", str(self.users), "--context", str(self.context), "--kv-tokens", str(self.kv)]

    def scheduler(self):
        if self.snapshots:
            self.arena.check_prefix(self.snapshots, 4096)
            return ["--prefix-slots", str(self.snapshots), "--prefix-consumed"]
        return []

    def model(self, *, candidate=False, tuned=False, baseline=False):
        if sum((candidate, tuned, baseline)) > 1:
            raise ValueError("Choose one schedule")
        # Explicit schedules reproduce the original engineering comparisons.
        # All launch modes (including the offline worker) share the default.
        selected = not (candidate or tuned or baseline)
        optimized = not baseline
        expert, short = ("front_peer", "dot-five-all") if candidate else ("prefix32", "full64_late2")
        if tuned or selected:
            expert, short = "half_both", "carry-low"

        # Use native checkpoint exponent groups for routed experts, BF16
        # for shared FFN, and retain the sensitive GDP value projections.
        args = [
            "--dual",
            "--shadow-v",
            "--shared-w1",
            "0",
            "--stripe-decode",
            "--overlap-decode",
            "--batch-unpack",
            "--prefill-4096",
            "--chunk",
            "4096",
            "--local-plans",
            "--expert-read",
            expert,
            "--short-read",
            short,
            "--ring-kib",
            "149",
            "--rolling-gdp",
            "--gdp-transport",
            "wave64_lag_compact_x24" if optimized else "wave64",
            "--short-projection",
            "--row-decode",
            "--early-experts",
            "--stage-input",
            "6",
        ]
        args += ["--gate-fraction", "3", "--rms-scale", "both"]
        if self.users == 16:
            args += [
                "--extended-route" if self.name == "extended" else "--batch-route",
                "both14",
                "--route-input",
                "2",
                "--early-tp",
                "5",
                "--split-expansion",
                "16",
                "--deep-experts",
                "--four-scatter",
                "--retain-batch",
                "--reuse-mixed",
                "--batch-projection",
                "row12_tall" if optimized else "row12",
            ]
        if self.name == "million":
            args += [
                "--bf16-million",
                "--tp-history",
                "8",
                "--page-order",
                "xor",
                "--million-scan",
                "fused_twin_adjacent"
                if tuned or selected
                else ("fused_buffered_adjacent" if candidate else "paired_adjacent"),
                "--protect-gdp",
                "half",
            ]
        elif self.snapshots:
            args += ["--conversation-pool", "--prefill-1024"]
        elif self.users == 16:
            args += [
                "--pack-prefill",
                "16",
                "--pack-dsa",
                "--pack-head",
                "--pack-gdp",
                "--pack-mixed",
                "--interleave",
                "1",
                "16",
                "--coalesce-ms",
                "12",
            ]
        if optimized:
            args += ["--gdp-short", "fold", "--dense-pipeline", "18", "--vocab-stream", "split"]
            if self.name == "million":
                args += ["--tp-packets"]
            else:
                args += ["--sparse-experts", "48", "--stagger-input"]
            if self.users == 16:
                args += [
                    "--batch-shared-depth",
                    "3",
                    "--batch-return",
                    "15",
                    "--batch-attention-depth",
                    "4",
                    "--batch-startup",
                    "3",
                    "--batch-stage",
                    "1",
                    "--batch-idle",
                    "2",
                    "--retain-down",
                    "--tiled-up",
                    "--join-first",
                ]
                if self.snapshots:
                    args += ["--prefix-inline", "--prefix-reserve"]
                else:
                    args += ["--finish-burst", "--cohort-decode", "--cold-finish"]
        if tuned or selected:
            args += ["--expert-read-2048", "medium_replica", "--gdp-gains", "2", "--sample-region", "64"]
            if self.name == "million":
                args.append("--kv-phase")
            elif self.name != "extended" or tuned:
                args += ["--sparse-waves", "32"]
            if self.users == 16:
                args += ["--batch-transfer", "10"]
                if self.snapshots:
                    args += ["--expert-read-1024", "medium_lead"]
                else:
                    args.append("--pack-join")
        return args

    def server(self, *, candidate=False, tuned=False, baseline=False):
        return self.geometry() + self.scheduler() + self.model(candidate=candidate, tuned=tuned, baseline=baseline)


POOL_REPLAYS = {"pool-b1": 1, "pool-b16": 16}
DECODE_AUX = {f"decode-b{n}": n for n in (2, 4, 8)}
STANDARD = Profile("standard", 16, 73728, 589312)
CONVERSATION = Profile("conversation", 16, 131072, 983040, 32)
EXTENDED = Profile("extended", 16, ExtendedConversationPool.length, ExtendedConversationPool.token_count, 32)
MILLION = Profile("million", 1, 1048576, 1048576)
PROFILES = {p.name: p for p in (STANDARD, CONVERSATION, EXTENDED, MILLION)}
