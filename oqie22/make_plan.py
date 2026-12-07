# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""oqie.22: write the driver plan for one measurement round (python oqie22/make_plan.py <round> > plan.txt).

A round: main and PR on all 12 PR-table cases (claims a, b), then every compile-constant / mla.py variant once on its
claim's cases (claim c), each variant built on the PR worktree, then the PR baseline rebuilt. Rounds rotate the order
of the main/PR jobs and of the variants, so each comes early and late across rounds. Jobs hold a few items each.
"""

import sys

WT = "/home/mvasilijevic/repos/tt-metal.worktrees"
PR, MAIN = f"{WT}/oqie-verify", f"{WT}/oqie-verify-main"
K, G = "blackhole-galaxy-4x4-subtorus-kimi_k3_1-", "blackhole-galaxy-4x4-subtorus-glm_5_3-L42-max-"
L31, L11 = K + "L31-median-", K + "L11-max-"

# Claim (a)/(b) jobs, run on both sides.
TABLE_JOBS = [
    [L11 + "64k", L31 + "64k", L11 + "128k", L31 + "128k"],
    [L11 + "256k", L31 + "256k"],
    [L11 + "512k", L31 + "512k"],
    [G + "64k", G + "128k", G + "256k"],
    [G + "512k"],
]
# Claim (c): variant -> (patches, jobs). Cases are the owner's for each claim.
VARIANTS = {
    "v-bs11": (["v-bs11.patch"], [[L11 + "64k", L31 + "128k", G + "64k", G + "128k"], [L31 + "512k", G + "512k"]]),
    "v-bs9": (["v-bs9.patch"], [[L11 + "64k", L31 + "512k"]]),
    "v-samp4x16": (["v-samp4x16.patch"], [[L11 + "64k", L31 + "64k", L31 + "512k", G + "512k"]]),
    "v-ring4": (["v-ring4.patch"], [[L11 + "64k", L31 + "64k", L31 + "512k"]]),
    "v-nores": (["v-nores.patch"], [[L11 + "64k", L31 + "64k", L11 + "128k", L31 + "128k"], [L31 + "256k"]]),
}


def rotate(xs, k):
    k %= len(xs)
    return xs[k:] + xs[:k]


def main():
    r = int(sys.argv[1])
    lines = [f"# round {r}", f"VARIANT {PR} prlog"]
    sides = [(MAIN, "mainlog"), (PR, "prlog")]
    for i, job in enumerate(rotate(TABLE_JOBS, r)):
        for wt, label in sides if (i + r) % 2 == 0 else sides[::-1]:
            lines.append(f"RUN {wt} {label} {' '.join(job)}")
    for name in rotate(list(VARIANTS), r):
        patches, jobs = VARIANTS[name]
        lines.append(f"VARIANT {PR} {name} {' '.join(patches)}")
        lines += [f"RUN {PR} {name} {' '.join(job)}" for job in jobs]
    lines.append(f"VARIANT {PR} prlog")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
