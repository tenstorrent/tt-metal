#!/usr/bin/env python3
"""Task 1694, after the landing: move the serve name and set the two Flash-cuts records. Usage: after-land.py <full sha>.
Each file gets a backup beside it (.bak-1210a) before its first change; a second run changes nothing."""
import os, shutil, subprocess, sys, time

sha = sys.argv[1]
assert len(sha) == 40, sha
os.environ["TZ"] = "America/Toronto"
time.tzset()
now = time.strftime("%Y-%m-%d %H:%M EST")
short = sha[:12]


def edit(path, change):
    text = open(path).read()
    new = change(text)
    if new == text:
        print("unchanged", path)
        return
    if not os.path.exists(path + ".bak-1210a"):
        shutil.copy2(path, path + ".bak-1210a")
    tmp = path + ".tmp-1694"
    open(tmp, "w").write(new)
    os.replace(tmp, path)
    print("set", path)


def serve_name_line(text):
    lines = text.split("\n")
    assert lines[0].startswith("serve: "), lines[0][:40]
    if lines[0].startswith("serve: " + sha):
        return text
    lines[0] = (
        f"serve: {sha}  # newest ltx-rt commit FastH3 calls validated for serving; set {now} (task 1694: the Flash key "
        "MINIMAX_H3_SDPA_LOFI_FORWARDS with no default; key unset is stock byte for byte on seeds 44/42/43, twin on "
        "yyz2-c21u08 on this commit; leave the key unset in serving)"
    )
    return "\n".join(lines)


def beyond(text):
    old_start = "    State: not landed. Device-run head 1952d7838cf3 was blocked in review;"
    if old_start not in text:
        return text
    i = text.index(old_start)
    j = text.index("    Task 1692 (02:30 EST 12-10): shelved", i)
    k = text.index("\n", j) + 1
    new = (
        f"    State: the key is landed, with no default (task 1694, ltx-rt {short}, {now}): MINIMAX_H3_SDPA_LOFI_FORWARDS\n"
        "    lists the forwards of this cell that run at LoFi; unset or 0 is stock on every cell. Twin on that commit\n"
        "    (yyz2-c21u08, seeds 44/42/43): key unset = stock byte for byte, key 6 = task 1686's a-last clips byte for\n"
        "    byte. The cell default waits for the look at pairs (task 1693; VBench slightly lower on 3 of 3 seeds); the\n"
        "    default-on change also has to make warm-up produce both programs (warm-up runs one forward with Sol-Attn\n"
        "    off) and needs a row on the background-stability sheet. Tables and pairs: t1686/TABLE.txt, t1686/pairs/.\n"
        "    Before: head 1952d7838cf3 blocked in review; 6d5da629f382 (default on) not pushed; task 1692 shelved.\n"
    )
    return text[:i] + new + text[k:]


def flash_table_landing(text):
    text = text.replace(
        "Not landed yet (see LANDING).", "The key is landed with no default; the cell default waits (see LANDING)."
    )
    old_start = "   LANDING: not landed. The review lane blocked head 1952d7838cf3"
    if old_start not in text:
        return text
    i = text.index(old_start)
    j = text.index("   Full tables: tables/RULE-a-last.txt", i)
    new = (
        f"   LANDING: the key is landed, with no default (task 1694, ltx-rt {short}, {now}).\n"
        "   MINIMAX_H3_SDPA_LOFI_FORWARDS lists the forwards (1 to 6) of this cell that run at LoFi; unset or 0 is stock\n"
        "   on every cell, any other value raises. Twin on that commit, one job on yyz2-c21u08, seeds 44/42/43: key unset\n"
        "   = stock byte for byte (seed 44 latent 73e4c51f503360d3), key 6 = the a-last clips above byte for byte (seed 44\n"
        "   latent ca562c5538ed58ac); records in /home/smarton/fasth3/data/t1694/ (VERDICT, out/). The cell default\n"
        "   waits for the look at pairs (task 1693), since VBench reads slightly lower on 3 of 3 seeds. The default-on\n"
        "   change also has to make warm-up produce both programs (warm-up runs one forward with Sol-Attn off, so one\n"
        "   compile falls on the first served request of the cell) and needs a row on the background-stability sheet.\n"
        "   Before: the review lane blocked head 1952d7838cf3; head 6d5da629f382 (default on, off value 0) was not\n"
        "   pushed; task 1692 was shelved with no twin and no push.\n"
    )
    return text[:i] + new + text[j:]


edit("/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt", serve_name_line)
edit("/home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt", beyond)
edit("/home/smarton/fasth3/private/flash-cuts/t1686/TABLE.txt", flash_table_landing)
r = subprocess.run(["/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-serve-stale"], capture_output=True, text=True)
print("serve-stale rc", r.returncode, (r.stdout or r.stderr).strip()[:300])
