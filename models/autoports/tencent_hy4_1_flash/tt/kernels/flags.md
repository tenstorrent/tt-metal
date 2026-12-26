# Waits on a value in L1: can something else be that value?

A wait ends when a word has a value. If the same word holds data at another time, or an old flag whose number has come round, the wait can
end before what it stands for is there: wrong numbers, or a stop. Read for this table: the one-user decode and
the verify pass (b4197c6f26f), prefill (pf-next, e0b6c027fbe). The sparse layers of the
16-user program (4db09578d22). Host tests: `tests/test_flags.py`, `tests/test_flags16.py`.

Rules for a new flag:
- a word of its own, that nothing else ever covers, set to zero by the image, compared with `>=` as a signed difference; or
- if it lies where data lies, 16 B that arrive with the data and hold the number **and** a word that no data can be (0xFFFFFFFF, two NaNs);
  the reader checks both.

How long a number lives: `Arena.load` brings the program's image, counters zero, whenever another program has used the block. A new
request goes through prefill or the one-user program, so an image lives at most as long as the longest row, 262,144 steps. Small numbers
therefore come round at every load; large ones (2^26 and more per step counter) do not occur.

## Holes

| Where | Flag | What else is in the word | Equal from | Effect | State |
|---|---|---|---|---|---|
| verify pass, s_d_c.hpp, tiles P and latents (`pin`, `lin`), written in s_d_dm.h `Units::run` | seq * 4 + part, exact | 90 of 144 words lie under window data: 77 in the units at KL2, 13 in KO and KTOKS. bf16 pair (v, +0) is 128 to 65535 | seq 32 to 16383 | wrong text, no stop. Estimate 0.005 per image that lives through these numbers (31 of 655,360 low halves of k_rot have this form; mixed4k, five layers) | fixed: `sign_tile`, `wait_tile`; test_flags |
| 16 users, `HY41_SPARSE=1` (not the default), d_c.hpp:438, the same tiles P | seq, exact | 62 of 65 P words in window units, 8 of them on low halves of k_rot; latents: none | seq 128 to 65535 | as above, not estimated | open; do not serve this mode. Both who looked at it agree: its counters are words of their own, these tags are not. Nothing needs the mode but the choice offered by test_dec16.py and stack_build.py |
| 16 users, default, v_map.h `SEL`: the header of a user core's list r lies in the histogram (HIN) of the row's K core 3 (r + 1) | seq << 6 \| r, exact | counts of the same item: r in bucket 8 r + 6, one in bucket 8 r + 7. In general counts (k, 64 s + r) at seq 1024 k + s | seq 1024 | wrong groups, or 65,536 and more words copied over the core's L1: the server's stop. Needs a row on four K cores: few, long rows | fixed in ae79d5b618d: bit 31 in the list's tag, which no count has. Tests: test_v_sel.py `miss`, `copy` |
| the same place the other way round, `HIN` | seq << 6 \| round, exact | words of the lists of the item before, any value | - | wrong cut | fixed in ae79d5b618d: cleared before the query goes out. Reading only: `list` has not failed on the old kernels yet |
| 16 users, default, `SEGH` + 12 on a K core without batches | seq << 6 \| pass, exact | nothing, but the next item's number can replace it before a compute thread has seen it | any | a stop | fixed in 4db09578d22. Test: `slow` |

## 16 users, default mode, the sparse layers: no further hole

Places computed from the headers (`tests/test_flags16.py`: every part of L1 per kind of core, 258 flags; the build before the fix is reported),
orders by reading. Two parts lie over others: HIN and SEL (above), and the multicasts to EVB over the units UUN of a user core, where no
flag lies. All flags lie below 0xF5400, inside the image. Not read: the kernels with guesses (`HY41_GUESS`, off).

| Core | Flags | Else in the word | Why the next number cannot come first |
|---|---|---|---|
| user | `V_IN`, `C_L1`, `C_L2`, `URDY`, `UBD`, `CMD` | nothing | set by the core itself; the next needs an answer to this one |
| user | `UCL`, 27 bits of the item's number | nothing | as above. From item 2^21 on (step 174,763 of one image) claims are not recognised: both RISCs read all parts then, the numbers stay the same |
| user | `UIP`, `UQST`, `UCH`, `AX`: last words of packets | their own packets only | the other chips need this chip's part of the same item |
| user | `HX` | histograms, 504 counts, end behind them | another chip is at most one round ahead, and the two rounds have two places |
| K | `CUT`, `Q`, `SEGH`, `BUSY`; the window's `KQ` | nothing | the next cut or query needs this core's histogram or list |
| K 16-23 | `KIN`, a new token's key | nothing | **by time only**: the same core's next key comes 4 sparse layers later at the earliest, about 5 ms against 10 to 20 us. If it did come first, the wait would not end. A build with wait limits notes it |
| lane | `LDESC` (for `LSLOT`, `LCAND`), `LIQ`, `LQV`, `LOC` | nothing | the next packet needs what the other chips send after this one |

## One user: no hole

| Where | Flag | Else in the word | Why it is safe |
|---|---|---|---|
| d_b.hpp, d_c.hpp, d_dm.h, d_lane.hpp `C_*`, `CMD`, `L_OWN` | counts, 32 bits | nothing | own words; `CMD` (d_c.hpp:399) exact, one writer |
| d_c.hpp:438, 439 tiles P and latents, at PIN, LIN + 2048 | seq, exact | nothing: 0x9A000 to 0xDD840 of the block belongs to the sparse layers alone on the K cores | inside the image (it reaches at least 0x100000), so no number of an earlier life |
| k_compute.cpp WIN, Q and P slots + 1024 | seq, exact | nothing | as above |
| k_dm.h `wait_q_tile`, dec_w_c.cpp `wait_o` | "not 0xFFFFFFFF" | the data itself | two NaNs in one word; only output that is broken already would stop it |
| k_compute.cpp `wait_rows` | "not 0" | the data itself | the sender sets bit 16 in the last word (k_a.cpp:139); the place is cleared after use |
| dec counters `S_*`, `FLG`, `META` | counts, 32 bits; dec_w_c.cpp:326 compares unsigned | nothing | 2^32 rounds are not reached in one image |
| engram feed, engram_loop.hpp and engram.cpp:293 | feed number, 15 bits, << 17, with the token | earlier feeds | every step of every program writes all 16 words, so what is there is a few feeds old, never 32768. **A step that did not publish would break this** |

## Verify pass, the rest: no hole

`C_*`, `S_*`, `LCNT`, `KWIN`, the KQ slots, `KDF` with `C_KD`, and the tails of packets (P, P2, PE, `>= item + 1`): own words, `>=` or exact with
one writer.

## Prefill: no hole

| Where | Flag | Else in the word | Who sets it to zero |
|---|---|---|---|
| p_s.hpp `S_*`, p_b.hpp `BC_*` | counts since the image, signed difference; targets are kept beside them | nothing: the first 4 KB are theirs | image "prefill"; all chips have loaded before one starts (prefill.py `_load`) |
| p_s_rd.cpp, p_s_tx.cpp `S_TABLE` + 4 | 1 | nothing | the sender, when it has seen it |
| p_m.hpp `C_*` | counts of one matmul | other stages' data before the image | the matmul's tables, loaded in front of every one |
| p_k.hpp, p_d.hpp, p_d2.hpp, p_d3.hpp `C_*`, `F_*`, `L_*`, `CHUNK` + 16 | counts of one stage, `>=` | other stages' data before the image | the attention's control block, all 4 KB (`Frame.image(im, 4096)`). For the next pass of 512 tokens p_d2_m.cpp and p_d3_o.cpp, on all 110 cores, before they return early |
| p_x.hpp counts, `FLAGS`, `HDR`, `MAIL` | task or slice number + 1, exact | nothing between the image and their use | the experts' tables, 32 KB, before every layer. A slot's old number is another one, and only equality counts |
| p_x inbox trailers `PTRL` | number + 1, exact | scores and keys of tile rows, in small chunks | p_g_top.cpp, after all have fetched those rows (`TOP_READ`) |
| p_g_top.hpp `TOP_*` | counts | nothing between the image and their use | with the experts' tables |

Two things hold this up, and a change can take them away: `Frame.image` cuts trailing zeros, so counters behind an image's last word are
cleared only if `least` covers them; and `Frame.region` and `tests/p_l1.py` check that nothing is laid over a table between its load and its
use, but know nothing of single words.
