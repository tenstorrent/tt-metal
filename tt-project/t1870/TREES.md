## Which tree each hedgehog render ran on (added 09:35 PST 12-14; ltx-rt-mac's note 14e2619b8e43ece6 asks for this label)

A render is evidence only for the tree it ran on. None of the renders below ran the final padding candidate as ltx-rt-mac binds it (its saved voice seed 42 reproduction); read them by their tree.

| Render (hedgehog first + last + voice case) | Where in this packet | Tree it ran on | Voice encode on that tree |
|---|---|---|---|
| arms v6, t6, v4, t4, p6, seed 42 | `v6/ t6/ v4/ t4/ p6/`, `clips/`, `reads/` | ltx-rt bd5ff4ccf50e (build key 7521c0d87053) | zero pad to a fixed length (before ltx-rt 0ef5cfaa8ead) |
| arms v6, t6, v4, t4, seeds 43 and 44 | `v6s43/ ... t4s44/` | ltx-rt bd5ff4ccf50e (build key 7521c0d87053) | zero pad to a fixed length |
| device dump of arm v6 used by the constructed reference compare (start rows, forwards 1 and 2) | `cpu-ref/` rows, dump on the project host `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/dev-v6/` | ltx-rt bd5ff4ccf50e (build key 7521c0d87053) | zero pad to a fixed length |
| task 1886's rows, side "before", seeds 42-44 | `findings/t1886/rows-ref.json`, `rows-fl.json` | cfce12888e58 | zero pad to a fixed length |
| task 1886's rows, side "after", seeds 42-44 | same files | 759b1ee379de (the change that reached ltx-rt as 0ef5cfaa8ead) | at the voice's own length |

- Source of the two task 1886 trees: `tt-project/t1886/flash1886.sh` lines 6 and 28-29 on the project host.
- No render of this packet ran on ltx-rt 0ef5cfaa8ead itself or on any later tree. The clips were not rendered again.
- ltx-rt-mac's reading (its note 14e2619b8e43ece6, quoted as data): the padding repair is insufficient for the hedgehog voice; that is not proof that padding contributes nothing, and these cohorts support no claim about the endpoint pictures as the cause.
