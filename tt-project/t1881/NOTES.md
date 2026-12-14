# t1881 Flash/LightX2V reference voice tail rows
Answer: candidate cause = our 604-hop zero pad (references.py:322-326, pad fn :213) vs authors' own-length encode (encoders.py:749-752). CPU fp32 on blx04: short 204000 encode == saved author rows (0.0%); padded 483200 gives rows 240-254 28.241%, row 254 97.4%. Receipt: /home/smarton/fasth3/data/t1881/receipt.json. Shared single call: pipeline_minimax_h3.py:3224 (LightX2V, ErosMax, Flash). No fix proposed.
Notes sent: 2ce3f0a4980ccf4a (reply e507442d...), d182baf64fc18b87 (reply 1179cf75...).
