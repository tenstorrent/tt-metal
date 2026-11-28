"""The Mystic case order of run990.sh: fixture 4 on both seeds, fixtures 5 and 6, the second seed of 1-3, then the rest."""
import json

R = "/home/smarton/fasth3/data/t990/fixtures/"
by = {(c["ex"], c["seed"]): c for c in json.load(open(R + "cases.json"))}
order = [("ex4", 42), ("ex4", 43), ("ex5", 42), ("ex6", 42), ("ex1", 43), ("ex2", 43), ("ex3", 43), ("ex1", 42), ("ex2", 42), ("ex3", 42), ("ex5", 43), ("ex6", 43)]
json.dump([by[k] for k in order], open(R + "cases-m.json", "w"), indent=1)
print(len(order), [c["ex"] + "/" + str(c["seed"]) for c in json.load(open(R + "cases-m.json"))][:7])
print(by[("ex4", 42)]["video_prompt"][:400])
print("H3:", by[("ex4", 42)]["h3_prompt"][:400])
