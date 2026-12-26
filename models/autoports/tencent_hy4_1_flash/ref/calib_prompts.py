# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Calibration prompts for gptq.py: the served model answers them and its own tokens become the calibration text.

No text of any eval we report may be fitted on, so none of these prompts comes from a benchmark, and none is a
paraphrase of one: they are written here. The agent prompts are sessions of several turns over this repository's files at
the base commit: the model calls the tools and its commands run in a container without network (`Box`). `check` searches every eval text on this machine for a shared 8-word run.

  python calib_prompts.py check                                  # overlap, prompt tokens, generated-token estimate
  python calib_prompts.py serve --port 8000 --out <dir>          # answers, 16 at a time, ids as served
  python calib_prompts.py more --port 8000 --out <dir>           # goes on with the replies their cap cut off
  python calib_prompts.py finish --out <dir> [--tokens 80000]    # sources.json (held-out own_* goldens appended)

`serve` writes <dir>/replies/<id>/ per prompt and `finish` links them to <dir>/NN/ as `gptq.py calib` reads them (roles: 0 template, 1 user,
2 what the model generated, 3 tool output) and is resumable: a prompt whose directory is already there is left alone. The reply is
asked for with /v1/completions on the rendered prompt's ids, so the ids are the served ones without a second
tokenisation, and thinking is on at the card's setting (reasoning_effort high) except in the few prompts marked
`think=False`. Sampling is the card's: temperature 0.9, top_p 1.0.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import texts
from texts import call, tool

EVAL_DATA = "/home/ttuser/bringup-hy41-opus56/work/evals"
MODEL = "tencent/Hy4.1-flash"


def u(text, cap=3000, kind="science", think=True, system=None):
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return dict(kind=kind, think=think, cap=cap, messages=m, tools=None)


PHYSICS = [
    "A thin-walled aluminium pipe of outer radius 24 mm and wall thickness 1.5 mm carries water at 68 C through a room "
    "at 19 C. The convective coefficient inside is 2600 W/m^2K, outside 11 W/m^2K, and the aluminium conducts at "
    "205 W/mK. Find the heat lost per metre of pipe, then say how much a 3 mm layer of insulation with k = 0.045 W/mK "
    "would save, and check whether that radius is above the critical radius of insulation.",
    "Two blocks of 3.0 kg and 5.0 kg sit on a frictionless table, joined by a spring of stiffness 180 N/m that is "
    "initially at its natural length. The 3.0 kg block is given 2.4 m/s towards the other one. Find the greatest "
    "compression of the spring, the velocity of each block when the spring is again at its natural length, and the "
    "period of the oscillation seen in the centre-of-mass frame.",
    "A proton enters a region of uniform magnetic field 0.42 T at 35 degrees to the field lines with a speed of "
    "1.8e6 m/s. Describe the path: find the radius, the pitch of the helix and the time for one turn. Then say what "
    "changes if the particle is a deuteron with the same kinetic energy.",
    "An ideal diatomic gas of 0.40 mol is taken around a cycle: isothermal expansion at 420 K from 8.0 L to 20.0 L, "
    "then cooling at constant volume to 300 K, then adiabatic compression back to 8.0 L, then whatever closes the "
    "cycle. Work out each step's heat and work, check the first law around the loop, and give the efficiency with the "
    "Carnot efficiency between the extreme temperatures for comparison.",
    "A 60 cm long organ pipe, open at one end and closed at the other, is in air at 14 C. Give its first three "
    "resonant frequencies. The pipe is then filled with helium at the same temperature. Explain what happens to the "
    "frequencies and to the intensity of the sound, with numbers, and state the assumptions you make about the "
    "end correction.",
    "A telescope with a 203 mm mirror observes at 550 nm. Find its diffraction-limited resolution in arcseconds, then "
    "say what the resolution really is when the atmospheric seeing is 1.8 arcseconds, how many pixels per resolution "
    "element a camera should have, and what pixel scale that implies for a focal length of 2000 mm.",
    "A charged parallel-plate capacitor with plate area 150 cm^2 and separation 1.2 mm is charged to 60 V and then "
    "disconnected. A slab of dielectric constant 4.5 and thickness 0.8 mm is pushed in. Find the field in the gap and "
    "in the slab, the new voltage, the energy before and after, and say where the energy difference went, including "
    "the direction of the force on the slab.",
    "A satellite in a circular orbit 780 km above the Earth's surface is to be moved to geostationary altitude with a "
    "Hohmann transfer. Give both burns and the transfer time. Then explain why a plane change to zero inclination is "
    "cheapest at apogee, with the delta-v for a 28.5 degree change done there and at perigee.",
]

CHEMISTRY = [
    "A buffer is made by dissolving 0.25 mol of sodium dihydrogen phosphate and 0.15 mol of disodium hydrogen "
    "phosphate in water to 1.00 L. Give the pH, the buffer capacity against strong acid and base, and the pH after "
    "adding 30 mmol of HCl. pKa2 of phosphoric acid is 7.21. Say when the Henderson-Hasselbalch equation stops being "
    "a good approximation here.",
    "Explain why the rate of an SN2 reaction of 1-bromobutane with sodium azide rises by a factor of about 1000 when "
    "the solvent is changed from methanol to DMSO, while the SN1 solvolysis of 2-bromo-2-methylpropane becomes much "
    "slower. Discuss solvation of the nucleophile and of the transition state, and predict the effect on an E2 "
    "reaction of the same substrate.",
    "0.820 g of an organic acid is titrated with 0.1050 M NaOH; the equivalence point is at 34.6 mL and the pH at half "
    "that volume is 4.19. Work out the molar mass per acidic proton and the Ka, then decide between benzoic acid, "
    "propanoic acid and a diprotic candidate, showing what else you would measure to be sure.",
    "The reaction 2 NO + O2 -> 2 NO2 is third order overall and its rate constant falls as the temperature rises. "
    "Propose a mechanism that explains both facts, derive the rate law from it with the steady-state and the "
    "pre-equilibrium treatment, and show which assumption gives the negative apparent activation energy.",
    "Calculate the cell potential at 298 K for a Daniell cell with 0.010 M Zn2+ and 1.50 M Cu2+, then find the "
    "equilibrium constant and the concentrations at equilibrium if the cell is left to discharge completely with "
    "1.00 L of each solution. State how the answer changes if the zinc electrode's surface is passivated.",
    "A sample shows a proton NMR spectrum with a triplet at 1.05 ppm (3H), a singlet at 2.11 ppm (3H) and a quartet at "
    "2.45 ppm (2H), with an infrared band at 1715 cm^-1 and a molecular ion at m/z 86. Identify the compound, assign "
    "every signal and explain the main fragment ions you expect at m/z 71, 57 and 43.",
    "Describe what happens to the crystal field splitting and the magnetic moment when [Fe(H2O)6]2+ is converted to "
    "[Fe(CN)6]4-. Give the electron configurations, the expected spin-only moments, and explain the colours of the "
    "two complexes in terms of the transitions allowed, including why one is much more weakly coloured than you might "
    "expect from the splitting alone.",
    "A chemical plant needs 50 t per day of ammonia. Using the Haber process at 450 C and 200 bar with a conversion "
    "per pass of 15 percent, estimate the recycle ratio, the heat released per tonne of ammonia and the minimum work "
    "to separate the product. Explain the compromise in the choice of temperature with Le Chatelier's principle and "
    "with the rate.",
]

BIOLOGY = [
    "In a diploid plant, flower colour is controlled by two genes: C is needed for any pigment, and at a second locus "
    "P the dominant allele makes the pigment purple while pp leaves it red. A true-breeding purple plant is crossed "
    "with a true-breeding white plant, and the F2 shows 9 purple : 3 red : 4 white. Explain the ratio, give the "
    "genotypes, and design a cross that distinguishes a CcPp plant from a CCPp plant with the fewest offspring.",
    "An enzyme has Km = 48 uM and Vmax = 1.9 umol/min/mg. In the presence of 100 uM of an inhibitor the apparent Km is "
    "190 uM and Vmax is unchanged. Decide the type of inhibition and give Ki. Then work out the rate at 25 uM "
    "substrate with and without the inhibitor, and explain how a Lineweaver-Burk plot and an Eadie-Hofstee plot would "
    "each show the result, with their weaknesses.",
    "A population of 4000 beetles has a recessive allele for pale colour at a frequency of 0.3 and is in "
    "Hardy-Weinberg equilibrium. Pale beetles are eaten at twice the rate of dark ones. Compute the allele frequency "
    "after one generation of selection, the number of generations until the allele is at 0.05, and explain why the "
    "last part of that decline is so slow and what mutation-selection balance it would settle at.",
    "You want to know whether a newly found protein is secreted, kept in the cytosol, or anchored in the membrane, "
    "and you have antibodies to it, a cell line that expresses it and the usual molecular biology equipment. Design "
    "an experiment of at most four steps, say what each control shows, and explain how a glycosylation assay with "
    "endoglycosidase H would change your conclusion.",
    "A lake receives 2.4e6 kJ/m^2/yr of light energy. Primary producers fix 1.1 percent of it; each trophic transfer "
    "is 12 percent efficient. Compute the energy available to third-order consumers per square metre, estimate the "
    "biomass that can support, and explain why the measured pyramid of biomass in a lake is often inverted while the "
    "pyramid of energy is not.",
    "Explain how a resting potential of -70 mV arises from the ion gradients of a neuron, using the Nernst potentials "
    "for potassium, sodium and chloride, then compute the membrane potential from the Goldman equation with relative "
    "permeabilities 1 : 0.04 : 0.45. Say what happens to the resting potential and to the action potential if the "
    "extracellular potassium is raised from 5 mM to 10 mM.",
    "Complete oxidation of one molecule of palmitate gives how much ATP? Count the activation cost, the rounds of beta "
    "oxidation, the NADH and FADH2 with the current P/O ratios, and compare the ATP per carbon and per gram with "
    "glucose. Then explain why the brain cannot run on fatty acids and what ketone bodies change about that.",
    "Four species share these character states: A and B have a four-chambered heart and amniotic eggs; C has a "
    "four-chambered heart and lays eggs in water; D has a three-chambered heart and lays eggs in water. Build the most "
    "parsimonious tree, mark where each character changed, and explain how you would test it with molecular data and "
    "what would make you prefer a tree with one more change.",
    "A cell of 15 um diameter divides every 22 hours and must import glucose by diffusion through its membrane. "
    "Estimate the surface-to-volume ratio, the flux needed to support a respiration rate of 2e-17 mol ATP per second, "
    "and whether diffusion alone suffices. Explain how the answer changes for a cell of 150 um and what adaptations "
    "large cells use.",
    "CRISPR-Cas9 editing of a mouse gene gives founders that are mosaic: some cells carry a 2 bp deletion, some an "
    "11 bp insertion, some the wild-type sequence. Explain how this arises, how you would genotype the founders and "
    "breed to a clean line, and what the phenotype of a frameshift in the last exon might be compared with one in the "
    "first.",
]

MATHS = [
    "Find all integer solutions of x^2 + y^2 = 5 z^2 with z not zero, or prove that none exist beyond the trivial "
    "family. Show your reasoning by descent and explain how the answer would change for x^2 + y^2 = 3 z^2.",
    "A fair coin is flipped until two heads appear in a row. Find the expected number of flips, the variance, and the "
    "probability that it takes more than 10 flips, each both by a recurrence and by a generating function, and say "
    "which method you trust more here.",
    "Evaluate the integral of x^3 / (e^x - 1) from 0 to infinity, with every step justified, and explain how the "
    "result connects to the Stefan-Boltzmann law. Then sketch how the method generalises to the integral with x^s - 1 "
    "in place of x^3.",
    "Let A be a 3x3 real matrix with trace 6, determinant 8 and the sum of its 2x2 principal minors equal to 12. Find "
    "its eigenvalues, decide whether A must be diagonalisable, give an example of each possible Jordan form and say "
    "which of them can be symmetric.",
    "Prove that the sum over primes of 1/p diverges. Give the argument in full, say exactly where you use the Euler "
    "product, and then explain what the stronger statement that the sum up to x is log log x + M tells you that "
    "divergence alone does not.",
    "Solve the partial differential equation u_t = 4 u_xx on 0 < x < pi with u(0,t) = u(pi,t) = 0 and u(x,0) = "
    "x (pi - x). Give the series solution, say how many terms are needed for three-digit accuracy at t = 0.05, and "
    "explain why the solution becomes smooth immediately even though the initial condition is only piecewise smooth "
    "in its derivatives.",
    "In a tournament of 8 players everyone plays everyone once and there are no draws. Prove that there is always a "
    "player who either beat everyone else or beat someone who beat each of the others. Then determine the smallest "
    "number of players for which a tournament can have no undefeated player, and count how many such tournaments "
    "exist up to isomorphism for that size.",
    "A manufacturer's parts have a length that is normal with mean 50.0 mm and standard deviation 0.20 mm. The "
    "tolerance is 50.0 +- 0.35 mm. Find the fraction rejected, the process capability indices Cp and Cpk if the mean "
    "drifts to 50.08 mm, and the sample size needed to detect such a drift with 90 percent power at the 5 percent "
    "level.",
]

CODE = [
    "Write a Python class `RateLimiter` that allows n operations per sliding window of w seconds, is safe to call "
    "from several threads, and does not keep more than n timestamps per key. Include the tests you would write and "
    "say what happens at the moment the window slides.",
    "This function is meant to merge overlapping intervals but returns wrong results for some inputs:\n\n"
    "```python\ndef merge(intervals):\n    out = []\n    for start, end in sorted(intervals):\n        if out and "
    "start < out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, "
    "end])\n    return out\n```\n\nFind every bug, give the failing input for each, and write the corrected version.",
    "Implement a bounded, lock-free single-producer single-consumer ring buffer in C++17 for trivially copyable "
    "types. Explain which memory orders you use and why, and describe a test that would catch a missing release "
    "fence on a weakly ordered machine.",
    "A service reads 40 GB of JSON lines and groups them by one field. The current code does "
    "`json.loads` on every line in a loop and keeps a dict of lists; it runs out of memory. Rewrite it to stream, "
    "keep memory bounded and use several cores, and say what you would measure before and after.",
    "Write a SQL query that, for each customer, gives the date of their first order, the number of orders in the 90 "
    "days after it and the revenue in that window, from tables `customers(id, signup_date)` and `orders(id, "
    "customer_id, placed_at, amount_cents)`. Explain the index you would add and how the plan changes with and "
    "without it.",
    "Debug this Rust code: the compiler rejects it with a borrow checker error.\n\n```rust\nfn longest<'a>(a: &'a str, "
    "b: &str) -> &'a str {\n    if a.len() > b.len() { a } else { b }\n}\n```\n\nExplain the error precisely, give two "
    "different fixes with their trade-offs, and say which one you would choose in a library.",
    "Write a small command-line tool in Python that watches a directory and, for every new file, computes its SHA-256 "
    "and appends it to a log, surviving restarts without re-hashing. Handle partially written files and deletion "
    "during the hash, and explain how you would test both.",
    "Our CI job sometimes fails with `address already in use` when a test starts a server on port 8080. Explain all "
    "the ways this happens, including TIME_WAIT and parallel jobs, and rewrite the test fixture so that it cannot "
    "happen.",
    "Implement binary search over a sorted array of 64-bit integers in C so that it works for arrays of up to 2^62 "
    "elements and has no undefined behaviour. Then describe a branchless variant and say when it would actually be "
    "faster.",
    "Write a React component that shows a paginated table of 50000 rows fetched from an API, with sorting by column "
    "and a text filter, without blocking the main thread. Say which parts belong on the server and what you would "
    "memoise.",
    "Given this test that fails intermittently, explain the cause and fix the code under test:\n\n```python\nasync def "
    "test_worker_drains_queue():\n    q = asyncio.Queue()\n    w = asyncio.create_task(worker(q))\n    for i in "
    "range(5):\n        q.put_nowait(i)\n    await asyncio.sleep(0.01)\n    assert q.empty()\n    w.cancel()\n```",
    "Write a function that formats a byte count as a human-readable string (1023 B, 1.0 KiB, 12.3 MiB) with correct "
    "rounding at the boundaries, in Python and then in C, and give a property-based test that compares the two.",
]

GENERAL = [
    ("law", "A tenant signs a two-year lease and the landlord sells the building after six months. Explain in general "
     "terms how the lease is usually treated in common-law jurisdictions, what a sale-and-leaseback or an "
     "attornment clause changes, and which questions a tenant should ask before signing. Make clear that this is not "
     "legal advice."),
    ("business", "A subscription business has 8000 customers, 2.1 percent monthly churn, an average revenue per user "
     "of 42 currency units a month and a gross margin of 78 percent. Compute the customer lifetime value, the "
     "payback period at an acquisition cost of 310, and explain how the answer changes if churn is not constant but "
     "falls with tenure."),
    ("economics", "Explain why a price ceiling on rents can reduce the supply of housing in the long run even when it "
     "helps current tenants, using supply elasticity, and then describe what the empirical literature generally finds "
     "and which of its measurement problems you find most serious."),
    ("psychology", "Describe the difference between the availability heuristic and the representativeness heuristic "
     "with an example of each from everyday judgement, explain how they can be told apart experimentally, and say "
     "what the replication record of that area looks like."),
    ("history", "Explain how the spread of the printing press in Europe changed the relation between written "
     "languages and dialects, with examples, and discuss the main competing explanations for why some dialects became "
     "standard languages and others did not."),
    ("philosophy", "What is the difference between a necessary and a sufficient condition, and why do so many "
     "arguments go wrong by confusing them? Give three examples from ordinary reasoning, and relate the distinction "
     "to the logical form of a conditional and its converse."),
    ("health", "A patient's laboratory report shows haemoglobin 10.2 g/dL, mean corpuscular volume 72 fL, ferritin "
     "8 ng/mL and raised total iron-binding capacity. Explain what the pattern suggests, what else would be checked "
     "and why, and how the picture would differ in anaemia of chronic disease. This is for study, not for diagnosis."),
    ("engineering", "A steel beam of I-section spans 6 m, simply supported, and carries a uniform load of 18 kN/m. "
     "Compute the maximum bending moment and shear, choose a section modulus for an allowable stress of 165 MPa, and "
     "check the deflection against a limit of span/360."),
    ("computer science", "Explain what makes a hash table's worst case O(n) and how open addressing, chaining and "
     "cuckoo hashing each behave under adversarial keys. Give the load factors at which each degrades, and say how a "
     "randomised hash function changes the analysis."),
    ("nutrition", "A person of 72 kg wants to maintain muscle mass on a 500 kcal daily deficit. Work out a protein "
     "target with the usual recommendations per kilogram, split the remaining energy between fat and carbohydrate "
     "with reasons, and explain which parts of this are well supported and which are not."),
    ("sociology", "Explain the difference between social capital as a property of an individual's network and as a "
     "property of a community, how each is usually measured, and what the two measurements can say about the same "
     "neighbourhood when they disagree."),
    ("accounting", "A company buys a machine for 240000 with a residual value of 20000 and a life of 8 years. Compare "
     "straight-line and double-declining-balance depreciation over the first three years, show the effect on the "
     "balance sheet and on taxable income, and explain why a company might prefer each."),
]

LANG = [
    ("de", "Ein Zug faehrt mit 90 km/h und bremst mit konstant 0,8 m/s^2 bis zum Stillstand. Berechne den Bremsweg "
     "und die Bremszeit, und erklaere, wie sich beides aendert, wenn der Zug beladen 20 Prozent mehr Masse hat, der "
     "Reibungskoeffizient aber gleich bleibt."),
    ("de", "Erklaere den Unterschied zwischen einem Prozess und einem Thread in einem Betriebssystem, und warum ein "
     "Speicherzugriff in einem Thread den ganzen Prozess beenden kann. Nenne je ein Beispiel, wann man das eine und "
     "wann man das andere waehlt."),
    ("de", "Schreibe eine kurze Funktion in Python, die aus einer Liste von Zeitstempeln die laengste Luecke findet, "
     "und erklaere, welche Faelle man beim Testen beachten muss, zum Beispiel leere Listen und gleiche Zeitstempel."),
    ("zh", "一个边长为 12 厘米的正方形内切一个圆，圆内又内接一个正方形。求两个正方形面积之比，并解释这个比值"
     "为什么与边长无关。再把这个推导推广到正六边形的情形。"),
    ("zh", "请解释在分布式系统中，为什么同时保证强一致性和高可用性在网络分区时无法做到，并举两个实际系统的例子"
     "说明它们各自选择了什么，以及这种选择对使用者意味着什么。"),
    ("zh", "下面这段代码想统计一个文件中每个单词出现的次数，但在处理大文件时内存会耗尽，请找出问题并改写："
     "\n\n```python\ndef count(path):\n    words = open(path).read().split()\n    return {w: words.count(w) for w in "
     "words}\n```"),
    ("es", "Explica por que las vacunas de ARN mensajero necesitan cadena de frio y que cambia con las "
     "formulaciones mas recientes. Describe el papel de los lipidos que las envuelven y por que la molecula es tan "
     "fragil en comparacion con una proteina."),
    ("es", "Una empresa vende 1200 unidades al mes a 45 euros con un coste variable de 28 euros y costes fijos de "
     "14000 euros mensuales. Calcula el punto de equilibrio, el margen de seguridad y el efecto de subir el precio un "
     "8 por ciento si eso reduce las ventas un 12 por ciento."),
    ("fr", "Explique pourquoi l'eau a une capacite thermique massique si elevee par rapport a la plupart des "
     "liquides, en parlant des liaisons hydrogene, et calcule l'energie necessaire pour amener 1,5 kg d'eau de 15 C "
     "jusqu'a la vapeur a 100 C."),
    ("fr", "Decris la difference entre une mediane et une moyenne pour decrire des salaires, montre avec un exemple "
     "chiffre a dix personnes pourquoi l'une peut tromper, et explique quel indicateur de dispersion tu ajouterais."),
]

SHORT = [  # thinking off in the request; short answers
    "Name the seven SI base units and the quantity each measures. Just the list.",
    "In one short paragraph, what is the difference between TCP and UDP?",
    "Convert 2.5 atmospheres to pascals, bars and millimetres of mercury. Show only the numbers.",
    "Give a one-sentence definition of enthalpy, entropy and Gibbs free energy each.",
]


AGENT_SYSTEM = ("You are a software engineering agent working in the repository at /workspace/tt-metal. Use the tools to look at the code "
                "before you answer, keep changes small and run what can be run. There is no network, no compiler and no device.")  # fmt: skip
AGENT = [  # each is a session of several turns: the model calls the tools, `Box` runs them, until it answers
    "A colleague says that converting a tensor to bfloat8_b rounds every value towards zero. Check in tt_metal/impl/data_format whether that "
    "is true and answer with the lines that decide it.",
    "How many circular buffers can one kernel use, and where is that limit defined? I want the constant, not a guess, and I want to know "
    "whether I may rely on it in new code. Start in tt_metal/api.",
    "I want to log every ttnn operation a model calls, with its name and its shapes, without touching the model code. Does "
    "ttnn/ttnn/decorators.py have a hook for that? Write a short example script under /workspace/tt-metal/examples_log that uses it.",
    "In tt_metal/impl/dispatch/kernels/cq_dispatch.cpp some writes go through an uncached alias of the same L1 address and some do not. Find "
    "the place where the go signal is written and explain the rule.",
    "Write a new host-only test in the style of tests/didt/test_matmul_window.py for a 1D matmul that multicasts in0, with a window that "
    "starts in the middle of the output, and say what the expected sizes are and why. ttnn cannot be imported here, so check the sizes by hand.",
    ".github/scripts/utils/merge_kernel_tidy_plists.py drops duplicate diagnostics. Write a unittest file next to it that builds two small "
    "plists with one shared and one distinct finding, run it, and tell me about any behaviour that surprised you.",
    "Look at tests/perf/compare.py and tests/perf/golden.py. I need a case whose golden value is zero to be handled sensibly. Find out what "
    "happens now, show it with a small script, and fix it if it is wrong.",
    "Add an option `--json` to .github/scripts/deprecation_reaper.py that prints the overdue items as JSON in a dry run. Keep the normal "
    "output unchanged and show me that the script still parses its arguments.",
    "Which Python files under tools/triage define a class that inherits from another class in the same directory? Give me the list with the "
    "line numbers, found with a script and not by eye.",
    "tests/perf/runner.py seems to swallow some failures. Read it, tell me which errors would never reach the caller, and propose the smallest "
    "change for the worst one. Do not apply it.",
]  # fmt: skip
BOX_PATHS = ("tt_metal/impl/data_format", "tt_metal/api", "tt_metal/impl/dispatch", "ttnn/ttnn", "tests/didt", "tt_py_test_utils_common",
             "tech_reports/FlashAttention", ".github/scripts", "tests/perf", "tools/triage")  # fmt: skip
BOX_IMAGE = "sweb.base.py.x86_64:latest"  # on this machine already; only its Python, git and shell are used, no task's files
TURNS, SESSION = 14, 12000  # an agent session ends after this many replies or tokens


class Box:
    """A container of its own for one session: no network, no mount, no capabilities, the repository's files at the base commit copied in,
    without those the golden and test texts were made of. The model's commands run only in here."""

    def __init__(self, name):
        self.name = f"hy41-calib-{os.getpid()}-{name}"
        run = ["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--memory", "2g", "--cpus", "1", "--cpuset-cpus",
               "5-7,13-15", "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "1000:1000",
               "--tmpfs", "/workspace:mode=1777,size=200m", "--entrypoint", "sleep", "--pull", "never", BOX_IMAGE, "3000"]  # fmt: skip
        subprocess.run(run, check=True, capture_output=True, timeout=120)
        try:
            tar = subprocess.run(["git", "-C", texts.REPO, "archive", "--prefix=tt-metal/", texts.BASE, *BOX_PATHS], check=True, capture_output=True).stdout
            subprocess.run(["docker", "exec", "-i", self.name, "tar", "x", "-C", "/workspace"], input=tar, check=True, capture_output=True, timeout=120)
            used = [x[0] for x in texts.LONG_FILES]
            long = f"{os.path.dirname(texts.GOLD)}/own/own_131k_prompt.json"
            used += json.load(open(long))["files"] if os.path.exists(long) else []
            self.sh("rm -f " + " ".join(f"'{p}'" for p in used))
        except BaseException:
            self.close()
            raise

    def close(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)

    def sh(self, cmd, stdin=None):
        r = subprocess.run(["docker", "exec", "-i", "-w", "/workspace/tt-metal", self.name, "timeout", "30", "bash", "-c", cmd],
                           input=(stdin or "").encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)  # fmt: skip
        return r.returncode, r.stdout.decode(errors="replace")

    def run(self, name, a):
        try:
            if name == "bash":
                rc, out = self.sh(a["command"])
                out = out if len(out) < 5000 else out[:2500] + "\n[...]\n" + out[-2300:]
                return out + (f"\n[exit code {rc}]" if rc else "") or "[no output]"
            path = a["path"]
            rc, text = self.sh('cat -- "$(cat)"', path)
            if rc:
                return f"Error: cannot read {path}"
            if name == "read_file":
                lines, lo = text.splitlines(), max(1, int(a.get("start") or 1))
                hi = min(int(a.get("end") or lo + 119), lo + 159, len(lines))
                return "\n".join(f"{i}\t{lines[i - 1]}" for i in range(lo, hi + 1)) + f"\n[{len(lines)} lines in the file]"
            if name == "edit_file":
                n = text.count(a["old"]) if a["old"] else 0
                if n != 1:
                    return f"Error: the old text occurs {n} times, it must occur once"
                rc, out = self.sh('IFS= read -r p; cat > "$p"', path + "\n" + text.replace(a["old"], a["new"]))
                return f"Edited {path}" if rc == 0 else f"Error: {out}"
            return f"Error: there is no tool {name}"
        except (KeyError, ValueError, TypeError) as e:
            return f"Error: bad arguments ({type(e).__name__}: {e})"
        except subprocess.TimeoutExpired:
            return "Error: timed out"


Q = ":opensource"


def calls_of(text):
    """The tool calls of a reply in the template's format: [(name, arguments)]"""
    out = []
    for c in re.findall(f"<tool_call{Q}>(.*?)</tool_call{Q}>", text.split(f"</think{Q}>")[-1], re.S):
        args = re.findall(f"<arg_key{Q}>(.*?)</arg_key{Q}>\\s*<arg_value{Q}>(.*?)</arg_value{Q}>", c, re.S)
        out.append((c.split(f"<arg_key{Q}>")[0].strip(), dict(args)))
    return out


def tool_turn(tok, calls, results):
    """The template's text between the end of an assistant turn with these calls and the model's next token."""
    m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [call(n, i, **a) for i, (n, a) in enumerate(calls)]},
         *(tool(i, r) for i, r in enumerate(results))]  # fmt: skip
    s = tok.t.apply_chat_template(m, tools=texts.TOOLS, chat_template=tok.template, tokenize=False, add_generation_prompt=True)
    return tok.t.encode(s[s.index(f"<｜hy_start{Q}｜>tool<｜hy_middle{Q}｜>") :], add_special_tokens=False)


def prompts():
    p = [u(t, 3000, "physics") for t in PHYSICS]
    p += [u(t, 3000, "chemistry") for t in CHEMISTRY]
    p += [u(t, 3000, "biology") for t in BIOLOGY]
    p += [u(t, 3000, "maths") for t in MATHS]
    p += [u(t, 2400, "code") for t in CODE]
    p += [dict(u(t, 2000, "agent", system=AGENT_SYSTEM), tools=texts.TOOLS) for t in AGENT]
    p += [u(t, 1800, f"general/{k}") for k, t in GENERAL]
    p += [u(t, 1800, f"lang/{k}") for k, t in LANG]
    p += [u(t, 400, "short", think=False) for t in SHORT]
    for i, x in enumerate(p):
        x["id"] = f"{i:02d}_{x['kind'].replace('/', '_')}"
    return p


def render(tok, p):
    kw = {} if p["think"] else {"reasoning_effort": "no_think"}
    s = tok.t.apply_chat_template(p["messages"], tools=p["tools"], chat_template=tok.template, tokenize=False,
                                 add_generation_prompt=True, **kw)  # fmt: skip
    return np.array(tok.t.encode(s, add_special_tokens=False), dtype=np.int64)


def shingles(s, n=8):
    w = re.findall(r"\w+", s.lower())
    return {hash(tuple(w[i : i + n])) for i in range(len(w) - n + 1)}


def forbidden(n=8):
    """8-word runs of every eval text on this machine and of the golden texts (which are test text, never fitted on)."""
    out, files = set(), 0
    for t in sorted(os.listdir(texts.GOLD)):
        f = f"{texts.GOLD}/{t}/text.txt"
        if os.path.exists(f):
            out |= shingles(open(f, errors="replace").read(), n)
    for d, _, fs in os.walk(EVAL_DATA):
        if "/venv" in d or "/logs" in d or "/results" in d or "/hf-datasets" in d:
            continue
        for f in fs:
            p = f"{d}/{f}"
            if os.path.getsize(p) > 3e8:
                continue
            if f.endswith((".json", ".jsonl", ".csv", ".md", ".txt", ".toml", ".yaml", ".yml", ".py", ".sh")):
                out |= shingles(open(p, errors="replace").read(), n)
                files += 1
            elif f.endswith((".parquet", ".arrow")):
                import pyarrow as pa
                import pyarrow.parquet as pq

                try:
                    tb = pq.read_table(p) if f.endswith(".parquet") else pa.ipc.open_stream(p).read_all()
                except (pa.ArrowInvalid, OSError):
                    continue
                for c in tb.column_names:
                    if pa.types.is_string(tb[c].type) or pa.types.is_large_string(tb[c].type):
                        out |= shingles("\n".join(x for x in tb[c].to_pylist() if x), n)
                files += 1
    print(f"eval and golden text searched: {files} files, {len(out)} runs of {n} words")
    return out


def check(n=8):
    tok, bad = texts.Tok(), forbidden(n)
    tot, bar = 0, 0
    for p in prompts():
        text = "\n".join(str(m.get("content") or "") + str(m.get("reasoning_content") or "") for m in p["messages"])
        hit = shingles(text, n) & bad
        ids = render(tok, p)
        tot, bar = tot + len(ids), bar + p["cap"]
        print(f"{p['id']:22s} prompt {len(ids):6d} cap {p['cap']:5d} {'OVERLAP' if hit else ''}")
        if hit:
            print("   shares an 8-word run with eval or golden text")
    print(f"{len(prompts())} prompts, {tot} prompt tokens, at most {bar} generated")
    return 0


def post(port, body, timeout):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})  # fmt: skip
    return json.load(urllib.request.urlopen(q, timeout=timeout))["choices"][0]


def serve(out, port, concurrency, temperature, top_p, tokens=0):
    tok, t0 = texts.Tok(), time.time()
    os.makedirs(f"{out}/replies", exist_ok=True)
    todo = [p for p in prompts() if not os.path.exists(f"{out}/replies/{p['id']}")]
    print(f"{len(todo)} prompts to answer", flush=True)
    if todo:  # fail now, not after half the run, if this build cannot answer on token ids
        probe = render(tok, todo[0])[:8].tolist()
        c = post(port, dict(model=MODEL, prompt=probe, max_tokens=1, temperature=0.0, return_token_ids=True), 600)
        assert c.get("token_ids"), "the server did not return token ids (needs vLLM's return_token_ids)"
        assert c.get("prompt_token_ids") in (None, probe), "the server used other prompt ids than the ones sent"
    total, lock = [0], threading.Lock()
    tok.end = tok.t.convert_tokens_to_ids(f"<｜hy_end{Q}｜>")

    def one(p):
        ids = render(tok, p).tolist()
        seq, roles, n, turns = list(ids), np.where(tok.roles(np.array(ids)) == 1, 1, 0).tolist(), 0, 0
        box = Box(p["id"]) if p["tools"] else None
        try:
            while True:
                c = post(port, dict(model=MODEL, prompt=seq, max_tokens=p["cap"], temperature=temperature, top_p=top_p, return_token_ids=True), 3600)  # fmt: skip
                o = c["token_ids"]
                assert c.get("prompt_token_ids") in (None, seq), "the server used other prompt ids"
                assert o, "empty reply"
                seq, roles, n, turns = seq + o, roles + [2] * len(o), n + len(o), turns + 1
                calls = calls_of(tok.t.decode(o, skip_special_tokens=False)) if box and c["finish_reason"] != "length" else []
                if not calls or turns >= TURNS or len(seq) >= SESSION:
                    break
                end = [] if o[-1] == tok.end else [tok.end]  # the closing token, where the server leaves it out
                more = end + tool_turn(tok, calls, [box.run(*x) for x in calls])
                seq, roles = seq + more, roles + [0] * len(end) + [3] * (len(more) - len(end))
        finally:
            if box:
                box.close()
        d = f"{out}/replies/{p['id']}.tmp"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/tokens.npy", np.array(seq, dtype=np.int64))
        np.save(f"{d}/roles.npy", np.array(roles, dtype=np.int8))
        json.dump(dict(id=p["id"], kind=p["kind"], think=p["think"], T=len(seq), prompt=len(ids), reply=n, turns=turns,
                       finish_reason=c["finish_reason"], temperature=temperature, top_p=top_p),
                  open(f"{d}/source.json", "w"), indent=1)  # fmt: skip
        os.replace(d, f"{out}/replies/{p['id']}")
        with lock:
            total[0] += n
            print(f"{time.strftime('%H:%M:%S')} {p['id']:22s} prompt {len(ids):6d} generated {n:5d} in {turns} turns, {len(seq)} tokens "
                  f"({c['finish_reason']}); {total[0]} generated in {time.time() - t0:.0f} s", flush=True)  # fmt: skip

    bad = []
    with ThreadPoolExecutor(concurrency) as ex:
        for p, f in [(p, ex.submit(one, p)) for p in todo]:
            try:
                f.result()
            except Exception as e:
                bad.append((p["id"], f"{type(e).__name__}: {e}"))
    for i, e in bad:
        print("FAILED", i, e, flush=True)
    print(f"{len(todo) - len(bad)} answered, {total[0]} tokens in {time.time() - t0:.0f} s", flush=True)
    return finish(out, tokens) or bool(bad)  # what was answered is usable; a second call asks for the rest


def more(out, port, concurrency, tokens):
    """Goes on with the replies that their cap cut off, from the ids they had, until they end or have `tokens` more: without it
    the set is nearly all thinking and hardly any answers. A reply that was continued once is not continued again."""
    t0, lock, total, todo, bad = time.time(), threading.Lock(), [0], [], []
    for d in sorted(os.listdir(f"{out}/replies")):
        f = f"{out}/replies/{d}/source.json"
        z = json.load(open(f)) if os.path.exists(f) else {}
        if z.get("finish_reason") == "length" and not z.get("continued"):
            todo.append((f"{out}/replies/{d}", z))
    print(f"{len(todo)} replies to continue", flush=True)

    def one(d, z):
        seq, roles = np.load(f"{d}/tokens.npy").tolist(), np.load(f"{d}/roles.npy").tolist()
        assert len(seq) == z["T"], f"{len(seq)} tokens on disk, {z['T']} in source.json"
        c = post(port, dict(model=MODEL, prompt=seq, max_tokens=tokens, temperature=z["temperature"], top_p=z["top_p"], return_token_ids=True), 3600)  # fmt: skip
        o = c["token_ids"]
        assert c.get("prompt_token_ids") in (None, seq), "the server used other prompt ids"
        assert o, "empty reply"
        new = d + ".more"
        os.makedirs(new, exist_ok=True)
        np.save(f"{new}/tokens.npy", np.array(seq + o, dtype=np.int64))
        np.save(f"{new}/roles.npy", np.array(roles + [2] * len(o), dtype=np.int8))
        z = dict(z, T=len(seq) + len(o), reply=z["reply"] + len(o), continued=len(o), finish_reason=c["finish_reason"])
        json.dump(z, open(f"{new}/source.json", "w"), indent=1)
        for n in ("source.json", "tokens.npy", "roles.npy"):  # an interruption in between fails the length check above
            os.replace(f"{new}/{n}", f"{d}/{n}")
        os.rmdir(new)
        with lock:
            total[0] += len(o)
            print(f"{time.strftime('%H:%M:%S')} {z['id']:22s} {len(o):5d} more ({c['finish_reason']}); {total[0]} in {time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(concurrency) as ex:
        for d, f in [(d, ex.submit(one, d, z)) for d, z in todo]:
            try:
                f.result()
            except Exception as e:
                bad.append(d)
                print("FAILED", d, f"{type(e).__name__}: {e}", flush=True)
    print(f"{len(todo) - len(bad)} continued, {total[0]} tokens in {time.time() - t0:.0f} s", flush=True)
    return finish(out) or bool(bad)


def link(out, k, src):
    """<out>/NN/ holds the token files of one sequence, one copy on disk. Always relinked: a number that kept a file of
    an earlier, differently ordered run would pair the wrong tokens with the wrong roles."""
    os.makedirs(f"{out}/{k:02d}", exist_ok=True)
    for n in ("tokens.npy", "roles.npy"):
        p = f"{out}/{k:02d}/{n}"
        if os.path.exists(p):
            os.remove(p)
        os.link(f"{src}/{n}", p) if src else None


def budget(have, tokens):
    """Which replies go into the calibration folder: one of each kind in turn until `tokens` is reached, the rest spare.
    The fp32 pass of `gptq.py calib` costs about 2.0 ms per token and layer, so the whole set is the price of this."""
    if not tokens:
        return have, []
    left, take, n = {}, [], 0
    for d, s in have:
        left.setdefault(s["kind"].split("/")[0], []).append((d, s))
    while any(left.values()) and n < tokens:
        for kind in sorted(left):
            if left[kind] and n < tokens:
                d, s = left[kind].pop(0)
                take.append((d, s))
                n += s["T"]
    spare = [x for x in have if x not in take]
    return [x for x in have if x in take], spare  # kept in the order they were answered


def finish(out, tokens=0):
    """sources.json as gptq.py reads it: the answered prompts, then the own_* goldens, held out from any fitting."""
    from goldens import ROOT, Golden

    have = []
    for d in sorted(os.listdir(f"{out}/replies")):
        if os.path.exists(f"{out}/replies/{d}/source.json"):
            have.append((d, json.load(open(f"{out}/replies/{d}/source.json"))))
    have, spare = budget(have, tokens)
    seqs, k = [], 0
    for d, s in have:
        link(out, k, f"{out}/replies/{d}")
        seqs.append(dict(seq=k, kind="generated", T=s["T"], held_out=False,
                         source=f"calib_prompts.py {s['id']} ({s['kind']}, thinking {'on' if s['think'] else 'off'}): "
                                f"prompt {s['prompt']} tokens, {s['reply']} generated in {s['turns']} turns, ids as served, {s['finish_reason']}, "
                                f"temperature {s['temperature']} top_p {s['top_p']}"))  # fmt: skip
        k += 1
    for t in ("own_bio", "own_chem", "own_phys", "own_quantum"):  # not the long ones: every token here costs fp32 time
        g, d = Golden(t), f"{out}/{k:02d}"
        link(out, k, None)  # a stale link would be written through
        np.save(f"{d}/tokens.npy", g.tokens)
        np.save(f"{d}/roles.npy", g.roles)
        seqs.append(dict(seq=k, kind="golden", T=len(g.tokens), source=t, held_out=True))
        k += 1
    out_json = {"sequences": seqs}
    if spare:
        out_json["spare"] = [f"{d} ({s['kind']}, {s['T']} tokens)" for d, s in spare]
    json.dump(out_json, open(f"{out}/sources.json", "w"), indent=1, ensure_ascii=False)
    for d in sorted(os.listdir(out)):  # numbers left over from a run with other prompts
        if re.fullmatch(r"\d\d", d) and int(d) >= k:
            for n in os.listdir(f"{out}/{d}"):
                os.remove(f"{out}/{d}/{n}")
            os.rmdir(f"{out}/{d}")
            print("removed, left over from an earlier run:", d)
    n = sum(s["T"] for s in seqs if not s["held_out"])
    a = sum(int((np.load(f"{out}/{s['seq']:02d}/roles.npy") == 2).sum()) for s in seqs if not s["held_out"])
    print(f"{len(seqs)} sequences in {out}: {n} calibration tokens, {a} of them the model's own"
          + (f"; {len(spare)} replies left spare ({sum(s['T'] for _, s in spare)} tokens)" if spare else ""), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "serve", "more", "finish"])
    ap.add_argument("--out", default="/home/ttuser/bringup-hy41-opus56/work/calib_gen")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--words", type=int, default=8, help="check: the length of a forbidden word run")
    ap.add_argument("--tokens", type=int, default=0, help="more: at most this many further tokens per reply (6000); finish: stop at about this many calibration tokens, one kind "
                    "after the other (0: every reply; the fp32 pass costs about 2.0 ms per token and layer)")  # fmt: skip
    a = ap.parse_args()
    if a.what == "check":
        sys.exit(check(a.words))
    if a.what == "serve":
        sys.exit(serve(a.out, a.port, a.concurrency, a.temperature, a.top_p, a.tokens))
    if a.what == "more":
        sys.exit(more(a.out, a.port, a.concurrency, a.tokens or 6000))
    sys.exit(finish(a.out, a.tokens))
