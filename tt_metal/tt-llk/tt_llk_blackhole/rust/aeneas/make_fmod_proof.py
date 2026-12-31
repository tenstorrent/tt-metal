#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Writes lean/Probe/Properties/Fmod.lean: the statements about the fmod kernel and their proofs.

    make_fmod_proof.py <what Lean prints for lean/Words.lean>

Nothing in the file is written by hand. It is put together from two things a machine produced:

- lean/Probe/Code/Funs.lean, Aeneas's translation of the kernel: which instructions the kernel pushes, in which
  order, where its loops are, and the values of the constants it ORs together;
- the words the translation issues for one vector when Lean evaluates it (`#eval`), which become the numbers in the
  statements.

Lean then checks every statement, so a wrong number or a wrong step here cannot give a false theorem: it gives a
proof that does not go through. The proofs are one recipe repeated: a push is one step (`hw.push.spec`) whose word is
shown by stepping through its encoder and closing with arithmetic, a counted loop is `range_loop_issues`.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAN = HERE / "lean"
funs = (LEAN / "Probe" / "Code" / "Funs.lean").read_text()
# As Lean prints a list of U32: `{ bv := 0x7d000c11#32 }`.
words = [
    word.rjust(8, "0")
    for word in re.findall(r"0x([0-9a-f]+)#32", Path(sys.argv[1]).read_text())
]


def definition(name: str) -> str:
    start = funs.index("def " + name)
    return funs[start : funs.index("\n\n", start)]


OUTER = definition("sfpu.fmod.calculate_loop0.body")
INNER = definition("sfpu.fmod.calculate_loop0_loop0.body")
KERNEL = definition("sfpu.fmod.calculate\n")
ITEM = re.compile(
    r"sfpu\.dst_load|sfpu\.dst_store|hw\.push|sfpu\.fmod\.calculate_loop0_loop0|sfpu\.fmod\.calculate_loop0"
)


def items(text: str) -> list:
    return ITEM.findall(text[text.index(":= do") :])


def literal(some_words) -> str:
    return "[" + ", ".join(f"0x{word}#u32" for word in some_words) + "]"


# The words, cut where the kernel's structure says: two before the loop over the vectors, then per vector what
# precedes the inner loop, ten turns of it, and what follows.
outer_items = items(OUTER)
before_inner = outer_items[
    : outer_items.index("sfpu.fmod.calculate_loop0_loop0")
].count("hw.push")
after_inner = outer_items[outer_items.index("sfpu.fmod.calculate_loop0_loop0") :].count(
    "hw.push"
)
inner_pushes = items(INNER).count("hw.push")
start_pushes = items(KERNEL).count("hw.push")
start, vector = words[:start_pushes], words[start_pushes:]
head = vector[:before_inner]
step = vector[before_inner : before_inner + inner_pushes]
tail = vector[before_inner + 10 * inner_pushes :]
assert (
    vector == head + step * 10 + tail and len(tail) == after_inner
), "the words do not have the kernel's shape"

# The encoders to unfold: those of the instruction types the kernel pushes.
types = sorted(
    set(
        re.findall(
            r"hw\.push ([A-Za-z_.]+)\.Insts\.ProbeHwInstruction", OUTER + INNER + KERNEL
        )
    )
)
encoders = ", ".join(f"{t}.Insts.ProbeHwInstruction.word, {t}.word" for t in types)

# The constants the kernel ORs together, by value.
constant = dict(re.findall(r"def ([A-Za-z_.0-9]+) : Std\.U32 := (\d+)#u32", funs))
pairs = set(
    re.findall(
        r"([A-Za-z_.0-9]+) \|\|\| ([A-Za-z_.0-9]+)",
        OUTER + INNER + KERNEL + definition("sfpu.ALL_LANES"),
    )
)
ors = sorted({(int(constant[a]), int(constant[b])) for a, b in pairs})
or_lemmas = "".join(
    f"theorem or_{a}_{b} : (({a}#u32 : U32) ||| {b}#u32) = {a | b}#u32 := by bv_tac 32\n"
    for a, b in ors
)
or_names = ", ".join(f"or_{a}_{b}" for a, b in ors)

ENTER_TURN = """  step as ⟨o, iter1, hnext, hend⟩
  split
  · simp_all
  · have hlt : iter.start.val < iter.end.val := by
      by_contra h
      simp [h] at hnext
    simp only [hlt, ite_true] at hnext
    normalize_body
"""


def script(sequence: list, some_words: list, indent: str) -> tuple:
    """The steps through a body's items, and the names of the facts they leave, in order."""
    lines, facts, word = [], [], iter(some_words)
    for index, item in enumerate(sequence):
        fact = f"hi{index}"
        if item == "hw.push":
            lines += [
                f"refine WP.spec_bind (hw.push.spec _ _ _ 0x{next(word)}#u32 (by word_tac)) ?_",
                f"intro t{index} {fact}",
            ]
            facts.append(fact)
        elif item in ("sfpu.dst_load", "sfpu.dst_store"):
            lines += [
                f"refine WP.spec_bind {item}_0_0 ?_",
                f"intro i{index} hi",
                "subst hi",
            ]
        elif item == "sfpu.fmod.calculate_loop0_loop0":
            lines += [
                f"refine WP.spec_bind (sfpu.fmod.calculate_loop0_loop0.spec _) ?_",
                f"intro t{index} {fact}",
            ]
            facts.append(fact)
        else:
            raise SystemExit(f"make_fmod_proof.py: no step for {item}")
    assert next(word, None) is None
    chain = facts[0]
    for fact in facts[1:]:
        chain = f"({chain}.trans {fact})"
    return "".join(f"{indent}{line}\n" for line in lines), chain


inner_script, inner_chain = script(items(INNER), step, "    ")
outer_script, outer_chain = script(outer_items, head + tail, "    ")
kernel_items = items(KERNEL)
assert kernel_items[-1] == "sfpu.fmod.calculate_loop0"
kernel_script, kernel_chain = script(kernel_items[:-1], start, "  ")

TURN_STATEMENT = """ (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    {name} iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' {words} ⦄ := by
  unfold {name}
"""

text = f"""-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

/- The fmod kernel (probe/src/sfpu.rs `fmod::calculate`, from ../../src/sfpu/fmod.rs): the words it issues, for
   every thread and every number of vectors, and from them a rule about the lane-flag stack.

   Written by ../../make_fmod_proof.py from Aeneas's translation of the kernel and the words that translation
   issues when evaluated. Do not edit: run ../../run.sh. -/
import Aeneas
import Probe.Code.Funs
import Probe.Properties.Stream
import Probe.Properties.Abs
open Aeneas Aeneas.Std Result ControlFlow
namespace probe

/-! ## The words -/

/-- Before the vectors: the divisor's magnitude and its reciprocal's into their LRegs. -/
def sfpu.fmod.start : List U32 := {literal(start)}
/-- A vector, up to the loop that takes the divisor off the remainder. -/
def sfpu.fmod.head : List U32 :=
  {literal(head)}
/-- One turn of that loop: compare, subtract in the lanes flagged, all lanes again. -/
def sfpu.fmod.step : List U32 := {literal(step)}
/-- A vector, after that loop. -/
def sfpu.fmod.tail : List U32 := {literal(tail)}
/-- What fmod issues for one vector. -/
def sfpu.fmod.vector : List U32 := sfpu.fmod.head ++ repeated 10 sfpu.fmod.step ++ sfpu.fmod.tail

/-! ## The recipe -/

@[simp] theorem disc_ImmFormat_Bf16 :
    (UScalar.cast UScalarTy.U32 (read_discriminant isa.ImmFormat.Bf16)).val = 0 := by decide

/-- The pairs of named bits the kernel ORs into a field. -/
{or_lemmas}
/-- `-23` as SFPIADD's 12-bit immediate (`(-23i32 as u32) & 0xfff`). -/
theorem sfpu.fmod.NEG_MANTISSA_BITS.eq : sfpu.fmod.NEG_MANTISSA_BITS = ok 4073#u32 := by
  unfold sfpu.fmod.NEG_MANTISSA_BITS
  have h : (IScalar.hcast UScalarTy.U32 ((-23)#i32) &&& 4095#u32) = 4073#u32 := by decide
  simp [lift, h]

/-- A body with its constants as numbers: the named ones, the ORs of two, and the one that is computed. -/
macro "normalize_body" : tactic =>
  `(tactic| (
    try simp only [sfpu.fmod.NEG_MANTISSA_BITS.eq]
    try simp only [global_simps]
    try simp only [{or_names}, lift, bind_ok, bind_tc_ok]))

/-- Closes what is left of a statement about a word once its encoder has been stepped through: a sum that must not
    overflow, or the word's value. -/
macro "fmod_arith" : tactic =>
  `(tactic| (
    subst_vars
    simp only [Nat.shiftLeft_eq, U32.size, disc_SfpFormat_SrcB, disc_ImmFormat_Bf16] at *
    scalar_tac))

/-- An instruction with constant fields encodes, without failing, to the word stated. -/
macro "word_tac" : tactic =>
  `(tactic| (
    simp only [{encoders}, isa.op, isa_llk.op]
    step*
    all_goals fmod_arith))

/-! ## The loop that takes the divisor off the remainder -/

set_option linter.unusedSimpArgs false in
theorem sfpu.fmod.calculate_loop0_loop0.body.spec{TURN_STATEMENT.format(name="sfpu.fmod.calculate_loop0_loop0.body", words="sfpu.fmod.step")}{ENTER_TURN}{inner_script}    simp only [WP.spec_ok]
    exact ⟨hlt, hnext.2, hend, {inner_chain}⟩

/-- It issues its three words ten times. -/
theorem sfpu.fmod.calculate_loop0_loop0.spec (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0_loop0 {{ start := 0#u32, «end» := 10#u32 }} thread
      ⦃ thread' => Issues thread thread' (repeated 10 sfpu.fmod.step) ⦄ := by
  unfold sfpu.fmod.calculate_loop0_loop0
  exact range_loop_issues _ _ sfpu.fmod.calculate_loop0_loop0.body.spec {{ start := 0#u32, «end» := 10#u32 }} thread

/-! ## The loop over the vectors -/

set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem sfpu.fmod.calculate_loop0.body.spec{TURN_STATEMENT.format(name="sfpu.fmod.calculate_loop0.body", words="sfpu.fmod.vector")}{ENTER_TURN}{outer_script}    simp only [WP.spec_ok]
    refine ⟨hlt, hnext.2, hend, ?_⟩
    have hall := {outer_chain}
    simpa [sfpu.fmod.vector, sfpu.fmod.head, sfpu.fmod.tail, List.append_assoc] using hall

theorem sfpu.fmod.calculate_loop0.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0 iter thread
      ⦃ thread' => Issues thread thread' (repeated (iter.end.val - iter.start.val) sfpu.fmod.vector) ⦄ := by
  unfold sfpu.fmod.calculate_loop0
  exact range_loop_issues _ _ sfpu.fmod.calculate_loop0.body.spec iter thread

/-! ## The kernel -/

set_option linter.unusedSimpArgs false in
/-- **fmod.** For every thread and every number of vectors, the kernel does not fail, changes nothing of the thread
    but what it was issued, and issues exactly its two opening words and then one vector's {len(vector)} words per vector. -/
theorem sfpu.fmod.calculate.spec (thread : hw.Thread) (iterations : U32) :
    sfpu.fmod.calculate thread iterations ⦃ thread' =>
      Issues thread thread' (sfpu.fmod.start ++ repeated iterations.val sfpu.fmod.vector) ⦄ := by
  unfold sfpu.fmod.calculate
  normalize_body
{kernel_script}  apply WP.spec_mono (sfpu.fmod.calculate_loop0.spec _ _)
  intro thread' hloop
  have hall := {kernel_chain}.trans hloop
  simpa [sfpu.fmod.start, List.append_assoc] using hall

/-! ## A rule on the words: the lane-flag stack

SFPPUSHC saves the lane flags on a stack and SFPPOPC takes them back. The rule: started with an empty stack, a kernel
never issues an SFPPOPC while the stack is empty, and leaves the stack empty. It is stated on the words alone, so it
is a statement about any stream, and the kernel's theorem above gives it for the kernel's. -/

/-- A word's opcode: its top byte. -/
def opcode (word : U32) : Nat := word.val / 16777216

/-- The stack's depth after `words`, started at `depth`; none if an SFPPOPC (opcode 0x88) found it empty.
    SFPPUSHC is opcode 0x87. -/
def stackAfter : Nat → List U32 → Option Nat
  | depth, [] => some depth
  | depth, word :: words =>
    if opcode word = 135 then stackAfter (depth + 1) words
    else if opcode word = 136 then (if depth = 0 then none else stackAfter (depth - 1) words)
    else stackAfter depth words

theorem stackAfter_append (depth : Nat) (a b : List U32) :
    stackAfter depth (a ++ b) = (stackAfter depth a).bind (fun d => stackAfter d b) := by
  induction a generalizing depth with
  | nil => simp [stackAfter]
  | cons word words ih =>
    simp only [List.cons_append, stackAfter]
    split
    · exact ih _
    · split
      · split <;> simp_all
      · exact ih _

theorem stackAfter_repeated (count : Nat) (words : List U32) (h : stackAfter 0 words = some 0) :
    stackAfter 0 (repeated count words) = some 0 := by
  induction count with
  | zero => simp [repeated, stackAfter]
  | succ n ih => rw [repeated_succ, stackAfter_append, ih]; simpa using h

theorem sfpu.fmod.start.stack : stackAfter 0 sfpu.fmod.start = some 0 := by decide +kernel
theorem sfpu.fmod.vector.stack : stackAfter 0 sfpu.fmod.vector = some 0 := by decide +kernel

/-- **fmod keeps the lane-flag stack rule**, for every thread and every number of vectors. -/
theorem sfpu.fmod.calculate.lane_stack (thread : hw.Thread) (iterations : U32) :
    sfpu.fmod.calculate thread iterations ⦃ thread' =>
      ∃ words, Issues thread thread' words ∧ stackAfter 0 words = some 0 ⦄ := by
  apply WP.spec_mono (sfpu.fmod.calculate.spec thread iterations)
  intro thread' h
  refine ⟨_, h, ?_⟩
  rw [stackAfter_append, sfpu.fmod.start.stack]
  exact stackAfter_repeated _ _ sfpu.fmod.vector.stack

end probe
"""
(LEAN / "Probe" / "Properties" / "Fmod.lean").write_text(text)
print(
    f"make_fmod_proof.py: {len(types)} instruction types, {len(start)} + {len(head)} + 10 x {len(step)} + {len(tail)} words"
)
