-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
def sfpu.fmod.start : List U32 := [0x7d000c11#u32, 0x7d000d21#u32]
/-- A vector, up to the loop that takes the divisor off the remainder. -/
def sfpu.fmod.head : List U32 :=
  [0x7000e000#u32, 0x7d000041#u32, 0x86042950#u32, 0x77000552#u32, 0x8b000000#u32, 0x87000000#u32, 0x79fe9531#u32, 0x86042970#u32, 0x79fe9535#u32, 0x7a000370#u32, 0x79fe9565#u32, 0x79000966#u32, 0x7c000932#u32, 0x7c000730#u32, 0x7a000630#u32, 0x8b000000#u32, 0x86042930#u32, 0x88000000#u32, 0x8a00300a#u32, 0x79fe9551#u32, 0x86031950#u32, 0x97000451#u32, 0x850a3b30#u32, 0x8a00300a#u32, 0x84031431#u32, 0x89000300#u32, 0x7b000106#u32, 0x71007fc0#u32, 0x8a00300a#u32]
/-- One turn of that loop: compare, subtract in the lanes flagged, all lanes again. -/
def sfpu.fmod.step : List U32 := [0x96000011#u32, 0x850a1001#u32, 0x8a00300a#u32]
/-- A vector, after that loop. -/
def sfpu.fmod.tail : List U32 := [0x7d000031#u32, 0x850a1331#u32, 0x7b000306#u32, 0x7c000900#u32, 0x8a00300a#u32, 0x7200e000#u32, 0x38008000#u32]
/-- What fmod issues for one vector. -/
def sfpu.fmod.vector : List U32 := sfpu.fmod.head ++ repeated 10 sfpu.fmod.step ++ sfpu.fmod.tail

/-! ## The recipe -/

@[simp] theorem disc_ImmFormat_Bf16 :
    (UScalar.cast UScalarTy.U32 (read_discriminant isa.ImmFormat.Bf16)).val = 0 := by decide

/-- The pairs of named bits the kernel ORs into a field. -/
theorem or_0_2 : ((0#u32 : U32) ||| 2#u32) = 2#u32 := by bv_tac 32
theorem or_1_2 : ((1#u32 : U32) ||| 2#u32) = 3#u32 := by bv_tac 32
theorem or_1_4 : ((1#u32 : U32) ||| 4#u32) = 5#u32 := by bv_tac 32
theorem or_2_4 : ((2#u32 : U32) ||| 4#u32) = 6#u32 := by bv_tac 32
theorem or_2_8 : ((2#u32 : U32) ||| 8#u32) = 10#u32 := by bv_tac 32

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
    try simp only [or_0_2, or_1_2, or_1_4, or_2_4, or_2_8, lift, bind_ok, bind_tc_ok]))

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
    simp only [isa.SfpAdd.Insts.ProbeHwInstruction.word, isa.SfpAdd.word, isa.SfpEnCc.Insts.ProbeHwInstruction.word, isa.SfpEnCc.word, isa.SfpIAdd.Insts.ProbeHwInstruction.word, isa.SfpIAdd.word, isa.SfpLoad.Insts.ProbeHwInstruction.word, isa.SfpLoad.word, isa.SfpLoadI.Insts.ProbeHwInstruction.word, isa.SfpLoadI.word, isa.SfpMad.Insts.ProbeHwInstruction.word, isa.SfpMad.word, isa.SfpMov.Insts.ProbeHwInstruction.word, isa.SfpMov.word, isa.SfpMul.Insts.ProbeHwInstruction.word, isa.SfpMul.word, isa.SfpSetCc.Insts.ProbeHwInstruction.word, isa.SfpSetCc.word, isa.SfpSetSgn.Insts.ProbeHwInstruction.word, isa.SfpSetSgn.word, isa.SfpStore.Insts.ProbeHwInstruction.word, isa.SfpStore.word, isa_llk.IncRwc.Insts.ProbeHwInstruction.word, isa_llk.IncRwc.word, isa_llk.SfpAbs.Insts.ProbeHwInstruction.word, isa_llk.SfpAbs.word, isa_llk.SfpCompC.Insts.ProbeHwInstruction.word, isa_llk.SfpCompC.word, isa_llk.SfpExExp.Insts.ProbeHwInstruction.word, isa_llk.SfpExExp.word, isa_llk.SfpGt.Insts.ProbeHwInstruction.word, isa_llk.SfpGt.word, isa_llk.SfpLe.Insts.ProbeHwInstruction.word, isa_llk.SfpLe.word, isa_llk.SfpPopC.Insts.ProbeHwInstruction.word, isa_llk.SfpPopC.word, isa_llk.SfpPushC.Insts.ProbeHwInstruction.word, isa_llk.SfpPushC.word, isa_llk.SfpShft.Insts.ProbeHwInstruction.word, isa_llk.SfpShft.word, isa.op, isa_llk.op]
    step*
    all_goals fmod_arith))

/-! ## The loop that takes the divisor off the remainder -/

set_option linter.unusedSimpArgs false in
theorem sfpu.fmod.calculate_loop0_loop0.body.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0_loop0.body iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' sfpu.fmod.step ⦄ := by
  unfold sfpu.fmod.calculate_loop0_loop0.body
  step as ⟨o, iter1, hnext, hend⟩
  split
  · simp_all
  · have hlt : iter.start.val < iter.end.val := by
      by_contra h
      simp [h] at hnext
    simp only [hlt, ite_true] at hnext
    normalize_body
    refine WP.spec_bind (hw.push.spec _ _ _ 0x96000011#u32 (by word_tac)) ?_
    intro t0 hi0
    refine WP.spec_bind (hw.push.spec _ _ _ 0x850a1001#u32 (by word_tac)) ?_
    intro t1 hi1
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8a00300a#u32 (by word_tac)) ?_
    intro t2 hi2
    simp only [WP.spec_ok]
    exact ⟨hlt, hnext.2, hend, ((hi0.trans hi1).trans hi2)⟩

/-- It issues its three words ten times. -/
theorem sfpu.fmod.calculate_loop0_loop0.spec (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0_loop0 { start := 0#u32, «end» := 10#u32 } thread
      ⦃ thread' => Issues thread thread' (repeated 10 sfpu.fmod.step) ⦄ := by
  unfold sfpu.fmod.calculate_loop0_loop0
  exact range_loop_issues _ _ sfpu.fmod.calculate_loop0_loop0.body.spec { start := 0#u32, «end» := 10#u32 } thread

/-! ## The loop over the vectors -/

set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem sfpu.fmod.calculate_loop0.body.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0.body iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' sfpu.fmod.vector ⦄ := by
  unfold sfpu.fmod.calculate_loop0.body
  step as ⟨o, iter1, hnext, hend⟩
  split
  · simp_all
  · have hlt : iter.start.val < iter.end.val := by
      by_contra h
      simp [h] at hnext
    simp only [hlt, ite_true] at hnext
    normalize_body
    refine WP.spec_bind sfpu.dst_load_0_0 ?_
    intro i0 hi
    subst hi
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7000e000#u32 (by word_tac)) ?_
    intro t1 hi1
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7d000041#u32 (by word_tac)) ?_
    intro t2 hi2
    refine WP.spec_bind (hw.push.spec _ _ _ 0x86042950#u32 (by word_tac)) ?_
    intro t3 hi3
    refine WP.spec_bind (hw.push.spec _ _ _ 0x77000552#u32 (by word_tac)) ?_
    intro t4 hi4
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8b000000#u32 (by word_tac)) ?_
    intro t5 hi5
    refine WP.spec_bind (hw.push.spec _ _ _ 0x87000000#u32 (by word_tac)) ?_
    intro t6 hi6
    refine WP.spec_bind (hw.push.spec _ _ _ 0x79fe9531#u32 (by word_tac)) ?_
    intro t7 hi7
    refine WP.spec_bind (hw.push.spec _ _ _ 0x86042970#u32 (by word_tac)) ?_
    intro t8 hi8
    refine WP.spec_bind (hw.push.spec _ _ _ 0x79fe9535#u32 (by word_tac)) ?_
    intro t9 hi9
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7a000370#u32 (by word_tac)) ?_
    intro t10 hi10
    refine WP.spec_bind (hw.push.spec _ _ _ 0x79fe9565#u32 (by word_tac)) ?_
    intro t11 hi11
    refine WP.spec_bind (hw.push.spec _ _ _ 0x79000966#u32 (by word_tac)) ?_
    intro t12 hi12
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7c000932#u32 (by word_tac)) ?_
    intro t13 hi13
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7c000730#u32 (by word_tac)) ?_
    intro t14 hi14
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7a000630#u32 (by word_tac)) ?_
    intro t15 hi15
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8b000000#u32 (by word_tac)) ?_
    intro t16 hi16
    refine WP.spec_bind (hw.push.spec _ _ _ 0x86042930#u32 (by word_tac)) ?_
    intro t17 hi17
    refine WP.spec_bind (hw.push.spec _ _ _ 0x88000000#u32 (by word_tac)) ?_
    intro t18 hi18
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8a00300a#u32 (by word_tac)) ?_
    intro t19 hi19
    refine WP.spec_bind (hw.push.spec _ _ _ 0x79fe9551#u32 (by word_tac)) ?_
    intro t20 hi20
    refine WP.spec_bind (hw.push.spec _ _ _ 0x86031950#u32 (by word_tac)) ?_
    intro t21 hi21
    refine WP.spec_bind (hw.push.spec _ _ _ 0x97000451#u32 (by word_tac)) ?_
    intro t22 hi22
    refine WP.spec_bind (hw.push.spec _ _ _ 0x850a3b30#u32 (by word_tac)) ?_
    intro t23 hi23
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8a00300a#u32 (by word_tac)) ?_
    intro t24 hi24
    refine WP.spec_bind (hw.push.spec _ _ _ 0x84031431#u32 (by word_tac)) ?_
    intro t25 hi25
    refine WP.spec_bind (hw.push.spec _ _ _ 0x89000300#u32 (by word_tac)) ?_
    intro t26 hi26
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7b000106#u32 (by word_tac)) ?_
    intro t27 hi27
    refine WP.spec_bind (hw.push.spec _ _ _ 0x71007fc0#u32 (by word_tac)) ?_
    intro t28 hi28
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8a00300a#u32 (by word_tac)) ?_
    intro t29 hi29
    refine WP.spec_bind (sfpu.fmod.calculate_loop0_loop0.spec _) ?_
    intro t30 hi30
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7d000031#u32 (by word_tac)) ?_
    intro t31 hi31
    refine WP.spec_bind (hw.push.spec _ _ _ 0x850a1331#u32 (by word_tac)) ?_
    intro t32 hi32
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7b000306#u32 (by word_tac)) ?_
    intro t33 hi33
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7c000900#u32 (by word_tac)) ?_
    intro t34 hi34
    refine WP.spec_bind (hw.push.spec _ _ _ 0x8a00300a#u32 (by word_tac)) ?_
    intro t35 hi35
    refine WP.spec_bind sfpu.dst_store_0_0 ?_
    intro i36 hi
    subst hi
    refine WP.spec_bind (hw.push.spec _ _ _ 0x7200e000#u32 (by word_tac)) ?_
    intro t37 hi37
    refine WP.spec_bind (hw.push.spec _ _ _ 0x38008000#u32 (by word_tac)) ?_
    intro t38 hi38
    simp only [WP.spec_ok]
    refine ⟨hlt, hnext.2, hend, ?_⟩
    have hall := ((((((((((((((((((((((((((((((((((((hi1.trans hi2).trans hi3).trans hi4).trans hi5).trans hi6).trans hi7).trans hi8).trans hi9).trans hi10).trans hi11).trans hi12).trans hi13).trans hi14).trans hi15).trans hi16).trans hi17).trans hi18).trans hi19).trans hi20).trans hi21).trans hi22).trans hi23).trans hi24).trans hi25).trans hi26).trans hi27).trans hi28).trans hi29).trans hi30).trans hi31).trans hi32).trans hi33).trans hi34).trans hi35).trans hi37).trans hi38)
    simpa [sfpu.fmod.vector, sfpu.fmod.head, sfpu.fmod.tail, List.append_assoc] using hall

theorem sfpu.fmod.calculate_loop0.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.fmod.calculate_loop0 iter thread
      ⦃ thread' => Issues thread thread' (repeated (iter.end.val - iter.start.val) sfpu.fmod.vector) ⦄ := by
  unfold sfpu.fmod.calculate_loop0
  exact range_loop_issues _ _ sfpu.fmod.calculate_loop0.body.spec iter thread

/-! ## The kernel -/

set_option linter.unusedSimpArgs false in
/-- **fmod.** For every thread and every number of vectors, the kernel does not fail, changes nothing of the thread
    but what it was issued, and issues exactly its two opening words and then one vector's 66 words per vector. -/
theorem sfpu.fmod.calculate.spec (thread : hw.Thread) (iterations : U32) :
    sfpu.fmod.calculate thread iterations ⦃ thread' =>
      Issues thread thread' (sfpu.fmod.start ++ repeated iterations.val sfpu.fmod.vector) ⦄ := by
  unfold sfpu.fmod.calculate
  normalize_body
  refine WP.spec_bind (hw.push.spec _ _ _ 0x7d000c11#u32 (by word_tac)) ?_
  intro t0 hi0
  refine WP.spec_bind (hw.push.spec _ _ _ 0x7d000d21#u32 (by word_tac)) ?_
  intro t1 hi1
  apply WP.spec_mono (sfpu.fmod.calculate_loop0.spec _ _)
  intro thread' hloop
  have hall := (hi0.trans hi1).trans hloop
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
