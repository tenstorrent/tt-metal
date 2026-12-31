-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

/- The abs kernel (probe/src/sfpu.rs `abs::calculate`, from ../../src/sfpu/abs.rs): for every thread and every
   number of vectors it does not fail, and the words it issues are known. -/
import Aeneas
import Probe.Code.Funs
import Probe.Properties.Stream
open Aeneas Aeneas.Std Result ControlFlow
namespace probe

/-! ## The instruction words of the kernel's constants

One statement per constant instruction: its encoding does not fail (every field fits, no sum overflows) and is this
word. Each is proved the same way: step through the encoder, then arithmetic. -/

@[simp] theorem disc_SfpFormat_SrcB :
    (UScalar.cast UScalarTy.U32 (read_discriminant isa.SfpFormat.SrcB)).val = 0 := by decide

/-- Closes what is left of a statement about a word once the encoder has been stepped through: a sum that must not
    overflow, or the word's value. -/
macro "word_arith" : tactic =>
  `(tactic| (
    subst_vars
    simp only [Nat.shiftLeft_eq, U32.size, disc_SfpFormat_SrcB] at *
    scalar_tac))

theorem sfpu.abs.word_load :
    isa.SfpLoad.word { lreg := 0#u32, format := .SrcB, addr_mod := 7#u32, dst_addr := 0#u32 }
      ⦃ w => w = 0x7000e000#u32 ⦄ := by
  unfold isa.SfpLoad.word isa.op
  step*
  · word_arith
  · word_arith

theorem sfpu.abs.word_store :
    isa.SfpStore.word { lreg := 0#u32, format := .SrcB, addr_mod := 7#u32, dst_addr := 0#u32 }
      ⦃ w => w = 0x7200e000#u32 ⦄ := by
  unfold isa.SfpStore.word isa.op
  step*
  · word_arith
  · word_arith

theorem sfpu.abs.word_abs :
    isa_llk.SfpAbs.word { imm := 0#u32, src := 0#u32, dest := 0#u32, mode := isa_llk.SFPABS_FLOAT }
      ⦃ w => w = 0x7d000001#u32 ⦄ := by
  unfold isa_llk.SfpAbs.word isa_llk.op
  simp [global_simps]
  step*

theorem sfpu.abs.word_next : isa_llk.IncRwc.word sfpu.NEXT_VECTOR ⦃ w => w = 0x38008000#u32 ⦄ := by
  unfold isa_llk.IncRwc.word isa_llk.op
  simp [global_simps]
  step*

theorem sfpu.dst_load_0_0 :
    sfpu.dst_load 0#u32 0#u32 ⦃ i => i = { lreg := 0#u32, format := .SrcB, addr_mod := 7#u32, dst_addr := 0#u32 } ⦄ := by
  unfold sfpu.dst_load
  simp [global_simps]
  step*

theorem sfpu.dst_store_0_0 :
    sfpu.dst_store 0#u32 0#u32 ⦃ i => i = { lreg := 0#u32, format := .SrcB, addr_mod := 7#u32, dst_addr := 0#u32 } ⦄ := by
  unfold sfpu.dst_store
  simp [global_simps]
  step*

/-! ## One vector -/

/-- What abs issues for one vector: SFPLOAD, SFPABS, SFPSTORE, INCRWC. -/
def sfpu.abs.vector : List U32 := [0x7000e000#u32, 0x7d000001#u32, 0x7200e000#u32, 0x38008000#u32]

/-- One turn of the loop over the vectors: past the end it leaves the thread as it is, else it issues one vector's
    words and moves on by one. -/
theorem sfpu.abs.calculate_loop0.body.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.abs.calculate_loop0.body iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' sfpu.abs.vector ⦄ := by
  unfold sfpu.abs.calculate_loop0.body
  step as ⟨o, iter1, h1, h2⟩
  split
  · simp_all
  · have hlt : iter.start.val < iter.end.val := by
      by_contra h
      simp [h] at h1
    simp only [hlt, ite_true] at h1
    step with sfpu.dst_load_0_0 as ⟨sl, hsl⟩
    step with hw.push.spec isa.SfpLoad.Insts.ProbeHwInstruction thread sl 0x7000e000#u32
      (by subst hsl; simpa [isa.SfpLoad.Insts.ProbeHwInstruction.word] using sfpu.abs.word_load) as ⟨t1, ht1⟩
    step with hw.push.spec isa_llk.SfpAbs.Insts.ProbeHwInstruction t1 _ 0x7d000001#u32
      (by simpa [isa_llk.SfpAbs.Insts.ProbeHwInstruction.word] using sfpu.abs.word_abs) as ⟨t2, ht2⟩
    step with sfpu.dst_store_0_0 as ⟨ss, hss⟩
    step with hw.push.spec isa.SfpStore.Insts.ProbeHwInstruction t2 ss 0x7200e000#u32
      (by subst hss; simpa [isa.SfpStore.Insts.ProbeHwInstruction.word] using sfpu.abs.word_store) as ⟨t3, ht3⟩
    step with hw.push.spec isa_llk.IncRwc.Insts.ProbeHwInstruction t3 _ 0x38008000#u32
      (by simpa [isa_llk.IncRwc.Insts.ProbeHwInstruction.word] using sfpu.abs.word_next) as ⟨t4, ht4⟩
    exact ⟨hlt, h1.2, h2, ((ht1.trans ht2).trans ht3).trans ht4⟩

/-! ## The whole-tile BF16 form: one pair of vectors, proved by unfolding everything -/

/-- What the BF16 form issues for a pair of vectors. -/
def sfpu.abs.pair : List U32 :=
  [0x7000e000#u32, 0x7010e002#u32, 0x7d000001#u32, 0x7d000111#u32, 0x7200e000#u32, 0x7210e002#u32, 0x38010000#u32]

theorem sfpu.abs.calculate_bf16_tile_loop.body.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.abs.calculate_bf16_tile_loop.body iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' sfpu.abs.pair ⦄ := by
  unfold sfpu.abs.calculate_bf16_tile_loop.body
  step as ⟨o, iter1, h1, h2⟩
  split
  · simp_all
  · have hlt : iter.start.val < iter.end.val := by
      by_contra h
      simp [h] at h1
    simp only [hlt, ite_true] at h1
    simp only [hw.push, hw.raw.Tensix.insn, sfpu.dst_load, sfpu.dst_store,
      isa.SfpLoad.Insts.ProbeHwInstruction.word, isa.SfpLoad.word,
      isa.SfpStore.Insts.ProbeHwInstruction.word, isa.SfpStore.word,
      isa_llk.SfpAbs.Insts.ProbeHwInstruction.word, isa_llk.SfpAbs.word,
      isa_llk.IncRwc.Insts.ProbeHwInstruction.word, isa_llk.IncRwc.word,
      isa.op, isa_llk.op]
    simp only [global_simps]
    step*
    all_goals first
      | word_arith
      | (refine ⟨hlt, h1.2, h2, ?_⟩
         simp only [Issues, hw.Thread.issued, sfpu.abs.pair, List.append_assoc, List.cons_append, List.nil_append,
           List.append_cancel_left_eq, List.cons.injEq, and_true]
         refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> word_arith)

/-! ## The kernel -/

/-- The loop over the vectors issues one vector's words for each. The kernel has the loop three times, once per way
    into it, with the same body. -/
theorem sfpu.abs.calculate_loop0.spec (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    sfpu.abs.calculate_loop0 iter thread
      ⦃ thread' => Issues thread thread' (repeated (iter.end.val - iter.start.val) sfpu.abs.vector) ⦄ := by
  unfold sfpu.abs.calculate_loop0
  exact range_loop_issues _ _ sfpu.abs.calculate_loop0.body.spec iter thread

theorem sfpu.abs.calculate_loop1.eq : sfpu.abs.calculate_loop1 = sfpu.abs.calculate_loop0 := rfl
theorem sfpu.abs.calculate_loop2.eq : sfpu.abs.calculate_loop2 = sfpu.abs.calculate_loop0 := rfl

theorem sfpu.abs.calculate_bf16_tile.spec (thread : hw.Thread) :
    sfpu.abs.calculate_bf16_tile thread ⦃ thread' => Issues thread thread' (repeated 16 sfpu.abs.pair) ⦄ := by
  unfold sfpu.abs.calculate_bf16_tile sfpu.abs.calculate_bf16_tile_loop
  exact range_loop_issues _ _ sfpu.abs.calculate_bf16_tile_loop.body.spec { start := 0#u32, «end» := 16#u32 } thread

/-- Whether the SrcB format is one the whole-tile BF16 form is for (abs.rs `bf16_dest`). -/
def sfpu.abs.bf16 (srcb_format : U32) : Bool :=
  srcb_format = 5#u32 ∨ srcb_format = 6#u32 ∨ srcb_format = 7#u32 ∨ srcb_format = 15#u32

theorem sfpu.abs.bf16_dest.spec (thread : hw.Thread) :
    sfpu.abs.bf16_dest thread ⦃ b => b = sfpu.abs.bf16 thread.srcb_format ⦄ := by
  unfold sfpu.abs.bf16_dest sfpu.abs.bf16
  split <;> simp_all
  · decide
  · decide
  · decide
  · decide
  · rename_i h5 h6 h7 h15
    have e5 : (5#32#uscalar : U32).val = 5 := by decide
    have e6 : (6#32#uscalar : U32).val = 6 := by decide
    have e7 : (7#32#uscalar : U32).val = 7 := by decide
    have e15 : (15#32#uscalar : U32).val = 15 := by decide
    rw [e5] at h5; rw [e6] at h6; rw [e7] at h7; rw [e15] at h15
    exact ⟨h5, h6, h7, h15⟩

/-- **abs.** For every thread, every number of vectors and either Dst width, the kernel does not fail, changes
    nothing of the thread but what it was issued, and issues exactly: the pair's seven words sixteen times for a
    whole tile of a 16-bit Dst read as BF16, else the vector's four words once per vector. -/
theorem sfpu.abs.calculate.spec (thread : hw.Thread) (iterations : U32) (is_fp32_dest_acc_en : Bool) :
    sfpu.abs.calculate thread iterations is_fp32_dest_acc_en ⦃ thread' =>
      Issues thread thread'
        (if !is_fp32_dest_acc_en ∧ iterations = 32#u32 ∧ sfpu.abs.bf16 thread.srcb_format
         then repeated 16 sfpu.abs.pair
         else repeated iterations.val sfpu.abs.vector) ⦄ := by
  unfold sfpu.abs.calculate
  rw [sfpu.abs.calculate_loop1.eq, sfpu.abs.calculate_loop2.eq]
  split
  · -- a 32-bit Dst
    apply WP.spec_mono (sfpu.abs.calculate_loop0.spec { start := 0#u32, «end» := iterations } thread)
    intro thread' h
    simp_all
  · split
    · -- a whole tile of a 16-bit Dst
      step with sfpu.abs.bf16_dest.spec as ⟨b, hb⟩
      split
      · apply WP.spec_mono (sfpu.abs.calculate_bf16_tile.spec thread)
        intro thread' h
        simp_all
      · apply WP.spec_mono (sfpu.abs.calculate_loop0.spec { start := 0#u32, «end» := iterations } thread)
        intro thread' h
        simp_all
    · apply WP.spec_mono (sfpu.abs.calculate_loop0.spec { start := 0#u32, «end» := iterations } thread)
      intro thread' h
      simp_all

end probe
