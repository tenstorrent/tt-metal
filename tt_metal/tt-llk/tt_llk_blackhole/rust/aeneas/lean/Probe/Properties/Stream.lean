-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

/- What the statements about a kernel are written with: the words a thread was issued, and the two facts every
   kernel's proof rests on: what `push` adds, and what a `for _ in a..b` loop adds when each turn adds the same words. -/
import Aeneas
import Probe.Code.Funs
open Aeneas Aeneas.Std Result ControlFlow
namespace probe

/-- The instruction words a thread was issued, oldest first. -/
abbrev hw.Thread.issued (thread : hw.Thread) : List U32 := thread.tensix.issued

/-- `thread'` is `thread` after it was issued `words` and nothing else changed. -/
def Issues (thread thread' : hw.Thread) (words : List U32) : Prop :=
  thread'.issued = thread.issued ++ words ∧ thread'.srcb_format = thread.srcb_format

theorem Issues.nil (thread : hw.Thread) : Issues thread thread [] := by simp [Issues]

theorem Issues.trans {a b c : hw.Thread} {v w : List U32} (h1 : Issues a b v) (h2 : Issues b c w) :
    Issues a c (v ++ w) := by
  simp_all [Issues]

/-- `push` issues the instruction's word, if the instruction has one: a field that does not fit has none. -/
theorem hw.push.spec {T : Type} (inst : hw.Instruction T) (thread : hw.Thread) (instruction : T) (word : U32)
    (h : inst.word instruction ⦃ w => w = word ⦄) :
    hw.push inst thread instruction ⦃ thread' => Issues thread thread' [word] ⦄ := by
  unfold hw.push hw.raw.Tensix.insn
  step*
  simp_all [Issues]

/-- A list repeated: what a loop issues when every turn issues the same words. -/
def repeated (count : Nat) (words : List U32) : List U32 := (List.replicate count words).flatten

theorem repeated_succ (count : Nat) (words : List U32) :
    repeated (count + 1) words = repeated count words ++ words := by
  simp [repeated, List.replicate_succ']

/-- A `for _ in a..b` loop over a thread whose every turn issues the same `words`: it ends, and has issued them
    `b - a` times (none when `b ≤ a`). `hbody` is the statement about one turn. -/
theorem range_loop_issues
    (body : core.ops.range.Range U32 → hw.Thread →
      Result (ControlFlow (core.ops.range.Range U32 × hw.Thread) hw.Thread))
    (words : List U32)
    (hbody : ∀ iter thread, body iter thread ⦃ r =>
      match r with
      | done thread' => ¬ iter.start.val < iter.end.val ∧ thread' = thread
      | cont (iter', thread') =>
        iter.start.val < iter.end.val ∧ iter'.start.val = iter.start.val + 1 ∧ iter'.end = iter.end ∧
        Issues thread thread' words ⦄)
    (iter : core.ops.range.Range U32) (thread : hw.Thread) :
    loop (fun (p : core.ops.range.Range U32 × hw.Thread) => body p.1 p.2) (iter, thread)
      ⦃ thread' => Issues thread thread' (repeated (iter.end.val - iter.start.val) words) ⦄ := by
  apply loop.spec_decr_nat
    (measure := fun p => p.1.end.val - p.1.start.val)
    (inv := fun p => ∃ k, k ≤ iter.end.val - iter.start.val ∧ p.1.start.val = iter.start.val + k ∧
      p.1.end = iter.end ∧ Issues thread p.2 (repeated k words))
  · rintro ⟨it, th⟩ ⟨k, hk, hstart, hend, hissued⟩
    apply WP.spec_mono (hbody it th)
    intro r hr
    cases r with
    | done th' =>
      obtain ⟨hnot, rfl⟩ := hr
      have : k = iter.end.val - iter.start.val := by
        simp only at hstart hend
        rw [hend] at hnot
        omega
      subst this
      exact hissued
    | cont p =>
      obtain ⟨it', th'⟩ := p
      obtain ⟨hlt, hnext, hend', hstep⟩ := hr
      simp only at hstart hend hnext hend' ⊢
      refine ⟨⟨k + 1, ?_, ?_, ?_, ?_⟩, ?_⟩
      · rw [hend] at hlt; omega
      · omega
      · rw [hend', hend]
      · rw [repeated_succ]; exact hissued.trans hstep
      · rw [hend', hend] at *; omega
  · exact ⟨0, by omega, by simp, rfl, by simpa [repeated] using Issues.nil thread⟩

end probe
