import Loom.MonadAlgebras.Defs
universe u v w

instance : MAlgOrdered Id Prop where
  μ := id
  μ_ord_pure := by simp [pure]
  μ_ord_bind := by solve_by_elim

instance : MAlgDet Id Prop where
  demonic := by
    intros α c p q;
    simp [MAlg.lift, MAlg.μ, MAlgOrdered.μ]
    solve_by_elim
  angelic := by
    intros α c p q;
    simp [MAlg.lift, MAlg.μ, MAlgOrdered.μ]
    solve_by_elim

inductive DivM (α : Type u) where
  | res (x : α)
  | div

def DivM.run {α : Type u} [Inhabited α] : DivM α -> α
  | DivM.res x => x
  | DivM.div => default

instance : Monad DivM where
  pure := DivM.res
  bind := fun x y => match x with
    | DivM.res x => y x
    | DivM.div => DivM.div

class CCPOBot (m : Type u -> Type v)  where
  compBot {α} : m α

class CCPOBotLawful (m : Type u -> Type v) [∀ α, Lean.Order.CCPO (m α)] [CCPOBot m] where
  prop {α} : CCPOBot.compBot (m := m) (α := α) = Lean.Order.bot

instance : LawfulMonad DivM := by
  refine LawfulMonad.mk' _ ?_ ?_ ?_
  · intro α x; cases x <;> rfl
  · intro α β x f; rfl
  · intro α β γ x f g; cases x <;> rfl

-- 4.33: `CCPO` carries only the `has_csup : ... → Exists ...` Prop (csup is derived
-- via choice at use sites), so this instance is now computable; the 4.24
-- `noncomputable` marker would make every extracted program uncompilable.
instance : Lean.Order.CCPO (DivM α) := inferInstanceAs (Lean.Order.CCPO (Lean.Order.FlatOrder .div))
instance : CCPOBot DivM where
  compBot := .div

instance : CCPOBotLawful DivM where
  prop := by
    intro α
    -- 4.33: `csup` is `Classical.choose` of `has_csup`, so it no longer computes;
    -- characterise `bot` by antisymmetry instead (`div` is below everything).
    apply Lean.Order.PartialOrder.rel_antisymm
    · exact Lean.Order.FlatOrder.rel.bot
    · exact Lean.Order.bot_le _

instance : Lean.Order.MonoBind DivM where
  bind_mono_left := by
    rintro _ _ (_|_) _ _ (_|_) <;> solve_by_elim
  bind_mono_right := by
    rintro _ _ (_|_) <;> solve_by_elim

namespace PartialCorrectness


scoped instance : MAlgOrdered DivM Prop where
  μ := fun x => match x with
    | .res x => x
    | .div => ⊤
  μ_ord_pure := by intro l; rfl
  μ_ord_bind {α} f g := by
    rintro h (_|_) <;> simp [Bind.bind] <;> solve_by_elim

scoped instance : MAlgDet DivM Prop where
  demonic := by
    rintro _ _ (_|_) <;> simp [MAlg.lift, MAlgOrdered.μ, Functor.map]
  angelic := by
    rintro _ _ (_|_) <;> simp [MAlg.lift, MAlgOrdered.μ, Functor.map]

instance : MAlgPartial DivM where
  csup_lift {α} {xc} post hchain := by
    have hb : Lean.Order.CCPO.csup hchain
            = Lean.Order.flat_csup (b := (DivM.div : DivM α)) (· ∈ xc) :=
      (Lean.Order.flat_csup_eq _ hchain).symm
    rw [hb]
    simp [Lean.Order.flat_csup]
    split_ifs with ch
    · intro h; apply h
      rcases Classical.choose_spec ch
      solve_by_elim
    · solve_by_elim

instance : NoFailure DivM where
  noFailure := by
    rintro _ (_|_) <;> simp [MAlg.lift, MAlgOrdered.μ, Functor.map]

/-- 4.33: instance projections no longer unfold under `simp`; expose them. -/
@[simp] lemma μ_res (p : Prop) : (MAlgOrdered.μ (DivM.res p) : Prop) = p := rfl
@[simp] lemma μ_div : (MAlgOrdered.μ (m := DivM) DivM.div : Prop) = ⊤ := rfl

end PartialCorrectness

namespace TotalCorrectness

scoped instance : MAlgOrdered DivM Prop where
  μ := fun x => match x with
    | .res x => ⌜x⌝
    | .div => ⊥
  μ_ord_pure := by intro l; show (⌜l⌝ : Prop) = l; simp [LE.pure]
  μ_ord_bind {α} f g := by
    rintro h (_|_) <;> simp [Bind.bind] <;> solve_by_elim

scoped instance : MAlgDet DivM Prop where
  angelic := by
    rintro _ _ (_|_) <;> simp [MAlg.lift, MAlgOrdered.μ, Functor.map, LE.pure]
  demonic := by
    rintro _ _ (_|_) <;> simp [MAlg.lift, MAlgOrdered.μ, Functor.map, LE.pure]

/-- 4.33: instance projections no longer unfold under `simp`; expose them. -/
@[simp] lemma μ_res (p : Prop) : (MAlgOrdered.μ (DivM.res p) : Prop) = ⌜p⌝ := rfl
@[simp] lemma μ_div : (MAlgOrdered.μ (m := DivM) DivM.div : Prop) = ⊥ := rfl

instance : MAlgTotal DivM where
  bot_lift := by
    rintro _ _; simp [MAlg.lift, MAlgOrdered.μ, Functor.map, LE.pure]
    rw [<-CCPOBotLawful.prop]
    -- 4.33: instance projections are no longer unfolded by `simp` here; `compBot`
    -- is `.div` definitionally, so both goals are `¬False`.
    all_goals exact not_false

end TotalCorrectness
