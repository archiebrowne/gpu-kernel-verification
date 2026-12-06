/-
  Per-problem helper lemma library (module `KernelValidationHelpers`).

  RESET by the campaign controller at the start of every problem; the round
  contract files import this module, so lemmas proved here are available to
  the proof region. The prover agent may APPEND fully proved lemmas during a
  problem. Deterministically audited every round (proof-subversion constructs
  and non-whitelisted imports reject the round; see the prover agent brief
  for the exact lists), and a library that fails its audit or build is
  reverted to the last good version. Archived with the problem logs.
-/
import Velvet.Std
import KernelValidation.Intrinsics
import KernelValidationSpecs.Level1.S2_Standard_matrix_multiplication_

-- Problem: level 1 / 2_Standard_matrix_multiplication_
-- Helper lemmas may be added below this line.
