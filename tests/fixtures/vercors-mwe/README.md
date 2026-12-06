# VerCors 2.4.0 MWE: `\pointer_length` inside a permission quantifier range

Repro (pinned binary VerCors 2.4.0, commit 8096f5b):

    vercors ptrlen_crash_full.cu   # crashes deterministically:
                                   #   BlameUnreachable: "An error condition was
                                   #   reached, which should be statically
                                   #   unreachable. schematic."
                                   # (observed 12+ consecutive crashes, incl.
                                   #  3-retry batches)
    vercors ptrlen_minimal.cu      # minimal shape: flips between the crash and
                                   #  a spurious "insufficient permission" FAIL
                                   #  across identical runs
    vercors ptrlen_ok.cu           # differs from ptrlen_minimal.cu ONLY in the
                                   #  quantifier range (`j < n` instead of
                                   #  `j < \pointer_length(A)`): PASSES
    vercors guard_forall_crash.cu  # second crash family: `==>` into a
                                   #  quantified resource (see below)
    vercors strided_ok.cu          # passing reference: guarded 1D perm at a
                                   #  strided literal location (2/2)
    vercors grid2d_fail.cu         # minimal 2D-thread-space contract: fails
                                   #  the exhale every roll (parPre/post/perm)

The trigger is `(\forall* int j; 0 <= j && j < \pointer_length(A); Perm(A[j], read));`
— using `\pointer_length` in the RANGE of a quantified permission. The same
expression in a plain comparison context is fine.

## Second member of the same crash family

`guard ==> (\forall* … Perm(…))` — an implication whose right-hand side is a
quantified resource in a kernel `context` — dies with the same
`BlameUnreachable … schematic` panic (2/2 observed):

    context \gtid < 128 ==> (\forall* int j; 0 <= j && j < 64; Perm(C[\gtid * 64 + j], 1\1));

Moving the guard into the quantifier range (`… && \gtid < 128;`) avoids the
crash but then fails verification nondeterministically (0/7:
parPreFailed/postFailed/perm on identical files).

## Related findings on the same binary (2026-09-02 isolation sweep)

- `kernelNotInjective` on `Perm(C[gid * N + j])` with SYMBOLIC `N` is the
  nonlinear injectivity obligation; with a LITERAL coefficient
  (`Perm(C[gid * 64 + j])`) it discharges.
- `ptrBlock` ("offset may be outside bounds") on a guarded perm is fixed by
  adding the flat bound as a guard conjunct (`… && gid1*64+gid0 < 128*64 ==>`).
- Guarded 1D single-cell perms at strided literal locations verify:
  `\gtid < 128 ==> Perm(C[\gtid * 64], 1\1)` passes (2/2).
- UNGUARDED `Perm(C[\gtid], 1\1)` (exact-cover launch, pinned num_groups)
  failed 2/2 in isolation here — but the SAME shape later passed inside a
  full matmul kernel (campaign 6_Matmul_with_large_K round-3, joint PASS,
  VerCors 11s): treat single-digit-roll verdicts on this binary as
  probabilistic, not structural. The decisive factor in that pass was
  keeping every in-loop index AFFINE in the loop counter (hoist `i/N`,
  `i%N`, `r*K` into pre-loop locals with literal linear bounds as
  loop_invariants); computing `(i/N)*K+k` inline in the loop = 600s timeout.
- NO 2D-thread-space contract verifies (0/7 across guarded, strengthened-guard,
  and unguarded exact-cover forms), even after fixing injectivity and bounds —
  the same shapes pass as 1D.
- Viper trigger markers `{: … :}` on the perm location send Silicon into
  10-minute timeouts.
