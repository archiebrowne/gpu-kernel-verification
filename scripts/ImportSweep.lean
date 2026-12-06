import KernelValidation.FxImport

/-!
# KernelBenchIR import sweep

Runs every `KernelBenchIR/level<n>/*.fxir.json` artifact through the same
kv.fxir.v1 → `NN.IR.Graph` translation that `#import_fx_graph` performs
(`KernelValidation.FxIR.translate`, including TorchLean's `checkWellFormed`
and `checkShapes`), catching errors per file instead of aborting a build.

Writes a per-file report plus a per-level summary to
`KernelBenchIR/import_report.txt` and prints the summary to stdout. If a
KernelBench checkout is present next to this repo, each level's problem
count is included so the summary reads "captured X of N, Y translate".

Usage (from the repo root, after `lake build`):

    lake env lean --run scripts/ImportSweep.lean
-/

open Lean System KernelValidation.FxIR

/-- Numeric-prefix sort key so `9_...` comes before `19_...`. -/
private def numKey (s : String) : Nat :=
  ((s.takeWhile Char.isDigit).toNat?).getD 1000000

/-- Collapse digit runs to `#` so per-node errors group into one blocker line. -/
private def normalizeErr (e : String) : String := Id.run do
  let mut out := ""
  let mut inRun := false
  for c in (e.replace "\n" " ").toList do
    if c.isDigit then
      unless inRun do out := out.push '#'
      inRun := true
    else
      out := out.push c
      inRun := false
  return out

private def bump (h : Array (String × Nat)) (k : String) : Array (String × Nat) :=
  match h.findIdx? (·.1 == k) with
  | some i => h.modify i fun (k, n) => (k, n + 1)
  | none => h.push (k, 1)

def main : IO Unit := do
  let irRoot : FilePath := "KernelBenchIR"
  let kbRoot : FilePath := ".." / "KernelBench" / "KernelBench"
  unless (← irRoot.isDir) do
    throw <| IO.userError s!"{irRoot} not found; run scripts/analyze_kernelbench.py first"

  let levelDirs := (← irRoot.readDir).filter fun e => e.fileName.startsWith "level"
  let levelDirs := levelDirs.qsort fun a b => a.fileName < b.fileName

  let mut report : Array String := #[]
  let mut summary : Array String := #["== summary =="]
  let mut blockers : Array (String × Nat) := #[]

  for lvl in levelDirs do
    let files := (← lvl.path.readDir).filter fun e => e.fileName.endsWith ".fxir.json"
    let files := files.qsort fun a b =>
      numKey a.fileName < numKey b.fileName
        || (numKey a.fileName == numKey b.fileName && a.fileName < b.fileName)
    report := report.push s!"== {lvl.fileName} =="
    let mut ok := 0
    for f in files do
      let name := (f.fileName.dropEnd ".fxir.json".length).toString
      let outcome ← do
        match Json.parse (← IO.FS.readFile f.path) with
        | .error e => pure <| .error s!"not JSON: {e}"
        | .ok j => pure (translate j)
      match outcome with
      | .ok fg =>
          ok := ok + 1
          report := report.push s!"  {name}  ok  ({fg.graph.nodes.size} IR nodes)"
      | .error e =>
          blockers := bump blockers (normalizeErr e)
          report := report.push s!"  {name}  ERROR  {e.replace "\n" " "}"
    -- Total problems in this level, if the KernelBench checkout is available.
    let kbLevel := kbRoot / lvl.fileName
    let total? ← do
      if ← kbLevel.isDir then
        pure <| some ((← kbLevel.readDir).filter fun e => e.fileName.endsWith ".py").size
      else
        pure none
    let captured := match total? with
      | some n => s!"{files.size} of {n} problems have IR"
      | none => s!"{files.size} IR artifacts"
    summary := summary.push s!"{lvl.fileName}: {captured}, {ok} translate to NN.IR"

  let blockerLines := (blockers.qsort fun a b => a.2 > b.2).map
    fun (msg, n) => s!"  {n}x  {msg}"
  let out := String.intercalate "\n" <|
    (report ++ summary ++ #["", "== blockers (digits collapsed to #) =="]
      ++ blockerLines).toList
  IO.FS.writeFile (irRoot / "import_report.txt") (out ++ "\n")
  IO.println (String.intercalate "\n" summary.toList)
  IO.println s!"full report: {irRoot / "import_report.txt"}"
