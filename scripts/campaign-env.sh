#!/usr/bin/env bash
# campaign-env.sh -- shared environment resolution for the campaign scripts.
#
# Source this from import-kernel-in-lean.sh / validate-submission.sh / tests.
# Every external tool is resolved here, once, so the gates stay deterministic
# and the whole campaign can be re-pointed (different machine, different
# toolchain) by editing or overriding a single file.
#
# Overridable via environment:
#   KV_REPO_ROOT        repo root (default: git toplevel of this script's dir)
#   KV_LAKE             lake binary          (default: ~/.elan/bin/lake, else PATH)
#   KV_PYTHON           python for repo venv (default: $KV_REPO_ROOT/.venv/bin/python)
#   KV_VERCORS          vercors binary       (default: vercors on PATH)
#   KERNELEQ_CLANG      clang++ 17 for the CUDA front end (default: auto-detect
#                       clang++-17 on PATH; unset -> translator falls back to the
#                       pinned silkeh/clang:17 docker image)
#   KV_LEAN_TIMEOUT     seconds per `lake env lean` elaboration   (default 1800)
#   KV_VERCORS_TIMEOUT  seconds per VerCors run                   (default 600)
#   KV_VERCORS_ATTEMPTS attempts per submission, stop on PASS      (default 3)
#                       (VerCors 2.4.0 is nondeterministic; every attempt's
#                        verdict is recorded in the round JSON)
#   KV_LEAN_MEM_MAX     memory cap for Lean subprocesses, systemd-run units
#                       (default 6G; ignored where systemd-run is unavailable)

set -u

_this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export KV_REPO_ROOT="${KV_REPO_ROOT:-$(cd "$_this_dir/.." && pwd)}"

# --- Lean -------------------------------------------------------------------
if [ -z "${KV_LAKE:-}" ]; then
  if [ -x "$HOME/.elan/bin/lake" ]; then KV_LAKE="$HOME/.elan/bin/lake"
  else KV_LAKE="$(command -v lake || true)"; fi
fi
export KV_LAKE

# --- Python (repo venv: torch + fx analyzer) ---------------------------------
export KV_PYTHON="${KV_PYTHON:-$KV_REPO_ROOT/.venv/bin/python}"

# --- VerCors ------------------------------------------------------------------
export KV_VERCORS="${KV_VERCORS:-$(command -v vercors || true)}"

# --- clang 17 front end for the CUDA -> Lean translator -----------------------
# The translator (translator/clang_to_kernel.py) uses
# $KERNELEQ_CLANG when set and otherwise the pinned silkeh/clang:17 docker
# image. On Ubuntu/WSL `apt install clang-17` provides clang++-17 natively.
if [ -z "${KERNELEQ_CLANG:-}" ]; then
  for c in clang++-17 clang++-17.0; do
    if command -v "$c" >/dev/null 2>&1; then export KERNELEQ_CLANG="$c"; break; fi
  done
fi

export KV_TRANSLATOR="$KV_REPO_ROOT/translator/clang_to_velvet.py"
export KV_LEAN_TIMEOUT="${KV_LEAN_TIMEOUT:-1800}"
export KV_VERCORS_TIMEOUT="${KV_VERCORS_TIMEOUT:-600}"
export KV_LEAN_MEM_MAX="${KV_LEAN_MEM_MAX:-6G}"

# kv_run_lean FILE LOGFILE -> exit status of lean; output (stdout+stderr) to LOGFILE.
# Runs from the repo root (module + relative-path resolution). Applies the
# timeout, and a memory cap when systemd-run is available (Linux with systemd;
# harmless no-op elsewhere, e.g. macOS or systemd-less WSL).
kv_run_lean() {
  local file="$1" log="$2" rc
  local -a runner=()
  if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q true 2>/dev/null; then
    runner=(systemd-run --user --scope -q -p "MemoryMax=$KV_LEAN_MEM_MAX")
  fi
  ( cd "$KV_REPO_ROOT" && \
    "${runner[@]}" timeout "$KV_LEAN_TIMEOUT" "$KV_LAKE" env lean "$file" ) \
    >"$log" 2>&1
  rc=$?
  return $rc
}

# kv_count_lean_errors LOGFILE -> echoes the number of error lines.
# Counts the substring "error" (not "error:"): Lean 4.33 also emits
# "error(lean.someCode):" variants, and counting only "error:" once let a
# dirty receipt through (see vericodegen history).
kv_count_lean_errors() {
  grep -c "error" "$1" 2>/dev/null || true
}

# kv_abspath PATH -> echo the absolute form (the file need not exist yet).
# VerCors (and other launchers that cd internally) mis-resolve relative
# paths, so every gate absolutizes its path arguments up front.
kv_abspath() {
  case "$1" in
    /*) printf '%s\n' "$1";;
    *)  printf '%s/%s\n' "$(pwd)" "$1";;
  esac
}

# kv_have_clang -> 0 iff a usable CUDA front end exists: a KERNELEQ_CLANG
# binary, or a docker daemon that actually responds (a docker CLI with the
# daemon down must not count).
kv_have_clang() {
  if [ -n "${KERNELEQ_CLANG:-}" ] && command -v "$KERNELEQ_CLANG" >/dev/null 2>&1; then
    return 0
  fi
  command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1
}

# kv_require NAME VALUE -> die with a clear message if a tool is missing.
kv_require() {
  if [ -z "$2" ] || ! command -v "$2" >/dev/null 2>&1 && [ ! -x "$2" ]; then
    echo "FATAL: required tool '$1' not found (resolved: '${2:-}')." >&2
    echo "       Run scripts/setup-environment.sh or set the override env var." >&2
    exit 3
  fi
}
