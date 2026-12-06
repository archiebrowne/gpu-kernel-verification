#!/usr/bin/env bash
# setup-environment.sh -- provision the campaign toolchain on Ubuntu / WSL.
#
# Idempotent: safe to re-run; each step is skipped when already satisfied.
# Installs/verifies:
#   1. clang-17            CUDA front end for the translator (KERNELEQ_CLANG)
#   2. JDK 17+ and VerCors 2.4.0, with a `vercors` wrapper on PATH
#   3. the repo Python venv (.venv) with torch (CPU), numpy, matplotlib
#   4. elan/lake (Lean toolchain) -- verified, not installed
#   5. opencode CLI -- verified, not installed
#
# apt steps use sudo and will prompt; everything else is user-local.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$HOME/tools"
BIN="$HOME/.local/bin"
VERCORS_VERSION="2.4.0"
VERCORS_URL="https://github.com/utwente-fmt/vercors/releases/download/v${VERCORS_VERSION}/vercors-${VERCORS_VERSION}-unix.tar.xz"
mkdir -p "$TOOLS" "$BIN"

step() { printf '\n== %s\n' "$*"; }

# ---- 1. clang 17 --------------------------------------------------------------
step "clang-17 (translator front end)"
if command -v clang++-17 >/dev/null 2>&1; then
  echo "   ok: $(clang++-17 --version | head -1)"
else
  echo "   installing clang-17 via apt (sudo)..."
  sudo apt-get update -qq
  sudo apt-get install -y clang-17 || {
    echo "   clang-17 not in the default repos; using apt.llvm.org:"
    wget -qO- https://apt.llvm.org/llvm.sh | sudo bash -s -- 17
  }
  command -v clang++-17 >/dev/null || { echo "FATAL: clang-17 install failed"; exit 1; }
fi

# ---- 2. JDK + VerCors -----------------------------------------------------------
step "JDK 17+ (VerCors runtime)"
JAVA_OK=false
if command -v java >/dev/null 2>&1; then
  JV=$(java -version 2>&1 | sed -n 's/.*version "\([0-9]*\).*/\1/p' | head -1)
  [ "${JV:-0}" -ge 17 ] && JAVA_OK=true
fi
if $JAVA_OK; then
  echo "   ok: $(java -version 2>&1 | head -1)"
else
  echo "   installing openjdk-21-jre-headless via apt (sudo)..."
  sudo apt-get update -qq
  sudo apt-get install -y openjdk-21-jre-headless
fi

step "VerCors ${VERCORS_VERSION}"
if [ ! -x "$TOOLS/vercors-${VERCORS_VERSION}/vercors" ]; then
  echo "   downloading $(basename "$VERCORS_URL") (~170 MB)..."
  sudo apt-get install -y xz-utils >/dev/null 2>&1 || true
  mkdir -p "$TOOLS/vercors-${VERCORS_VERSION}"
  curl -fsSL "$VERCORS_URL" | tar -xJ -C "$TOOLS/vercors-${VERCORS_VERSION}"
fi
cat > "$BIN/vercors" <<EOF
#!/usr/bin/env bash
# VerCors ${VERCORS_VERSION} wrapper (installed by scripts/setup-environment.sh)
exec "\$HOME/tools/vercors-${VERCORS_VERSION}/vercors" "\$@"
EOF
chmod +x "$BIN/vercors"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "   NOTE: add 'export PATH=\"\$HOME/.local/bin:\$PATH\"' to your shell rc";;
esac
"$BIN/vercors" --version || { echo "FATAL: vercors wrapper failed"; exit 1; }

# ---- 3. Python venv --------------------------------------------------------------
step "Python venv (.venv: torch CPU, numpy, matplotlib)"
if [ ! -x "$REPO_ROOT/.venv/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    (cd "$REPO_ROOT" && uv venv .venv --python 3.12)
    uv pip install --python "$REPO_ROOT/.venv/bin/python" \
      torch numpy matplotlib --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple
  else
    python3 -m venv "$REPO_ROOT/.venv"
    "$REPO_ROOT/.venv/bin/pip" install --quiet \
      torch numpy matplotlib --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple
  fi
fi
"$REPO_ROOT/.venv/bin/python" - <<'PY'
import torch, numpy, matplotlib
print(f"   ok: torch {torch.__version__}, numpy {numpy.__version__}, "
      f"matplotlib {matplotlib.__version__}")
PY

# ---- 4. Lean toolchain --------------------------------------------------------------
step "Lean (elan/lake)"
if [ -x "$HOME/.elan/bin/lake" ] || command -v lake >/dev/null 2>&1; then
  echo "   ok: $("${HOME}/.elan/bin/lake" --version 2>/dev/null || lake --version)"
  echo "   (first build: cd $REPO_ROOT && lake build -- this takes a while)"
else
  echo "   MISSING: install elan first:"
  echo "     curl https://elan.lean-lang.org/elan-init.sh -sSf | sh"
fi

# ---- 5. opencode --------------------------------------------------------------------
step "opencode CLI"
if command -v opencode >/dev/null 2>&1; then
  echo "   ok: opencode $(opencode --version 2>/dev/null | tail -1)"
else
  echo "   MISSING: install from https://opencode.ai (needed only for real"
  echo "   model rounds; tests use --mock-generator and run without it)"
fi

step "summary"
echo "   KERNELEQ_CLANG=clang++-17 is auto-detected by scripts/campaign-env.sh"
echo "   Next: bash tests/run-tests.sh   (verifies the pipeline end to end)"
