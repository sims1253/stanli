#!/usr/bin/env bash
# Fetch pinned dependencies into deps/. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

MATH_SHA=8f326d14599d3030c626c46532d8e8534c1cdbec
STAN_SHA=c96d04115d35cb04f42e45c5a69a82f9704798f1

fetch() { # name url sha sparse-paths...
  local name=$1 url=$2 sha=$3
  shift 3
  if [ ! -d "$name/.git" ]; then
    git clone --filter=blob:none --no-checkout "$url" "$name"
    git -C "$name" sparse-checkout init --cone
  fi
  git -C "$name" sparse-checkout set "$@"
  git -C "$name" fetch -q origin "$sha"
  git -C "$name" checkout -q "$sha"
}

fetch math https://github.com/stan-dev/math.git "$MATH_SHA" stan lib
fetch stan https://github.com/stan-dev/stan.git "$STAN_SHA" src/stan

# fortk F-10: carry the Phase-2a base_nuts scratch-hoist patch (apin
# patches/stan-2a2-scratch-hoist-PLAN.md, adapted to c96d0411) on top of
# the pinned stan SHA; fortk F-17 adds the endpoint-carry patch (C.1).
# git apply is atomic (all-or-nothing), and the reverse-check branch
# makes re-running safe. deps/stan can be symlinked into several
# worktrees (and the symlink makes repo-relative paths lie), so the
# patches are located from this script's own directory and applied in
# sorted order -- 0002's context assumes 0001 is already in.
for STAN_PATCH in "$PWD"/../patches/deps-stan/*.patch; do
  [ -f "$STAN_PATCH" ] || continue
  if git -C stan apply --check --reverse "$STAN_PATCH" 2>/dev/null; then
    echo "deps/stan: $(basename "$STAN_PATCH") already applied"
  else
    git -C stan apply "$STAN_PATCH"
    echo "deps/stan: applied $(basename "$STAN_PATCH")"
  fi
done

# stanc3 release binary (pinned nightly, stanc3 ac69570). Per-OS asset name.
STANC_ASSET=mac-arm64-stanc
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) STANC_ASSET=mac-arm64-stanc ;;
  Darwin-x86_64) STANC_ASSET=mac-stanc ;;
  Linux-aarch64) STANC_ASSET=linux-arm64-stanc ;;
  Linux-x86_64) STANC_ASSET=linux-stanc ;;
  MINGW*|MSYS*|CYGWIN*) STANC_ASSET=windows-stanc ;;
esac
mkdir -p stanc3
if [ ! -x stanc3/stanc ]; then
  curl -sL -o stanc3/stanc \
    "https://github.com/stan-dev/stanc3/releases/download/nightly/$STANC_ASSET"
  chmod +x stanc3/stanc
fi
./stanc3/stanc --version

echo "deps ready: math@$MATH_SHA stan@$STAN_SHA"
