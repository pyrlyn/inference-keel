#!/usr/bin/env bash
# Generates .github/workflows/*.yml from this CUE package and github.com/pyrlyn/ci.
#   gen     (default) rewrite the YAML
#   check   fail when the YAML differs from the CUE
#   update  move to the newest commit of pyrlyn/ci main (or the given one), then rewrite the YAML
# The commit of pyrlyn/ci in use is in `revision`. This script is the same in every repository;
# the work is done by scripts/generate-project.sh of that commit.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
readonly repo="https://github.com/pyrlyn/ci.git"
readonly deps=".deps/pyrlyn-ci"
mode="${1:-gen}"

if [ "$mode" = update ]; then
  revision="${2:-$(git ls-remote "$repo" refs/heads/main | cut -f1)}"
  [[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit SHA: '$revision'" >&2; exit 1; }
  printf '%s\n' "$revision" > revision
  mode=gen
fi

revision="$(cat revision)"
if [ "$(git -C "$deps" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]; then
  rm -rf "$deps"
  git init -q "$deps"
  git -C "$deps" fetch -q --depth 1 "$repo" "$revision"
  git -C "$deps" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
exec bash "$deps/scripts/generate-project.sh" "$mode" "$PWD"
