#!/bin/bash
# Install the Flang that setup.py compiles the Fortran with for WebAssembly, on x86_64 Linux
#
#   tools/install_wasm_flang.sh DIR     puts the compiler at DIR/env/bin/flang
#
# Flang as LLVM and conda-forge release it has no wasm32 target; emscripten-forge patches
# one in. Everything is pinned: _wasm/flang_runtime.c relies on what this version writes.
set -euo pipefail

DIR=$(realpath -m "${1:?usage: $0 DIR}")
MAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
MAMBA_SHA256=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d

mkdir -p "$DIR"
curl -fsSL --retry 5 --retry-all-errors -o "$DIR/micromamba" "$MAMBA_URL"
echo "$MAMBA_SHA256  $DIR/micromamba" | sha256sum --check --quiet
chmod +x "$DIR/micromamba"
MAMBA_ROOT_PREFIX="$DIR/root" "$DIR/micromamba" create --yes --quiet --no-rc \
    --prefix "$DIR/env" --override-channels \
    --channel https://repo.prefix.dev/emscripten-forge-4x --channel conda-forge \
    flang_emscripten-wasm32=22.1.6=h90af20b_0 libllvm22=22.1.8 libclang-cpp22.1=22.1.8
"$DIR/env/bin/flang" --version
