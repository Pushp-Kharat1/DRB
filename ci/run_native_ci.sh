#!/usr/bin/env bash
set -euo pipefail
toolchain="${1:?expected pinned Rust version}"
case "$toolchain" in
    1.85.0|1.101.0) ;;
    *) echo 'Unqualified compiler requested' >&2; exit 2 ;;
esac
export PYO3_PYTHON="${PYO3_PYTHON:-python}"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
libdir="$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out="$(mktemp -d "${RUNNER_TEMP:-/tmp}/drb-ordinary-native.XXXXXX")"
trap 'rm -rf -- "$out"' EXIT
cargo +"$toolchain" rustc --release --locked --lib -- --test --cfg test -L "native=$libdir" -l dylib=python3.12 -o "$out/pkboost_tests"
mapfile -t executables < <(find "$out" -maxdepth 1 -name 'pkboost_tests*' -type f -executable)
test "${#executables[@]}" -eq 1
python ci/run_native_ordinary.py "${executables[0]}"
