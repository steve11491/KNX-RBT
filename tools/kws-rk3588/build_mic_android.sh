#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOOLCHAIN="$TASK_ROOT/runtime/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64"
"$TOOLCHAIN/bin/clang" --target=aarch64-linux-android24 \
  --sysroot="$TOOLCHAIN/sysroot" -O2 -std=c11 -Wall -Wextra \
  -I"$TASK_ROOT/runtime" "$TASK_ROOT/knx_kws_mic.c" \
  -L"$TASK_ROOT/runtime/bundle/lib" -lsherpa-onnx-c-api \
  -L"$TASK_ROOT/runtime" -ltinyalsa -lm \
  -Wl,-rpath,'$ORIGIN/../lib' -Wl,--build-id=sha1 \
  -o "$TASK_ROOT/runtime/bundle/bin/knx-kws-mic"
file "$TASK_ROOT/runtime/bundle/bin/knx-kws-mic"
