#!/usr/bin/env bash
# Set up the CPU bake-off machine: Canonical Ubuntu 24.04 arm64 on Graviton (ADR 0007,
# run protocol step 2). The same runtimes as on the Pi (ADR 0001, "Engines on the Pi"),
# built from the same commits: whisper.cpp (whisper-cli, parakeet-cli) and antirez
# qwen-asr with OpenBLAS.
#
# Run on the instance from a checkout of this repository:
#   infra/aws/setup-arm.sh [ASR_DIR]          ASR_DIR defaults to ~/asr
#
# Safe to run again: finished steps are skipped. Everything is logged to ASR_DIR/setup.log.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=versions.env
. "$HERE/versions.env"
ASR=${1:-$HOME/asr}
mkdir -p "$ASR/models" "$ASR/versions"
exec > >(tee -a "$ASR/setup.log") 2>&1
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

step "system packages"
bash "$HERE/apt-wait.sh" || exit 1               # the boot-time automatic update may hold the lock
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential cmake git curl libopenblas-dev python3

step "whisper.cpp ${WHISPER_CPP_COMMIT:0:10} (CPU, as on the Pi)"
[ -d "$ASR/whisper.cpp/.git" ] || git clone -q "$WHISPER_CPP_REPO" "$ASR/whisper.cpp"
git -C "$ASR/whisper.cpp" fetch -q origin
git -C "$ASR/whisper.cpp" checkout -q "$WHISPER_CPP_COMMIT"
if [ ! -x "$ASR/whisper.cpp/build/bin/parakeet-cli" ]; then
  cmake -S "$ASR/whisper.cpp" -B "$ASR/whisper.cpp/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$ASR/whisper.cpp/build" -j "$(nproc)" --config Release
fi
test -x "$ASR/whisper.cpp/build/bin/whisper-cli"
test -x "$ASR/whisper.cpp/build/bin/parakeet-cli"

step "antirez qwen-asr ${QWEN_ASR_C_COMMIT:0:10} (make blas: OpenBLAS, as on the Pi)"
[ -d "$ASR/qwen-asr/.git" ] || git clone -q "$QWEN_ASR_C_REPO" "$ASR/qwen-asr"
git -C "$ASR/qwen-asr" fetch -q origin
git -C "$ASR/qwen-asr" checkout -q "$QWEN_ASR_C_COMMIT"
[ -x "$ASR/qwen-asr/qwen_asr" ] || make -C "$ASR/qwen-asr" blas -j "$(nproc)"
test -x "$ASR/qwen-asr/qwen_asr"

step "models (revisions from versions.env)"
fetch() { python3 "$HERE/hf_fetch.py" "$@"; }
fetch "$HF_WHISPER_GGML" "$HF_WHISPER_GGML_REV" "$ASR/models" ggml-base.en.bin ggml-small.en.bin ggml-large-v3-turbo.bin
fetch "$HF_PARAKEET_GGUF" "$HF_PARAKEET_GGUF_REV" "$ASR/models" ggml-parakeet-tdt-0.6b-v3-q8_0.bin
fetch "$HF_QWEN_SMALL" "$HF_QWEN_SMALL_REV" "$ASR/models/qwen3-asr-0.6b"
fetch "$HF_QWEN_LARGE" "$HF_QWEN_LARGE_REV" "$ASR/models/qwen3-asr-1.7b"
fetch "$HF_QWEN_P25" "$HF_QWEN_P25_REV" "$ASR/models/qwen3-asr-p25-0.6b"

step "versions (run protocol step 2)"
V="$ASR/versions"
{ lscpu | grep -E '^(Model name|CPU\(s\)|Architecture)'; gcc --version | head -1; } | tee "$V/cpu.txt"
{ echo "whisper.cpp $(git -C "$ASR/whisper.cpp" rev-parse HEAD)"
  echo "qwen-asr $(git -C "$ASR/qwen-asr" rev-parse HEAD)"; } | tee "$V/builds.txt"
echo "repo $(git -C "$REPO" rev-parse HEAD)" | tee "$V/repo.txt"
cp "$HERE/versions.env" "$V/versions.env"
curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token \
  | { read -r tok || true; for k in instance-type instance-id placement/availability-zone ami-id; do
        printf '%s %s\n' "$k" "$(curl -s -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$k")"; done; } \
  | tee "$V/instance.txt"
step "done"
