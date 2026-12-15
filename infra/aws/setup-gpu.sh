#!/usr/bin/env bash
# Set up a GPU bake-off machine: the Deep Learning Base OSS Nvidia Driver GPU AMI
# (Ubuntu 24.04), which brings the NVIDIA driver and CUDA (ADR 0007, run protocol step 2).
#
# Run on the instance from a checkout of this repository:
#   infra/aws/setup-gpu.sh [ASR_DIR]          ASR_DIR defaults to ~/asr
#
# Builds whisper.cpp with CUDA (whisper-server), downloads every model at the revision
# pinned in versions.env, makes one Python environment for NeMo and one for qwen-asr, checks
# that each sees the GPU, and ends by writing versions into ASR_DIR/versions/. Safe to run
# again: finished steps are skipped. Everything is logged to ASR_DIR/setup.log.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=versions.env
. "$HERE/versions.env"
ASR=${1:-$HOME/asr}
mkdir -p "$ASR/models" "$ASR/versions"
exec > >(tee -a "$ASR/setup.log") 2>&1
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

step "system packages"
bash "$HERE/apt-wait.sh" || exit 1               # the boot-time automatic update may hold the lock
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential cmake git curl ffmpeg libsndfile1

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

step "whisper.cpp ${WHISPER_CPP_COMMIT:0:10} with CUDA (T4 = sm_75, L4 = sm_89)"
[ -d "$ASR/whisper.cpp/.git" ] || git clone -q "$WHISPER_CPP_REPO" "$ASR/whisper.cpp"
git -C "$ASR/whisper.cpp" fetch -q origin
git -C "$ASR/whisper.cpp" checkout -q "$WHISPER_CPP_COMMIT"
if [ ! -x "$ASR/whisper.cpp/build/bin/whisper-server" ]; then
  cmake -S "$ASR/whisper.cpp" -B "$ASR/whisper.cpp/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=1 -DCMAKE_CUDA_ARCHITECTURES="75;89"
  cmake --build "$ASR/whisper.cpp/build" -j "$(nproc)" --config Release
fi
test -x "$ASR/whisper.cpp/build/bin/whisper-server"

step "models (revisions from versions.env)"
fetch() { python3 "$HERE/hf_fetch.py" "$@"; }
fetch "$HF_WHISPER_GGML" "$HF_WHISPER_GGML_REV" "$ASR/models" ggml-base.en.bin ggml-small.en.bin ggml-large-v3-turbo.bin
fetch "$HF_PARAKEET_NEMO" "$HF_PARAKEET_NEMO_REV" "$ASR/models" parakeet-tdt-0.6b-v3.nemo
fetch "$HF_QWEN_SMALL" "$HF_QWEN_SMALL_REV" "$ASR/models/qwen3-asr-0.6b"
fetch "$HF_QWEN_LARGE" "$HF_QWEN_LARGE_REV" "$ASR/models/qwen3-asr-1.7b"
fetch "$HF_QWEN_P25" "$HF_QWEN_P25_REV" "$ASR/models/qwen3-asr-p25-0.6b"

venv() {  # venv NAME PACKAGE...
  local dir="$ASR/venv-$1"; shift
  [ -x "$dir/bin/python" ] || uv venv -q --python "$PYTHON_VERSION" "$dir"
  uv pip install -q --python "$dir/bin/python" "$@"
}
step "Python environment for NeMo $NEMO_TOOLKIT_VERSION"
venv nemo "nemo_toolkit[asr]==$NEMO_TOOLKIT_VERSION" librosa
step "Python environment for qwen-asr $QWEN_ASR_VERSION"
venv qwen "qwen-asr==$QWEN_ASR_VERSION" librosa

gpucheck() {  # gpucheck VENV MODULE
  # In the servers' environment (engines-gpu.json): without the image's LD_LIBRARY_PATH, whose
  # CUDA breaks PyTorch's own cuDNN. A convolution proves cuDNN loads; is_available() alone did not.
  env -u LD_LIBRARY_PATH "$ASR/venv-$1/bin/python" -c "
import torch, $2
assert torch.cuda.is_available(), 'no GPU'
y = torch.nn.functional.conv2d(torch.randn(1, 1, 32, 32, device='cuda'), torch.randn(4, 1, 3, 3, device='cuda'))
print('$1  torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'conv2d', tuple(y.shape))"
}
step "each environment imports its runtime, sees the GPU and runs cuDNN"
gpucheck nemo nemo.collections.asr
gpucheck qwen qwen_asr

step "versions (run protocol step 2)"
V="$ASR/versions"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$V/gpu.csv"
(nvcc --version 2>/dev/null || echo "nvcc not on PATH") | tail -2 | tee "$V/cuda.txt"
uv pip freeze --python "$ASR/venv-nemo/bin/python" > "$V/venv-nemo.txt"
uv pip freeze --python "$ASR/venv-qwen/bin/python" > "$V/venv-qwen.txt"
echo "whisper.cpp $(git -C "$ASR/whisper.cpp" rev-parse HEAD)" | tee "$V/builds.txt"
echo "repo $(git -C "$REPO" rev-parse HEAD)" | tee "$V/repo.txt"
cp "$HERE/versions.env" "$V/versions.env"
curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token \
  | { read -r tok || true; for k in instance-type instance-id placement/availability-zone ami-id; do
        printf '%s %s\n' "$k" "$(curl -s -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$k")"; done; } \
  | tee "$V/instance.txt"
step "done"
