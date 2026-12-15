#!/usr/bin/env bash
# Add what training needs to a GPU machine that setup-gpu.sh has already set up (ADR 0013):
# sox for the audio preparation, Qwen's repository at the pinned commit for its fine-tuning
# script, and one Python environment for training, apart from the engines' environments.
#
#   infra/aws/setup-train.sh [ASR_DIR]          ASR_DIR defaults to ~/asr
#
# Safe to run again. Logged to ASR_DIR/setup.log. Ends by writing what it installed into
# ASR_DIR/versions/venv-train.txt, after checking that the environment runs cuDNN on the GPU and
# that the fine-tuning script is the one train_qwen.py wraps.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=versions.env
. "$HERE/versions.env"
ASR=${1:-$HOME/asr}
mkdir -p "$ASR/versions"
exec > >(tee -a "$ASR/setup.log") 2>&1
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) train: $*"; }
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

step "sox"
command -v sox >/dev/null || bash "$HERE/apt-wait.sh" || exit 1
command -v sox >/dev/null || { sudo apt-get update -q; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q sox; }

step "Qwen3-ASR ${QWEN3_ASR_COMMIT:0:10} (the fine-tuning script, as shipped)"
[ -d "$ASR/Qwen3-ASR/.git" ] || git clone -q "$QWEN3_ASR_REPO" "$ASR/Qwen3-ASR"
git -C "$ASR/Qwen3-ASR" fetch -q origin
git -C "$ASR/Qwen3-ASR" checkout -q "$QWEN3_ASR_COMMIT"
test -f "$ASR/Qwen3-ASR/finetuning/qwen3_asr_sft.py"
grep -q "^def patch_outer_forward(model):" "$ASR/Qwen3-ASR/finetuning/qwen3_asr_sft.py"

step "Python environment for training (qwen-asr $QWEN_ASR_VERSION, datasets, accelerate)"
[ -x "$ASR/venv-train/bin/python" ] || uv venv -q --python "$PYTHON_VERSION" "$ASR/venv-train"
uv pip install -q --python "$ASR/venv-train/bin/python" "qwen-asr==$QWEN_ASR_VERSION" datasets accelerate librosa

step "the environment imports its runtime and sees the GPU"
# Without the image's LD_LIBRARY_PATH, as for the engines (setup-gpu.sh): a convolution
# proves cuDNN loads; is_available() alone did not.
env -u LD_LIBRARY_PATH "$ASR/venv-train/bin/python" -c "
import torch, datasets, accelerate, transformers, qwen_asr
assert torch.cuda.is_available(), 'no GPU'
y = torch.nn.functional.conv2d(torch.randn(1, 1, 32, 32, device='cuda'), torch.randn(4, 1, 3, 3, device='cuda'))
print('train  torch', torch.__version__, 'cudnn', torch.backends.cudnn.version(), 'conv2d', tuple(y.shape),
      'transformers', transformers.__version__, 'datasets', datasets.__version__, 'accelerate', accelerate.__version__)"

step "versions"
uv pip freeze --python "$ASR/venv-train/bin/python" > "$ASR/versions/venv-train.txt"
echo "Qwen3-ASR $(git -C "$ASR/Qwen3-ASR" rev-parse HEAD)" | tee -a "$ASR/versions/builds.txt"
step "done"
