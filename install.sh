#!/usr/bin/env bash
# Wakeword Studio installer: builds two Python environments next to this script.
#   .envs/train  TensorFlow + microWakeWord (training, features)
#   .envs/voice  PyTorch + Piper/Kokoro/OmniVoice + Whisper + the web UI
# Re-running it is safe (it upgrades in place).
#
#   ./install.sh                 detect the GPU (NVIDIA, AMD or none)
#   ./install.sh --gpu nvidia    force a GPU type: nvidia | amd | cpu
#   ./install.sh --rocm 6.4      AMD only: your ROCm version (default: read from /opt/rocm)
#   ./install.sh --cuda cu126    NVIDIA only: PyTorch CUDA build (default cu128; use cu126 for drivers older than 570)
#   ./install.sh --no-omnivoice  skip the voice-cloning engine (saves ~3 GB of downloads)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="$HERE/.envs"
PY=3.12
TF_VERSION=2.21.0
MWW_COMMIT=4665173cd35f1cff9a61e06fc427f124766c488e
AUDIO_METADATA="git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f"

GPU=auto; ROCM=""; CUDA=cu128; OMNIVOICE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --rocm) ROCM="$2"; shift 2 ;;
    --cuda) CUDA="$2"; shift 2 ;;
    --no-omnivoice) OMNIVOICE=0; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------- tools ----------
command -v git >/dev/null || die "git is needed (sudo apt install git / sudo dnf install git)"
command -v curl >/dev/null || die "curl is needed"
if ! command -v espeak-ng >/dev/null; then
  echo "Note: espeak-ng is not installed. Kokoro still works (it ships its own copy), but if you see"
  echo "      espeak errors install it: sudo apt install espeak-ng  /  sudo dnf install espeak-ng"
fi
if ! command -v uv >/dev/null; then
  if [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"
  else
    say "Installing uv (Python package manager) into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

# ---------- GPU detection ----------
if [ "$GPU" = auto ]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then GPU=nvidia
  elif [ -e /dev/kfd ] || [ -d /opt/rocm ]; then GPU=amd
  else GPU=cpu; fi
fi
case "$GPU" in nvidia|amd|cpu) ;; *) die "--gpu must be nvidia, amd or cpu" ;; esac
if [ "$GPU" = amd ] && [ -z "$ROCM" ]; then
  [ -f /opt/rocm/.info/version ] || die "AMD GPU: ROCm not found in /opt/rocm. Install ROCm first, or pass --rocm X.Y"
  ROCM="$(cut -d. -f1,2 /opt/rocm/.info/version)"
fi
say "GPU type: $GPU${ROCM:+ (ROCm $ROCM)}"

mkdir -p "$ENVS"

# ---------- training environment ----------
say "Training environment (TensorFlow + microWakeWord)"
uv venv -q --allow-existing --python "$PY" "$ENVS/train"
TPY="$ENVS/train/bin/python"
case "$GPU" in
  nvidia) uv pip install -q --python "$TPY" "tensorflow[and-cuda]==$TF_VERSION" ;;
  cpu)    uv pip install -q --python "$TPY" "tensorflow==$TF_VERSION" ;;
  amd)
    REPO="https://repo.radeon.com/rocm/manylinux/rocm-rel-$ROCM/"
    WHEEL="$(curl -fsSL "$REPO" | grep -o 'tensorflow_rocm-2\.[0-9]*\.[0-9]*-cp312-cp312-manylinux[^"<]*\.whl' \
             | grep -v -e dev -e selfbuilt | sort -uV | tail -1)" || true
    [ -n "$WHEEL" ] || die "No tensorflow-rocm wheel for Python 3.12 at $REPO (check your ROCm version with --rocm)"
    TFR="$(echo "$WHEEL" | cut -d- -f2)"
    case "$TFR" in 2.1[0-7].*) die "ROCm $ROCM only offers tensorflow-rocm $TFR; microWakeWord needs 2.18+. Use ROCm 6.4 or newer." ;; esac
    echo "Using tensorflow-rocm $TFR"
    uv pip install -q --python "$TPY" "tensorflow-rocm==$TFR" -f "$REPO" ;;
esac
# microWakeWord's own dependency list, minus tensorflow (so a ROCm build is never replaced)
uv pip install -q --python "$TPY" "numpy>=2.0" "datasets<4" "setuptools<81" audiomentations "$AUDIO_METADATA" \
  mmap_ninja pymicro-features pyyaml webrtcvad-wheels ai-edge-litert soundfile librosa scipy tqdm \
  huggingface_hub pyarrow tensorboard
# Editable install from a pinned clone: upstream's audio/ and layers/ folders have no __init__.py,
# so a normal (non-editable) install leaves them out.
MWW_DIR="$ENVS/microWakeWord"
[ -d "$MWW_DIR/.git" ] || git clone -q https://github.com/kahrendt/microWakeWord "$MWW_DIR"
git -C "$MWW_DIR" fetch -q origin
git -C "$MWW_DIR" checkout -q "$MWW_COMMIT"
uv pip uninstall -q --python "$TPY" microwakeword 2>/dev/null || true
uv pip install -q --python "$TPY" --no-deps -e "$MWW_DIR"
uv pip install -q --python "$TPY" --no-deps -e "$HERE"

# ---------- voice environment ----------
say "Voice environment (PyTorch, Piper, Kokoro, $([ "$OMNIVOICE" = 1 ] && echo "OmniVoice, ")Whisper, web UI)"
uv venv -q --allow-existing --python "$PY" "$ENVS/voice"
VPY="$ENVS/voice/bin/python"
case "$GPU" in
  nvidia) TORCH_INDEX="https://download.pytorch.org/whl/$CUDA" ;;
  cpu)    TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
  amd)
    case "$ROCM" in
      6.3) T=rocm6.3 ;; 6.4) T=rocm6.4 ;; 7.0) T=rocm7.0 ;; 7.*) T=rocm7.1 ;;
      *) die "No PyTorch build for ROCm $ROCM (need 6.3 or newer)" ;;
    esac
    TORCH_INDEX="https://download.pytorch.org/whl/$T" ;;
esac
uv pip install -q --python "$VPY" torch torchaudio --index-url "$TORCH_INDEX"
uv pip install -q --python "$VPY" "gradio>=6,<7" PySide6 sounddevice webrtcvad-wheels cmudict wordfreq "transformers>=5.3" accelerate piper-tts kokoro "misaki[en]" \
  soundfile librosa scipy pyyaml pandas ai-edge-litert pymicro-features mmap_ninja huggingface_hub \
  "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
if [ "$OMNIVOICE" = 1 ]; then
  uv pip install -q --python "$VPY" omnivoice
fi
uv pip install -q --python "$VPY" --no-deps -e "$HERE"

# ---------- launcher ----------
cat > "$ENVS/info.env" <<EOF
WWSTUDIO_GPU=$GPU
WWSTUDIO_ROCM=$ROCM
EOF
chmod +x "$HERE/studio"

say "Checking the GPU from both environments"
"$HERE/studio" doctor || true

say "Done. Start the app with:  $HERE/studio ui"
echo "Then open http://localhost:7860 (add --https to record from a phone on your network)."
