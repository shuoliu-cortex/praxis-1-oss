#!/usr/bin/env bash
# Set up the system tools of a new Ubuntu cloud GPU machine for praxis work.
#
# Installs: build tools and the Python 3.12 headers (the causal-conv1d build
# needs Python.h), git-lfs, tmux, the GitHub CLI (gh), uv, the Hugging Face
# CLI (hf), the Weights & Biases CLI (wandb) and Tailscale.
#
# It does not install the Python environment of the repository. That is the
# "Quick start" of README.md (uv venv + uv pip install ...), after this script.
#
# Usage (Ubuntu 22.04 / 24.04, a user with sudo):
#   bash scripts/new-machine-setup.bash
# Then log in (each command is interactive):
#   gh auth login
#   hf auth login
#   wandb login          # a CoreWeave-hosted W&B: wandb login --host https://api.forge.coreweave.com
#   sudo tailscale up --hostname <name>
# The login prompts of hf and wandb hide the pasted token: paste once, press Enter.
#
# The script is safe to run again: each step skips what is already there.

set -euo pipefail

log() { printf '\n==> %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive
. /etc/os-release
CODENAME="${VERSION_CODENAME:?no VERSION_CODENAME in /etc/os-release}"
ARCH="$(dpkg --print-architecture)"

log "apt packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq \
  build-essential curl wget ca-certificates gnupg git git-lfs tmux htop \
  python3.12-dev python3.12-venv >/dev/null
git lfs install --skip-repo >/dev/null

log "GitHub CLI (gh)"
if ! have gh; then
  $SUDO mkdir -p -m 755 /etc/apt/keyrings
  wget -qO- https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | $SUDO tee /etc/apt/keyrings/githubcli-archive-keyring.gpg >/dev/null
  $SUDO chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg
  echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    | $SUDO tee /etc/apt/sources.list.d/github-cli.list >/dev/null
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq gh >/dev/null
fi

log "Tailscale"
if ! have tailscale; then
  curl -fsSL "https://pkgs.tailscale.com/stable/ubuntu/${CODENAME}.noarmor.gpg" \
    | $SUDO tee /usr/share/keyrings/tailscale-archive-keyring.gpg >/dev/null
  curl -fsSL "https://pkgs.tailscale.com/stable/ubuntu/${CODENAME}.tailscale-keyring.list" \
    | $SUDO tee /etc/apt/sources.list.d/tailscale.list >/dev/null
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq tailscale >/dev/null
fi
$SUDO systemctl enable --now tailscaled >/dev/null 2>&1 || true

log "uv"
export PATH="$HOME/.local/bin:$PATH"
if ! have uv; then
  installer="$(mktemp)"
  curl -LsSf https://astral.sh/uv/install.sh -o "$installer"
  sh "$installer" >/dev/null
  rm -f "$installer"
fi

log "hf and wandb CLIs (uv tools in ~/.local/bin)"
have hf || uv tool install -q "huggingface_hub[cli]"
have wandb || uv tool install -q wandb

# ~/.local/bin on PATH for later shells.
if ! grep -q 'HOME/.local/bin' "$HOME/.bashrc" 2>/dev/null; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >>"$HOME/.bashrc"
fi

log "GPU and CUDA"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  nvidia-smi | grep -o 'CUDA Version: [0-9.]*' || true
else
  echo "warning: nvidia-smi not found (no NVIDIA driver)"
fi
NVCC="$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1 || true)"
if [ -n "$NVCC" ]; then
  echo "nvcc: $NVCC ($("$NVCC" --version | grep -o 'release [0-9.]*'))"
else
  echo "warning: no nvcc; the causal-conv1d build of the repo env needs the CUDA 13.0 toolkit"
fi

log "versions"
git --version
git lfs version | cut -d' ' -f1
gh --version | head -1
uv --version
hf version 2>/dev/null | head -1 || true
wandb --version 2>/dev/null | head -1 || true
tailscale version | head -1
tmux -V

log "login status"
gh auth status >/dev/null 2>&1 && echo "gh: logged in" || echo "gh: run 'gh auth login'"
hf auth whoami >/dev/null 2>&1 && echo "hf: logged in" || echo "hf: run 'hf auth login'"
[ -f "$HOME/.netrc" ] && grep -qE "api\.wandb\.ai|forge\.coreweave\.com" "$HOME/.netrc" && echo "wandb: logged in" || echo "wandb: run 'wandb login' (CoreWeave W&B: 'wandb login --host https://api.forge.coreweave.com')"
tailscale status >/dev/null 2>&1 && echo "tailscale: up" || echo "tailscale: run 'sudo tailscale up --hostname <name>'"

echo
echo "Done. Open a new shell (or 'source ~/.bashrc') so that ~/.local/bin is on PATH."
