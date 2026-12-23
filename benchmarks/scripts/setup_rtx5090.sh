#!/usr/bin/env bash
set -euo pipefail

# Linux RTX 5090 (Blackwell, sm_120) setup script.
# Installs the official PyTorch CUDA wheel first, pins torch/torchvision into
# constraints-rtx5090.txt, and then installs latent-bridge with constraints so
# downstream embodied packages (lerobot/libero) cannot silently downgrade Torch.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONSTRAINTS_FILE="${REPO_ROOT}/constraints-rtx5090.txt"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

echo "[setup_rtx5090] Repo root: ${REPO_ROOT}"
echo "[setup_rtx5090] Installing PyTorch CUDA wheel from: ${TORCH_INDEX_URL}"

python3 -m pip install --upgrade pip
python3 -m pip install --upgrade torch torchvision --index-url "${TORCH_INDEX_URL}"

echo "[setup_rtx5090] Generating ${CONSTRAINTS_FILE}..."
python3 - <<'PY' > "${CONSTRAINTS_FILE}"
import importlib.metadata as meta

for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        ver = meta.version(pkg)
        print(f"{pkg}=={ver}")
    except meta.PackageNotFoundError:
        pass
PY

cat "${CONSTRAINTS_FILE}"

echo "[setup_rtx5090] Installing latent-bridge[embodied,dev] with constraints..."
python3 -m pip install -e "${REPO_ROOT}[embodied,dev]" -c "${CONSTRAINTS_FILE}"

echo "[setup_rtx5090] Running pip check..."
python3 -m pip check

echo "[setup_rtx5090] Verifying Torch & CUDA capability..."
python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_name:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
PY
