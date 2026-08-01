#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
torch_version="${TORCH_VERSION:-2.8.0}"
torch_flavor="${TORCH_FLAVOR:-cu128}"
torch_index_url="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/${torch_flavor}}"

cd "$repo_dir"

torch_ready=0
if [[ "${FORCE_TORCH_INSTALL:-0}" != "1" ]]; then
  if "$python_bin" - "$torch_version" "$torch_flavor" <<'PY'
import sys

try:
    import torch
except ImportError:
    raise SystemExit(1)

expected_version, flavor = sys.argv[1:3]
installed_version = torch.__version__.split("+", 1)[0]
if installed_version != expected_version:
    raise SystemExit(1)

if flavor == "cpu":
    if torch.version.cuda is not None:
        raise SystemExit(1)
elif flavor.startswith("cu"):
    digits = flavor[2:]
    expected_cuda = f"{digits[:-1]}.{digits[-1]}"
    if torch.version.cuda != expected_cuda:
        raise SystemExit(1)
PY
  then
    torch_ready=1
  fi
fi

if [[ "$torch_ready" != "1" ]]; then
  "$python_bin" -m pip install --force-reinstall \
    "torch==${torch_version}" \
    --index-url "$torch_index_url"
fi

"$python_bin" -m pip install -r requirements.txt
"$python_bin" - <<'PY'
import torch

print(f"PyTorch {torch.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
PY
"$python_bin" demo_train.py --config config/default.yaml --check
