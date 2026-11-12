# Usage: source env/activate.sh   (from the project root)
# Activates the project venv and keeps every cache inside the project folder.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
if [ ! -d "$_ROOT" ]; then echo "Project folder not found. Is the drive mounted?"; return 1; fi
export HF_HOME="$_ROOT/.cache/huggingface"
export TORCH_HOME="$_ROOT/.cache/torch"
export TIMM_CACHE_DIR="$_ROOT/.cache/timm"
export PIP_CACHE_DIR="$_ROOT/.cache/pip"
export MPLCONFIGDIR="$_ROOT/.cache/matplotlib"
export TMPDIR="$_ROOT/.cache/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TIMM_CACHE_DIR" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR"
source "$_ROOT/.venv/bin/activate"
# Load private keys (ROBOFLOW_API_KEY) from the untracked .env file.
if [ -f "$_ROOT/.env" ]; then set -a; . "$_ROOT/.env"; set +a; fi
