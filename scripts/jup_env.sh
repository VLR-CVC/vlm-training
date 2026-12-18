# Shared JUPITER environment setup (conda + venv, CUDA module, caches pinned to open-sci-mm).
# Sourced by scripts/multinode_jup.sh, scripts/pipeline_jup.sh and scripts/dcp_to_hf_jup.sh.

export WANDB_MODE=offline
# NOT inherited. The login shell exports WANDB_DIR and --export=ALL carries it in,
# and in the shell job 2268024 was submitted from that value was
# /e/project1/jureap59/ockier1/cache/wandb/runs -- a different project allocation,
# whose quota we do not have, so wandb died with
#   OSError: [Errno 122] Disk quota exceeded: '.../offline-run-20261010_231758-fgdsqyjl'
# before the run could log anything. Same trap as the jureap59 miniforge path below.
# Pinned to open-sci-mm's scratch, which has the room (25.9 of 214.7 TB used).
# wandb puts runs in $WANDB_DIR/wandb/offline-run-*, which is what sync_wandb_jup.sh expects.
export WANDB_DIR="${JUP_WANDB_DIR:-/e/scratch/open-sci-mm/ockier1/wandb}"
export WANDB_CACHE_DIR="$WANDB_DIR/cache"
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR"

# Same trap as WANDB_DIR, for every other cache. These are derived from the login
# shell's CACHE_ROOT/XDG_CACHE_HOME and carried in by --export=ALL already
# expanded, so a job inherits whichever project the submitting shell had active.
# Job 2268024 was submitted from a jureap59 shell and left
# /e/project1/jureap59/ockier1/cache/{attention_gym,nv} behind holding nothing but
# lock files -- we have no quota on that allocation. Pinned so where a job caches
# does not depend on who launched it.
CACHE_ROOT="${JUP_CACHE_ROOT:-/e/project1/open-sci-mm/ockier1/cache}"
export CACHE_ROOT
export XDG_CACHE_HOME="$CACHE_ROOT"
# attn_gym's CuTeDSL kernels. ATTN_GYM_CUTE_CACHE_DIR wins over XDG_CACHE_HOME and
# is used verbatim, so it carries the attention_gym/cute suffix itself -- see
# get_cache_path() in attn_gym/_backends/cute/cache.py.
export ATTN_GYM_CUTE_CACHE_DIR="$CACHE_ROOT/attention_gym/cute"
export CUDA_CACHE_PATH="$CACHE_ROOT/nv"
export TRITON_HOME="$CACHE_ROOT/triton"
export TILELANG_CACHE_DIR="$CACHE_ROOT/tilelang"
export TILELANG_TMP_DIR="$CACHE_ROOT/tilelang/tmp"
mkdir -p "$ATTN_GYM_CUTE_CACHE_DIR" "$CUDA_CACHE_PATH" "$TRITON_HOME" "$TILELANG_TMP_DIR"
# TRITON_CACHE_DIR is deliberately NOT set here: the per-job compile cache in
# multinode_jup.sh owns it.

export HF_HUB_OFFLINE=1
export DOMAIN_BLACKLIST=github.com,huggingface.co

CONDA_ROOT="${JUP_CONDA_ROOT:-/e/project1/open-sci-mm/ockier1/envs/miniforge3}"
TORCH_ENV="${JUP_TORCH_ENV:-/e/project1/open-sci-mm/ockier1/cache/conda/envs/torch_main_214}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$TORCH_ENV"
source "${JUP_VENV:-/e/project1/open-sci-mm/ockier1/torchtitan/venv_214}/bin/activate"

command -v module >/dev/null 2>&1 || source /etc/profile
module load CUDA/13

JUP_LOGS="${JUP_LOGS:-/e/scratch/open-sci-mm/ockier1/logs}"
mkdir -p "$JUP_LOGS"
