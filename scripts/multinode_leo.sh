#!/bin/bash
# Multinode training on Leonardo Booster (4x A100 64 GB per node, 32 cores, InfiniBand).
#   cd <repo> && sbatch --nodes=2 scripts/multinode_leo.sh
#   CONFIG_FILE=configs/leonardo/<x>.toml sbatch ... to pick another config.
#   TRAIN_ARGS="--data.seq-len 8192 ..." sbatch ... to override config fields.
#   TRAIN_NODES=64 sbatch --nodes=65 ... trains on the first 64 nodes only (boost_qos_bprod needs >= 65).
# 10 min before the walltime Slurm sends SIGUSR1 to this shell, which touches $QWEN_STOP_FILE; training
# then saves a checkpoint and exits. `touch <logs>/stop_<jobid>` does the same by hand.
# No numa_wrapper.sh: it binds rank N to NUMA node N, written for JUPITER's 4-NUMA GH200 nodes.
#SBATCH -D .
#SBATCH --job-name=qwen4_leo
#SBATCH --account=EUHPC_E07_125
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=482G  # boost_qos_bprod needs >= 31280G per 65-node job (QOSMinMemory with 480G)
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/leonardo_scratch/fast/EUHPC_E07_125/ockier1/logs/%x_%j.out

set -eo pipefail
source scripts/leo_env.sh

TRAIN_NODES="${TRAIN_NODES:-$SLURM_JOB_NUM_NODES}"
nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n "$TRAIN_NODES") )
head_node=${nodes[0]}
# Rendezvous endpoint must be the hostname: torchrun's c10d backend hosts the store only on
# the node whose hostname matches it (an ib0 IP matched nothing; job 64103595 timed out).
echo "nodes ${nodes[*]} head $head_node job $SLURM_JOB_ID (training on $TRAIN_NODES of $SLURM_JOB_NUM_NODES)"

# Per-job compile cache: kernels compiled by another job are not safe to replay
# (numa_wrapper.sh, job 2259891 on JUPITER). Node-local /tmp, not Lustre: with
# several nodes writing one Lustre cache, inductor's mkdir(exist_ok=True) raced
# into FileExistsError (job 64171713). Each node compiles into its own copy.
# A pipeline stage (QWEN_STAGE) gets its own, not the previous stage's kernels.
# Not named CC: the gcc module exports CC=gcc, and triton runs $CC as the C compiler (smoke 282200).
COMPILE_CACHE="/tmp/$USER-$SLURM_JOB_ID${QWEN_STAGE:+-stage$QWEN_STAGE}"
export TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor"
export TRITON_CACHE_DIR="$COMPILE_CACHE/triton"

export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 LOGLEVEL=INFO
export OMP_NUM_THREADS=8
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_SOCKET_IFNAME=ib0
export NCCL_DEBUG=WARN
export NCCL_BUFFSIZE=2097152
export QWEN_SECTION_TIMING=1
export QWEN_NCCL_TIMEOUT_S="${QWEN_NCCL_TIMEOUT_S:-1800}"
ulimit -l unlimited
ulimit -s unlimited
ulimit -c 0

CONFIG_FILE="${CONFIG_FILE:-configs/leonardo/qwen3_5_2b.toml}"
echo "config $CONFIG_FILE ${TRAIN_ARGS:-}"
nvidia-smi -i 0 --query-gpu=name,driver_version --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, 'nccl', torch.cuda.nccl.version())"

# B:USR1 reaches only this shell: torchrun's agent does not handle SIGUSR1 (default action: die) and the
# workers use it for faulthandler stack dumps. A trap runs only while `wait` waits, hence srun in background.
export QWEN_STOP_FILE="${QWEN_STOP_FILE:-$LEO_BASE/logs/stop_$SLURM_JOB_ID}"
trap 'echo "SIGUSR1: walltime close, asking training to save and stop ($QWEN_STOP_FILE)"; touch "$QWEN_STOP_FILE"' USR1

srun --cpu-bind=none -N "$TRAIN_NODES" -n "$TRAIN_NODES" --nodelist="$(IFS=,; echo "${nodes[*]}")" torchrun \
    --nnodes="$TRAIN_NODES" \
    --nproc_per_node=4 \
    --rdzv_id "$SLURM_JOB_ID" \
    --rdzv_backend c10d \
    --rdzv_endpoint "$head_node:29500" \
    -m train.train_qwen --config "$CONFIG_FILE" $TRAIN_ARGS &
pid=$!
while true; do
    wait "$pid" && rc=0 || rc=$?
    kill -0 "$pid" 2>/dev/null || break  # still running: wait was interrupted by the trap
done
exit "$rc"
