#!/bin/bash -x
#SBATCH --account=open-sci-mm
#SBATCH --nodes=64
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=4:00:00
#SBATCH --partition=booster
#SBATCH --exclusive
#SBATCH --job-name=qwen_test
# No --cpus-per-task here: since 2026-12-18 JUPITER's job_submit_filter rejects any job that sets it
# ("option --mincpus was used"); --exclusive gets the whole node and the srun step asks for the cores.
#SBATCH --signal=B:USR1@600

#SBATCH --output=logs_jup/%j/log_%x.out
#SBATCH --error=logs_jup/%j/errors/rank_%t.err

# TRAIN_NODES=N trains on the first N nodes of the allocation (default all); TRAIN_ARGS (and the older
# JUP_EXTRA_ARGS) override config fields. 10 min before the walltime Slurm sends SIGUSR1 to this shell
# (--signal=B:USR1@600), which touches $QWEN_STOP_FILE; training then saves a checkpoint and exits.
TRAIN_NODES="${TRAIN_NODES:-$SLURM_JOB_NUM_NODES}"
nodes=( $(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n "$TRAIN_NODES") )
head_node=${nodes[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

echo Node IP: $head_node_ip "(training on $TRAIN_NODES of $SLURM_JOB_NUM_NODES nodes)"

source scripts/jup_env.sh
echo "wandb dir: $WANDB_DIR"

export OMP_NUM_THREADS=64
export OPENBLAS_NUM_THREADS=64

export NCCL_SOCKET_IFNAME="ib,eth"
export NCCL_P2P_LEVEL=NVL
export LOGLEVEL=INFO
export NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1
export NCCL_BUFFSIZE=2097152

export QWEN_SECTION_TIMING=1

export QWEN_NCCL_TIMEOUT_S="${QWEN_NCCL_TIMEOUT_S:-3600}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# One cache per job by default: kernels another job compiled are not safe to
# replay (job 2259891, `misaligned address` on step 5). QWEN_COMPILE_CACHE points
# at an existing cache to reuse it deliberately -- numa_wrapper.sh reads it and
# appends the per-node suffix, so it has to reach the ranks, not just this shell.
COMPILE_CACHE="${QWEN_COMPILE_CACHE:-${JUP_COMPILE_CACHE:-/e/scratch/open-sci-mm/ockier1/compile_cache/${SLURM_JOB_ID}${QWEN_STAGE:+_stage$QWEN_STAGE}}}"
export QWEN_COMPILE_CACHE="$COMPILE_CACHE"
export TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor"
export TRITON_CACHE_DIR="$COMPILE_CACHE/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
echo "compile cache: $COMPILE_CACHE"

ulimit -l unlimited
ulimit -s unlimited
ulimit -c 0

sleep 5

# *****
NGPUS=4
# *****

CONFIG_FILE="${CONFIG_FILE:-configs/jupiter/qwen3_5_35b_a3b.toml}"
# NOT `dirname $BASH_SOURCE`: inside a batch job that is SLURM's spool copy
# (/var/spool/parastation/jobs/<id>), not the checkout, so the helper was never
# found and the job exited 127 after training finished cleanly -- job 2260406.
CONV_HELPER="${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/convert_final_checkpoint.sh"

export QWEN_STOP_FILE="${QWEN_STOP_FILE:-$JUP_LOGS/stop_$SLURM_JOB_ID}"
trap 'echo "SIGUSR1: walltime close, asking training to save and stop ($QWEN_STOP_FILE)"; touch "$QWEN_STOP_FILE"' USR1

srun --cpu-bind=none --cpus-per-task="${SLURM_CPUS_ON_NODE:-288}" -N "$TRAIN_NODES" -n "$TRAIN_NODES" --nodelist="$(IFS=,; echo "${nodes[*]}")" \
        torchrun \
        --nnodes=$TRAIN_NODES \
        --nproc_per_node=$NGPUS \
        --rdzv_id 101 \
        --rdzv_backend c10d \
        --rdzv_endpoint="$head_node_ip:29500" \
        --no-python \
        ./numa_wrapper.sh python -m train.train_qwen --config "$CONFIG_FILE" \
            ${JUP_EXTRA_ARGS:-} ${TRAIN_ARGS:-} &  # unquoted, word-split on purpose, as jup_scaling.sbatch does
# B:USR1 reaches only this shell, and a trap runs only while `wait` waits, hence srun in background.
pid=$!
while true; do
    wait "$pid" && rc=0 || rc=$?
    kill -0 "$pid" 2>/dev/null || break  # still running: wait was interrupted by the trap
done

# batch-script body runs on the head node only -> convert final checkpoint once
# (JUP_SKIP_CONVERT=1: scripts/pipeline_jup.sh exports each stage in its own job)
if [ "$(hostname -s)" = "$head_node" ] && [ -z "${JUP_SKIP_CONVERT:-}" ]; then
    bash "$CONV_HELPER" "$CONFIG_FILE"
fi
exit "$rc"
