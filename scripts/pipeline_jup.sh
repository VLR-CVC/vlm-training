#!/bin/bash
# JUPITER version of scripts/pipeline_leo.sh (same stages, handoff, restart, CHAIN and smoke logic; see
# there), with JUPITER's env, launcher (multinode_jup.sh) and HF export job (dcp_to_hf_jup.sh):
#   STAGES="configs/jupiter/elliot/repro_s2_32n.toml configs/jupiter/elliot/repro_s3_32n.toml" CHAIN=4 \
#     sbatch --nodes=32 --ntasks=32 --time=12:00:00 scripts/pipeline_jup.sh  # --ntasks: JUPITER's submit filter
#   JUPITER QOS "normal" (our only one) caps jobs at 12 h; S2+S3 at 32 nodes is ~33 h, so CHAIN=4 (<= 5 jobs).
# or with the smoke test first: scripts/submit_pipeline_leo.sh (detects JUPITER).
#SBATCH -D .
#SBATCH --job-name=pipeline_jup
#SBATCH --account=open-sci-mm
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@600
# No --cpus-per-task here: since 2026-12-18 JUPITER's job_submit_filter rejects any job that sets it
# ("option --mincpus was used"); --exclusive gets the whole node and the srun step asks for the cores.
#SBATCH --output=/e/scratch/open-sci-mm/ockier1/logs/%x_%j.out

export ENV_SCRIPT=scripts/jup_env.sh LAUNCHER=scripts/multinode_jup.sh EXPORT_SCRIPT=scripts/dcp_to_hf_jup.sh \
    PIPELINE_SCRIPT=scripts/pipeline_jup.sh LOG_DIR=/e/scratch/open-sci-mm/ockier1/logs JUP_SKIP_CONVERT=1
source scripts/pipeline_leo.sh
