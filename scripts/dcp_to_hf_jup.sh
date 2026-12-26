#!/bin/bash
# JUPITER version of scripts/dcp_to_hf_leo.sh (same conversion and checks; usage there).
#SBATCH -D .
#SBATCH --job-name=dcp_to_hf
#SBATCH --account=open-sci-mm
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=/e/scratch/open-sci-mm/ockier1/logs/%x_%j.out

export ENV_SCRIPT=scripts/jup_env.sh
source scripts/dcp_to_hf_leo.sh
