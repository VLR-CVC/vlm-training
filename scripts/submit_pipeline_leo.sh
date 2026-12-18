#!/bin/bash
# Submit a pipeline run together with its smoke test, from a login node:
#   STAGES="configs/leonardo/elliot/repro_s2_64n.toml configs/leonardo/elliot/repro_s3_64n.toml" \
#   TRAIN_NODES=64 CHAIN=3 PYTHONPATH=<energon8>:<pylibs/site> \
#     scripts/submit_pipeline_leo.sh --nodes=65 --qos=boost_qos_bprod --time=24:00:00
# Arguments go to the full run's sbatch. The smoke test is one 2-node debug job per stage
# (afterok chain, SMOKE_STEPS steps each, outputs in SMOKE_DIR), the same configs, code and handoff
# (init_dcp) as the full run. The full run is queued at the same time, without a dependency so it
# builds up queue priority meanwhile; when it starts it waits for SMOKE_DIR/PASSED (up to
# SMOKE_WAIT_MIN) and exits without training if a smoke job failed. Failed smoke jobs make the later
# ones in the chain unrunnable; --kill-on-invalid-dep removes those from the queue.
# The bad-node list (BAD_NODES_FILE) is excluded from every job.
# On a JUPITER login node (jp*) it submits scripts/pipeline_jup.sh instead, smoke jobs on `booster`:
#   STAGES="configs/jupiter/elliot/repro_s2_32n.toml configs/jupiter/elliot/repro_s3_32n.toml" CHAIN=3 \
#     scripts/submit_pipeline_leo.sh --nodes=32 --ntasks=32 --time=24:00:00
# (JUPITER's submit filter rejects --cpus-per-task without --ntasks: "option --mincpus was used")
set -eo pipefail
: "${STAGES:?set STAGES to the stage configs, in order}"
read -ra STAGE_LIST <<<"$STAGES"
if [[ $(hostname -s) == jp* ]]; then  # JUPITER
    L=/e/scratch/open-sci-mm/ockier1 PIPELINE=scripts/pipeline_jup.sh SMOKE_SBATCH=(--partition=booster)
else
    L=/leonardo_scratch/large/userexternal/$USER PIPELINE=scripts/pipeline_leo.sh SMOKE_SBATCH=(--qos=boost_qos_dbg)
fi
BAD_NODES_FILE="${BAD_NODES_FILE:-$L/bad_nodes.txt}"
# one "<node> <date> <reason>" per line; "#" lines are suspects, not excluded
EXCLUDE=$( [ -f "$BAD_NODES_FILE" ] && grep -v '^#' "$BAD_NODES_FILE" | awk 'NF{print $1}' | paste -sd, || true)
export SMOKE_DIR="${SMOKE_DIR:-$L/smoke/pipeline_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$SMOKE_DIR"

prev="" ids=()
for _ in "${STAGE_LIST[@]}"; do
    prev=$(env -u TRAIN_NODES -u CHAIN SMOKE_STEPS="${SMOKE_STEPS:-20}" sbatch --parsable \
        --nodes="${SMOKE_NODES:-2}" --ntasks="${SMOKE_NODES:-2}" "${SMOKE_SBATCH[@]}" --time=00:30:00 -J smoke_pipeline \
        --kill-on-invalid-dep=yes ${prev:+--dependency=afterok:$prev} ${EXCLUDE:+--exclude=$EXCLUDE} \
        "$PIPELINE")
    ids+=("$prev")
done
SMOKE_JOBS=$(IFS=,; echo "${ids[*]}")
echo "smoke jobs $SMOKE_JOBS -> $SMOKE_DIR"

full=$(SMOKE_JOBS="$SMOKE_JOBS" sbatch --parsable ${EXCLUDE:+--exclude=$EXCLUDE} "$@" "$PIPELINE")
echo "full run $full (starts training only once $SMOKE_DIR/PASSED exists)"
