#!/bin/bash
# Several training stages (e.g. S2 -> S3) back to back in ONE allocation, one torchrun per stage.
#   STAGES="configs/leonardo/elliot/repro_s2_64n.toml configs/leonardo/elliot/repro_s3_64n.toml" \
#   TRAIN_NODES=64 CHAIN=3 PYTHONPATH=<energon8>:<pylibs/site> \
#     sbatch --nodes=65 --qos=boost_qos_bprod --time=24:00:00 --exclude=$(cat bad_nodes.txt) scripts/pipeline_leo.sh
#
# Handoff: stage i+1 starts from stage i's final DCP checkpoint (`--training.init-dcp`, weights
# rounded to bf16 = what the HF export holds), so no DCP -> HF conversion sits between stages.
# Each finished stage gets its HF export (`<output_dir>/models/final`, verified) from a separate
# 1-node debug job (scripts/dcp_to_hf_leo.sh) that does not hold up the allocation.
# The architecture config of every stage after the first comes from the first stage's model_dir.
#
# Restartable: a stage whose `checkpoint-step-<total_steps>` is complete is skipped, a stage with
# a complete intermediate checkpoint resumes from it, data position included (dataloader_state_rank*.pth;
# without it, data.seed-offset = step reshuffles instead of replaying steps 1..step).
# CHAIN=N queues a successor (afterany, same nodes/qos/time/partition/exclude) that continues after a walltime kill, up to N more jobs; the successor is cancelled
# once every stage is done.
# Smoke test (scripts/submit_pipeline_leo.sh sets these): SMOKE_STEPS=N runs every stage for N steps into
# SMOKE_DIR on the job's nodes, one stage per job, no HF export, and touches SMOKE_DIR/PASSED at the end.
# A full run started with SMOKE_DIR (and SMOKE_JOBS) set waits for PASSED and exits if a smoke job failed.
# A stage is `config.toml` or `config.toml:NODES` (trains on NODES of the allocation, default
# TRAIN_NODES or all). TRAIN_ARGS apply to every stage. output_dir / total_steps / model_dir /
# train_* are read from the toml, so set them there, not in TRAIN_ARGS.
#SBATCH -D .
#SBATCH --job-name=pipeline_leo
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
# scripts/pipeline_jup.sh sources this file with the JUPITER ENV_SCRIPT / LAUNCHER / EXPORT_SCRIPT / PIPELINE_SCRIPT / LOG_DIR
source "${ENV_SCRIPT:-scripts/leo_env.sh}"  # python >= 3.11 (tomllib)
LOG_DIR="${LOG_DIR:-$LEO_BASE/logs}"
: "${STAGES:?set STAGES to the stage configs, in order}"
read -ra STAGE_LIST <<<"$STAGES"
ALL_NODES="${TRAIN_NODES:-$SLURM_JOB_NUM_NODES}"
BASE_ARGS="${TRAIN_ARGS:-}"
# SIGUSR1 (10 min before the walltime) only reaches this shell: touch the file the trainer polls
# always per job: sbatch exports the environment, so a successor would inherit the parent's (already touched) file
export QWEN_STOP_FILE="$LOG_DIR/stop_$SLURM_JOB_ID"
trap 'echo "SIGUSR1: walltime close, asking training to save and stop"; touch "$QWEN_STOP_FILE"' USR1

# toml -> "output_dir total_steps model_dir FROZEN_PREFIX|TRAINED" for the export check. FROZEN =
# parts not trained in this or any earlier stage (they still equal the first model_dir).
stage_info() {  # $1 config, $2 parts trained so far ("llm vit mlp" subset)
    python - "$1" "$2" "$FIRST_MODEL_DIR" <<'PY'
import json, sys, tomllib
from pathlib import Path
c = tomllib.load(open(sys.argv[1], "rb"))
t, m = c["training"], c.get("model", {})
trained = set(sys.argv[2].split()) | {k for k in ("llm", "vit", "mlp") if m.get(f"train_{k}", True)}
mdir = sys.argv[3] or t["model_dir"]
elliot = json.loads((Path(mdir) / "config.json").read_text()).get("model_type") == "elliot_vlm"
if elliot:
    frozen = [p for k, p in (("llm", "language_model."), ("vit", "vision_model.")) if k not in trained]
    tr = "patch_merger."
else:  # Qwen layout: the merger sits under model.visual., so only the LLM is checked as frozen
    frozen = [] if "llm" in trained else ["model.language_model."]
    tr = ".merger."
print(t["output_dir"], t["total_steps"], t["model_dir"], " ".join(sorted(trained)).replace(" ", ","),
      " ".join(frozen) + "|" + tr)
PY
}

complete_step() {  # newest checkpoint-step-N with the .metadata DCP writes last
    local d
    for d in $(ls -d "$1"/checkpoint-step-* 2>/dev/null | sort -rV); do
        [ -f "$d/.metadata" ] && { echo "${d##*-}"; return; }
    done
}

# ---- pass 1: what is left
FIRST_MODEL_DIR=""
todo=0 trained=""
declare -a OUT TOTAL MDIR TRAINED CHECK NODES CFG
for i in "${!STAGE_LIST[@]}"; do
    spec=${STAGE_LIST[$i]}
    CFG[$i]=${spec%%:*}; NODES[$i]=$ALL_NODES
    [[ $spec == *:* ]] && NODES[$i]=${spec##*:}
    read -r OUT[$i] TOTAL[$i] MDIR[$i] tr CHECK_RAW <<<"$(stage_info "${CFG[$i]}" "$trained")"
    [ -n "${OUT[$i]}" ] || { echo "could not read ${CFG[$i]}" >&2; exit 1; }
    trained=${tr//,/ }; CHECK[$i]=$CHECK_RAW
    [ -n "$FIRST_MODEL_DIR" ] || FIRST_MODEL_DIR=${MDIR[$i]}
    if [ -n "${SMOKE_STEPS:-}" ]; then
        OUT[$i]=$SMOKE_DIR/stage${i}_$(basename "${CFG[$i]}" .toml); TOTAL[$i]=$SMOKE_STEPS; NODES[$i]=$SLURM_JOB_NUM_NODES
    fi
    [ "$(complete_step "${OUT[$i]}")" = "${TOTAL[$i]}" ] || todo=$((todo + 1))
done
# a part is a config's position in this job, not its recipe stage (S1/S2/S3: `stage` in the TOML)
NPARTS=${#STAGE_LIST[@]}
echo "job $SLURM_JOB_ID: $NPARTS parts, $todo not finished; arch config from $FIRST_MODEL_DIR"

# ---- smoke gate: a full run starts only after its smoke test passed
if [ -n "${SMOKE_DIR:-}" ] && [ -z "${SMOKE_STEPS:-}" ]; then
    waited=0
    until [ -e "$SMOKE_DIR/PASSED" ]; do
        bad=$(sacct -X -n -P -o JobID,State -j "${SMOKE_JOBS:?}" | grep -vE '\|(COMPLETED|PENDING|RUNNING|REQUEUED|CONFIGURING)$' || true)
        [ -z "$bad" ] || { echo "smoke test failed, not training: ${bad//$'\n'/ }; logs in $LOG_DIR/smoke_pipeline_*" >&2; exit 1; }
        [ "$waited" -lt "${SMOKE_WAIT_MIN:-20}" ] || { echo "smoke test not done after $waited min, not training" >&2; exit 1; }
        echo "waiting for smoke test $SMOKE_JOBS ($SMOKE_DIR)"
        sleep 60; waited=$((waited + 1))
    done
    echo "smoke test passed: $SMOKE_DIR"
fi

# ---- successor for the walltime case
NEXT=""
if [ "$todo" -gt 0 ] && [ "${CHAIN:-0}" -gt 0 ] && [ -z "${SMOKE_STEPS:-}" ]; then
    info=$(scontrol show job -o "$SLURM_JOB_ID")
    get() { grep -oP "(?<=\b$1=)\S+" <<<"$info" | head -1 || true; }
    exc=$(get ExcNodeList); [ "$exc" = "(null)" ] && exc=""
    mem=$(get MinMemoryNode)  # the header default may be stale; bprod rejects too little memory (309720)
    # a failed submission must not kill a job that already holds its nodes
    if NEXT=$(CHAIN=$((CHAIN - 1)) sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" \
        --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --qos="$(get QOS)" --partition="$(get Partition)" \
        --time="$(get TimeLimit)" ${mem:+--mem="$mem"} -J "$SLURM_JOB_NAME" ${exc:+--exclude="$exc"} \
        "${PIPELINE_SCRIPT:-scripts/pipeline_leo.sh}"); then
        echo "queued successor $NEXT (CHAIN $((CHAIN - 1)) left after it)"
    else
        NEXT=""; echo "WARNING: successor submission failed; training without a successor" >&2
    fi
fi

export_hf() {  # $1 stage index; skipped when an export exists or was already submitted
    [ -z "${SMOKE_STEPS:-}" ] || return 0
    local out=${OUT[$1]} flag="${OUT[$1]}/models/.export_job"
    [ -e "$out/models/final" ] || [ -e "$flag" ] && return 0
    mkdir -p "$out/models"
    RUN_DIR="$out" BASE="$FIRST_MODEL_DIR" OUT="$out/models/final" \
        FROZEN_PREFIX="${CHECK[$1]%|*}" TRAINED="${CHECK[$1]#*|}" \
        sbatch --parsable -J "dcp_to_hf_$(basename "$out")" "${EXPORT_SCRIPT:-scripts/dcp_to_hf_leo.sh}" >"$flag"
    echo "part $(($1 + 1))/$NPARTS: HF export job $(cat "$flag") -> $out/models/final"
}

# ---- pass 2: train
trained_here=0
for i in "${!STAGE_LIST[@]}"; do
    out=${OUT[$i]} total=${TOTAL[$i]}
    step=$(complete_step "$out")
    if [ "$step" = "$total" ]; then
        echo "part $((i + 1))/$NPARTS ${CFG[$i]}: done (step $total)"
        export_hf "$i"
        continue
    fi
    [ ! -e "$QWEN_STOP_FILE" ] || { echo "walltime close: not starting part $((i + 1))/$NPARTS" >&2; exit 1; }
    if [ -n "${SMOKE_STEPS:-}" ] && [ "$trained_here" -gt 0 ]; then
        echo "smoke: one part per job, part $((i + 1))/$NPARTS is for the next one"; exit 0
    fi
    trained_here=$((trained_here + 1))
    args="$BASE_ARGS"
    if [ -n "${SMOKE_STEPS:-}" ]; then
        args+=" --training.output-dir $out --training.total-steps $total --training.save-steps $total"
        args+=" --training.warmup-steps 1 --wandb.run-name smoke_$(basename "$out")"
    fi
    if [ "$i" -gt 0 ]; then
        prev=${OUT[$((i - 1))]}/checkpoint-step-${TOTAL[$((i - 1))]}
        args+=" --training.model-dir $FIRST_MODEL_DIR --training.init-dcp $prev"
    fi
    if [ -n "$step" ]; then
        args+=" --training.resume-checkpoint --training.start-step $step"
        # saved loader state restores the exact data position (same node count); without it,
        # reshuffle so the resume does not replay the batches of steps 1..step
        [ -f "$out/checkpoint-step-$step/dataloader_state_rank0.pth" ] || args+=" --data.seed-offset $step"
    fi
    echo "part $((i + 1))/$NPARTS ${CFG[$i]} on ${NODES[$i]} nodes from step ${step:-0}: $args"
    t0=$(date +%s)
    QWEN_STAGE=$i CONFIG_FILE="${CFG[$i]}" TRAIN_NODES="${NODES[$i]}" TRAIN_ARGS="$args" bash "${LAUNCHER:-scripts/multinode_leo.sh}" &
    pid=$!
    while true; do
        wait "$pid" && rc=0 || rc=$?
        kill -0 "$pid" 2>/dev/null || break  # still running: wait was interrupted by the trap
    done
    [ "$rc" = 0 ] || { echo "part $((i + 1))/$NPARTS: training exited with $rc" >&2; exit "$rc"; }
    step=$(complete_step "$out")
    if [ "$step" != "$total" ]; then
        [ -e "$QWEN_STOP_FILE" ] && echo "part $((i + 1))/$NPARTS: saved step $step before the walltime; the successor resumes" >&2 \
            || echo "part $((i + 1))/$NPARTS ended at checkpoint ${step:-none}, expected $total" >&2
        exit 1
    fi
    echo "part $((i + 1))/$NPARTS done in $(( ($(date +%s) - t0) / 60 )) min"
    export_hf "$i"
done

echo "all parts done"
[ -z "${SMOKE_STEPS:-}" ] || { touch "$SMOKE_DIR/PASSED"; echo "smoke test PASSED: $SMOKE_DIR"; }
if [ -n "$NEXT" ]; then
    scancel "$NEXT" && echo "cancelled successor $NEXT (nothing left to run)"
fi
