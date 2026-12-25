# AGENTS.md

Guide for coding agents (and new people) working on this repo and on the clusters it runs on.
Read [README.md](README.md) for what the trainer is, [docs/USAGE.md](docs/USAGE.md) for how a run is
configured, and `train/config.py` for every config field (its docstrings are the reference).

## Ground rules

- **Never cancel a job you did not just submit for that purpose** (`scancel`, any cluster, pending
  or running) without the owner's explicit OK for that job. A queued job holds priority that takes
  hours to rebuild.
- **Full training runs need explicit approval.** State the plan first (config, nodes, QOS, time,
  output dir, W&B project). Smoke tests and debug-queue jobs are fine to run.
- **Run jobs from a read-only code snapshot**, never from a working tree someone is editing
  (see [Code snapshots](#code-snapshots)).
- **Other users' files are read-only.** On Leonardo the data lives under other accounts
  (`hwang004`, `/leonardo_work/EUHPC_E07_125/ElliotVL`); on JUPITER under `nekrasov2`. Read them,
  never write, move or `energon prepare` inside them; build derived copies under our own dirs.
- **Deleting anything** (checkpoints, data, runs, W&B runs) needs an explicit OK.
- **Commit or push only when asked.** Messages: `[fix]`, `[feat]`, `[config]`, `[perf]`,
  `[refactor]` + one line; the body says *why*, with the job id that showed the problem.
- **No secrets on clusters.** Don't copy tokens or SSH keys to a cluster; don't read other users' caches.
- Test configs parse before queueing: `python -m pytest models/tests/test_configs_parse.py`.

## Clusters

| | Leonardo (CINECA) | JUPITER (JSC) |
|---|---|---|
| Node | 4x A100 64 GB, 32 cores | 4x GH200 96 GB, 288 cores (4 NUMA) |
| Account / partition | `EUHPC_E07_125` / `boost_usr_prod` | `open-sci-mm` / `booster` |
| QOS | `boost_qos_dbg` (30 min, 8 nodes and 2 running jobs per user), `normal`, `boost_qos_lprod`, `boost_qos_bprod` (**>= 65 nodes**) | `normal` only (**12 h max**) |
| Env | `scripts/leo_env.sh` | `scripts/jup_env.sh` |
| Launcher | `scripts/multinode_leo.sh` | `scripts/multinode_jup.sh` |
| HF export | `scripts/dcp_to_hf_leo.sh` (debug job) | `scripts/dcp_to_hf_jup.sh` |
| Pipeline | `scripts/pipeline_leo.sh` | `scripts/pipeline_jup.sh` (sources the Leonardo one) |
| W&B | offline; `scripts/sync_wandb_leo.sh` | offline; `scripts/sync_wandb_jup.sh` |

MareNostrum 5 has its own `scripts/mn5_env.sh`, `multinode_mn5.sh`, `sync_wandb_mn5.sh`.

### Access

Both clusters use SSH ControlMaster sockets opened by a human; agents reuse them
(`ssh -o BatchMode=yes leonardo ...`). If SSH fails (expired certificate, host-key warning,
"Permission denied (keyboard-interactive)"), stop and ask the user to log in again; never bypass
host-key checks or hunt for agent sockets.
- Leonardo: `step ssh login '<email>' --provisioner cineca-hpc`, then `ssh -MNf -o ControlPersist=12h leonardo`.
- JUPITER: interactive login; it goes into maintenance for days at a time ("This node is in maintenance").

### Paths

Leonardo:
- `LEO_BASE=/leonardo_scratch/fast/EUHPC_E07_125/ockier1`: `envs/qwen4_leo`, `logs/`, `models/`,
  `evals/`, `wandb/`. The fast scratch is near quota: no big outputs there.
- `/leonardo_scratch/large/userexternal/tockierp`: `checkpoints/`, `code_snapshots/`, `pylibs/`
  (`energon8`, `site` = dion), `bad_nodes.txt`, `smoke/`, `checks/`, `elliot_data/clean_v12`.
- `/leonardo_work/EUHPC_E07_125`: shared project space, read-only for us.

JUPITER: logs, checkpoints and wandb in `/e/scratch/open-sci-mm/ockier1`; code snapshots, envs
and models in `/e/project1/open-sci-mm/ockier1`; data in `/e/data1/mmlaion/...`.

### Cluster quirks that cost a job

- **Leonardo PYTHONPATH:** energon 8 and dion (`optimizer = "muon_fused"`) are not in the env.
  Every job needs `PYTHONPATH=<large>/pylibs/energon8:<large>/pylibs/site:.` (sbatch exports it).
- **Leonardo `module load gcc` exports `CC=gcc`.** Never use `CC` (or `CXX`) as a script variable:
  triton runs `$CC` as its C compiler (smoke 282200).
- **JUPITER submit filter (since 2026-12-18):** a job that sets `--cpus-per-task` in its header or
  on `sbatch` is rejected. Use `--exclusive` and pass `-c` on the `srun` step; pipeline jobs need
  `--ntasks=<nodes>`.
- **JUPITER power cap:** GH200 modules are capped at 680 W by design; lowering the CPU cap
  (`sbatch --comment`) gives the GPU more.
- **bprod needs >= 65 nodes:** use `--nodes=65` with `TRAIN_NODES=64`; the spare node is idle.
  It also needs >= 31,280 GB per job: `--mem=482G` per node (480G is rejected with `QOSMinMemory`).
- **Compile cache** is per job and per pipeline stage in node-local `/tmp` (a shared Lustre cache
  raced). The first step of a stage takes ~5 min (compile + data warmup); that is normal.

## Running training

### One stage

```bash
CONFIG_FILE=configs/leonardo/elliot/repro_s3_64n.toml TRAIN_NODES=64 \
PYTHONPATH=<energon8>:<pylibs/site>:. TRAIN_ARGS="--training.save-steps 500" \
  sbatch --nodes=65 --qos=boost_qos_bprod --time=24:00:00 --exclude=<bad nodes> scripts/multinode_leo.sh
```

`TRAIN_ARGS` overrides config fields (`--section.field-name value`).

### Several stages in one allocation (S2 -> S3)

`scripts/pipeline_leo.sh` runs the `STAGES` configs back to back, one torchrun each. Stage i+1
starts from stage i's final DCP checkpoint (`--training.init-dcp`), so no HF conversion sits between
stages; each finished stage gets its HF export from a separate 1-node debug job. Finished stages are
skipped, so it is restartable. `CHAIN=N` queues up to N follow-up jobs for the walltime case.

Submit with the smoke test in front:

```bash
STAGES="configs/leonardo/elliot/repro_s2_64n_clean.toml configs/leonardo/elliot/repro_s3_64n_clean.toml" \
TRAIN_NODES=64 CHAIN=3 PYTHONPATH=<energon8>:<pylibs/site>:. \
  scripts/submit_pipeline_leo.sh --nodes=65 --qos=boost_qos_bprod --time=24:00:00
```

It queues one 2-node debug job per stage (`SMOKE_STEPS=20` each, same configs and handoff, output in
`SMOKE_DIR`) and the full run at the same time. The full run builds queue priority meanwhile, then
trains only after `SMOKE_DIR/PASSED` exists. On a JUPITER login node the same script submits
`pipeline_jup.sh`. To smoke-test without queueing the full run, submit `pipeline_leo.sh` yourself
with `SMOKE_STEPS` / `SMOKE_DIR` set, one job per stage chained `afterok`.

Every stage config must have its **own `output_dir`**: a run pointed at an existing output dir
resumes from whatever checkpoint is there.

**Every long run goes through `pipeline_leo.sh` with `CHAIN>=1`** (one stage = one entry in
`STAGES`), never plain `multinode_leo.sh`. The `afterany` successor is queued at the start, so it
also covers crashes, node failures and hangs, not only the walltime; it is cancelled when every
stage is done. 244618 (plain launcher) died on a head-node store timeout and sat dead for 10 h.

### Walltime, resume, data position

- 10 min before the walltime Slurm sends SIGUSR1; the job script touches
  `$LOG_DIR/stop_<jobid>` and training saves and exits. `touch` it by hand for a clean stop.
- A checkpoint is complete only when `checkpoint-step-N/.metadata` exists (written last).
- Resume: `--training.resume-checkpoint --training.start-step N`. With
  `dataloader_state_rank*.pth` in the checkpoint (code from c0ab752 on) the data position restores
  exactly; this needs the **same node count**. Without it, add `--data.seed-offset N` so the
  resume reshuffles instead of replaying steps 1..N.

## HPC management

### Code snapshots

Jobs read the code when they start, so they run from a frozen copy:

```bash
S=<purpose>_<yyyymmdd>_<commit>
git archive --prefix=$S/ HEAD | ssh leonardo "cd <large>/code_snapshots && tar -x && chmod -R a-w $S"
```

Submit from inside the snapshot. JUPITER: `/e/project1/open-sci-mm/ockier1/code_snapshots`.

### Bad nodes

`<large>/bad_nodes.txt` holds one `<node> <date> <reason>` per line; `#` lines are suspects, not
excluded. Pass it to **every** sbatch:

```bash
--exclude=$(grep -v '^#' bad_nodes.txt | awk 'NF{print $1}' | paste -sd,)
```

Add a node only for a node-specific fault (prolog failure, EIO or bad data on one rank). Do not add
nodes for cluster-wide failures.

### Reading failures

| Symptom | Meaning | Action |
|---|---|---|
| `ncclOsSocketPollConnect ... Network is unreachable` on many nodes, then watchdog timeout | cluster network fault | not our bug; resubmit once, then wait or report to the centre |
| `DistNetworkError` at c10d rendezvous to `<node>:29500` | the head node is unreachable | resubmit excluding that node for that job only |
| Pending `QOSGrpNodeLimit` | the project or QOS node cap is in use | wait; `squeue -A <account>` shows who holds it |
| Pending `Priority` with no `squeue --start` estimate | low-priority QOS | small CPU work fits in `boost_qos_dbg` chunks |
| Prolog failure or one rank with EIO / bad marshal data | bad node | add to `bad_nodes.txt` |
| `PIL.UnidentifiedImageError` a few times | broken images in the data | harmless; the loader skips them |
| `'NoneType' object has no attribute 'SimpleQueue'` at exit | energon worker shutdown during interpreter exit | harmless if "checkpoint ... saved" came first |

### Monitoring and chains

- `sacct -X -j <id> -o JobID,State,Elapsed,Reason`; `squeue --start` for estimates.
- Logs: `<LEO_BASE>/logs/<jobname>_<jobid>.out`. Training lines look like
  `<time> - <step> - loss ... tps ... mfu ... mem ...`.
- Prefer dependency chains (`afterok` / `afterany`, `--kill-on-invalid-dep=yes`) over babysitting.
  Long CPU work on Leonardo can run as 30-min `boost_qos_dbg` jobs that resubmit themselves until a
  marker file says done (example: `code_snapshots/contam_leo_*/scan_dbg.sh`).
- HPC tracker dashboard (smol, `/hpc`): only runs with `dashboard = true` under `[training]` show up
  (the trainer prints it in its `Training(...)` startup line). Set it on main training runs only, not
  smoke tests, evals or ablations. Code older than fe8aa69 rejects the field; don't start it with one of
  the new TOMLs. The tracker parses the step, `checkpoint at step N saved`, `loaded ... weights from`
  and `Training(... output_dir=..., total_steps=...)` lines: changing them breaks the dashboard.
- `stage = "S1" | "S2" | "S3"` under `[training]`: the recipe stage the run trains. It goes into the
  manifest and the export stamps, and labels the run on the tracker. A pipeline job's position index is
  a *part* ("part 2/2" in its log), not a stage. Code older than the commit that added it rejects the field.
- Run manifest (`train/manifest.py`): rank 0 keeps `<output_dir>/run.json` (run id, recipe stage, parent
  run and step, one entry per job and per checkpoint), rewritten atomically; a failed write only logs a
  warning. `utils/dcp_to_hf.py` stamps every HF export with `elliot_run.json` (run, run id, step,
  source checkpoint), so a copy of the export still says where it came from. Keep both: the tracker
  ties evals to runs through them. Self-check: `python -m train.manifest`.

### Evaluation

Conversion and evals run from the `elliot-vllm-eval` checkout under `LEO_BASE`, not from this repo:
`checks/convert_elliot.sh <run_dir> <step>` (DCP -> HF -> `stepN_vllm`, debug job), then
`checks/eval16_corr.sh` with `M=<model> NAME=<name>` (4 nodes, ~23 min, fits the debug QOS).
Results go to `evals/elliot/<NAME>`; tabulate with `eval/report/tab.py <dirs...>`. Use the
corrected protocol (letter_only, 128 tokens) for every comparison: the older reference dirs were
evaluated with 20 tokens and are not comparable.

### W&B

Compute nodes have no internet, so runs log offline and are synced from the workstation
(`scripts/sync_wandb_{leo,jup}.sh`). Pick the project by experiment family, never the default:
`elliot_v12_repro` holds only the core Leonardo S1/S2/S3 chain; `_smoke`, `_perf`, `_variants` and
`_clean` take the rest. Moving runs between projects: GraphQL `moveRuns`.

### Data decontamination

S2/S3 mixes have `*_clean.yaml` variants whose manifests drop every sample whose image matches an
eval benchmark (sha256 exact, or dHash <= 2 and pHash <= 2; IDL pages by DocVQA document). The
parquets are unchanged; only the manifest tars are rewritten, under `elliot_data/clean_v12` on each
cluster.
