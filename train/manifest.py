"""Run manifest: `<output_dir>/run.json`, the run's identity, jobs and checkpoints for the HPC tracker.

Rank 0 rewrites the whole file atomically at job start, after every checkpoint and at the end, so
a reader never sees half a file. HF exports of a checkpoint get `elliot_run.json` (see
`stamp_export`): run.json stays in the output dir, the stamp travels with every copy of the export.
"""

import json
import os
import re
import time
import uuid
from pathlib import Path

MANIFEST, STAMP = "run.json", "elliot_run.json"
_CKPT = re.compile(r"^(?P<run>.+)/checkpoint-step-(?P<step>\d+)/?$")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def origin(path: str | None, step: int | None = None) -> dict | None:
    """Where weights came from: a run's DCP checkpoint, a stamped HF export (its run and step), or a plain model dir."""
    if not path or path in ("NULL", ""):
        return None
    path = os.path.realpath(path)
    m = _CKPT.match(path)
    if m:
        return {"run": m["run"], "step": int(m["step"]), "path": path}
    stamp = _read(Path(path) / STAMP)
    if stamp:
        return {"run": stamp["run"], "run_id": stamp.get("run_id"), "step": stamp["step"], "path": path}
    return {"run": None, "step": step, "path": path}


def _job() -> dict:
    env = os.environ.get
    return {"job_id": env("SLURM_JOB_ID"), "cluster": env("SLURM_CLUSTER_NAME"),
            "nodes": int(env("SLURM_JOB_NUM_NODES", "0")) or None, "code_dir": os.getcwd()}


def start(out: str, *, total_steps: int, dashboard: bool, stage: str, start_step: int, parent: dict | None) -> None:
    path = Path(out) / MANIFEST
    m = _read(path) or {"schema": 1, "run_id": uuid.uuid4().hex, "name": Path(out).name,
                        "output_dir": os.path.realpath(out), "created_at": _now(),
                        "parent": parent, "jobs": [], "checkpoints": []}
    m.update(total_steps=total_steps, dashboard=dashboard, stage=stage or None)
    m["jobs"].append({**_job(), "started_at": _now(), "start_step": start_step})
    _write(path, m)


def checkpoint(out: str, step: int, **extra) -> None:
    path = Path(out) / MANIFEST
    m = _read(path)
    if m is None:  # no start(): a tool outside the trainer saved; nothing to attach the checkpoint to
        return
    m["checkpoints"] = [c for c in m["checkpoints"] if c["step"] != step]
    m["checkpoints"].append({"step": step, "path": os.path.join(m["output_dir"], f"checkpoint-step-{step}"),
                             "saved_at": _now(), "job_id": os.environ.get("SLURM_JOB_ID"), **extra})
    _write(path, m)


def end(out: str, step: int) -> None:
    path = Path(out) / MANIFEST
    m = _read(path)
    if m and m["jobs"]:
        m["jobs"][-1].update(ended_at=_now(), end_step=step)
        _write(path, m)


def stamp_export(ckpt_dir: str, out: str) -> dict:
    """Write `<out>/elliot_run.json`: which run and step these HF weights are. Overwrites a stamp copied from a base."""
    o = origin(ckpt_dir)
    manifest = _read(Path(o["run"]) / MANIFEST) if o["run"] else None
    stamp = {"schema": 1, "run": o["run"], "run_id": manifest and manifest["run_id"],
             "name": manifest and manifest["name"], "stage": manifest and manifest.get("stage"), "step": o["step"],
             "source_checkpoint": o["path"], "exported_at": _now()}
    _write(Path(out) / STAMP, stamp)
    return stamp


if __name__ == "__main__":  # self-check: python -m train.manifest
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        run = Path(d, "elliot_s2")
        run.mkdir()
        start(str(run), total_steps=10, dashboard=True, stage="S2", start_step=0, parent=None)
        checkpoint(str(run), 5, tokens_seen=123)
        checkpoint(str(run), 5, tokens_seen=124)  # re-save of a step replaces it
        start(str(run), total_steps=10, dashboard=True, stage="S2", start_step=5, parent=None)  # resume job
        checkpoint(str(run), 10)
        end(str(run), 10)
        m = _read(run / MANIFEST)
        assert [c["step"] for c in m["checkpoints"]] == [5, 10] and m["checkpoints"][0]["tokens_seen"] == 124
        assert len(m["jobs"]) == 2 and m["jobs"][1]["end_step"] == 10 and "ended_at" not in m["jobs"][0]

        exp = run / "models" / "step10"
        exp.mkdir(parents=True)
        (run / "checkpoint-step-10").mkdir()
        s = stamp_export(str(run / "checkpoint-step-10"), str(exp))
        assert (s["run"], s["step"], s["run_id"], s["stage"]) == (str(run.resolve()), 10, m["run_id"], "S2")
        # an S3 run starting from that export resolves to S2 at step 10
        assert origin(str(exp)) == {"run": str(run.resolve()), "run_id": m["run_id"], "step": 10, "path": str(exp.resolve())}
        assert origin(str(run / "checkpoint-step-10"))["step"] == 10 and origin("NULL") is None
        assert origin(d)["run"] is None
    print("manifest ok")
