"""DCP checkpoint of a training run -> HF safetensors snapshot.

    python utils/dcp_to_hf.py <checkpoint-step-N dir> <base HF snapshot> <out dir>

Replaces the key-prefix conversion scripts for this model: torchtitan's module
tree splits HF's fused tensors (GDN in_proj_qkv / conv1d, ViT qkv) and renames
modules, so the state-dict adapter does the conversion. The base snapshot gives
the model config and supplies every non-weight file (config, tokenizer, templates).
Single process, CPU.
"""

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.qwen3_5.checkpoint import build_meta, materialize, state_dict_adapter
from train.manifest import STAMP, stamp_export

def convert(ckpt_dir: Path, base: Path, out: Path, dtype: torch.dtype = torch.bfloat16) -> None:
    model = build_meta(base, seq_len=1024)  # seq_len only sizes RoPE caches
    materialize(model, "cpu")
    model_sd = model.state_dict()
    # the trainer saves {"model": model, ...}; DCP loads a matching nested dict
    state = {"model": model_sd}
    dcp.load(state, checkpoint_id=str(ckpt_dir))
    model.load_state_dict(state["model"])
    model.retie_weights()

    hf_sd = state_dict_adapter(model)(model.config, str(base)).to_hf(model.state_dict())
    hf_sd = {k: v.to(dtype).contiguous() for k, v in hf_sd.items()}
    # ElliotVL snapshots store the tied lm_head as its own (identical) tensor; keep the base's key set
    base_keys = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    head, embed = "language_model.lm_head.weight", "language_model.model.embed_tokens.weight"
    if head in base_keys and head not in hf_sd and embed in hf_sd:
        hf_sd[head] = hf_sd[embed].clone()

    out.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        # weights come from the checkpoint: skip the base's shards, their index and its provenance
        if f.is_file() and f.suffix != ".safetensors" and f.name not in (
                "model.safetensors.index.json", STAMP, "SOURCE_CHECKPOINT"):
            shutil.copy2(f, out / f.name)
        elif f.is_dir():  # e.g. image_processor/ (processor_config.json points into it), examples/
            shutil.copytree(f, out / f.name, dirs_exist_ok=True)
    total = save_sharded(hf_sd, out)
    stamp_export(str(ckpt_dir), str(out))  # elliot_run.json: run + step, travels with copies of the export
    print(f"wrote {len(hf_sd)} tensors, {total / 2**30:.2f} GiB -> {out}")


def save_sharded(sd: dict, out: Path, shard_bytes: int = 5 * 2**30) -> int:
    """HF-style model-0000i-of-0000N.safetensors shards (<= shard_bytes each), written in parallel:
    one 19 GB file is a single write stream to one Lustre OST; shards also upload in parallel."""
    shards, cur, size = [], {}, 0
    for k, v in sd.items():
        n = v.numel() * v.element_size()
        if cur and size + n > shard_bytes:
            shards.append(cur); cur, size = {}, 0
        cur[k] = v; size += n
    shards.append(cur)
    names = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
    with ThreadPoolExecutor(len(shards)) as ex:  # safetensors writes outside the GIL
        list(ex.map(lambda a: save_file(a[0], str(out / a[1]), metadata={"format": "pt"}), zip(shards, names)))
    total = sum(v.numel() * v.element_size() for v in sd.values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total},
         "weight_map": {k: n for sh, n in zip(shards, names) for k in sh}}, indent=2))
    return total

if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
