from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.energon_dataloader import cap_image_size
from data.model_batch import fold_video_frames, mrope_positions
from data.video_decode import decode_video_frames

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
PAD_TO = 512
PLACEHOLDER_RE = re.compile(r"<(?:image|video)>\s*")


def _norm(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return re.sub(r"\s+", " ", s.strip().lower()).strip(".,!?;:\"'")


def _mc_letter(s: str) -> str | None:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    m = re.match(r"^(?:\(?([A-E])\)?)(?:[\.\)\:\s]|$)", s)
    return m.group(1) if m else None


def _load_model(args, device: torch.device, dtype: torch.dtype):
    from models.qwen3_5.checkpoint import build_meta, load_hf, materialize

    cfg_path = Path(args.model) / "config.json"
    raw = json.loads(cfg_path.read_text())
    model_type = raw["model_type"]

    model = build_meta(
        args.model,
        seq_len=args.max_model_len,
        image_positions=args.image_positions if model_type == "elliot_vlm" else "mrope",
    )
    materialize(model, torch.device("cpu"))
    if args.dcp_ckpt:
        import torch.distributed.checkpoint as dcp

        state = {"model": model.state_dict()}
        dcp.load(state, checkpoint_id=args.dcp_ckpt)
        model.load_state_dict(state["model"])
    else:
        load_hf(model, args.model)

    for p in model.parameters():
        p.data = p.data.to(device=device, dtype=dtype)
    for b in model.buffers():
        b.data = b.data.to(device=device)
    model.retie_weights()
    model.eval()

    if model_type == "elliot_vlm":
        from models.elliot.configs import qwen_style_hf_config

        raw = qwen_style_hf_config(raw)
    image_id = raw["image_token_id"]
    video_id = raw["video_token_id"]
    merge = raw["vision_config"]["spatial_merge_size"]
    return model, image_id, video_id, merge


@contextmanager
def _embeddings_in(model):
    emb = model.tok_embeddings
    model.tok_embeddings = None
    try:
        yield emb
    finally:
        model.tok_embeddings = emb


def _decode_video(path: str, *, fps: float, max_frames: int, max_side: int):
    from megatron.energon.av import AVDecoder

    with open(path, "rb") as f:
        dec = AVDecoder(f)
        return decode_video_frames(dec, fps=fps, max_frames=max_frames, max_side=max_side)


@torch.no_grad()
def generate_one(
    model,
    proc,
    *,
    video_path: str,
    prompt: str,
    image_id: int,
    video_id: int,
    merge: int,
    device: torch.device,
    dtype: torch.dtype,
    fps: float,
    max_frames: int,
    max_side: int,
    max_image_size: int,
    max_new_tokens: int,
    stop_ids: set[int],
    no_think: bool = False,
) -> tuple[str, int, float]:
    from transformers.video_utils import VideoMetadata

    frames, eff_fps = _decode_video(video_path, fps=fps, max_frames=max_frames, max_side=max_side)
    frames = [cap_image_size(f, max_image_size) for f in frames]

    messages = [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]},
    ]
    ct_kwargs = {"enable_thinking": False} if no_think else {}
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **ct_kwargs)
    inputs = proc(
        text=[text],
        videos=[frames],
        video_metadata=[
            VideoMetadata(
                total_num_frames=len(frames),
                fps=float(eff_fps),
                frames_indices=list(range(len(frames))),
            )
        ],
        do_sample_frames=False,
        padding=False,
        return_tensors="pt",
    )

    ids = inputs["input_ids"][0]
    ids, pv, grid = fold_video_frames(
        ids,
        None,
        None,
        inputs["pixel_values_videos"],
        inputs["video_grid_thw"],
        image_token_id=image_id,
        video_token_id=video_id,
    )

    ids_dev = ids.to(device)
    pv_dev = pv.to(device=device, dtype=dtype)
    grid_dev = grid.to(device)

    x = model._prepare_multimodal_embeds(
        ids_dev,
        pixel_values=pv_dev,
        grid_thw=grid_dev,
        special_tokens={"image_id": image_id},
    )

    pad_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    new: list[int] = []
    with _embeddings_in(model) as emb:
        for _ in range(max_new_tokens):
            all_ids = torch.cat([ids_dev, ids_dev.new_tensor(new)]) if new else ids_dev
            n = all_ids.shape[0]
            pad = -n % PAD_TO
            ids_p = torch.cat([all_ids, all_ids.new_full((pad,), pad_id)])
            x_p = torch.cat([x, emb(ids_p[n:])]) if pad else x
            mrope = mrope_positions(
                ids_p.cpu(),
                torch.tensor([0, n + pad]),
                grid,
                image_token_id=image_id,
                video_token_id=video_id,
                spatial_merge_size=merge,
            ).to(device)
            pos = torch.arange(n + pad, device=device)
            inp, _, extra = model.preprocess_inputs(
                {"input": x_p, "labels": ids_p, "positions": pos, "mrope_positions": mrope}
            )
            logits = model(inp, **extra)
            nxt = int(logits[n - 1].float().argmax())
            if nxt in stop_ids:
                break
            new.append(nxt)
            x = torch.cat([x, emb(ids_dev.new_tensor([nxt]))])

    answer = proc.tokenizer.decode(new, skip_special_tokens=True).strip()
    return answer, len(frames), eff_fps


def _load_dataset_items(ann_path: str, video_root: str, limit: int) -> list[dict]:
    with open(ann_path) as f:
        rows = json.load(f) if ann_path.endswith(".json") else [json.loads(line) for line in f if line.strip()]

    by_name: dict[str, str] = {}
    for root, _, files in os.walk(video_root):
        for fn in files:
            by_name.setdefault(fn, os.path.join(root, fn))

    items = []
    for row in rows:
        vid = row.get("video")
        if not vid:
            continue
        path = os.path.join(video_root, vid)
        if not os.path.isfile(path):
            path = by_name.get(os.path.basename(vid), "")
        if not path or not os.path.isfile(path):
            continue
        convs = row.get("conversations") or row.get("messages") or []
        q = a = None
        for turn in convs:
            role = str(turn.get("from") or turn.get("role") or "").lower()
            val = turn.get("value") or turn.get("content") or ""
            if isinstance(val, list):
                val = " ".join(p if isinstance(p, str) else p.get("text", "") for p in val)
            val = PLACEHOLDER_RE.sub("", val).strip()
            if role in ("human", "user") and q is None:
                q = val
            elif role in ("gpt", "assistant") and q is not None and a is None:
                a = val
                break
        if q is not None:
            items.append({"id": row.get("id", str(len(items))), "video": path, "prompt": q, "gt": a})
            if limit > 0 and len(items) >= limit:
                break
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF snapshot directory (used for config + weights unless --dcp-ckpt)")
    ap.add_argument("--dcp-ckpt", default=None, help="Optional DCP training checkpoint dir to load weights from")
    ap.add_argument("--processor-dir", default=None, help="HF processor dir (defaults to --model)")
    ap.add_argument("--chat-template", default=None, help="Optional Jinja chat template override")
    ap.add_argument("--no-think", action="store_true", help="Pass enable_thinking=False to apply_chat_template")
    ap.add_argument("--image-positions", default="mrope", choices=["mrope", "1d"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-image-size", type=int, default=4096)
    # Single-video mode
    ap.add_argument("--video", default=None, help="Single video path for interactive check")
    ap.add_argument("--prompt", default="Describe what happens in this video.")
    # Dataset mode
    ap.add_argument("--ann", default=None, help="LLaVA-Video / ShareGPT .json or .jsonl file")
    ap.add_argument("--video-root", default=None, help="Root directory containing video files")
    ap.add_argument("--limit", type=int, default=20, help="Max samples to evaluate (0 = all)")
    ap.add_argument("--out", default=None, help="Optional JSONL file to save predictions")
    args = ap.parse_args()

    if not args.video and not (args.ann and args.video_root):
        ap.error("Provide either --video or both --ann and --video-root")

    from transformers import AutoProcessor

    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)

    proc = AutoProcessor.from_pretrained(args.processor_dir or args.model)
    if args.chat_template:
        proc.chat_template = Path(args.chat_template).read_text()
    stop_ids = {proc.tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS}

    t0 = time.perf_counter()
    model, image_id, video_id, merge = _load_model(args, device, dtype)
    print(f"Loaded model in {time.perf_counter() - t0:.1f}s ({args.dcp_ckpt or args.model})", flush=True)

    if args.video:
        items = [{"id": Path(args.video).stem, "video": args.video, "prompt": args.prompt, "gt": None}]
    else:
        items = _load_dataset_items(args.ann, args.video_root, args.limit)
        print(f"Evaluating {len(items)} samples from {args.ann}", flush=True)

    out_f = open(args.out, "w") if args.out else None
    matched = mc_matched = total_mc = total_with_gt = 0
    try:
        for i, item in enumerate(items, 1):
            ts = time.perf_counter()
            pred, n_frames, eff_fps = generate_one(
                model,
                proc,
                video_path=item["video"],
                prompt=item["prompt"],
                image_id=image_id,
                video_id=video_id,
                merge=merge,
                device=device,
                dtype=dtype,
                fps=args.fps,
                max_frames=args.max_frames,
                max_side=args.max_side,
                max_image_size=args.max_image_size,
                max_new_tokens=args.max_new_tokens,
                stop_ids=stop_ids,
                no_think=args.no_think,
            )
            dt = time.perf_counter() - ts
            rec = {**item, "pred": pred, "n_frames": n_frames, "eff_fps": round(eff_fps, 3), "time_s": round(dt, 2)}
            if item["gt"] is not None:
                ok = _norm(pred) == _norm(item["gt"])
                rec["exact_match"] = ok
                total_with_gt += 1
                matched += int(ok)
                gt_l = _mc_letter(item["gt"])
                if gt_l is not None:
                    total_mc += 1
                    mc_ok = _mc_letter(pred) == gt_l
                    rec["mc_match"] = mc_ok
                    mc_matched += int(mc_ok)
            if out_f:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
            tag = "OK" if (rec.get("mc_match") if "mc_match" in rec else rec.get("exact_match")) else "MISS"
            gt_str = f" | GT: {item['gt']!r} ({tag})" if item["gt"] is not None else ""
            print(f"[{i}/{len(items)}] ({n_frames}f@{eff_fps:.2f}fps, {dt:.2f}s) Q: {item['prompt'][:80]!r}\n"
                  f"    PRED: {pred!r}{gt_str}", flush=True)
    finally:
        if out_f:
            out_f.close()

    if total_with_gt:
        print(f"\nNormalized exact match: {matched}/{total_with_gt} ({100.0 * matched / total_with_gt:.1f}%)", flush=True)
    if total_mc:
        print(f"Multiple-choice letter match: {mc_matched}/{total_mc} ({100.0 * mc_matched / total_mc:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
