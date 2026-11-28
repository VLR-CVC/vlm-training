import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.tensor import DTensor, distribute_tensor

from train.logger import logger

from models.qwen3_5.model import Qwen35Model
from models.qwen3_5.state_dict_adapter import (
    is_local_only_state,
    Qwen35StateDictAdapter,
)

def _snapshot_is_multimodal(snapshot: str | Path) -> bool:
    """Does this HF snapshot nest its decoder under `model.language_model.*`?"""
    config = Path(snapshot) / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"{config}: needed to tell a VLM snapshot from a text-only one")
    return "vision_config" in json.loads(config.read_text())

@torch.no_grad()
def load_text_weights(model: Qwen35Model, snapshot: str | Path) -> None:
    source_config = model.config
    if not _snapshot_is_multimodal(snapshot):
        source_config = replace(source_config, vision_encoder=None)
    adapter = Qwen35StateDictAdapter(source_config, str(snapshot))
    decoder = {k: v for k, v in model.state_dict().items() if not k.startswith("vision_encoder.")}

    hf_state_dict = adapter.to_hf(decoder)
    # A vocab padded past the snapshot's (ElliotNext: Prelude's 262145 -> 262272, its
    # pretraining TP padding) loads the real rows into full tensors and zeroes the rest
    hf = json.loads((Path(snapshot) / "config.json").read_text())
    src_vocab = hf.get("text_config", hf).get("vocab_size")
    padded = {
        k: hf_state_dict.pop(k)
        for k in list(hf_state_dict)
        if k.endswith(("embed_tokens.weight", "lm_head.weight"))
        and src_vocab is not None and hf_state_dict[k].shape[0] > src_vocab
    }
    reader = lambda: HuggingFaceStorageReader(str(snapshot))
    dcp.load(hf_state_dict, storage_reader=reader())
    if padded:
        rows = {k: torch.empty(src_vocab, *v.shape[1:], dtype=v.dtype) for k, v in padded.items()}
        dcp.load(rows, storage_reader=reader())
        for k, param in padded.items():
            table = torch.zeros(param.shape, dtype=param.dtype)
            table[:src_vocab] = rows[k]
            _copy_param(param, table)
            hf_state_dict[k] = param
        logger.info(f"vocab {src_vocab} -> {param.shape[0]}: padded rows zero ({sorted(padded)})")
    loaded = adapter.from_hf(hf_state_dict)

    missing = {k for k in set(decoder) - set(loaded) if not is_local_only_state(k)}
    if model.enable_weight_tying:
        missing.discard("tok_embeddings.weight")
    if missing:
        raise KeyError(
            f"text snapshot {snapshot} did not provide: {sorted(missing)[:10]} ... "
            "(is it the matching architecture? the decoder must have the same depth, "
            "width and head layout as the VLM's text config)"
        )
    model.load_state_dict(loaded, strict=False)
    model.retie_weights()

@torch.no_grad()
def load_native_vision(model: Qwen35Model, snapshot: str | Path) -> None:
    if model.vision_encoder is None:
        raise ValueError("model has no vision encoder to load into")
    if not _snapshot_is_multimodal(snapshot):
        raise ValueError(f"{snapshot} has no vision_config: no native tower to take")

    adapter = Qwen35StateDictAdapter(model.config, str(snapshot))
    tower = {
        k: v
        for k, v in model.state_dict().items()
        if k.startswith("vision_encoder.") and "merger" not in k
    }
    if not tower:
        raise ValueError("no non-projector vision parameters to fill")

    hf_state_dict = adapter.to_hf(tower)
    dcp.load(hf_state_dict, storage_reader=HuggingFaceStorageReader(str(snapshot)))
    loaded = adapter.from_hf(hf_state_dict)

    missing = set(tower) - set(loaded)
    if missing:
        raise KeyError(
            f"snapshot {snapshot} did not provide: {sorted(missing)[:10]} ... "
            "(the towers must agree on depth, width and patch size)"
        )
    model.load_state_dict(loaded, strict=False)
    fresh = sorted(n for n, _ in model.named_parameters()
                   if n.startswith("vision_encoder.") and "merger" in n)
    logger.info(
        f"native ViT: loaded {len(loaded)} tensors from {snapshot}, left "
        f"{len(fresh)} randomly initialised (merger + DeepStack)"
    )

@torch.no_grad()
def load_vision_weights(model: Qwen35Model, snapshot: str | Path) -> None:
    """Dispatch on what the snapshot actually is, rather than on a second config
    flag that could disagree with the path it sits next to."""
    config = Path(snapshot) / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"{config}: needed to pick a vision loader")
    hf = json.loads(config.read_text())
    model_type = hf.get("model_type", "")
    if "RADIOModel" in hf.get("architectures", []):
        return load_radio_vision(model, snapshot)
    if model_type.startswith("siglip"):
        return load_siglip_vision(model, snapshot)
    return load_native_vision(model, snapshot)

_BLOCK_MAP = {
    "layer_norm1.weight": "norm1.weight",
    "layer_norm1.bias": "norm1.bias",
    "layer_norm2.weight": "norm2.weight",
    "layer_norm2.bias": "norm2.bias",
    "self_attn.q_proj.weight": "attn.wq.weight",
    "self_attn.q_proj.bias": "attn.wq.bias",
    "self_attn.k_proj.weight": "attn.wk.weight",
    "self_attn.k_proj.bias": "attn.wk.bias",
    "self_attn.v_proj.weight": "attn.wv.weight",
    "self_attn.v_proj.bias": "attn.wv.bias",
    "self_attn.out_proj.weight": "attn.proj.weight",
    "self_attn.out_proj.bias": "attn.proj.bias",
    "mlp.fc1.weight": "mlp.linear_fc1.weight",
    "mlp.fc1.bias": "mlp.linear_fc1.bias",
    "mlp.fc2.weight": "mlp.linear_fc2.weight",
    "mlp.fc2.bias": "mlp.linear_fc2.bias",
}

_SKIP_PREFIXES = ("head.",)


def _vit_params(model) -> dict:
    # SAC (checkpoint_wrapper) and compile wrap modules and insert these into parameter names
    return {
        n.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", ""): p
        for n, p in model.named_parameters()
    }


def _copy_param(param: torch.Tensor, tensor: torch.Tensor) -> None:
    source = tensor.to(dtype=param.dtype, device=param.device)
    if isinstance(param, DTensor):
        # every rank holds the full tensor: split locally, no scatter. The scatter path
        # asserts on uneven _StridedShard splits (FSDP2 x TP: 262272 rows over 2 x 128
        # ranks, Leonardo job 65448389)
        source = distribute_tensor(
            source, param.device_mesh, param.placements, src_data_rank=None
        )
    param.copy_(source)


# Qwen processor pixel normalisation, (x - 0.5) / 0.5 per channel: C-RADIO normalises [0, 1]
# pixels itself (CLIP mean/std), so that affine map is folded into the patch embedding
QWEN_PIXEL_MEAN = QWEN_PIXEL_STD = 0.5


@torch.no_grad()
def load_radio_vision(model: Qwen35Model, snapshot: str | Path) -> None:
    """NVIDIA C-RADIO (timm ViT, e.g. nvidia/C-RADIOv4-H) into a `pos_embed = "radio_cpe"` ViT.
    Dropped: the summary/adaptor heads (the CLS outputs are discarded before the merger).
    RADIO has no final norm, so the merger's pre-merge norm starts at 1/0."""
    from safetensors.torch import load_file

    encoder = model.vision_encoder
    if encoder is None:
        raise ValueError("model has no vision encoder to load into")
    pre = "radio_model."
    src = {
        k.removeprefix(pre): v
        for f in sorted(Path(snapshot).glob("*.safetensors"))
        for k, v in load_file(str(f)).items()
        if k.startswith(pre)
    }
    params = _vit_params(model)
    loaded = []

    def copy_to(name, tensor):
        param = params[name]
        if param.shape != tensor.shape:
            raise ValueError(
                f"shape mismatch for {name}: model {tuple(param.shape)}, RADIO {tuple(tensor.shape)}"
            )
        _copy_param(param, tensor)
        loaded.append(name)

    cfg = encoder.config
    p, c, t, d = cfg.patch_size, cfg.in_channels, cfg.temporal_patch_size, cfg.dim
    # patch embedding: Linear over (c, yy, xx) patches, no bias. RADIO sees (x01 - m) / s with
    # x01 = x * QWEN_PIXEL_STD + QWEN_PIXEL_MEAN: W' = W * std_q / s, b' = W @ ((mean_q - m) / s)
    w = src["model.patch_generator.embedder.weight"].double().reshape(d, c, p, p)
    m = src["input_conditioner.norm_mean"].double().view(1, c, 1, 1)
    sd = src["input_conditioner.norm_std"].double().view(1, c, 1, 1)
    bias = (w * (QWEN_PIXEL_MEAN - m) / sd).sum(dim=(1, 2, 3))
    w = w * QWEN_PIXEL_STD / sd
    copy_to(
        "vision_encoder.patch_embed.weight",
        (w.unsqueeze(2).repeat(1, 1, t, 1, 1) / t).reshape(d, -1).float(),
    )
    copy_to("vision_encoder.patch_embed.bias", bias.float())
    copy_to("vision_encoder.pos_embed", src["model.patch_generator.pos_embed"][0])
    copy_to("vision_encoder.cls_token", src["model.patch_generator.cls_token.token"])

    n_src = len({int(k.split(".")[2]) for k in src if k.startswith("model.blocks.")})
    if n_src != len(encoder.layers):
        raise ValueError(
            f"depth differs: RADIO has {n_src} blocks, model wants {len(encoder.layers)}"
        )
    for i in range(n_src):
        b, o = f"model.blocks.{i}.", f"vision_encoder.layers.{i}."
        for wb in ("weight", "bias"):
            for q, x in zip(("wq", "wk", "wv"), src[b + "attn.qkv." + wb].chunk(3)):
                copy_to(o + f"attn.{q}.{wb}", x)
            for sname, dname in (
                ("attn.proj", "attn.proj"),
                ("mlp.fc1", "mlp.linear_fc1"),
                ("mlp.fc2", "mlp.linear_fc2"),
                ("norm1", "norm1"),
                ("norm2", "norm2"),
            ):
                copy_to(o + f"{dname}.{wb}", src[b + f"{sname}.{wb}"])
    fresh = sorted(n for n in params if n.startswith("vision_encoder.") and n not in set(loaded))
    logger.info(
        f"C-RADIO -> ViT: loaded {len(loaded)} tensors across {n_src} blocks, "
        f"left {len(fresh)} randomly initialised: {fresh[:4]}{' ...' if len(fresh) > 4 else ''}"
    )


@torch.no_grad()
def load_siglip_vision(model: Qwen35Model, snapshot: str | Path) -> None:
    """Transfer a SigLIP2 vision tower (fixed-resolution `siglip` or NaFlex `siglip2`)
    into our ViT"""
    from safetensors import safe_open

    encoder = model.vision_encoder
    if encoder is None:
        raise ValueError("model has no vision encoder to load into")

    # Read the tensors directly: `SiglipVisionModel` builds a Conv2d patch embedding
    # and cannot hold a NaFlex (`siglip2`) checkpoint, whose patch embedding is a Linear.
    src = {}
    for f in sorted(Path(snapshot).glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                if k.startswith("vision_model."):
                    src[k.removeprefix("vision_model.")] = s.get_tensor(k)
    if not src:
        raise ValueError(f"{snapshot}: no vision_model.* tensors in its safetensors files")
    params = _vit_params(model)
    loaded: list[str] = []

    def copy_to(name: str, tensor: torch.Tensor) -> None:
        param = params.get(name)
        if param is None:
            raise KeyError(f"no such parameter: {name}")
        # `param.shape` is the global shape on a DTensor too, so this compares like
        # with like whether or not the model has been sharded already.
        if param.shape != tensor.shape:
            raise ValueError(
                f"shape mismatch for {name}: model wants {tuple(param.shape)}, "
                f"SigLIP2 gives {tuple(tensor.shape)}. The towers must agree on "
                "hidden size, patch size and MLP width -- check the SigLIP2 variant."
            )
        source = tensor.to(dtype=param.dtype, device=param.device)
        if isinstance(param, DTensor):
            source = distribute_tensor(source, param.device_mesh, param.placements)
        param.copy_(source)
        loaded.append(name)

    cfg = encoder.config
    # --- patch embedding: Conv2d -> inflated Conv3d -> Linear ------------------
    pe = src["embeddings.patch_embedding.weight"].float()
    if pe.ndim == 2:
        # NaFlex: Linear over patches flattened as (row, col, channel) -- see HF
        # `convert_image_to_patches` -- so restore the Conv2d (D, C, p, p) layout
        p, c = cfg.patch_size, cfg.in_channels
        if pe.shape[1] != p * p * c:
            raise ValueError(f"NaFlex patch embedding is {tuple(pe.shape)}, want (D, {p * p * c})")
        pe = pe.reshape(pe.shape[0], p, p, c).permute(0, 3, 1, 2)
    if pe.shape[-1] != cfg.patch_size:
        raise ValueError(
            f"patch size differs: SigLIP2 {pe.shape[-1]}, model {cfg.patch_size}"
        )
    t = cfg.temporal_patch_size
    copy_to("vision_encoder.patch_embed.weight",
            (pe.unsqueeze(2).repeat(1, 1, t, 1, 1) / t).reshape(pe.shape[0], -1))
    copy_to("vision_encoder.patch_embed.bias",
            src["embeddings.patch_embedding.bias"])

    # --- position embedding: bilinear resample to our grid ---------------------
    pos = src["embeddings.position_embedding.weight"].float()
    src_n, dim = pos.shape
    tgt_n = params["vision_encoder.pos_embed"].shape[0]
    if src_n != tgt_n:
        src_g, tgt_g = round(src_n**0.5), round(tgt_n**0.5)
        logger.info(f"interpolating SigLIP2 pos_embed {src_g}x{src_g} -> {tgt_g}x{tgt_g}")
        pos = F.interpolate(
            pos.reshape(1, src_g, src_g, dim).permute(0, 3, 1, 2),
            size=(tgt_g, tgt_g), mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1).reshape(tgt_n, dim)
    copy_to("vision_encoder.pos_embed", pos)

    # --- blocks ----------------------------------------------------------------
    n_src = len({int(k.split(".")[2]) for k in src if k.startswith("encoder.layers.")})
    n_dst = len(encoder.layers)
    if n_src != n_dst:
        raise ValueError(f"depth differs: SigLIP2 has {n_src} blocks, model wants {n_dst}")
    for i in range(n_dst):
        for src_suffix, dst_suffix in _BLOCK_MAP.items():
            copy_to(f"vision_encoder.layers.{i}.{dst_suffix}",
                    src[f"encoder.layers.{i}.{src_suffix}"])

    # SigLIP's final LayerNorm sits where our merger's pre-merge norm does (same
    # width, before the 2x2 merge), so it carries over instead of starting at 1/0
    copy_to("vision_encoder.merger.norm.weight", src["post_layernorm.weight"])
    copy_to("vision_encoder.merger.norm.bias", src["post_layernorm.bias"])

    skipped = [k for k in src if k.startswith(_SKIP_PREFIXES)]
    fresh = sorted(n for n in params
                   if n.startswith("vision_encoder.") and n not in set(loaded))
    logger.info(
        f"SigLIP2 -> ViT: loaded {len(loaded)} tensors across {n_dst} blocks, "
        f"skipped {len(skipped)} pooling-head tensors, left {len(fresh)} randomly "
        f"initialised (merger MLP + DeepStack): {fresh[:4]}{' ...' if len(fresh) > 4 else ''}"
    )