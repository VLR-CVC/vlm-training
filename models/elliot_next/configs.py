import json
from pathlib import Path

import torch.nn as nn

from models.common.attention import VarlenInnerAttention
from models.common.feed_forward import make_ffn_config
from models.common.nn_modules import Embedding, Linear
from models.common.rope import MRoPE
from models.qwen3_5.configs import (
    _depth_init,
    _EMBEDDING_INIT,
    _LINEAR_INIT,
    _output_linear_init,
    _qwen35_vision_encoder_config,
)
from models.qwen3_vl.configs import apply_parallelism_config as apply_parallelism_config
from models.qwen3_vl.model import Qwen3VLAttention, Qwen3VLTransformerBlock, RMSNorm

from .model import DECODER_MASKS, ElliotNextModel, IMAGE_POSITIONS

_NORM_INIT = {"weight": nn.init.ones_}

def _norm(dim: int, eps: float) -> RMSNorm.Config:
    return RMSNorm.Config(dim=dim, eps=eps, param_init=_NORM_INIT)

def _default_mrope_section(head_dim: int) -> list[int]:
    """Balanced 3-way split summing to ``head_dim // 2`` (e.g. [24, 20, 20] for head_dim=128)."""
    half = head_dim // 2
    if half == 64:
        return [24, 20, 20]
    base = half // 3
    return [half - 2 * base, base, base]

def elliot_next_config_from_hf(
    config_path: str | Path,
    *,
    seq_len: int,
    attn_backend: str = "varlen",
    decoder_mask: str = "causal_doc",
    with_vision: bool = True,
    image_positions: str = "mrope",
) -> ElliotNextModel.Config:
    if attn_backend != "varlen":
        raise NotImplementedError(
            f"attn_backend {attn_backend!r} is not supported for elliot_next; only 'varlen' is supported"
        )
    if decoder_mask not in DECODER_MASKS:
        raise ValueError(f"decoder_mask {decoder_mask!r} not in {DECODER_MASKS}")
    if image_positions not in IMAGE_POSITIONS:
        raise ValueError(f"image_positions {image_positions!r} not in {IMAGE_POSITIONS}")

    path = Path(config_path)
    if path.is_dir():
        path = path / "config.json"
    raw = json.loads(path.read_text())
    if raw.get("model_type") != "elliot_next":
        raise ValueError(f"{path} is not an elliot_next config")

    tc = raw["text_config"]
    vc = raw.get("vision_config")
    rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
    theta = rope.get("rope_theta", tc.get("rope_theta"))
    if theta is None:
        raise ValueError(f"{path}: no rope_theta")
    if tc.get("attention_bias", False):
        raise NotImplementedError("attention_bias is not ported")

    dim = tc["hidden_size"]
    head_dim = tc["head_dim"]
    eps = tc["rms_norm_eps"]
    # embedding / LM head rows: Prelude pretrained with 262145 padded to 262272 for TP, the
    # HF release trims it; the padded rows are never labels
    vocab_size = tc.get("padded_vocab_size", tc["vocab_size"])
    if vocab_size < tc["vocab_size"]:
        raise ValueError(f"{path}: padded_vocab_size {vocab_size} < vocab_size {tc['vocab_size']}")
    n_heads = tc["num_attention_heads"]
    n_kv_heads = tc["num_key_value_heads"]
    mrope_section = list(rope.get("mrope_section") or _default_mrope_section(head_dim))

    full_attention_interval = int(tc.get("full_attention_interval", 1))
    sliding_window = tc.get("sliding_window")
    if full_attention_interval > 1:
        sliding_window = 4096 if sliding_window is None else int(sliding_window)
        if sliding_window <= 0:
            raise ValueError(f"sliding_window must be > 0, got {sliding_window}")

    def _window_size(layer_idx: int) -> tuple[int, int]:
        if full_attention_interval <= 1 or (layer_idx + 1) % full_attention_interval == 0:
            return (-1, 0)  # global causal
        return (sliding_window, 0)  # local sliding-window causal

    mrope = MRoPE.Config(
        dim=head_dim,
        max_context_length=seq_len,
        theta=float(theta),
        mrope_section=mrope_section,
    )
    layers = [
        Qwen3VLTransformerBlock.Config(
            attention=Qwen3VLAttention.Config(
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                rope=mrope,
                wq=Linear.Config(
                    in_features=dim, out_features=n_heads * head_dim, param_init=_LINEAR_INIT
                ),
                wk=Linear.Config(
                    in_features=dim, out_features=n_kv_heads * head_dim, param_init=_LINEAR_INIT
                ),
                wv=Linear.Config(
                    in_features=dim, out_features=n_kv_heads * head_dim, param_init=_LINEAR_INIT
                ),
                wo=Linear.Config(
                    in_features=n_heads * head_dim, out_features=dim, param_init=_depth_init(i)
                ),
                q_norm=_norm(head_dim, eps),
                k_norm=_norm(head_dim, eps),
                inner_attention=VarlenInnerAttention.Config(window_size=_window_size(i)),
            ),
            feed_forward=make_ffn_config(
                dim=dim,
                hidden_dim=tc["intermediate_size"],
                w1_param_init=_LINEAR_INIT,
                w2w3_param_init=_depth_init(i),
            ),
            attention_norm=_norm(dim, eps),
            ffn_norm=_norm(dim, eps),
        )
        for i in range(tc["num_hidden_layers"])
    ]

    vision_encoder = None
    if vc is not None and vc.get("deepstack_visual_indexes"):
        raise ValueError(f"{path}: elliot_next has no DeepStack, drop deepstack_visual_indexes")
    if with_vision and vc is not None:
        vision_encoder = _qwen35_vision_encoder_config(
            dim=vc["hidden_size"],
            ffn_dim=vc["intermediate_size"],
            num_layers=vc["depth"],
            num_heads=vc["num_heads"],
            patch_size=vc["patch_size"],
            temporal_patch_size=vc.get("temporal_patch_size", 2),
            spatial_merge_size=vc.get("spatial_merge_size", 2),
            out_hidden_size=vc.get("out_hidden_size", dim),
            num_position_embeddings=vc["num_position_embeddings"],
            in_channels=vc.get("in_channels", 3),
            use_rope=vc.get("use_rope", False),
            hidden_act=vc.get("hidden_act", "gelu"),
            pos_embed=vc.get("pos_embed", "radio_cpe"),
            num_cls_tokens=vc.get("num_cls_tokens", 10),
            merger_style=vc.get("merger_style", "qwen"),
            merger_hidden_size=vc.get("merger_hidden_size", 0),
        )

    return ElliotNextModel.Config(
        vocab_size=vocab_size,
        dim=dim,
        norm=_norm(dim, eps),
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size, embedding_dim=dim, param_init=_EMBEDDING_INIT
        ),
        lm_head=Linear.Config(
            in_features=dim, out_features=vocab_size, param_init=_output_linear_init(dim)
        ),
        enable_weight_tying=bool(
            tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
        ),
        layers=layers,
        vision_encoder=vision_encoder,
        image_positions=image_positions,
        decoder_mask=decoder_mask,
        row_len=seq_len,
    )
