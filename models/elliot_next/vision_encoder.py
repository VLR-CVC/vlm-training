from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.rope import CosSinRoPE
from models.qwen3_5.vision_encoder import (
    _compute_2d_rope_cache,
    _no_rope,
    create_block_diagonal_mask,
    Qwen35VisionEncoder,
)

_INTERP_CACHE: dict = {}

def _interp_matrix(side: int, size: int, device, mode: str = "bilinear") -> torch.Tensor:
    """`(size, side)` matrix of 1D resizing (`align_corners=False`): `F.interpolate` of the
    identity, so the weights and border clamping are PyTorch's own. Separable 2D resize is
    `A_h @ P @ A_w^T`."""
    key = (side, size, str(device), mode)
    mat = _INTERP_CACHE.get(key)
    if mat is None:
        eye = torch.eye(side, dtype=torch.float64, device=device).view(1, side, side, 1)
        mat = F.interpolate(eye, size=(size, 1), mode=mode, align_corners=False)[0, :, :, 0].T
        mat = _INTERP_CACHE[key] = mat.contiguous()
    return mat

def radio_pos_embeds(pos_embed: torch.Tensor, grids: list[list[int]], merge: int) -> torch.Tensor:
    """C-RADIO's eval-mode CPE (`ViTPatchGenerator._get_pos_embeddings`): the square table is
    resized bilinearly (`align_corners=False`) to `max(h, w)` per side and the top-left `(h, w)`
    window is kept, i.e. the first h / w rows of the 1D resize matrices. Packed in 2x2 block order."""
    n, dim = pos_embed.shape
    side = int(n**0.5)
    base = pos_embed.view(side, side, dim)
    ct = torch.promote_types(base.dtype, torch.float32)
    out = []
    for t, h, w in grids:
        a = _interp_matrix(side, max(h, w), base.device, "bilinear").to(ct)
        x = (a[:h] @ base.to(ct).reshape(side, side * dim)).view(h, side, dim)
        grid = torch.einsum("wj,hjd->hwd", a[:w], x).to(base.dtype)
        block = grid.reshape(h // merge, merge, w // merge, merge, dim).permute(0, 2, 1, 3, 4)
        out.append(block.reshape(h * w, dim).repeat(t, 1))
    packed = torch.cat(out)
    if spmd.is_type_checking():
        packed = spmd.mutate_type(packed, src=spmd.R, dst={"dp": spmd.V, "tp": spmd.I})
    return packed

class RadioVisionEncoder(Qwen35VisionEncoder):
    """NVIDIA C-RADIO tower (timm ViT, CPE position table) in the Qwen3.5 encoder. Its
    `num_cls_tokens` CLS + register tokens are prepended to every frame's segment (no position
    embedding, identity RoPE) and removed before the merger; dropping them instead moves the
    patch features far from RADIO's."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35VisionEncoder.Config):
        num_cls_tokens: int = 10

    def __init__(self, config: Config):
        if config.deepstack_visual_indexes:
            raise ValueError("RadioVisionEncoder has no DeepStack: deepstack_visual_indexes must be empty")
        super().__init__(config)
        self.cls_token = nn.Parameter(torch.empty(config.num_cls_tokens, config.dim))

    def forward(self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor) -> torch.Tensor:
        grids = grid_thw.tolist()
        k = self.config.num_cls_tokens
        frames = [h * w for t, h, w in grids for _ in range(t)]
        if pixel_values.shape[0] != sum(frames):
            raise ValueError(
                f"pixel_values contains {pixel_values.shape[0]} patches but grid_thw describes {sum(frames)}."
            )
        x = self.patch_embed(pixel_values)
        learned_pos, rope_cache = self.compute_position_embeddings(grids)
        x = x + learned_pos
        # [cls+registers, frame patches] per frame; RoPE row for the extra tokens = no rotation
        half = rope_cache.shape[-1] // 2
        rope_id = torch.cat(
            [
                torch.ones_like(rope_cache[:1, :, :half]),
                torch.zeros_like(rope_cache[:1, :, half:]),
            ],
            -1,
        )
        cls = self.cls_token.to(x.dtype)
        xs, rs = [], []
        for xp, rp in zip(x.split(frames), rope_cache.split(frames)):
            xs += [cls, xp]
            rs += [rope_id.expand(k, -1, -1), rp]
        x, rope_cache = torch.cat(xs), torch.cat(rs)
        keep = torch.cat(
            [
                torch.arange(k, k + n, device=x.device) + i * k + sum(frames[:i])
                for i, n in enumerate(frames)
            ]
        )
        segment_lengths = torch.tensor([n + k for n in frames], device=x.device)
        torch._dynamo.maybe_mark_dynamic(x, 0)
        torch._dynamo.maybe_mark_dynamic(rope_cache, 0)
        with spmd.no_typecheck():
            attention_mask = create_block_diagonal_mask(segment_lengths, x.shape[0], x.device)
        for layer in self.layers.values():
            x = layer(
                x,
                rope_cache=rope_cache,
                rope_apply=CosSinRoPE.apply_rotary_emb if self.config.use_rope else _no_rope,
                attention_mask=attention_mask,
            )
        return self.merger(x[keep])

    def compute_position_embeddings(self, grids):
        head_dim = self.config.dim // self.config.num_heads
        max_hw = max(max(h, w) for _, h, w in grids)
        if self._cached_freq_table is None or self._cached_freq_table.shape[0] < max_hw:
            self._cached_freq_table = self.rotary_pos_emb(max_hw)
        learned = radio_pos_embeds(self.pos_embed, grids, self.spatial_merge_size)
        rope = _compute_2d_rope_cache(
            self._cached_freq_table, grids, self.spatial_merge_size, head_dim
        )
        return learned, rope
