from dataclasses import dataclass

import torch

from models.common import data_balance
from models.common.multimodal import get_vision_positions, scatter_vision_embeds
from models.qwen3_vl.model import Qwen3VLModel

IMAGE_POSITIONS = ("mrope", "1d")
DECODER_MASKS = ("causal_doc", "causal")

class ElliotNextModel(Qwen3VLModel):
    """Dense Qwen3 decoder (Prelude-Base) paired with C-RADIOv4-H (`RadioVisionEncoder`).
    No DeepStack: `_embed` returns an empty DeepStack list.

    Inherits the Qwen3 dense decoder, varlen attention, MRoPE / 1D RoPE, and
    multimodal scatter from `Qwen3VLModel`, adding `image_positions`,
    `decoder_mask`, and `vision_balance_group` support.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen3VLModel.Config):
        image_positions: str = "mrope"
        decoder_mask: str = "causal_doc"
        row_len: int = 0  # packed row length, used by decoder_mask "causal"

    def __init__(self, config: Config):
        if config.image_positions not in IMAGE_POSITIONS:
            raise ValueError(
                f"image_positions {config.image_positions!r} not in {IMAGE_POSITIONS}"
            )
        if config.decoder_mask not in DECODER_MASKS:
            raise ValueError(
                f"decoder_mask {config.decoder_mask!r} not in {DECODER_MASKS}"
            )
        if config.decoder_mask == "causal" and (
            config.image_positions != "1d" or config.row_len <= 0
        ):
            raise ValueError(
                'decoder_mask "causal" needs image_positions "1d" and row_len > 0'
            )
        super().__init__(config)
        self.vision_balance_group = None

    def preprocess_inputs(self, input_dict, *, parallel_dims=None):
        if self.config.image_positions == "1d":
            input_dict = {k: v for k, v in input_dict.items() if k != "mrope_positions"}
        if self.config.decoder_mask == "causal":
            pos = input_dict["positions"]
            if pos.shape[0] % self.config.row_len:
                raise ValueError(
                    f"{pos.shape[0]} tokens are not whole rows of {self.config.row_len}"
                )
            input_dict = {
                **input_dict,
                "positions": torch.arange(pos.shape[0], device=pos.device)
                % self.config.row_len,
            }
        return super().preprocess_inputs(input_dict, parallel_dims=parallel_dims)

    def _run_vision_encoder(
        self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor, balance: bool
    ) -> torch.Tensor:
        group = self.vision_balance_group if balance else None
        encoder_pixels, encoder_grid = pixel_values, grid_thw
        if group is not None:
            encoder_pixels, encoder_grid, restore = data_balance.balance(
                pixel_values, grid_thw, self.vision_encoder.spatial_merge_unit, group
            )
        encoder_pixels = encoder_pixels.to(self.vision_encoder.patch_embed.weight.dtype)
        out = self.vision_encoder(encoder_pixels, grid_thw=encoder_grid)
        if group is not None:
            out = restore(out)
        return out

    def _zero_vision_contribution(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        dummy_pixels, dummy_grid = self.vision_encoder.dummy_inputs(
            device=x.device, dtype=torch.bfloat16
        )
        out = self._run_vision_encoder(dummy_pixels, grid_thw=dummy_grid, balance=True)
        return x + (out * 0.0).sum(), []

    def _prepare_multimodal_embeds(
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        special_tokens: dict[str, int] | None,
    ) -> torch.Tensor:
        """Embed tokens, run vision encoder, and scatter vision features into text."""
        x = self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens

        if pixel_values is None or grid_thw is None:
            if self.vision_encoder is None:
                return x
            x, _ = self._zero_vision_contribution(x)
            return x
        if self.vision_encoder is None:
            raise ValueError("Vision inputs were provided without a vision encoder.")
        if special_tokens is None:
            raise ValueError("special_tokens is required for image inputs")

        out = self._run_vision_encoder(pixel_values, grid_thw=grid_thw, balance=True)
        num_tokens = grid_thw.prod(-1) // self.vision_encoder.spatial_merge_unit
        image_positions = get_vision_positions(
            tokens, num_tokens, special_tokens["image_id"]
        )
        if not image_positions:
            return x + (out * 0.0).sum()
        return scatter_vision_embeds(x, vision_embeds=out, vision_positions=image_positions)

    def _embed(
        self,
        tokens: torch.Tensor,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        special_tokens: dict[str, int] | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.tok_embeddings is None:
            return tokens, []
        return (
            self._prepare_multimodal_embeds(
                tokens,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
                special_tokens=special_tokens,
            ),
            [],
        )
