"""Native multimodal processor for ElliotNext (OpenEuroLLM Prelude-Base + C-RADIOv4-H).

Wraps Prelude-Base's own tokenizer with Qwen2VLImageProcessor + Qwen3VLVideoProcessor
inside a standard `Qwen3VLProcessor`, binding Prelude's native special tokens:
  - vision_start_token: "<start_of_image>" (id 5)
  - vision_end_token:   "<end_of_image>"   (id 6)
  - image_token:        "<image_soft_token>" (id 7)
  - video_token:        "<unused_0>"       (id 13)

Because `load_radio_vision()` folds Qwen's `(x - 0.5) / 0.5` pixel normalization into
C-RADIOv4-H's `patch_embed`, the image/video processors keep `mean = std = [0.5, 0.5, 0.5]`,
`patch_size = 16`, `merge_size = 2`, `temporal_patch_size = 2`.
"""

from pathlib import Path

import transformers

DEFAULT_CHAT_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "assets" / "chat_template_elliot_next.jinja"
)

PRELUDE_VISION_TOKENS = {
    "vision_start_token": "<start_of_image>",
    "vision_end_token": "<end_of_image>",
    "image_token": "<image_soft_token>",
    "video_token": "<unused_0>",
}

def build_elliot_next_processor(
    tokenizer_dir: str | Path,
    *,
    max_pixels: int = 4_194_304,
    min_pixels: int = 56 * 56,
    chat_template: str | Path | None = None,
) -> transformers.Qwen3VLProcessor:
    """Build a `Qwen3VLProcessor` directly from a text-only Prelude-Base snapshot."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_dir))
    for attr, tok_str in PRELUDE_VISION_TOKENS.items():
        tok_id = tokenizer.convert_tokens_to_ids(tok_str)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            raise ValueError(
                f"tokenizer at {tokenizer_dir} is missing required special token {tok_str!r}"
            )
        setattr(tokenizer, attr, tok_str)
        setattr(tokenizer, f"{attr}_id", tok_id)

    image_processor = transformers.Qwen2VLImageProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
    )
    video_processor = transformers.Qwen3VLVideoProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )

    if chat_template is None:
        tpl = DEFAULT_CHAT_TEMPLATE.read_text() if DEFAULT_CHAT_TEMPLATE.is_file() else None
    elif Path(chat_template).is_file():
        tpl = Path(chat_template).read_text()
    else:
        tpl = str(chat_template)

    return transformers.Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=tpl,
    )
