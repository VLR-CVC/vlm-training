from __future__ import annotations

from typing import Any

from data.energon_dataloader import PackedBatchEncoder, PretrainBatchEncoder, RollingPackedBatchEncoder
from train.config import Data as DataArgs
from train.logger import Color, logger

def build_task_encoder(
    data_args: DataArgs,
    processor,
    *,
    image_token_id: int | None,
    video_token_id: int | None,
    spatial_merge_size: int | None,
) -> tuple[Any, dict[str, Any]]:
    if data_args.pretrain:
        cls = PretrainBatchEncoder
    else:
        cls = RollingPackedBatchEncoder if data_args.rolling_packing else PackedBatchEncoder
        check_assistant_prefix(processor, data_args.assistant_prefix)
    encoder = cls(
        processor,
        int(data_args.seq_len),
        data_args.microbatch_tokens,
        image_token_id=-1 if image_token_id is None else image_token_id,
        video_token_id=-1 if video_token_id is None else video_token_id,
        spatial_merge_size=spatial_merge_size or 1,
        max_image_size=data_args.max_image_size,
        video_fps=data_args.video_fps,
        video_max_frames=data_args.video_max_frames,
        video_max_side=data_args.video_max_side,
        loss_unit=data_args.loss_unit,
        loss_sqrt=data_args.loss_sqrt,
        assistant_prefix=data_args.assistant_prefix,
        label_turn_newline=data_args.label_turn_newline,
    )
    return encoder, {"packing_buffer_size": data_args.packing_buffer_size}

def check_assistant_prefix(processor, prefix: str) -> None:
    """Fail now if the chat template never emits `prefix`. The encoder supervises only what
    follows it, so with no match every sample is skipped and no batch is ever emitted."""
    conversation = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    text = processor.apply_chat_template(
        conversation=conversation, tokenize=False, add_generation_prompt=False
    )
    tok = processor.tokenizer
    ids = tok.encode(text, add_special_tokens=False)
    pre = tok.encode(prefix, add_special_tokens=False)
    if not any(ids[i : i + len(pre)] == pre for i in range(len(ids) - len(pre) + 1)):
        raise ValueError(
            f"data.assistant_prefix {prefix!r} does not occur in the chat template's output "
            f"{text!r}, so no sample would be supervised: set data.assistant_prefix to what "
            f"opens an assistant turn (Prelude / ElliotNext: '<start_of_turn>assistant\\n')"
        )


def build_processor(processor_dir, hf_config: dict, *, max_pixels: int | None = None):
    """The model's multimodal processor. ElliotNext's text-only Prelude snapshot has no
    image processor (and its exports carry a `model_type` transformers does not know),
    so it is assembled from the tokenizer instead of loaded with AutoProcessor.
    `max_pixels` None keeps the processor's own default."""
    kwargs = {} if max_pixels is None else {"max_pixels": max_pixels}
    if hf_config.get("model_type") == "elliot_next":
        from models.elliot_next.processor import build_elliot_next_processor

        return build_elliot_next_processor(processor_dir, **kwargs)
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(processor_dir, **kwargs)


def apply_chat_template(processor, path: str) -> None:
    """Override the processor's chat template, and warn about the Qwen default."""
    if path and path != "NULL":
        with open(path) as f:
            processor.chat_template = f.read()
        logger.info(f"chat template overridden from {path}")
        return

    template = getattr(processor, "chat_template", None) or ""
    if "> ns.last_query_index" in template:
        c = Color()
        logger.warning(
            f"{c.red}chat template in {processor.__class__.__name__} drops "
            f"<think> spans from all but the last turn. Fine for inference, "
            f"wrong for SFT on reasoning data. Set "
            f"training.chat_template=assets/chat_template_sft.jinja if this "
            f"dataset has reasoning.{c.reset}"
        )
