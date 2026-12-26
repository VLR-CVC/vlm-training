from megatron.energon import SampleDecoder, TaskEncoder, stateless, SkipSample
from megatron.energon.task_encoder.base import get_stateless
from megatron.energon.wrappers.packing_dataset import PackingDataset

try:
    from megatron.energon import PackedSamplesOutput as _PackedSamplesOutput
except ImportError:
    _PackedSamplesOutput = None

from megatron.energon.edataclass import edataclass
from megatron.energon.flavors.base_dataset import Sample

import torch
import random
from PIL import Image

from data.cookers import COOKERS, EnergonSample
from train.logger import logger
from data.model_batch import fold_video_frames, mrope_positions
from data.video_decode import decode_video_frames

def _tar_members_end(path, offset: int) -> int:
    """Byte offset where the tar members starting at `offset` stop: the first
    all-zero header block, i.e. the end-of-archive padding."""
    with path.open("rb") as f:
        f.seek(offset)
        while (hdr := f.read(512)) and hdr.strip(b"\0"):
            size = int(hdr[124:136].strip(b"\0 ") or b"0", 8)
            offset += 512 + -(-size // 512) * 512
            f.seek(offset)
    return offset

def _patch_itar_eof_padding():
    """Some shards' `.tar.idx` (e.g. the mt_{wordnet,eval,wiki}cap_wds midtrain sets) give the last
    sample a span that runs over the end-of-archive padding; energon 7.4 then meets EOF
    inside the span and raises "Unexpected end of tar file". Retry that sample with its
    span clamped to the real members."""
    from dataclasses import replace
    from megatron.energon.flavors.webdataset.itar_reader import ITarReader

    original = ITarReader._get_item_by_sample_pointer
    if getattr(original, "_eof_padding_patch", False):
        return

    def patched(self, sample_pointer, *args, **kwargs):
        try:
            return original(self, sample_pointer, *args, **kwargs)
        except ValueError as e:
            if not str(e).startswith("Unexpected end of tar file"):
                raise
            start = sample_pointer.byte_offset
            end = _tar_members_end(self.tar_filepaths[sample_pointer.tar_file_id], start)
            if end >= start + sample_pointer.byte_size:
                raise  # truly truncated, not just padding
            return original(self, replace(sample_pointer, byte_size=end - start), *args, **kwargs)

    patched._eof_padding_patch = True
    ITarReader._get_item_by_sample_pointer = patched

_patch_itar_eof_padding()

class RollingPackingDataset(PackingDataset):
    """PackingDataset with a rolling buffer. Energon packs each buffer whole, so every
    buffer ends in partly filled rows. Here the pre-packer's first pack is kept and the
    other samples go back to the reading buffer, in arrival order; energon tops the buffer
    up before the next round. Only full rows leave, except when nothing else fits.

    Returned samples are saved as restore keys like any other. Relies on next_pre_pack
    clearing the reading buffer before it calls the pre-packer (energon 7.4.1)."""

    def __init__(self, dataset, buffer_size, pre_packer, final_packer, **kwargs):
        self._select = pre_packer
        super().__init__(dataset, buffer_size, self._first_pack_only, final_packer, **kwargs)

    def _first_pack_only(self, samples):
        packs = self._select(samples)
        kept = {id(s) for s in packs[0]} if packs else set()
        self._reading_buffer.extend([s for s in samples if id(s) not in kept])
        return packs[:1]

# not a knob: above 200:1 the processor's `smart_resize` raises
MAX_ASPECT_RATIO = 200

def pad_to_aspect_ratio(image, limit: int = MAX_ASPECT_RATIO):
    """Letterbox the short side until the image is no longer than `limit:1`.

    Padding rather than stretching: the alternative is resizing the short side
    up, which changes the geometry of a sliver that is mostly unreadable
    already. Padding costs a few extra patch rows and keeps the pixels honest.
    """
    w, h = image.size
    if max(w, h) <= limit * min(w, h):
        return image
    target = (max(w, -(-h // limit), 1), max(h, -(-w // limit), 1))
    out = Image.new(image.mode, target)
    out.paste(image, ((target[0] - w) // 2, (target[1] - h) // 2))
    return out

def cap_image_size(image, max_size: int):
    """Downscale a PIL image so neither side exceeds `max_size` (`data.max_image_size`), preserving aspect
    ratio, then letterbox it if it is too long and thin for the processor.
    Returns the image unchanged if it already fits (or is None)."""
    if image is None:
        return None
    w, h = image.size
    longest = max(w, h)
    if longest > max_size:
        scale = max_size / longest
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = image.resize(new_size, Image.BICUBIC)
    # after the downscale, so the padding is as small as it can be
    return pad_to_aspect_ratio(image)

@edataclass
class PackedSample(Sample):
    """One document, already in the model's per-token layout (see `pack_selected_samples`)."""
    input_ids: torch.Tensor        # (L,)
    labels: torch.Tensor           # (L,) the token to predict at t, -100 on the last token
    positions: torch.Tensor        # (L,) arange
    mrope_positions: torch.Tensor  # (L, 3)
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    length: int

class PackedBatchEncoder(TaskEncoder):
    """Samples -> packed micro-batches in the input layout of `models/qwen3_5` and
    `models/qwen3_vl`, the only training path.

    Each sample becomes one document of at most `seq_len` tokens. Documents are
    first-fit-decreasing packed into rows of exactly `seq_len` tokens (right padding
    is a segment of its own), and `tokens_per_microbatch // seq_len` rows are joined
    into one micro-batch -- torchtitan's layout (TITAN_MIGRATION_v2.md S4).

    A micro-batch is a dict:
      input (T,), labels (T,) shifted with -100 on every document's last token,
      positions (T,) restarting at 0 per document (the model derives the varlen
      offsets from them), mrope_positions (T, 3), pixel_values / grid_thw when the
      row has images, and host ints num_valid_tokens (loss normaliser), num_tokens
      (non-padding) and num_samples.

    Per-sample work (labels, positions, MRoPE) runs here, in the loader workers.
    """

    # PIL image decode (uint8 [0,255]); avoids the float[0,1] -> double-rescale ->
    # near-blank image bug with the HF processor. See utils/diff_image_preprocessing.py.
    # av_decode="AVDecoder" returns Energon's lazy AVDecoder for online video decoding.
    decoder = SampleDecoder(image_decode="pil", av_decode="AVDecoder", video_decode_audio=False)

    def __init__(
        self,
        processor,
        seq_len: int,
        tokens_per_microbatch: int,
        *,
        image_token_id: int,
        video_token_id: int,
        spatial_merge_size: int,
        max_image_size: int,
        video_fps: float = 2.0,
        video_max_frames: int = 32,
        video_max_side: int = 448,
        loss_unit: str = "token",
        loss_sqrt: bool = False,
        assistant_prefix: str = "<|im_start|>assistant\n",
        label_turn_newline: bool = True,
    ):
        super().__init__()
        self.max_image_size = max_image_size
        self.video_fps = video_fps
        self.video_max_frames = video_max_frames
        self.video_max_side = video_max_side
        if loss_unit not in ("token", "row", "sample"):
            raise ValueError(f"loss_unit must be token, row or sample, got {loss_unit!r}")
        self.loss_unit, self.loss_sqrt = loss_unit, loss_sqrt
        if tokens_per_microbatch % seq_len:
            raise ValueError(f"tokens_per_microbatch {tokens_per_microbatch} is not a multiple of seq_len {seq_len}")
        self.processor = processor
        self.tokenizer = self.processor.tokenizer
        self.row_length = seq_len
        self.rows = tokens_per_microbatch // seq_len
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.spatial_merge_size = spatial_merge_size
        # The chat template opens every answer with `<|im_start|>assistant\n`. Matching
        # the whole prefix, not the `assistant` token alone: that token is also what
        # "assistant" at the start of a line in user text encodes to, and would
        # supervise the rest of that turn.
        self.assistant_prefix = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)
        self.label_turn_newline = label_turn_newline
        self.EOS_token = self.tokenizer.eos_token_id
        self.turn_end_token = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.turn_end_token is None or self.turn_end_token == self.tokenizer.unk_token_id:
            self.turn_end_token = self.EOS_token
        self._skipped = self._seen = 0

    cookers = COOKERS

    def assistant_labels(self, ids: list[int]) -> torch.Tensor:
        """Unshifted labels: every assistant answer, through its `<|im_end|>` and (with
        `label_turn_newline`) the newline after it, as the id; everything else -100."""
        labels = torch.full((len(ids),), -100, dtype=torch.long)
        prefix, n = self.assistant_prefix, len(self.assistant_prefix)
        pos = 0
        while pos + n <= len(ids):
            if ids[pos : pos + n] != prefix:
                pos += 1
                continue
            start = end = pos + n
            while end < len(ids) and ids[end] != self.turn_end_token:
                end += 1
            if end == len(ids):
                break  # unterminated answer: truncated, leave it unsupervised
            stop = end + (2 if self.label_turn_newline else 1)
            labels[start:stop] = torch.tensor(ids[start:stop])
            pos = end
        return labels

    def _skip(self, sample: EnergonSample, reason: str) -> SkipSample:
        """Count a skip and, if nothing at all is getting through, say so once.

        Energon's reaction to SkipSample is to read another sample, so a reject-all
        encoder spins forever without an error: the packing buffer never fills, no
        batch is ever emitted, and the ranks die in the batch-coordination allreduce
        on the process-group timeout. 200 for 200 is not bad luck."""
        self._skipped += 1
        if self._skipped == 200 and self._skipped == self._seen:
            logger.error(
                f"every one of {self._seen} samples skipped ({reason} on {sample.__key__}): "
                "this dataloader will never emit a batch. Check the chat template and the "
                "tokenizer's turn terminator against the dataset."
            )
        return SkipSample()

    @stateless(restore_seeds=True)
    def encode_sample(self, sample: EnergonSample) -> PackedSample:

        self._seen += 1

        text = self.processor.apply_chat_template(
            conversation=sample.messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        if sample.images:
            images = [cap_image_size(im, self.max_image_size) for im in sample.images]
        elif sample.image is not None:
            images = [cap_image_size(sample.image, self.max_image_size)]
        else:
            images = None
        video_kwargs = {}
        if sample.videos:
            from transformers.video_utils import VideoMetadata
            decoded_videos = []
            video_metadata = []
            for v in sample.videos:
                if "decoder" in v:
                    try:
                        frames, eff_fps = decode_video_frames(
                            v["decoder"],
                            fps=float(v.get("fps", self.video_fps)),
                            max_frames=int(v.get("max_frames", self.video_max_frames)),
                            max_side=self.video_max_side,
                            start=v.get("start"),
                            end=v.get("end"),
                        )
                    except Exception as e:
                        raise self._skip(sample, f"video decode failed: {type(e).__name__}: {e}")
                    frames = [cap_image_size(f, self.max_image_size) for f in frames]
                else:
                    frames = [cap_image_size(f, self.max_image_size) for f in v["frames"]]
                    eff_fps = float(v["fps"])
                decoded_videos.append(frames)
                video_metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=eff_fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            video_kwargs = {
                "videos": decoded_videos,
                "video_metadata": video_metadata,
                "do_sample_frames": False,
            }
        try:
            inputs = self.processor(text=[text], images=images, padding=False, return_tensors="pt", **video_kwargs)
        except StopIteration:
            raise self._skip(sample, "more image placeholders than images")

        input_ids = inputs["input_ids"][0]
        length = input_ids.shape[0]
        if length > self.row_length:
            raise self._skip(sample, f"{length} tokens over the {self.row_length} row length")
        labels = self.assistant_labels(input_ids.tolist())
        if (labels != -100).sum() == 0:
            raise self._skip(sample, "no supervised tokens")

        shifted = torch.full_like(labels, -100)
        shifted[:-1] = labels[1:]

        grid_thw = inputs.get("image_grid_thw")
        if grid_thw is not None and grid_thw.ndim == 3:
            grid_thw = grid_thw[0]  # remove dummy batch dim -> (num_images, 3)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None and pixel_values.ndim == 3:
            pixel_values = pixel_values[0]
        if video_kwargs:
            try:
                input_ids, pixel_values, grid_thw = fold_video_frames(
                    input_ids, pixel_values, grid_thw,
                    inputs["pixel_values_videos"], inputs["video_grid_thw"],
                    image_token_id=self.image_token_id, video_token_id=self.video_token_id,
                )
            except ValueError as e:
                raise self._skip(sample, f"video fold failed: {e}")

        is_image = input_ids == self.image_token_id
        n_runs = int(is_image[:1].sum() + (is_image[1:] & ~is_image[:-1]).sum())
        n_grids = 0 if grid_thw is None else grid_thw.shape[0]
        if n_runs != n_grids:
            logger.warning(
                f"skipping {sample.__key__}: {n_runs} image run(s), {n_grids} image(s)"
            )
            raise SkipSample()

        # derive_from carries the source sample's __restore_key__ so the loader
        # state can be checkpointed/restored.
        return PackedSample.derive_from(
            sample,
            input_ids=input_ids,
            labels=shifted,
            positions=torch.arange(length),
            mrope_positions=mrope_positions(
                input_ids,
                torch.tensor([0, length], dtype=torch.int32),
                grid_thw,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                spatial_merge_size=self.spatial_merge_size,
            ),
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
            length=length,
        )

    def select_samples_to_pack(self, samples: list[PackedSample]) -> list[list[PackedSample]]:
        samples.sort(key=lambda x: x.length, reverse=True)
        groups = []
        while samples:
            current_group = [samples.pop(0)]
            current_len = current_group[0].length
            i = 0
            while i < len(samples):
                if current_len + samples[i].length <= self.row_length:
                    sample = samples.pop(i)
                    current_group.append(sample)
                    current_len += sample.length
                else:
                    i += 1
            groups.append(current_group)

        random.shuffle(groups)
        # one micro-batch = `rows` bins, back to back; pack_selected_samples recovers
        # the row boundaries greedily (the longest prefix that fits a row is the first bin)
        return [sum(groups[i : i + self.rows], []) for i in range(0, len(groups), self.rows)]

    @stateless
    def pack_selected_samples(self, samples: list[PackedSample]) -> dict:
        rows, row, used = [], [], 0
        for sample in samples:
            if used + sample.length > self.row_length:
                rows.append(row)
                row, used = [], 0
            row.append(sample)
            used += sample.length
        rows.append(row)
        if len(rows) > self.rows:
            raise ValueError(f"{len(samples)} samples do not fit {self.rows} rows of {self.row_length}")
        rows += [[] for _ in range(self.rows - len(rows))]

        input_ids, labels, positions, mrope = [], [], [], []
        for row in rows:
            pad = self.row_length - sum(s.length for s in row)
            input_ids += [s.input_ids for s in row] + [torch.full((pad,), self.tokenizer.pad_token_id)]
            labels += [s.labels for s in row] + [torch.full((pad,), -100)]
            # padding is a document of its own: positions restart at 0
            positions += [s.positions for s in row] + [torch.arange(pad)]
            mrope += [s.mrope_positions for s in row] + [torch.arange(pad).unsqueeze(-1).expand(-1, 3)]

        labels = torch.cat(labels)
        batch = {
            "input": torch.cat(input_ids),
            "labels": labels,
            "positions": torch.cat(positions),
            "mrope_positions": torch.cat(mrope),
            "num_valid_tokens": int((labels != -100).sum()),
            "num_tokens": sum(s.length for s in samples),
            "num_samples": len(samples),
            # energon only attaches a restore key to a dict that already has this slot; without it
            # every prefetched batch has key None and save_state_rank() raises, so resumes restart
            # the data stream from scratch
            "__restore_key__": None,
        }
        if self.loss_unit != "token" or self.loss_sqrt:
            batch.update(self._loss_weights(rows))
        with_images = [s for s in samples if s.pixel_values is not None]
        if with_images:
            batch["pixel_values"] = torch.cat([s.pixel_values for s in with_images])
            batch["grid_thw"] = torch.cat([s.image_grid_thw for s in with_images])
        return batch

    def _loss_weights(self, rows: list[list[PackedSample]]) -> dict:
        """Per-token weights for `loss_unit`/`loss_sqrt`, laid out like `labels`.

        `loss_weights` / sum(`loss_norm` over the step) is the training objective;
        `log_weights` / sum(`log_norm`) is the logged loss, ElliotVL's Megatron
        `lm loss`: sum(w CE) / sum(w) over the step with w = 1 or 1/sqrt(N)."""
        weights, log_weights, norm, log_norm = [], [], 0.0, 0.0
        for row in rows:
            n = [int((s.labels != -100).sum()) for s in row]
            base = [k**-0.5 if self.loss_sqrt and k else 1.0 for k in n]
            row_w = sum(k * b for k, b in zip(n, base))
            for s, k, b in zip(row, n, base):
                mask = (s.labels != -100).float()
                scale = {"token": b, "row": b / row_w if row_w else 0.0, "sample": 1.0 / k if k else 0.0}
                weights.append(mask * scale[self.loss_unit])
                log_weights.append(mask * b)
            pad = self.row_length - sum(s.length for s in row)
            weights.append(torch.zeros(pad))
            log_weights.append(torch.zeros(pad))
            norm += {"token": row_w, "row": float(row_w > 0), "sample": float(sum(k > 0 for k in n))}[self.loss_unit]
            log_norm += row_w
        return {
            "loss_weights": torch.cat(weights),
            "log_weights": torch.cat(log_weights),
            "loss_norm": norm,
            "log_norm": log_norm,
        }

    @stateless
    def batch(self, samples: list[dict]) -> dict:
        # the loader runs with batch_size=1: pass the packed micro-batch through
        # uncollated, so no field gains a leading dimension
        return samples[0]

class RollingPackedBatchEncoder(PackedBatchEncoder):
    """PackedBatchEncoder on a rolling buffer: one micro-batch per round, the rest of the
    buffer waits for the next one, so only full rows leave."""

    def build_batch(self, dataset, *, packing_buffer_size=None, worker_config, **kwargs):
        if _PackedSamplesOutput is not None:
            # Energon 8.0+: packing happens before build_batch; pushback is native via PackedSamplesOutput.
            return super().build_batch(dataset, worker_config=worker_config, **kwargs)
        # Energon 7.x: wrap our RollingPackingDataset, then let TaskEncoder batch.
        if packing_buffer_size is not None:
            dataset = RollingPackingDataset(
                dataset,
                buffer_size=packing_buffer_size,
                pre_packer=self.select_samples_to_pack,
                final_packer=self.pack_selected_samples,
                final_packer_stateless=get_stateless(self.pack_selected_samples),
                worker_config=worker_config,
            )
        return super().build_batch(dataset, packing_buffer_size=None, worker_config=worker_config, **kwargs)

    def select_samples_to_pack(self, samples: list[PackedSample]):
        """`rows` rows, each first-fit in arrival order (the oldest sample, then every later
        one that still fits), no length sort, so long and short samples share rows. A row's
        leftover room is smaller than every sample it passed over, so pack_selected_samples
        recovers the same row boundaries."""
        picked = []
        for _ in range(self.rows):
            room, rest = self.row_length, []
            for s in samples:
                if s.length <= room:
                    picked.append(s)
                    room -= s.length
                else:
                    rest.append(s)
            samples = rest
        if _PackedSamplesOutput is not None:
            return _PackedSamplesOutput(packs=[picked] if picked else [], pushback=samples)
        return [picked]

class PretrainBatchEncoder(PackedBatchEncoder):
    """Decoder-only pretraining from scratch: raw text, every token supervised"""

    @stateless
    def encode_sample(self, sample: EnergonSample):
        text = sample.messages[-1]["content"][0]["text"]
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.append(self.EOS_token)

        for start in range(0, len(ids), self.row_length):
            chunk = ids[start : start + self.row_length]
            if len(chunk) < 2:
                continue
            n = len(chunk)
            input_ids = torch.tensor(chunk, dtype=torch.long)
            labels = torch.full((n,), -100, dtype=torch.long)
            labels[:-1] = input_ids[1:]  # every token predicts the next one

            yield PackedSample.derive_from(
                sample,
                input_ids=input_ids,
                labels=labels,
                positions=torch.arange(n),
                mrope_positions=mrope_positions(
                    input_ids,
                    torch.tensor([0, n], dtype=torch.int32),
                    None,
                    image_token_id=self.image_token_id,
                    video_token_id=self.video_token_id,
                    spatial_merge_size=self.spatial_merge_size,
                ),
                pixel_values=None,
                image_grid_thw=None,
                length=n,
            )
