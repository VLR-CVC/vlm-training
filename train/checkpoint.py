import os
import re

import torch
import torch.distributed.checkpoint

from train.logger import logger

def _checkpoint_dir(output_dir: str, step) -> str:
    return os.path.join(output_dir, f"checkpoint-step-{step}")

def _dataloader_state_path(output_dir: str, step, data_rank: int) -> str:
    return os.path.join(_checkpoint_dir(output_dir, step), f"dataloader_state_rank{data_rank}.pth")

def save_dataloader_state(
    output_dir: str, step, loader, data_rank: int, is_leader: bool, is_log_rank: bool
) -> None:
    """Save the energon dataloader state to data_rank. Raises on failure: a checkpoint without
    loader state silently replays the data stream from step 1 on resume (energon 8, c0ab752)."""
    if not is_leader:
        return
    checkpoint_dir = _checkpoint_dir(output_dir, step)
    # the distributed checkpoint save creates this dir, but a config with
    # save_steps not aligned to the DCP write (or DCP disabled) may not have
    os.makedirs(checkpoint_dir, exist_ok=True)
    try:
        state = loader.save_state_rank()
    except Exception as e:
        raise RuntimeError(
            f"saving dataloader state failed on data_rank {data_rank} at step {step}; set "
            f"data.save_dataloader_state=false to train without it (resumes then replay the data)"
        ) from e
    torch.save(state, _dataloader_state_path(output_dir, step, data_rank))
    if is_log_rank:
        logger.info(f"dataloader state at step {step} saved.")

def load_dataloader_state(output_dir: str, step, loader, data_rank: int) -> None:
    """Restore the energon dataloader state for ``data_rank``. A checkpoint with no loader state at
    all (saved before c0ab752) starts the data stream from scratch; anything else that fails raises
    (data.restore_dataloader_state=false skips the restore on purpose)."""
    path = _dataloader_state_path(output_dir, step, data_rank)
    if not os.path.exists(path):
        if os.path.exists(_dataloader_state_path(output_dir, step, 0)):
            raise FileNotFoundError(f"{path} missing while data_rank 0 has one: incomplete save, "
                                    f"or a different number of data ranks than the saving run")
        logger.info(f"no dataloader state at {path}; starting data stream from scratch")
        return
    try:
        loader.restore_state_rank(torch.load(path, weights_only=False))
    except Exception as e:
        raise RuntimeError(f"restoring dataloader state {path} failed (same node count as the saving run?); "
                           f"data.restore_dataloader_state=false resumes without it") from e

def save_distributed_checkpoint(output_dir: str, step, state_dict: dict, rank: int, is_log_rank: bool,
                                async_group=None):
    """Save ``state_dict`` for ``step``. Failures are logged, not raised, so a
    single bad rank does not abort the whole run. With ``async_group`` (a gloo group) the
    state is staged to CPU and written in the background; returns that write's future."""
    checkpoint_dir = _checkpoint_dir(output_dir, step)
    try:
        logger.info(f"checkpointing at {checkpoint_dir}{' (async)' if async_group is not None else ''}")
        if async_group is not None:
            return torch.distributed.checkpoint.async_save(
                state_dict=state_dict, checkpoint_id=checkpoint_dir, process_group=async_group)
        torch.distributed.checkpoint.save(
            state_dict=state_dict,
            checkpoint_id=checkpoint_dir,
        )
    except Exception as e:
        logger.info(f"rank: {rank}")
        logger.info(f"exception during checkpointing: {e}")
    else:
        if is_log_rank:
            logger.info(f"checkpoint at step {step} saved.")

def load_distributed_checkpoint(output_dir: str, step_num, state_dict: dict, rank: int) -> dict | None:
    """Load ``step_num`` into ``state_dict`` in-place and return it, or ``None``
    on failure. Synchronizes all ranks before loading."""
    checkpoint_dir = _checkpoint_dir(output_dir, step_num)

    # we syncronize all of the processes
    torch.distributed.barrier()

    try:
        logger.info(f"checkpointing at {checkpoint_dir}")
        torch.distributed.checkpoint.load(
            state_dict=state_dict,
            checkpoint_id=checkpoint_dir,
        )
    except Exception as e:
        logger.info(f"rank: {rank}")
        logger.info(f"exception during checkpointing: {e}")
        return None
    return state_dict

def find_latest_checkpoint_step(output_dir: str) -> int | None:
    """Return the largest step number among ``checkpoint-step-*`` dirs, or
    ``None`` if there is nothing to resume from."""
    possible_steps = []
    for path in os.listdir(output_dir):
        match = re.search(r"(\d+\.?\d*)$", path)
        if not match:
            continue
        try:
            possible_steps.append(int(match.group(1)))
        except ValueError:
            pass
    return max(possible_steps) if possible_steps else None
