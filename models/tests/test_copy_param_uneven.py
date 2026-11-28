"""`models/vlm_init._copy_param` into FSDP2 x TP parameters whose rows do not split evenly.

Leonardo job 65448389: Prelude's padded vocab (262272 rows) over TP 2 x FSDP 128 gives
1024.5 rows per rank, and `distribute_tensor`'s scatter path asserts on the uneven
`_StridedShard`. 8 CPU ranks (gloo, dp 4 x tp 2) with 1028 / 1029 rows hit the same case.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _run(rank, rows, port, results):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Shard, distribute_tensor

    from models.vlm_init import _copy_param

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=8)
    try:
        mesh = init_device_mesh("cpu", (4, 2), mesh_dim_names=("dp", "tp"))
        emb = torch.nn.Embedding(rows, 8)
        emb.weight = torch.nn.Parameter(
            distribute_tensor(emb.weight.detach(), mesh["tp"], [Shard(0)])
        )
        fully_shard(emb, mesh=mesh["dp"])
        full = torch.arange(rows * 8, dtype=torch.float32).view(rows, 8)
        with torch.no_grad():
            _copy_param(emb.weight, full)
        ok = torch.equal(emb.weight.full_tensor(), full)
        if rank == 0:
            results.put(ok)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [64, 1028, 1029])
def test_copy_param_uneven_fsdp_tp(rows):
    ctx = mp.get_context("spawn")
    results = ctx.SimpleQueue()
    mp.start_processes(_run, args=(rows, 29700 + rows % 97, results), nprocs=8, start_method="spawn")
    assert results.get(), f"{rows} rows: sharded copy differs from the source"
