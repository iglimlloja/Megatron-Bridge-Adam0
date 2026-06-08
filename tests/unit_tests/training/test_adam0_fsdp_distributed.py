# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real-distributed (multi-process) tests for Adam0 FSDP path.

These tests spawn a real process group (gloo backend, CPU) to exercise the
all_reduce code path inside compute_attention_variance_vectorized_efficient
that the in-process mocks bypass.  Specifically: when an MLP weight is
row-sharded (H=1, d_out_local != d_out_global), the FSDP variance helper
must all_reduce `col` and `total` across ranks to recover the full-matrix
denominator.

mp.spawn is used instead of torchrun so the tests run under the standard
pytest invocation without requiring a wrapper script.
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    """Pick an unused port for MASTER_PORT."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_pg(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _shutdown_pg() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Worker functions (run in spawned processes)
# ---------------------------------------------------------------------------

def _variance_mlp_sharded_worker(rank: int, world_size: int, port: int, full_matrix_pickle: bytes) -> None:
    """Run MLP-variance on a row-shard, assert it matches the full-matrix result.

    Both ranks receive the same full matrix (deterministic), shard it the same
    way, run the FSDP variance helper, then gather their local results and
    compare against the full-matrix reference computed locally.
    """
    import io
    _init_pg(rank, world_size, port)
    try:
        from megatron.bridge.training.custom_optim.adam0_fsdp import (
            compute_attention_variance_vectorized_efficient,
        )

        full_grad: torch.Tensor = torch.load(io.BytesIO(full_matrix_pickle))
        d_out_global, d_in = full_grad.shape
        assert d_out_global % world_size == 0, "test requires divisible row count"
        d_out_local = d_out_global // world_size

        # ---- reference: full-matrix variance (no comm; matches what DDP would compute)
        full_var = compute_attention_variance_vectorized_efficient(
            full_grad, beta=0.9, n_attention_heads=1, d_out_global=d_out_global,
        )
        ref_local = full_var[rank * d_out_local : (rank + 1) * d_out_local]

        # ---- sharded: each rank computes on its own slice; the helper all_reduces internally
        local_grad = full_grad[rank * d_out_local : (rank + 1) * d_out_local].contiguous()
        sharded_var = compute_attention_variance_vectorized_efficient(
            local_grad, beta=0.9, n_attention_heads=1, d_out_global=d_out_global,
        )

        max_diff = (ref_local - sharded_var).abs().max().item()
        assert max_diff < 1e-5, (
            f"[rank {rank}] sharded variance diverges from full-matrix slice: "
            f"max_diff={max_diff:.2e}"
        )
    finally:
        _shutdown_pg()


def _variance_attention_local_worker(rank: int, world_size: int, port: int, full_matrix_pickle: bytes) -> None:
    """Attention variance (H>1) is computed per-head locally; no comm should fire.

    Verifies the sharded result equals the full-matrix slice for attention
    weights, requiring each rank to hold whole heads (rows = H_local * head_dim).
    """
    import io
    _init_pg(rank, world_size, port)
    try:
        from megatron.bridge.training.custom_optim.adam0_fsdp import (
            compute_attention_variance_vectorized_efficient,
        )

        full_grad: torch.Tensor = torch.load(io.BytesIO(full_matrix_pickle))
        n_heads = 4
        d_out_global, d_in = full_grad.shape
        head_dim = d_out_global // n_heads
        assert n_heads % world_size == 0, "test requires whole-head shards"
        H_local = n_heads // world_size
        d_out_local = H_local * head_dim

        full_var = compute_attention_variance_vectorized_efficient(
            full_grad, beta=0.9, n_attention_heads=n_heads, d_out_global=d_out_global,
        )
        ref_local = full_var[rank * d_out_local : (rank + 1) * d_out_local]

        local_grad = full_grad[rank * d_out_local : (rank + 1) * d_out_local].contiguous()
        sharded_var = compute_attention_variance_vectorized_efficient(
            local_grad, beta=0.9, n_attention_heads=n_heads, d_out_global=d_out_global,
        )

        max_diff = (ref_local - sharded_var).abs().max().item()
        assert max_diff < 1e-5, (
            f"[rank {rank}] attention sharded variance diverges from full slice: "
            f"max_diff={max_diff:.2e}"
        )
    finally:
        _shutdown_pg()


def _is_vector_sharded_worker(rank: int, world_size: int, port: int, full_vec_pickle: bytes) -> None:
    """is_vector path: 1D param reshaped to [d_local, 1]; H=1 with all_reduce."""
    import io
    _init_pg(rank, world_size, port)
    try:
        from megatron.bridge.training.custom_optim.adam0_fsdp import (
            compute_attention_variance_vectorized_efficient,
        )

        full_grad: torch.Tensor = torch.load(io.BytesIO(full_vec_pickle))  # [N]
        N = full_grad.numel()
        assert N % world_size == 0
        local_n = N // world_size

        full_var = compute_attention_variance_vectorized_efficient(
            full_grad.view(N, 1), beta=0.9, n_attention_heads=1, d_out_global=N,
        )
        ref_local = full_var[rank * local_n : (rank + 1) * local_n]

        local_grad = full_grad[rank * local_n : (rank + 1) * local_n].view(local_n, 1).contiguous()
        sharded_var = compute_attention_variance_vectorized_efficient(
            local_grad, beta=0.9, n_attention_heads=1, d_out_global=N,
        )

        max_diff = (ref_local - sharded_var).abs().max().item()
        assert max_diff < 1e-5, (
            f"[rank {rank}] is_vector sharded variance diverges: max_diff={max_diff:.2e}"
        )
    finally:
        _shutdown_pg()


# ---------------------------------------------------------------------------
# Pytest entry points
# ---------------------------------------------------------------------------

def _run_spawned(worker, world_size: int, payload: bytes) -> None:
    """Launch `world_size` ranks running `worker`, propagate the first failure."""
    port = _free_port()
    ctx = mp.spawn(
        worker,
        args=(world_size, port, payload),
        nprocs=world_size,
        join=False,
    )
    try:
        ctx.join(timeout=60)
    finally:
        # mp.spawn raises if any process exits with a non-zero status; the
        # finally block ensures cleanup even on test failure.
        for p in ctx.processes:
            if p.is_alive():
                p.terminate()


def _pickle_tensor(t: torch.Tensor) -> bytes:
    import io
    buf = io.BytesIO()
    torch.save(t.cpu(), buf)
    return buf.getvalue()


WORLD_SIZE = 2


def test_mlp_variance_sharded_matches_full_matrix():
    """H=1 MLP weight: 2-rank shard with all_reduce equals full-matrix variance.

    Per-test timeout enforcement comes from `_run_spawned()`'s ctx.join(timeout=60),
    which terminates any hanging child processes after 60s.
    """
    torch.manual_seed(123)
    full_grad = torch.randn(8, 6)  # 8 rows, 4 per rank
    payload = _pickle_tensor(full_grad)
    _run_spawned(_variance_mlp_sharded_worker, WORLD_SIZE, payload)


def test_attention_variance_sharded_matches_full_matrix():
    """H=4 attention weight: 2-rank whole-head shards (no comm) match full-matrix."""
    torch.manual_seed(124)
    n_heads, head_dim, d_in = 4, 4, 8
    full_grad = torch.randn(n_heads * head_dim, d_in)
    payload = _pickle_tensor(full_grad)
    _run_spawned(_variance_attention_local_worker, WORLD_SIZE, payload)


def test_is_vector_variance_sharded_matches_full():
    """is_vector path: 1D shard with all_reduce on col/total matches full vector."""
    torch.manual_seed(125)
    full_grad = torch.randn(16)  # 16 elements, 8 per rank
    payload = _pickle_tensor(full_grad)
    _run_spawned(_is_vector_sharded_worker, WORLD_SIZE, payload)
