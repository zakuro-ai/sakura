"""Multi-rank ShardedOptimizer test using torch.multiprocessing.spawn."""
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    from sakura.zero.sharded_optimizer import ShardedOptimizer

    torch.manual_seed(0)  # all ranks see the same initial weights
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sharded = ShardedOptimizer(opt)

    # Set fake gradients (uniform; all ranks have the same).
    for p in model.parameters():
        p.grad = torch.ones_like(p)

    # Capture pre-step weights.
    before = [p.detach().clone() for p in model.parameters()]
    sharded.step()
    after = [p.detach().clone() for p in model.parameters()]

    # Weights moved.
    assert any(not torch.allclose(b, a) for b, a in zip(before, after))

    # All ranks should have the SAME weights after step (broadcast).
    # Verify by gathering rank 0's weights and comparing.
    if rank == 0:
        # rank 0 holds even-indexed params (0, 2, ...). After broadcast, every
        # rank has every param.
        pass
    # Use all_reduce to verify everyone agrees.
    for p in model.parameters():
        snapshot = p.detach().clone()
        summed = snapshot.clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM)
        # If all ranks have the same value, sum should be world_size * snapshot.
        expected = snapshot * world_size
        assert torch.allclose(summed, expected, atol=1e-5)

    dist.barrier()
    dist.destroy_process_group()


def _find_free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_sharded_optimizer_2_ranks():
    """Spawn 2 processes, run ShardedOptimizer.step on a 4-param model."""
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed not available")
    port = _find_free_port()
    mp.spawn(_worker, args=(2, port), nprocs=2, join=True)


def test_sharded_optimizer_world_size_1_passthrough():
    """Sanity: world_size=1 (no dist init) passes through to opt.step()."""
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sharded = ShardedOptimizer(opt)

    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before = [p.detach().clone() for p in model.parameters()]
    sharded.step()
    after = [p.detach().clone() for p in model.parameters()]
    assert any(not torch.allclose(b, a) for b, a in zip(before, after))


def test_coalesced_broadcast_call_count_scales_with_world_size(monkeypatch):
    """200 parameters across 4 ranks coalesce into 4 broadcasts (O(world_size)), not 200 (O(P))."""
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    model = torch.nn.Sequential(*[torch.nn.Linear(8, 8) for _ in range(100)])  # 200 params
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sharded = ShardedOptimizer(opt, bucket_size_mb=16)
    sharded._world_size = 4
    sharded._rank = 0
    sharded._param_owner = sharded._partition_params()
    sharded._buckets_cache = None

    for p in model.parameters():
        p.grad = torch.ones_like(p)

    calls = []
    monkeypatch.setattr(dist, "broadcast", lambda tensor, src, group=None: calls.append((src, tensor.numel())))
    sharded.step()
    assert len(calls) == 4
    assert [src for src, _ in calls] == [0, 1, 2, 3]

    # Small bucket_size_mb splits into bounded buckets while remaining << P.
    sharded_small = ShardedOptimizer(opt, bucket_size_mb=512 / (1024 * 1024))
    sharded_small._world_size = 4
    sharded_small._rank = 0
    sharded_small._param_owner = sharded_small._partition_params()
    calls.clear()
    sharded_small.step()
    assert 4 < len(calls) < 200


def test_coalesced_broadcast_handles_mixed_dtypes_and_non_owner_copy(monkeypatch):
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    p0 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p1 = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    opt = torch.optim.SGD([p0, p1, p2], lr=0.1)
    sharded = ShardedOptimizer(opt, bucket_size_mb=16)
    sharded._world_size = 2
    sharded._rank = 1
    sharded._param_owner = sharded._partition_params()  # owners: p0->0, p1->1, p2->0
    for p in (p0, p1, p2):
        p.grad = torch.ones_like(p)

    def fake_broadcast(tensor, src, group=None):
        if src == 0:
            tensor.fill_(3.0)

    monkeypatch.setattr(dist, "broadcast", fake_broadcast)
    sharded.step()
    # Rank 1 received owner 0's coalesced float32 values and stepped its own p1 locally.
    assert torch.allclose(p0, torch.full((4,), 3.0))
    assert torch.allclose(p2, torch.full((4,), 3.0))
    assert torch.allclose(p1, torch.full((4,), -0.1, dtype=torch.bfloat16))


def test_sharded_optimizer_closure_runs_before_grad_masking(monkeypatch):
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    model = torch.nn.Linear(4, 2)  # weight -> rank 0, bias -> rank 1
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sharded = ShardedOptimizer(opt)
    sharded._world_size = 2
    sharded._rank = 0
    sharded._param_owner = sharded._partition_params()

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src, group=None: None)

    w_before = model.weight.detach().clone()
    b_before = model.bias.detach().clone()
    x = torch.ones(2, 4)

    def closure():
        opt.zero_grad()
        loss = model(x).sum()
        loss.backward()
        return loss

    loss = sharded.step(closure)
    assert loss is not None
    # Rank 0 stepped weight (owned) and left bias (unowned) untouched locally, while keeping bias.grad.
    assert not torch.equal(model.weight.detach(), w_before)
    assert torch.equal(model.bias.detach(), b_before)
    assert model.bias.grad is not None

    # LBFGS multi-evaluation closures fail cleanly.
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.1)
    sharded_lbfgs = ShardedOptimizer(lbfgs)
    sharded_lbfgs._world_size = 2
    sharded_lbfgs._rank = 0
    with pytest.raises(NotImplementedError, match="LBFGS"):
        sharded_lbfgs.step(closure)


def test_broadcast_resolves_global_rank_for_non_default_process_group(monkeypatch):
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    p0 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p1 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p2 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    opt = torch.optim.SGD([p0, p1, p2], lr=0.1)

    fake_pg = object()
    sharded = ShardedOptimizer(opt, process_group=fake_pg, bucket_size_mb=16)
    sharded._world_size = 2
    sharded._rank = 1  # group-local rank 1 (global rank 3)
    sharded._param_owner = sharded._partition_params()  # p0->0, p1->1, p2->0
    sharded._buckets_cache = None

    for p in (p0, p1, p2):
        p.grad = torch.ones_like(p)

    # Subgroup [2, 3]: group-local 0 -> global 2, group-local 1 -> global 3.
    rank_map = {0: 2, 1: 3}
    monkeypatch.setattr(dist, "get_global_rank", lambda pg, r: rank_map[r] if pg is fake_pg else r)

    seen = []

    def fake_broadcast(tensor, src, group=None):
        seen.append((src, group, tensor.numel()))
        if src == 2:
            tensor.fill_(7.0)

    monkeypatch.setattr(dist, "broadcast", fake_broadcast)
    sharded.step()

    # Global ranks 2 (coalesced p0+p2 = 8 elems) and 3 (solo p1 = 4 elems) were used as src.
    assert seen == [(2, fake_pg, 8), (3, fake_pg, 4)]
    assert torch.allclose(p0, torch.full((4,), 7.0))
    assert torch.allclose(p2, torch.full((4,), 7.0))
    # Owner 1 stepped locally (0 - 0.1) and was NOT overwritten by broadcast.
    assert torch.allclose(p1, torch.full((4,), -0.1))


def test_cache_invalidates_on_param_replacement_dtype_and_numel_change(monkeypatch):
    from sakura.zero.sharded_optimizer import ShardedOptimizer

    p0 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p1 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p2 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    opt = torch.optim.SGD([p0, p1, p2], lr=0.1)
    sharded = ShardedOptimizer(opt, bucket_size_mb=16)
    sharded._world_size = 2
    sharded._rank = 0
    sharded._param_owner = sharded._partition_params()

    calls = []
    monkeypatch.setattr(
        dist, "broadcast", lambda tensor, src, group=None: calls.append((src, tensor.dtype, tensor.numel()))
    )
    for p in (p0, p1, p2):
        p.grad = torch.ones_like(p)
    sharded.step()
    assert calls == [(0, torch.float32, 8), (1, torch.float32, 4)]

    # 1. Replace p2 in-place (same param count!): must re-partition without KeyError.
    p2_new = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p2_new.grad = torch.ones_like(p2_new)
    opt.param_groups[0]["params"][2] = p2_new
    calls.clear()
    sharded.step()
    assert id(p2_new) in sharded._param_owner
    assert calls == [(0, torch.float32, 8), (1, torch.float32, 4)]

    # 2. Change p2_new's dtype -> buckets must split instead of crashing flatten().
    p2_new.data = p2_new.data.to(torch.bfloat16)
    p2_new.grad = torch.ones_like(p2_new)
    calls.clear()
    sharded.step()
    assert len(calls) == 3
    assert set(calls) == {
        (0, torch.float32, 4),
        (0, torch.bfloat16, 4),
        (1, torch.float32, 4),
    }

    # 3. Change p0's numel -> cache invalidates and broadcasts updated size.
    p0.data = torch.zeros(10, dtype=torch.float32)
    p0.grad = torch.ones_like(p0)
    calls.clear()
    sharded.step()
    assert (0, torch.float32, 10) in calls
