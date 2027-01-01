"""ZeRO1 under the runtime step contract.

A loop that follows the contract emits ``OnOptimizerStep`` and then lets the services drive the step:

    adapter.on_optimizer_step(opt)
    if not rt.optimizer_step(opt):
        opt.step()

(the bench harness's raw-PyTorch loop is written this way). ZeRO1 must claim that step, so the optimizer steps once
per iteration, and on two ranks every rank must end with the parameters of an unsharded run.

The two-rank case runs on the CPU with the gloo backend, so every CI run checks it: what is checked is the step count
and the arithmetic, not the transport. The NCCL variant and the fp16 GradScaler case are marked ``gpu``.
"""
from __future__ import annotations

import gc
import os
import tempfile
import time
import warnings

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
mp = pytest.importorskip("torch.multiprocessing")

import torch.nn.functional as F  # noqa: E402

from sakura.adapters.ddp import DDPAdapter  # noqa: E402
from sakura.runtime import SakuraRuntime  # noqa: E402
from sakura.service import BaseService  # noqa: E402
from sakura.services.zero1 import ZeRO1  # noqa: E402

STEPS = 20
GLOBAL_BATCH = 32
WORLD_SIZE = 2


def _make_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))


def _make_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    # Momentum keeps per-parameter state: a second step per iteration, or a step on a rank that does not own the
    # parameter, shows up in the weights.
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def _batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(GLOBAL_BATCH, 8, generator=g), torch.randint(0, 4, (GLOBAL_BATCH,), generator=g))
            for _ in range(STEPS)]


def _count_steps(opt: torch.optim.Optimizer) -> list[int]:
    """Count every ``opt.step()`` call, whoever makes it (the loop, a service, or the sharded wrapper)."""
    calls = [0]
    inner = opt.step

    def step(*args, **kwargs):
        calls[0] += 1
        return inner(*args, **kwargs)

    opt.step = step  # type: ignore[method-assign]
    return calls


def _contract_loop(rt: SakuraRuntime, adapter: DDPAdapter, forward, opt, batches) -> None:
    for x, y in batches:
        opt.zero_grad()
        loss = rt.scale_loss(F.cross_entropy(forward(x), y))
        loss.backward()
        adapter.on_optimizer_step(opt)
        if not rt.optimizer_step(opt):
            opt.step()


def _reference() -> list[torch.Tensor]:
    """The unsharded run: one process, the whole batch, ``opt.step()`` once per iteration."""
    model = _make_model()
    opt = _make_optimizer(model)
    for x, y in _batches():
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    return [p.detach().clone() for p in model.parameters()]


def test_one_rank_steps_once_per_iteration_and_matches_the_unsharded_run():
    model = _make_model()
    opt = _make_optimizer(model)
    steps = _count_steps(opt)
    rt = SakuraRuntime(record_history=False)
    rt.install(ZeRO1())
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    adapter.on_train_begin(model, opt, None)

    _contract_loop(rt, adapter, model, opt, _batches())

    assert steps[0] == STEPS
    for got, want in zip(model.parameters(), _reference()):
        assert torch.equal(got.detach(), want)


def test_zero1_claims_the_step_and_the_event_does_not_step():
    model = _make_model()
    opt = _make_optimizer(model)
    steps = _count_steps(opt)
    rt = SakuraRuntime(record_history=False)
    rt.install(ZeRO1())
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    adapter.on_train_begin(model, opt, None)
    x, y = _batches()[0]
    F.cross_entropy(model(x), y).backward()
    before = [p.detach().clone() for p in model.parameters()]

    adapter.on_optimizer_step(opt)
    assert steps[0] == 0
    assert all(torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))

    assert rt.optimizer_step(opt) is True
    assert steps[0] == 1


def test_an_optimizer_zero1_did_not_wrap_is_left_to_the_loop():
    model = _make_model()
    opt = _make_optimizer(model)
    other = _make_optimizer(_make_model())
    rt = SakuraRuntime(record_history=False)
    rt.install(ZeRO1())
    assert rt.optimizer_step(opt) is False  # no OnTrainBegin yet
    DDPAdapter(rt, rank=0, world_size=1).on_train_begin(model, opt, None)
    assert rt.optimizer_step(other) is False


def test_zero1_warns_once_when_something_else_steps_the_sharded_optimizer():
    """A service that claims the step first (MixedPrecision fp16 has priority 10, before ZeRO1's 30) leaves ZeRO1's
    sharded wrapper unused: one step per iteration still, but no state sharding. ZeRO1 says so, once."""

    class _ClaimsFirst(BaseService):
        name = "claims_first"
        priority = 10

        def optimizer_step(self, optimizer) -> bool:
            optimizer.step()
            return True

    def run(*services):
        model = _make_model()
        opt = _make_optimizer(model)
        steps = _count_steps(opt)
        rt = SakuraRuntime(record_history=False)
        for svc in services:
            rt.install(svc)
        # world_size 2 without a process group: the sharded wrapper is built and falls back to one rank.
        adapter = DDPAdapter(rt, rank=0, world_size=2)
        adapter.on_train_begin(model, opt, None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _contract_loop(rt, adapter, model, opt, _batches()[:3])
        return steps[0], [w for w in caught if "ZeRO1" in str(w.message)]

    steps, caught = run(ZeRO1())
    assert (steps, caught) == (3, [])
    steps, caught = run(ZeRO1(), _ClaimsFirst())
    assert steps == 3 and len(caught) == 1


# ------------------------------------------------------------------------------------------------------- two ranks

def _train_one_rank(rank: int, world_size: int, result_dir: str, device: torch.device) -> None:
    model = _make_model().to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank] if device.type == "cuda" else None)
    opt = _make_optimizer(model)
    steps = _count_steps(opt)
    rt = SakuraRuntime(record_history=False)
    rt.install(ZeRO1())
    adapter = DDPAdapter(rt, rank=rank, world_size=world_size)
    adapter.on_train_begin(model, opt, None)
    shard = GLOBAL_BATCH // world_size
    mine = [(x[rank * shard:(rank + 1) * shard].to(device), y[rank * shard:(rank + 1) * shard].to(device))
            for x, y in _batches()]

    _contract_loop(rt, adapter, ddp, opt, mine)

    torch.save({"steps": steps[0], "params": [p.detach().cpu().clone() for p in model.parameters()]},
               os.path.join(result_dir, f"rank_{rank}.pt"))


def _two_rank_worker(rank: int, world_size: int, init_file: str, result_dir: str, backend: str) -> None:
    if backend == "nccl":
        # As tests/zero/test_sharded_optimizer_nccl.py: shared-memory and peer-to-peer transports fail in some
        # containers; the socket transport works anywhere.
        os.environ.setdefault("NCCL_SHM_DISABLE", "1")
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        _train_one_rank(rank, world_size, result_dir, torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu"))
        # DDP's reducer holds the process group. Destroying the group while it is alive left a worker hanging at
        # exit (torch 2.5.1, gloo): free it first.
        gc.collect()
    finally:
        dist.destroy_process_group()


def _run_two_ranks(backend: str, timeout_s: float = 180.0) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="sak-zero1-contract-") as result_dir:
        init_file = os.path.join(result_dir, "pg.init")
        ctx = mp.spawn(_two_rank_worker, args=(WORLD_SIZE, init_file, result_dir, backend), nprocs=WORLD_SIZE,
                       join=False)
        deadline = time.monotonic() + timeout_s
        while not ctx.join(timeout=1.0):
            if time.monotonic() > deadline:
                for proc in ctx.processes:
                    proc.kill()
                pytest.fail(f"the two {backend} ranks did not finish within {timeout_s:.0f} s")
        return [torch.load(os.path.join(result_dir, f"rank_{r}.pt"), weights_only=True) for r in range(WORLD_SIZE)]


def _check_two_ranks(results: list[dict], atol: float) -> None:
    # Each rank steps its own shard once per iteration through the sharded wrapper.
    assert [r["steps"] for r in results] == [STEPS] * WORLD_SIZE
    # Every parameter is broadcast from its owner: the ranks hold the same weights, bit for bit.
    for p0, p1 in zip(results[0]["params"], results[1]["params"]):
        assert torch.equal(p0, p1)
    # DDP averages the two half-batch gradients: the same weights as one process on the whole batch, up to the
    # order of the float additions.
    for got, want in zip(results[0]["params"], _reference()):
        assert torch.allclose(got, want, rtol=0, atol=atol), float((got - want).abs().max())


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_two_ranks_step_once_per_iteration_agree_and_match_the_unsharded_run():
    _check_two_ranks(_run_two_ranks("gloo"), atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not (dist.is_available() and dist.is_nccl_available() and torch.cuda.is_available()
                         and torch.cuda.device_count() >= WORLD_SIZE),
                    reason=f"needs NCCL and {WORLD_SIZE} CUDA devices")
def test_two_ranks_over_nccl_step_once_per_iteration_agree_and_match_the_unsharded_run():
    # The reference runs on the CPU; the cards' reductions differ from it in the last bits only.
    _check_two_ranks(_run_two_ranks("nccl"), atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the GradScaler path needs CUDA")
def test_one_rank_with_fp16_mixed_precision_steps_once_per_iteration():
    """MixedPrecision fp16 claims the step first (priority 10) and steps through its GradScaler; ZeRO1 is a
    passthrough on one rank, so nothing is lost and the optimizer steps at most once per iteration: exactly once,
    less the steps the scaler skipped on non-finite gradients."""
    from sakura.services.mixed_precision import MixedPrecision

    model = _make_model().cuda()
    opt = _make_optimizer(model)
    steps = _count_steps(opt)
    rt = SakuraRuntime(record_history=False)
    rt.install(MixedPrecision(dtype="fp16"))
    rt.install(ZeRO1())
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    adapter.on_train_begin(model, opt, None)
    scaler = rt.find("mixed_precision")._scaler
    skipped = 0
    for x, y in _batches():
        scale = scaler.get_scale()
        _contract_loop(rt, adapter, model, opt, [(x.cuda(), y.cuda())])
        skipped += scaler.get_scale() < scale
    adapter.on_train_end(model)
    assert steps[0] == STEPS - skipped and skipped < STEPS
    assert all(torch.isfinite(p).all() for p in model.parameters())
