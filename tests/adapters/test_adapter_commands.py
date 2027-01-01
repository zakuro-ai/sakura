"""The adapters apply stop, save and set_lr commands at the step boundary (Lightning, HF, DDP, the bench's raw
loop)."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from sakura.commands import Command, CommandRefused
from sakura.events import OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService


class _IssueAt(BaseService):
    """Issues ``kind`` through its runtime when training reaches global_step ``at``."""
    name = "issue_at"
    priority = 50

    def __init__(self, at: int, kind: str, **args: Any) -> None:
        super().__init__()
        self.at, self.kind, self.args = at, kind, args
        self._runtime: Any = None

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        if event.global_step == self.at:
            self._runtime.issue(Command(kind=self.kind, args=dict(self.args)))


# -------------------------------------------------------------------- DDP


def _ddp(rt: SakuraRuntime, world_size: int = 1) -> Any:
    from sakura.adapters.ddp import DDPAdapter

    a = DDPAdapter(rt, rank=0, world_size=world_size)
    a.on_train_begin(object(), object(), object())
    return a


def _ddp_step(a: Any, step: int) -> list[Command]:
    a.on_optimizer_step(object())
    return a.on_train_step_end(step)


@pytest.mark.parametrize("kind", ["stop", "save"])
def test_ddp_poll_returns_the_commands_drained_at_the_step_end(kind):
    rt = SakuraRuntime()
    rt.install(_IssueAt(at=2, kind=kind))
    a = _ddp(rt)
    _ddp_step(a, 0)
    assert a.poll() == []
    returned = _ddp_step(a, 1)
    (polled,) = a.poll()
    assert returned == [polled]
    assert polled.kind == kind and polled.applied_at_step == 2
    assert a.poll() == [], "a command is handed over once"


def test_ddp_poll_keeps_commands_until_polled():
    rt = SakuraRuntime()
    a = _ddp(rt)
    rt.issue(Command(kind="save"))
    _ddp_step(a, 0)
    rt.issue(Command(kind="stop"))
    _ddp_step(a, 1)
    assert [(c.kind, c.applied_at_step) for c in a.poll()] == [("save", 1), ("stop", 2)]


def test_a_multi_rank_run_refuses_commands_with_a_clear_message(caplog):
    rt = SakuraRuntime()
    a = _ddp(rt, world_size=2)
    with pytest.raises(CommandRefused, match=r"multi-rank run \(world_size=2\)"):
        rt.issue(Command(kind="stop"))
    assert len(rt.refused_commands) == 1


def test_a_command_queued_before_the_run_is_refused_at_a_multi_rank_step_end(caplog):
    rt = SakuraRuntime()
    rt.issue(Command(kind="stop"))  # world size not known yet
    a = _ddp(rt, world_size=4)
    with caplog.at_level(logging.WARNING, logger="sakura.runtime"):
        assert _ddp_step(a, 0) == []
    assert a.poll() == [] and rt.applied_commands == ()
    (refused, reason), = rt.refused_commands
    assert refused.kind == "stop" and "world_size=4" in reason
    assert "refused" in caplog.text


# --------------------------------------------------------------- Lightning


class _FakeTrainer:
    def __init__(self, root: str) -> None:
        self.global_step = 0
        self.should_stop = False
        self.default_root_dir = root
        self.saved: list[str] = []

    def save_checkpoint(self, path: str) -> None:
        self.saved.append(path)


def _lightning_steps(adapter: Any, trainer: _FakeTrainer, n: int) -> None:
    for i in range(n):
        trainer.global_step += 1
        adapter.on_train_batch_end(trainer, None, None, None, i)


def test_lightning_stop_sets_should_stop_at_that_step(tmp_path):
    pytest.importorskip("lightning")
    from sakura.adapters.lightning import LightningAdapter

    rt = SakuraRuntime()
    rt.install(_IssueAt(at=3, kind="stop"))
    trainer = _FakeTrainer(str(tmp_path))
    adapter = LightningAdapter(rt)
    stopped_at = None
    for i in range(5):
        trainer.global_step += 1
        adapter.on_train_batch_end(trainer, None, None, None, i)
        if trainer.should_stop and stopped_at is None:
            stopped_at = trainer.global_step
    assert stopped_at == 3
    assert [(c.kind, c.applied_at_step) for c in rt.applied_commands] == [("stop", 3)]


def test_lightning_save_writes_a_checkpoint_through_the_trainer(tmp_path):
    pytest.importorskip("lightning")
    from sakura.adapters.lightning import LightningAdapter

    rt = SakuraRuntime()
    rt.install(_IssueAt(at=2, kind="save"))
    trainer = _FakeTrainer(str(tmp_path))
    adapter = LightningAdapter(rt)
    _lightning_steps(adapter, trainer, 3)
    rt.issue(Command(kind="save", args={"path": str(tmp_path / "mine.ckpt")}))
    _lightning_steps(adapter, trainer, 1)
    assert trainer.saved == [str(tmp_path / "step-2.ckpt"), str(tmp_path / "mine.ckpt")]
    assert not trainer.should_stop


def test_lightning_commands_in_a_real_fit(tmp_path):
    """A real Trainer on the CPU: a save at step 2 writes a checkpoint and a stop at step 3 ends the fit there."""
    L = pytest.importorskip("lightning")
    torch = pytest.importorskip("torch")
    from sakura.adapters.lightning import LightningAdapter

    class Tiny(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.l = torch.nn.Linear(4, 1)

        def training_step(self, batch, batch_idx):
            x, y = batch
            return torch.nn.functional.mse_loss(self.l(x), y)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    torch.manual_seed(0)
    ds = torch.utils.data.TensorDataset(torch.randn(40, 4), torch.randn(40, 1))
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    rt = SakuraRuntime()
    rt.install(_IssueAt(at=2, kind="save"))

    class _StopAt3(_IssueAt):
        name = "stop_at_3"

    rt.install(_StopAt3(at=3, kind="stop"))
    trainer = L.Trainer(max_epochs=5, accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(tmp_path),
                        callbacks=[LightningAdapter(rt)])
    trainer.fit(Tiny(), loader)
    assert trainer.global_step == 3
    assert (tmp_path / "step-2.ckpt").is_file()
    assert [(c.kind, c.applied_at_step) for c in rt.applied_commands] == [("save", 2), ("stop", 3)]


def test_lightning_set_lr_sets_each_optimizer_and_rescales_its_scheduler(tmp_path):
    pytest.importorskip("lightning")
    from sakura.adapters.lightning import LightningAdapter

    rt = SakuraRuntime()
    trainer = _FakeTrainer(str(tmp_path))
    opt_a = SimpleNamespace(param_groups=[{"lr": 0.1, "initial_lr": 0.2}])
    opt_b = SimpleNamespace(param_groups=[{"lr": 0.4}])
    sched_a = SimpleNamespace(optimizer=opt_a, base_lrs=[0.2])
    trainer.optimizers = [opt_a, opt_b]  # type: ignore[attr-defined]
    trainer.lr_scheduler_configs = [SimpleNamespace(scheduler=sched_a)]  # type: ignore[attr-defined]
    adapter = LightningAdapter(rt)
    rt.issue(Command(kind="set_lr", args={"lr": 0.05}))
    _lightning_steps(adapter, trainer, 1)
    assert opt_a.param_groups[0]["lr"] == pytest.approx(0.05) and sched_a.base_lrs == pytest.approx([0.1])
    assert opt_a.param_groups[0]["initial_lr"] == pytest.approx(0.1)
    assert opt_b.param_groups[0]["lr"] == pytest.approx(0.05)
    assert not trainer.should_stop and trainer.saved == []


# ---------------------------------------------------------------------- HF


def _hf_step_end(adapter: Any, step: int) -> Any:
    state = SimpleNamespace(global_step=step)
    control = SimpleNamespace(should_training_stop=False, should_save=False)
    return adapter.on_step_end(None, state, control)


def test_hf_stop_sets_should_training_stop():
    pytest.importorskip("transformers")
    from sakura.adapters.huggingface import HFAdapter

    rt = SakuraRuntime()
    rt.install(_IssueAt(at=2, kind="stop"))
    adapter = HFAdapter(rt)
    flags = [_hf_step_end(adapter, s) for s in (1, 2, 3)]
    assert [c.should_training_stop for c in flags] == [False, True, False]
    assert not any(c.should_save for c in flags)
    assert [(c.kind, c.applied_at_step) for c in rt.applied_commands] == [("stop", 2)]


def test_hf_save_sets_should_save(caplog):
    pytest.importorskip("transformers")
    from sakura.adapters.huggingface import HFAdapter

    rt = SakuraRuntime()
    adapter = HFAdapter(rt)
    rt.issue(Command(kind="save"))
    assert _hf_step_end(adapter, 4).should_save
    rt.issue(Command(kind="save", args={"path": "elsewhere"}))
    with caplog.at_level(logging.WARNING, logger="sakura.adapters.huggingface"):
        control = _hf_step_end(adapter, 5)
    assert control.should_save and not control.should_training_stop
    assert "is not used" in caplog.text
    assert [c.applied_at_step for c in rt.applied_commands] == [4, 5]


def test_hf_set_lr_sets_the_trainers_optimizer_and_scheduler(caplog):
    pytest.importorskip("transformers")
    from sakura.adapters.huggingface import HFAdapter

    rt = SakuraRuntime()
    adapter = HFAdapter(rt)
    opt = SimpleNamespace(param_groups=[{"lr": 0.02}])
    sched = SimpleNamespace(base_lrs=[0.04], _last_lr=[0.02])
    rt.issue(Command(kind="set_lr", args={"lr": 0.01}))
    control = SimpleNamespace(should_training_stop=False, should_save=False)
    adapter.on_step_end(None, SimpleNamespace(global_step=3), control, optimizer=opt, lr_scheduler=sched)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01) and sched.base_lrs == pytest.approx([0.02])
    assert sched._last_lr == pytest.approx([0.01])
    assert not control.should_save and not control.should_training_stop
    rt.issue(Command(kind="set_lr", args={"lr": 0.5}))
    with caplog.at_level(logging.WARNING, logger="sakura.adapters.huggingface"):
        _hf_step_end(adapter, 4)
    assert "not applied" in caplog.text


# ------------------------------------------------------------ bench raw loop


def _workload() -> Any:
    torch = pytest.importorskip("torch")
    from sakura.bench.harness import Workload

    def make_loader():
        torch.manual_seed(0)
        ds = torch.utils.data.TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
        return torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

    return Workload(name="commands", tier="smoke", make_model=lambda: torch.nn.Linear(4, 2),
                    make_train_loader=make_loader, make_val_loader=make_loader,
                    eval_fn=lambda model, loader: {"val_acc": 0.5}, epochs=3)


class _Steps(BaseService):
    name = "steps"
    priority = 10

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[int] = []
        self.epochs: list[int] = []

    def on_train_step_end(self, event):
        self.steps.append(event.global_step)

    def on_epoch_end(self, event):
        self.epochs.append(event.epoch)


def test_bench_raw_loop_applies_save_and_stop(tmp_path):
    torch = pytest.importorskip("torch")
    from sakura.bench.harness import SakuraRunner

    class _StopAt(_IssueAt):
        name = "stop_at"

    rec = _Steps()
    ckpt = tmp_path / "at3.pt"
    services = [rec, _IssueAt(at=3, kind="save", path=str(ckpt)), _StopAt(at=6, kind="stop")]
    SakuraRunner(framework="pytorch-ddp", services=services, warmup_steps=0).run(_workload())
    # 4 steps per epoch: the stop at step 6 ends the run in epoch 1, after that epoch's end.
    assert rec.steps == [1, 2, 3, 4, 5, 6]
    assert rec.epochs == [0, 1]
    assert set(torch.load(ckpt)) == {"weight", "bias"}


def test_bench_raw_loop_applies_set_lr():
    pytest.importorskip("torch")
    from sakura.bench.harness import SakuraRunner

    class _LR(BaseService):
        name = "lr"
        priority = 20

        def __init__(self) -> None:
            super().__init__()
            self.seen: list[float] = []

        def on_optimizer_step(self, event):
            self.seen.append(event.optimizer.param_groups[0]["lr"])

    lr = _LR()
    services = [lr, _IssueAt(at=2, kind="set_lr", lr=0.001)]
    SakuraRunner(framework="pytorch-ddp", services=services, warmup_steps=0).run(_workload())
    # Applied at the end of step 2: the third optimizer step runs at the new rate.
    assert lr.seen[2:] == [0.001] * (len(lr.seen) - 2) and lr.seen[0] != 0.001
