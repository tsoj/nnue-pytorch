from types import SimpleNamespace

import pytest

from trainer.engine import SimpleTrainer


def _trainer(anchor_wd, global_step, anchor_groups=None):
    trainer = SimpleTrainer.__new__(SimpleTrainer)
    trainer.model = SimpleNamespace(config=SimpleNamespace(anchor_wd=anchor_wd))
    trainer.global_step = global_step
    if anchor_groups is not None:
        trainer._anchor_groups = anchor_groups
    return trainer


def test_resuming_an_anchored_run_is_an_error():
    with pytest.raises(RuntimeError, match="without the anchor"):
        _trainer(2.0, 100)._check_anchor()


@pytest.mark.parametrize(
    "args",
    [
        (2.0, 0),  # a new run
        (2.0, 100, [(0, ["pair"])]),  # its later epochs
        (0.0, 100),  # resumed, but not anchored
    ],
)
def test_other_runs_go_on(args):
    _trainer(*args)._check_anchor()
