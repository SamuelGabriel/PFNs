import math

import pytest

from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.model import bar_distribution
from pfns.model.criterions import BarDistributionConfig
from pfns.model.transformer_config import TransformerConfig
from pfns.optimizer import OptimizerConfig
from pfns.priors.prior import AdhocPriorConfig
from pfns.train import MainConfig, train


def test_sample_batch_shape_always_has_test_instances():
    """Every sampled batch must reserve at least one test instance."""
    sampler = BatchShapeSamplerConfig(
        batch_size=8,
        min_single_eval_pos=0,
        max_seq_len=20,
        min_num_features=1,
        max_num_features=1,
        fixed_num_test_instances=None,
        seed=42,
    )
    for epoch in range(1, 4):
        for step in range(100):
            shape = sampler.sample_batch_shape(epoch=epoch, step=step)
            assert shape.single_eval_pos < shape.seq_len

    fixed_sampler = BatchShapeSamplerConfig(
        batch_size=4,
        min_single_eval_pos=0,
        max_seq_len=20,
        fixed_num_test_instances=5,
        seed=42,
    )
    for step in range(20):
        shape = fixed_sampler.sample_batch_shape(epoch=1, step=step)
        assert shape.seq_len - shape.single_eval_pos == 5


def test_batch_shape_sampler_rejects_zero_test_instances():
    """Configurations that allow zero test instances must raise ValueError."""
    with pytest.raises(ValueError):
        BatchShapeSamplerConfig(min_single_eval_pos=20, max_seq_len=20)

    with pytest.raises(ValueError):
        BatchShapeSamplerConfig(max_seq_len=20, fixed_num_test_instances=0)


def test_train_no_nan_loss_when_fixed_num_test_instances_is_none():
    """Training with fixed_num_test_instances=None must not produce NaN epoch loss."""
    borders = bar_distribution.get_bucket_borders(10, full_range=(-1.0, 2.0)).tolist()
    cfg = MainConfig(
        priors=[
            AdhocPriorConfig(
                prior_names=["utils"],
                get_batch_names=["zero_time_get_batch"],
                prior_kwargs={"num_features": 1},
            )
        ],
        optimizer=OptimizerConfig("adamw", lr=1e-3),
        model=TransformerConfig(
            criterion=BarDistributionConfig(borders=borders, full_support=True),
            emsize=16,
            nhead=2,
            nhid=32,
            nlayers=1,
        ),
        batch_shape_sampler=BatchShapeSamplerConfig(
            batch_size=4,
            min_single_eval_pos=0,
            max_seq_len=20,
            min_num_features=1,
            max_num_features=1,
            fixed_num_test_instances=None,
            seed=42,
        ),
        epochs=1,
        steps_per_epoch=20,
        num_workers=0,
        train_mixed_precision=False,
        verbose=False,
    )
    result = train(cfg, device="cpu", reusable_config=False)
    assert math.isfinite(result["total_loss"])
