# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""``spectral_bound_by_task``: ||A N||_2 of the null basis a relaxed run actually used."""

import math

import numpy as np
import pytest
import stable_cl

from polynomial_cl.continual import (
    make_feature_data,
    make_task_plan,
    run_condition,
)
from polynomial_cl.continual.strategies import (
    UpdateRestrictions,
    achieved_spectral_bound,
    effective_rates,
)
from polynomial_cl.data import make_synthetic_2d


@pytest.fixture(scope="module")
def tiny_data():
    x_train, y_train, x_test, y_test, _ = make_synthetic_2d(
        9, n_train_per_class=6, n_test_per_class=5, separation=3.0, noise=0.2
    )
    return make_feature_data(x_train, y_train, x_test, y_test)


def run(data, method, **options):
    tasks, memory = make_task_plan(data.train_y, 2, memory_per_class=3)
    return run_condition(
        "expanding",
        data,
        tasks,
        memory,
        seed=2,
        epochs=1,
        learning_rate=0.05,
        batch_size=8,
        method=method,
        **options,
    )


def test_ordinary_records_no_spectral_bound(tiny_data):
    assert run(tiny_data, "ordinary")["spectral_bound_by_task"] is None


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_relaxed_records_one_value_per_experience(tiny_data, beta):
    bounds = run(tiny_data, "relaxed", beta=beta)["spectral_bound_by_task"]
    assert len(bounds) == 5
    assert bounds[0] == 0.0  # no reference inputs at the first experience
    assert all(isinstance(b, float) and math.isfinite(b) and b >= 0 for b in bounds)


def test_the_bound_does_not_depend_on_beta(tiny_data):
    """The null basis is built before beta enters; beta only relaxes the step."""
    # Only the first experience is guaranteed identical across beta: later experiences start
    # from different weights, but the reference design and rates are the same here, so the
    # bounds of every experience coincide.
    first = run(tiny_data, "relaxed", beta=0.0)["spectral_bound_by_task"]
    second = run(tiny_data, "relaxed", beta=1.0)["spectral_bound_by_task"]
    assert first == second


def test_the_record_carries_the_bound_of_a_zero_rate_noop_experience(tiny_data):
    tasks, memory = make_task_plan(tiny_data.train_y, 2, memory_per_class=3)
    record = run_condition(
        "expanding",
        tiny_data,
        tasks,
        memory,
        seed=2,
        epochs=1,
        learning_rate=[0.05, 0.05, 0.05, 0.05],
        batch_size=8,
        method="relaxed",
        degree_control_factors=[0.0, 1.0, 1.0, 1.0],
    )
    assert len(record["spectral_bound_by_task"]) == 5


def test_helper_equals_an_independent_numpy_computation():
    rng = np.random.default_rng(0)
    train_x = rng.normal(size=(30, 6)).astype(np.float32)
    refs = np.array([1, 4, 7, 9])  # 4 reference rows in 6 dimensions
    count, base_rate = 6, 0.3
    step_scale = np.array([1.0, 0.5, 2.0, 1.0, 1.5, 0.25])
    rates = effective_rates(count, base_rate, step_scale)
    reference = train_x[refs, :count].astype(np.float64)
    basis = stable_cl.null_basis(reference, rates).astype(np.float32)
    restrictions = UpdateRestrictions(None, basis, refs, None)
    expected = np.linalg.norm(
        (reference * np.sqrt(rates)) @ basis.astype(np.float64), 2
    )
    got = achieved_spectral_bound(
        restrictions,
        train_x=train_x,
        count=count,
        base_rate=base_rate,
        step_scale=step_scale,
    )
    assert got == pytest.approx(expected, abs=1e-12)
    assert got < 1e-5  # a null basis: the reference rows are (almost) annihilated


def test_helper_is_zero_without_a_restriction():
    nothing = UpdateRestrictions(None, None, None, None)
    value = achieved_spectral_bound(
        nothing,
        train_x=np.zeros((3, 3), np.float32),
        count=3,
        base_rate=1.0,
        step_scale=None,
    )
    assert value == 0.0


def test_effective_rates_is_rate_times_scale():
    np.testing.assert_array_equal(effective_rates(3, 0.5, None), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(
        effective_rates(3, 0.5, np.array([1.0, 2.0, 0.0], np.float32)), [0.5, 1.0, 0.0]
    )
