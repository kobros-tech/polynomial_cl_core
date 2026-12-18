# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""The class-incremental protocol is a ``task_order``: variable experiences and class counts.

Two things are checked here. The default (five experiences of two classes) must be exactly what
it was, for the polynomial head and for ER-MLP. Any other ``task_order`` must give the right
output width, accuracy matrix, class masking and replay. Everything runs on small synthetic
blobs; nothing downloads or measures how good a method is.
"""

import numpy as np
import pytest

import polynomial_cl.continual.er_mlp as er_mlp_module
import polynomial_cl.continual.experiment as experiment_module
from polynomial_cl.continual import (
    CONDITIONS,
    LEGACY_SIZES,
    TASK_ORDER,
    check_balanced_batch_size,
    check_degrees,
    check_task_order,
    derive_task_order,
    legacy_degrees,
    make_feature_data,
    make_task_plan,
    run_condition,
    run_er_mlp,
    run_joint_reference,
    seen_counts,
)
from polynomial_cl.continual.experiment import DEGREES, accuracy_by_task
from polynomial_cl.models.mlp import init_params
from polynomial_cl.models.multiclass import logits, predict

# ------------------------------------------------------------------ the legacy protocol


def test_the_default_protocol_is_exactly_what_it_was():
    assert TASK_ORDER == ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
    assert LEGACY_SIZES == (2, 2, 2, 2, 2)
    assert CONDITIONS == ("fixed_linear", "expanding", "fixed_capacity")
    assert DEGREES == {
        "fixed_linear": (1, 1, 1, 1, 1),
        "expanding": (1, 2, 3, 3, 3),
        "fixed_capacity": (3, 3, 3, 3, 3),
    }
    assert derive_task_order(LEGACY_SIZES) == TASK_ORDER


def test_legacy_degrees_exist_for_the_legacy_protocol_only():
    for condition in CONDITIONS:
        assert legacy_degrees(condition) == DEGREES[condition]
    with pytest.raises(ValueError, match="condition"):
        legacy_degrees("other")


# ------------------------------------------------------------------ the structure helpers


def test_derived_task_order_is_consecutive_blocks_and_allows_any_first_size():
    assert derive_task_order([3, 1, 2]) == ((0, 1, 2), (3,), (4, 5))
    assert derive_task_order([1, 4]) == (
        (0,),
        (1, 2, 3, 4),
    )  # no minimum first-experience size
    assert seen_counts(((0,), (1, 2), (3, 4, 5))) == (1, 3, 6)


@pytest.mark.parametrize("sizes", [[], [0, 2], [2, -1], [2.0], [True], "ab", 3])
def test_invalid_experience_sizes_are_refused(sizes):
    with pytest.raises(ValueError, match="sizes"):
        derive_task_order(sizes)


@pytest.mark.parametrize(
    "order",
    [
        [],
        [()],
        [(0, 1), (3, 4)],  # omission
        [(0, 1), (1, 2)],  # duplicate
        [(1, 0), (2, 3)],  # not in order of introduction
        [(0, 1), (2, "a")],
        [(0, True)],
        [(0, 1), ()],
        5,
    ],
)
def test_task_orders_that_break_the_invariant_are_refused(order):
    with pytest.raises(ValueError, match="task_order"):
        check_task_order(order)


def test_degree_schedule_constraints_are_those_of_the_polynomial_head():
    assert check_degrees([0, 1, 1, 3], 4) == (
        0,
        1,
        1,
        3,
    )  # degree 0 and repeats are fine
    for bad, message in (
        ([1, 2, 3], "one entry per experience"),
        ([1, 2, 1, 1], "must not decrease"),
        ([1, 4, 4, 4], "integer in 0..3"),
        ([1, -1, 2, 2], "integer in 0..3"),
        ([1, 1.5, 2, 2], "integer in 0..3"),
        ([True, 1, 1, 1], "integer in 0..3"),
    ):
        with pytest.raises(ValueError, match=message):
            check_degrees(bad, 4)


def test_class_balanced_batches_must_hold_a_slot_for_every_class_in_the_pool():
    order = derive_task_order([10] * 10)
    check_balanced_batch_size(100, order)  # exactly one slot per class
    with pytest.raises(ValueError, match="batch_size >= 100"):
        check_balanced_batch_size(99, order)
    check_balanced_batch_size(
        10, order, replay=False
    )  # without replay only the current ones
    with pytest.raises(ValueError, match="batch_size >= 10"):
        check_balanced_batch_size(9, order, replay=False)


# ------------------------------------------------------------------ the plan and the metrics


def blobs(n_classes, per_class, seed, dim=3):
    rng = np.random.default_rng(seed)
    means = np.random.default_rng(99).normal(0, 3.0, (n_classes, dim))
    x = np.concatenate(
        [rng.normal(means[c], 1.0, (per_class, dim)) for c in range(n_classes)]
    )
    return x.astype(np.float32), np.repeat(np.arange(n_classes), per_class)


def feature_data(n_classes, per_class=12):
    train_x, train_y = blobs(n_classes, per_class, 1)
    test_x, test_y = blobs(n_classes, 6, 2)
    return make_feature_data(train_x, train_y, test_x, test_y)


def test_task_plan_partitions_the_classes_for_any_protocol():
    labels = np.repeat(np.arange(7), 5)
    order = derive_task_order([3, 1, 3])
    tasks, memory = make_task_plan(labels, 0, 2, order)
    assert [sorted(set(labels[t])) for t in tasks] == [[0, 1, 2], [3], [4, 5, 6]]
    assert sorted(np.concatenate(tasks)) == list(range(len(labels)))
    assert sorted(memory) == list(range(7))
    assert all(
        len(rows) == 2 and (labels[rows] == c).all() for c, rows in memory.items()
    )


def test_the_default_task_plan_is_unchanged_by_stating_it_explicitly():
    labels = np.repeat(np.arange(10), 8)
    default_tasks, default_memory = make_task_plan(labels, 5, 3)
    tasks, memory = make_task_plan(labels, 5, 3, TASK_ORDER)
    assert all(np.array_equal(a, b) for a, b in zip(default_tasks, tasks))
    assert all(np.array_equal(default_memory[c], memory[c]) for c in range(10))


def test_accuracy_by_task_follows_the_protocol():
    order = derive_task_order([2, 3, 1])
    weights = np.zeros((4, 6), np.float32)
    weights[0, :] = np.arange(6)  # constant feature 1 -> always the highest class seen
    x = np.ones((6, 4), np.float32)
    y = np.arange(6)
    by_class = np.full(6, np.nan)
    accuracy = accuracy_by_task(weights, x, y, 2, by_class=by_class, task_order=order)
    assert accuracy.shape == (3,) and np.isnan(accuracy[2])
    # after two experiences 5 classes compete and class 4 always wins
    assert predict(logits(weights, x), 5).tolist() == [4] * 6
    assert accuracy[0] == 0.0 and accuracy[1] == pytest.approx(1 / 3)
    assert np.isnan(by_class[5]) and by_class[4] == 1.0


# ------------------------------------------------------------------ run_condition


PROTOCOLS = {
    "legacy-explicit": ([2, 2, 2, 2, 2], (1, 2, 3, 3, 3)),
    "uneven": ([3, 3, 4], (1, 2, 3)),
    "single-class-first": ([1, 3, 2], (1, 1, 2)),
    "six-experiences": ([2] * 6, (1, 1, 2, 2, 3, 3)),
}


def run(sizes, degrees, *, replay=True, memory=4, per_class=12, **options):
    order = derive_task_order(sizes)
    n_classes = sum(sizes)
    data = feature_data(n_classes, per_class)
    tasks, mem = make_task_plan(data.train_y, 0, memory, order)
    return run_condition(
        "expanding",
        data,
        tasks,
        mem,
        seed=0,
        epochs=1,
        batch_size=32,
        learning_rate=0.1,
        replay=replay,
        task_order=order,
        degrees=degrees,
        **options,
    )


@pytest.mark.parametrize("name", PROTOCOLS)
def test_output_width_matrix_and_masking_follow_the_protocol(name, monkeypatch):
    sizes, degrees = PROTOCOLS[name]
    n_classes, order = sum(sizes), derive_task_order(sizes)
    seen = seen_counts(order)
    snapshots = []
    real = experiment_module.fit_task

    def spy(weights, *args, **kwargs):
        out = real(weights, *args, **kwargs)
        snapshots.append(weights.copy())
        return out

    monkeypatch.setattr(experiment_module, "fit_task", spy)
    record = run(sizes, degrees)
    n = len(sizes)
    assert len(record["accuracy_matrix"]) == n
    for t, row in enumerate(record["accuracy_matrix"]):
        assert all(v is None for v in row[t + 1 :]) and all(
            v is not None for v in row[: t + 1]
        )
    assert record["active_degree_by_task"] == list(degrees)
    assert len(record["forgetting_by_task"]) == n
    assert len(snapshots) == n
    for t, weights in enumerate(snapshots):
        assert weights.shape[1] == n_classes  # the output width is the class count
        assert not weights[
            :, seen[t] :
        ].any()  # classes not introduced yet are never touched
        if (
            seen[t] == 1
        ):  # one class in play: the softmax is trivial and nothing is learnt
            assert not weights.any()
        else:
            assert weights[:, : seen[t]].any()


@pytest.mark.parametrize("name", PROTOCOLS)
def test_replay_holds_exactly_the_classes_seen_so_far(name):
    sizes, degrees = PROTOCOLS[name]
    n_classes, seen = sum(sizes), seen_counts(derive_task_order(sizes))
    record = run(sizes, degrees, memory=4, per_class=12)
    for t, log in enumerate(record["sampling_by_task"]):
        pool = log["pool_sizes_by_class"]
        assert len(pool) == n_classes
        current = range(seen[t] - sizes[t], seen[t])
        assert [pool[c] for c in current] == [12] * sizes[t]  # the whole experience
        assert pool[: seen[t] - sizes[t]] == [4] * (
            seen[t] - sizes[t]
        )  # the stored memory
        assert not any(pool[seen[t] :])  # classes of later experiences: nothing
    without = run(sizes, degrees, replay=False)
    for t, log in enumerate(without["sampling_by_task"]):
        assert not any(log["pool_sizes_by_class"][: seen[t] - sizes[t]])


def test_replay_memory_smaller_than_requested_stores_what_exists():
    record = run([2, 2, 2], (1, 2, 3), memory=1000, per_class=5)
    assert record["sampling_by_task"][2]["pool_sizes_by_class"][:4] == [5, 5, 5, 5]


def test_stating_the_default_protocol_explicitly_changes_nothing():
    data = feature_data(10)
    tasks, memory = make_task_plan(data.train_y, 0, 4)
    options = {"seed": 0, "epochs": 1, "batch_size": 32, "learning_rate": 0.1}
    default = run_condition("expanding", data, tasks, memory, **options)
    explicit = run_condition(
        "expanding",
        data,
        tasks,
        memory,
        task_order=TASK_ORDER,
        degrees=DEGREES["expanding"],
        **options,
    )
    assert default == explicit


def test_a_degree_schedule_is_never_inferred_for_another_protocol():
    data = feature_data(6)
    order = derive_task_order([3, 3])
    tasks, memory = make_task_plan(data.train_y, 0, 2, order)
    with pytest.raises(ValueError, match="explicitly"):
        run_condition(
            "expanding", data, tasks, memory, seed=0, epochs=1, task_order=order
        )
    with pytest.raises(ValueError, match="must not decrease"):
        run_condition(
            "expanding",
            data,
            tasks,
            memory,
            seed=0,
            epochs=1,
            task_order=order,
            degrees=(2, 1),
        )
    with pytest.raises(ValueError, match="one entry per experience"):
        run_condition(
            "expanding",
            data,
            tasks,
            memory,
            seed=0,
            epochs=1,
            task_order=order,
            degrees=(1,),
        )
    with pytest.raises(ValueError, match="one entry per experience"):
        run_condition(
            "expanding",
            data,
            tasks[:1],
            memory,
            seed=0,
            epochs=1,
            task_order=order,
            degrees=(1, 2),
        )


def test_the_relaxed_method_runs_on_a_protocol_with_many_classes():
    record = run([5, 5, 5], (1, 2, 3), method="relaxed", beta=0.0, memory=3)
    assert (
        len(record["accuracy_matrix"]) == 3
        and len(record["spectral_bound_by_task"]) == 3
    )


def test_joint_reference_takes_the_class_count():
    data = feature_data(6)
    record = run_joint_reference(data, degree=1, epochs=1, n_classes=6)
    assert len(record["per_class_accuracy"]) == 6


# ------------------------------------------------------------------ ER-MLP on the same protocol


ER_CONFIG = {"hidden": (8,), "learning_rate": 0.1, "epochs": 1, "batch_size": 128}


def er_run(n_classes, order, per_class=8, memory=3, **options):
    train_x, train_y = blobs(n_classes, per_class, 1, dim=4)
    test_x, test_y = blobs(n_classes, 4, 2, dim=4)
    tasks, mem = make_task_plan(train_y, 0, memory, order)
    return run_er_mlp(
        train_x,
        train_y,
        test_x,
        test_y,
        tasks,
        mem,
        seed=0,
        task_order=order,
        **{**ER_CONFIG, **options},
    )


def test_er_mlp_on_a_hundred_classes_in_ten_experiences(monkeypatch):
    order = derive_task_order([10] * 10)
    snapshots = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, *args, **kwargs):
        out = real(params, *args, **kwargs)
        snapshots.append([a.copy() for a in params.arrays()])
        return out

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    record = er_run(100, order, memory=3)
    assert len(record["accuracy_matrix"]) == 10
    assert record["replay_examples_by_task"] == [30 * t for t in range(10)]
    start = init_params(ER_CONFIG["hidden"], 0, n_inputs=4, n_outputs=100)
    for t, arrays in enumerate(snapshots):
        head, bias = arrays[1], arrays[3]  # (hidden -> classes) weights and bias
        future = slice(10 * (t + 1), None)
        assert head.shape[1] == 100
        assert np.array_equal(
            head[:, future], start.weights[-1][:, future]
        )  # never updated
        assert not bias[future].any()
        assert not np.array_equal(
            head[:, : 10 * (t + 1)], start.weights[-1][:, : 10 * (t + 1)]
        )
    pool = record["sampling_by_task"][9]["pool_sizes_by_class"]
    assert pool[:90] == [3] * 90 and pool[90:] == [8] * 10


def test_er_mlp_with_uneven_experiences_and_a_single_class_first():
    record = er_run(6, derive_task_order([1, 3, 2]), per_class=10, memory=2)
    assert len(record["accuracy_matrix"]) == 3
    assert record["replay_examples_by_task"] == [0, 2, 8]


def test_er_mlp_default_protocol_is_unchanged_by_stating_it_explicitly():
    train_x, train_y = blobs(10, 8, 1, dim=4)
    test_x, test_y = blobs(10, 4, 2, dim=4)
    tasks, mem = make_task_plan(train_y, 0, 3)
    args = (train_x, train_y, test_x, test_y, tasks, mem)
    default = run_er_mlp(*args, seed=0, **ER_CONFIG)
    explicit = run_er_mlp(*args, seed=0, task_order=TASK_ORDER, **ER_CONFIG)
    assert default == explicit


def test_er_mlp_refuses_a_plan_for_another_protocol():
    train_x, train_y = blobs(6, 8, 1, dim=4)
    tasks, mem = make_task_plan(train_y, 0, 2, derive_task_order([3, 3]))
    with pytest.raises(ValueError, match="one entry per experience"):
        run_er_mlp(
            train_x,
            train_y,
            train_x,
            train_y,
            tasks,
            mem,
            seed=0,
            task_order=derive_task_order([2, 2, 2]),
            **ER_CONFIG,
        )
