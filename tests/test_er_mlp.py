# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""ER-MLP: model, trainer, replay, the class-incremental protocol and its result records.

Every test uses small deterministic synthetic data (ten Gaussian classes in the 16 projected
dimensions). Nothing downloads a dataset, and nothing here measures how good ER-MLP is: the
tests check that it is built, trained, replayed and recorded as specified.
"""

import copy

import numpy as np
import pytest
from bundle_support import make_bundle, valid_manifest

import polynomial_cl.continual.er_mlp as er_mlp_module
from polynomial_cl.artifacts import check_bundle, schema, validate_bundle
from polynomial_cl.continual import (
    METHODS,
    TASK_ORDER,
    holdout_split,
    make_task_plan,
    run_er_mlp,
)
from polynomial_cl.continual.experiment import SUMMARY_METRICS
from polynomial_cl.continual.replay import stored_indices
from polynomial_cl.continual.sampling import epoch_sampler
from polynomial_cl.metrics import forgetting, mean_std_by_condition
from polynomial_cl.models.mlp import (
    N_OUTPUTS,
    init_params,
    logits,
    loss_and_gradients,
)
from polynomial_cl.models.multiclass import predict
from polynomial_cl.study.runner import _run_entry
from polynomial_cl.training.mlp import TrainingDiverged, fit_task_mlp
from polynomial_cl.training.multiclass import fit_task

N_INPUTS = 16
PER_CLASS = 40
MEMORY = 10
CONFIG = {"hidden": (12,), "learning_rate": 0.1, "epochs": 2, "batch_size": 32}


def blobs(per_class, seed):
    rng = np.random.default_rng(seed)
    means = np.random.default_rng(99).normal(0, 2.0, (10, N_INPUTS))
    x = np.concatenate(
        [rng.normal(means[c], 3.0, (per_class, N_INPUTS)) for c in range(10)]
    )
    return x.astype(np.float32), np.repeat(np.arange(10), per_class)


@pytest.fixture(scope="module")
def data():
    train_x, train_y = blobs(PER_CLASS, 1)
    test_x, test_y = blobs(25, 2)
    return train_x, train_y, test_x, test_y


def run(data, seed=0, memory=MEMORY, **changes):
    train_x, train_y, test_x, test_y = data
    tasks, mem = make_task_plan(train_y, seed, memory)
    options = {**CONFIG, **changes}
    return run_er_mlp(
        train_x, train_y, test_x, test_y, tasks, mem, seed=seed, **options
    )


# ------------------------------------------------------------------ model


def test_construction_shapes_dtypes_and_parameter_count():
    params = init_params((12, 7), seed=0, n_inputs=N_INPUTS)
    assert [w.shape for w in params.weights] == [(16, 12), (12, 7), (7, N_OUTPUTS)]
    assert [b.shape for b in params.biases] == [(12,), (7,), (N_OUTPUTS,)]
    assert all(a.dtype == np.float32 for a in params.arrays())
    assert all(not b.any() for b in params.biases)
    assert params.n_parameters == 16 * 12 + 12 + 12 * 7 + 7 + 7 * 10 + 10
    bias_free = init_params((12,), seed=0, n_inputs=N_INPUTS, use_bias=False)
    assert bias_free.n_parameters == 16 * 12 + 12 * 10


def test_no_hidden_layer_is_a_linear_softmax_head():
    params = init_params((), seed=0, n_inputs=N_INPUTS)
    assert [w.shape for w in params.weights] == [(N_INPUTS, N_OUTPUTS)]
    x = np.random.default_rng(0).normal(size=(5, N_INPUTS)).astype(np.float32)
    assert np.allclose(logits(params, x), x @ params.weights[0] + params.biases[0])


def test_forward_pass_shapes_and_class_restriction():
    params = init_params((12,), seed=0, n_inputs=N_INPUTS)
    x = np.random.default_rng(0).normal(size=(7, N_INPUTS)).astype(np.float32)
    full = logits(params, x)
    assert full.shape == (7, N_OUTPUTS)
    assert logits(params, x, 4).shape == (7, 4)
    assert np.allclose(logits(params, x, 4), full[:, :4], atol=1e-6)


@pytest.mark.parametrize("hidden", [(0,), (-3,), (1.5,), (True,), ("a",), (12, 0), 7])
def test_invalid_hidden_widths_are_refused(hidden):
    with pytest.raises(ValueError, match="hidden"):
        init_params(hidden, seed=0, n_inputs=N_INPUTS)


@pytest.mark.parametrize("n_inputs", [0, -1, 2.5])
def test_invalid_input_width_is_refused(n_inputs):
    with pytest.raises(ValueError, match="n_inputs"):
        init_params((4,), seed=0, n_inputs=n_inputs)


def test_initialisation_scales_are_he_for_hidden_layers_and_inverse_sqrt_for_the_head():
    params = init_params((400, 300), seed=0, n_inputs=200, dtype=np.float64)
    hidden_1, hidden_2, head = (w.std() for w in params.weights)
    assert hidden_1 == pytest.approx(np.sqrt(2 / 200), rel=0.05)
    assert hidden_2 == pytest.approx(np.sqrt(2 / 400), rel=0.05)
    assert head == pytest.approx(np.sqrt(1 / 300), rel=0.05)


def test_initialisation_is_seeded_and_only_a_function_of_its_arguments():
    first = init_params((12,), seed=3, n_inputs=N_INPUTS)
    again = init_params((12,), seed=3, n_inputs=N_INPUTS)
    other = init_params((12,), seed=4, n_inputs=N_INPUTS)
    assert all(np.array_equal(a, b) for a, b in zip(first.arrays(), again.arrays()))
    assert not np.array_equal(first.weights[0], other.weights[0])
    zero = init_params((12,), seed=3, n_inputs=N_INPUTS, zero=True)
    assert not any(a.any() for a in zero.arrays())


def numeric_gradients(params, x, y, eligible, eps=1e-6):
    grads = []
    for array in params.arrays():
        grad = np.zeros_like(array)
        for index in np.ndindex(*array.shape):
            original = array[index]
            array[index] = original + eps
            up = loss_and_gradients(params, x, y, eligible)[0]
            array[index] = original - eps
            down = loss_and_gradients(params, x, y, eligible)[0]
            array[index] = original
            grad[index] = (up - down) / (2 * eps)
        grads.append(grad)
    return grads


@pytest.mark.parametrize("hidden", [(), (5,), (4, 3)])
def test_gradients_match_finite_differences_and_masked_columns_get_none(hidden):
    rng = np.random.default_rng(0)
    params = init_params(hidden, 1, n_inputs=5, n_outputs=7, dtype=np.float64)
    for b in params.biases:  # non-zero biases, so their gradients are exercised too
        b += rng.normal(0, 0.3, b.shape)
    x = rng.normal(size=(9, 5))
    eligible = np.array([1, 2, 4])
    y = rng.integers(0, len(eligible), 9)
    loss, grad_w, grad_b = loss_and_gradients(params, x, y, eligible)
    numeric = numeric_gradients(params, x, y, eligible)
    analytic = [*grad_w, *grad_b]
    assert all(np.allclose(a, n, atol=1e-6) for a, n in zip(analytic, numeric))
    masked = np.setdiff1d(np.arange(7), eligible)
    assert not grad_w[-1][:, masked].any() and not grad_b[-1][masked].any()
    scores = logits(params, x)[:, eligible]
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    assert loss == pytest.approx(-log_probs[np.arange(9), y].mean())


def test_a_future_class_cannot_be_predicted_even_when_its_logit_dominates():
    params = init_params((6,), seed=0, n_inputs=N_INPUTS)
    params.biases[-1][:] = [0, 0, 0, 0, 0, 0, 0, 0, 50.0, 50.0]
    x = np.random.default_rng(0).normal(size=(20, N_INPUTS)).astype(np.float32)
    assert set(predict(logits(params, x))) <= {8, 9}
    assert set(predict(logits(params, x, 4))) <= {0, 1, 2, 3}


# ------------------------------------------------------------------ trainer


def small_task(seed=0):
    x, y = blobs(20, seed)
    keep = y < 4
    return x[keep], y[keep]


def test_trainer_refuses_invalid_arguments():
    x, y = small_task()
    nothing = (np.empty((0, N_INPUTS), np.float32), np.empty(0, np.int64))
    base = {"epochs": 1, "learning_rate": 0.1, "batch_size": 16, "seed": 0}
    eligible = np.arange(4)

    def call(**changes):
        params = init_params((4,), 0, n_inputs=N_INPUTS)
        args = {**base, "eligible_classes": eligible, **changes}
        return fit_task_mlp(
            params, args.pop("x", x), args.pop("y", y), *nothing, **args
        )

    with pytest.raises(ValueError, match="belong to eligible_classes"):
        call(eligible_classes=np.arange(2))
    for bad in (np.array([2, 1]), np.array([1, 1]), np.array([], dtype=int)):
        with pytest.raises(ValueError, match="sorted, unique, and in range"):
            call(eligible_classes=bad)
    with pytest.raises(ValueError, match="sorted, unique, and in range"):
        call(eligible_classes=np.arange(11))
    for rate in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="learning_rate"):
            call(learning_rate=rate)
    with pytest.raises(ValueError, match="positive"):
        call(epochs=0)
    with pytest.raises(ValueError, match="positive"):
        call(batch_size=0)
    with pytest.raises(ValueError, match="one column per model input"):
        call(x=x[:, :3])
    with pytest.raises(ValueError, match="one entry per feature row"):
        call(y=y[:-1])
    with pytest.raises(ValueError, match="non-empty 2D"):
        call(x=x[:0], y=y[:0])


def test_a_divergent_run_raises_instead_of_returning_a_result():
    x, y = small_task()
    params = init_params((8,), 0, n_inputs=N_INPUTS)
    with pytest.raises(TrainingDiverged):
        fit_task_mlp(
            params,
            x * 1e6,
            y,
            x[:0],
            y[:0],
            epochs=3,
            learning_rate=1e12,
            batch_size=16,
            seed=0,
            eligible_classes=np.arange(4),
        )


@pytest.mark.parametrize("policy", ["shuffled", "class_balanced"])
def test_linear_mlp_draws_the_cores_batches_and_follows_the_cores_trainer(policy):
    """Bias-free, zero-initialised ``hidden=()`` is the polynomial head on raw inputs.

    ``fit_task`` and ``fit_task_mlp`` are given the same pool, seed and sampler: they must draw
    the same rows (the per-class accounting is identical) and end at the same weights up to the
    float32 / float64 difference of the two update rules.
    """
    x, y = small_task()
    replay_x, replay_y = x[:6], y[:6]
    options = {
        "epochs": 2,
        "learning_rate": 0.1,
        "batch_size": 16,
        "seed": 5,
        "eligible_classes": np.arange(4),
        "epoch_sampler": epoch_sampler(policy),
    }
    weights = np.zeros((N_INPUTS, N_OUTPUTS), np.float32)
    core_stats, mlp_stats = {}, {}
    fit_task(weights, x, y, replay_x, replay_y, stats=core_stats, **options)
    params = init_params((), 0, n_inputs=N_INPUTS, use_bias=False, zero=True)
    fit_task_mlp(params, x, y, replay_x, replay_y, stats=mlp_stats, **options)
    assert mlp_stats == core_stats
    assert np.allclose(params.weights[0], weights, atol=1e-4)
    assert np.abs(weights).max() > 0.01  # it did learn something


# ------------------------------------------------------------------ replay


def test_memory_capacity_and_insertion_follow_the_core_plan(data):
    _, train_y, _, _ = data
    for requested, held in ((MEMORY, MEMORY), (10_000, PER_CLASS)):
        _, memory = make_task_plan(train_y, 0, requested)
        assert sorted(memory) == list(range(10))
        for class_id, rows in memory.items():
            assert len(rows) == held == len(set(rows))
            assert (train_y[rows] == class_id).all()


def test_replay_rows_of_every_experience_are_exactly_the_stored_memory(
    data, monkeypatch
):
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    seen = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, features, labels, replay_features, replay_labels, **kw):
        seen.append((features, labels, replay_features, replay_labels))
        return real(params, features, labels, replay_features, replay_labels, **kw)

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, seed=0, **CONFIG)
    assert len(seen) == len(TASK_ORDER)
    for task, (features, _labels, replay_x, replay_y) in enumerate(seen):
        assert np.array_equal(features, train_x[tasks[task]])
        rows = stored_indices(memory, 2 * task) if task else np.empty(0, dtype=np.int64)
        assert np.array_equal(replay_x, train_x[rows])
        assert np.array_equal(replay_y, train_y[rows])
        assert set(replay_y) == set(range(2 * task))  # old classes only


def test_replay_accumulates_over_successive_experiences(data):
    record = run(data)
    assert record["replay"] is True
    assert record["replay_examples_by_task"] == [
        0,
        2 * MEMORY,
        4 * MEMORY,
        6 * MEMORY,
        8 * MEMORY,
    ]
    for task, log in enumerate(record["sampling_by_task"]):
        pool = log["pool_sizes_by_class"]
        assert pool[2 * task : 2 * task + 2] == [
            PER_CLASS,
            PER_CLASS,
        ]  # current: all rows
        assert pool[: 2 * task] == [MEMORY] * (2 * task)  # old: the stored memory
        assert pool[2 * task + 2 :] == [0] * (8 - 2 * task)  # future: none
        assert sum(log["samples_drawn_by_class"][2 * task + 2 :]) == 0


def test_empty_memory_is_the_no_replay_ablation(data):
    record = run(data, replay=False)
    assert record["replay"] is False
    assert record["replay_examples_by_task"] == [0] * 5
    for task, log in enumerate(record["sampling_by_task"]):
        assert sum(log["pool_sizes_by_class"][: 2 * task]) == 0
        assert sum(log["samples_drawn_by_class"][: 2 * task]) == 0


def test_memory_larger_than_the_available_examples_stores_what_exists(data):
    record = run(data, memory=10_000)
    assert record["replay_examples_by_task"] == [0] + [
        2 * t * PER_CLASS for t in range(1, 5)
    ]
    # class_balanced gives an old class (40 rows) its equal share of every batch, repeating it
    log = record["sampling_by_task"][-1]
    assert log["pool_sizes_by_class"][0] == PER_CLASS
    assert log["samples_drawn_by_class"][0] > PER_CLASS


def test_sampling_is_reproducible_and_depends_on_the_seed(data):
    assert run(data, seed=3) == run(data, seed=3)
    assert run(data, seed=3) != run(data, seed=4)
    assert run(data, sampling="shuffled") == run(data, sampling="shuffled")
    assert run(data, sampling="shuffled") != run(data, sampling="class_balanced")


def test_policies_account_for_their_updates_as_the_cores_do(data):
    for policy in ("shuffled", "class_balanced"):
        record = run(data, sampling=policy)
        assert record["sampling"] == policy
        for log in record["sampling_by_task"]:
            rows = sum(log["pool_sizes_by_class"])
            assert log["policy"] == policy
            assert log["n_updates"] == CONFIG["epochs"] * -(
                -rows // CONFIG["batch_size"]
            )
            assert log["examples_available"] == CONFIG["epochs"] * rows


# ------------------------------------------------------------------ training protocol


def test_one_synthetic_task_is_learned_above_chance(data):
    train_x, train_y, test_x, test_y = data
    keep, keep_test = train_y < 2, test_y < 2
    params = init_params((12,), 0, n_inputs=N_INPUTS)
    columns = train_y[keep]
    options = {"batch_size": 32, "seed": 0, "eligible_classes": np.arange(2)}
    before = loss_and_gradients(params, train_x[keep], columns, np.arange(2))[0]
    fit_task_mlp(
        params,
        train_x[keep],
        columns,
        train_x[:0],
        train_y[:0],
        epochs=5,
        learning_rate=0.05,
        **options,
    )
    after = loss_and_gradients(params, train_x[keep], columns, np.arange(2))[0]
    assert after < before
    accuracy = np.mean(
        predict(logits(params, test_x[keep_test], 2)) == test_y[keep_test]
    )
    assert accuracy > 0.5


def test_successive_experiences_give_a_well_formed_matrix_and_metrics(data):
    record = run(data)
    matrix = np.array(
        [[np.nan if v is None else v for v in row] for row in record["accuracy_matrix"]]
    )
    n = len(TASK_ORDER)
    assert matrix.shape == (n, n)
    assert np.array_equal(np.isnan(matrix), np.triu(np.ones((n, n)), 1).astype(bool))
    assert ((matrix[~np.isnan(matrix)] >= 0) & (matrix[~np.isnan(matrix)] <= 1)).all()
    for i, row in enumerate(
        record["accuracy_matrix"]
    ):  # JSON form: None above the diagonal
        assert all(v is None for v in row[i + 1 :])
        assert all(isinstance(v, float) for v in row[: i + 1])
    # the three metrics keep the definitions of run_condition
    assert record["final_mean_accuracy"] == pytest.approx(np.mean(matrix[-1]))
    assert record["final_current_accuracy"] == matrix[-1, -1]
    by_task = forgetting(matrix, n - 1)
    assert record["forgetting_by_task"] == pytest.approx(list(by_task))
    assert record["mean_forgetting"] == pytest.approx(np.mean(by_task[:-1]))
    assert record["current_accuracy_by_task"] == [matrix[t, t] for t in range(n)]
    assert record["mean_old_accuracy_by_task"][0] is None


def test_every_matrix_row_is_an_independent_evaluation_of_the_final_weights(
    data, monkeypatch
):
    """Row ``t`` is scored by the weights right after experience ``t``, on classes seen so far."""
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    snapshots = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, *args, **kw):
        out = real(params, *args, **kw)
        snapshots.append(copy.deepcopy(params))
        return out

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    record = run_er_mlp(
        train_x, train_y, test_x, test_y, tasks, memory, seed=0, **CONFIG
    )
    for t, params in enumerate(snapshots):
        scores = logits(params, test_x)[:, : 2 * (t + 1)]  # full forward, then cut
        predicted = scores.argmax(axis=1)
        for j, classes in enumerate(TASK_ORDER[: t + 1]):
            rows = np.isin(test_y, classes)
            assert record["accuracy_matrix"][t][j] == pytest.approx(
                np.mean(predicted[rows] == test_y[rows])
            )


def test_future_class_output_columns_are_never_updated_during_a_run(data, monkeypatch):
    """After experience ``t`` the head columns of classes introduced later are untouched."""
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    snapshots = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, *args, **kw):
        out = real(params, *args, **kw)
        snapshots.append(copy.deepcopy(params))
        return out

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, seed=0, **CONFIG)
    start = init_params(CONFIG["hidden"], 0, n_inputs=N_INPUTS)
    for t, params in enumerate(snapshots):
        future = slice(2 * (t + 1), None)
        assert np.array_equal(
            params.weights[-1][:, future], start.weights[-1][:, future]
        )
        assert not params.biases[-1][future].any()
        assert not np.array_equal(  # the classes in play did move
            params.weights[-1][:, : 2 * (t + 1)], start.weights[-1][:, : 2 * (t + 1)]
        )


def test_training_never_reads_the_evaluation_rows(data, monkeypatch):
    """Hold-out protocol: the fit part trains, the held part only fills the matrix."""
    train_x, train_y, _, _ = data
    fit_x, fit_y, held_x, held_y = holdout_split(train_x, train_y, 0.2)
    marker = held_x + 1000.0  # no evaluation row equals, or resembles, a training row
    tasks, memory = make_task_plan(fit_y, 0, MEMORY)
    pools = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, features, labels, replay_features, replay_labels, **kw):
        pools.append(np.concatenate([features, replay_features]))
        return real(params, features, labels, replay_features, replay_labels, **kw)

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    first = run_er_mlp(fit_x, fit_y, held_x, held_y, tasks, memory, seed=0, **CONFIG)
    n_fit = len(fit_x)
    fit_rows = {row.tobytes() for row in fit_x}
    held_rows = {row.tobytes() for row in held_x}
    assert not fit_rows & held_rows
    for pool in pools:
        assert {row.tobytes() for row in pool} <= fit_rows
    assert all(index < n_fit for task in tasks for index in task)
    assert all(index < n_fit for rows in memory.values() for index in rows)
    pools.clear()
    second = run_er_mlp(fit_x, fit_y, marker, held_y, tasks, memory, seed=0, **CONFIG)
    # different evaluation inputs change the scores, never the training
    assert first["accuracy_matrix"] != second["accuracy_matrix"]
    assert first["sampling_by_task"] == second["sampling_by_task"]


def test_training_inputs_are_independent_of_the_evaluation_arrays(data, monkeypatch):
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    weights = []
    real = er_mlp_module.fit_task_mlp

    def spy(params, *args, **kw):
        out = real(params, *args, **kw)
        weights.append([a.copy() for a in params.arrays()])
        return out

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, seed=0, **CONFIG)
    first, weights[:] = list(weights), []
    run_er_mlp(
        train_x,
        train_y,
        test_x[::-1] * 0 + 7,
        test_y[::-1],
        tasks,
        memory,
        seed=0,
        **CONFIG,
    )
    for a, b in zip(first, weights):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_inputs_and_plan_are_not_modified(data):
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    before = (
        train_x.copy(),
        train_y.copy(),
        test_x.copy(),
        test_y.copy(),
        [t.copy() for t in tasks],
        {c: m.copy() for c, m in memory.items()},
    )
    run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, seed=0, **CONFIG)
    assert np.array_equal(train_x, before[0]) and np.array_equal(train_y, before[1])
    assert np.array_equal(test_x, before[2]) and np.array_equal(test_y, before[3])
    assert all(np.array_equal(a, b) for a, b in zip(tasks, before[4]))
    assert all(np.array_equal(memory[c], before[5][c]) for c in memory)


def test_invalid_run_configuration_is_refused_before_any_training(data):
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)

    def call(**changes):
        args = {"seed": 0, **CONFIG, **changes}
        return run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, **args)

    with pytest.raises(ValueError, match="hidden"):
        call(hidden=(0,))
    with pytest.raises(ValueError, match="learning_rate"):
        call(learning_rate=0.0)
    with pytest.raises(ValueError, match="positive"):
        call(epochs=0)
    with pytest.raises(ValueError, match="unknown sampling policy"):
        call(sampling="random")
    with pytest.raises(ValueError, match="one entry per experience"):
        run_er_mlp(
            train_x, train_y, test_x, test_y, tasks[:3], memory, seed=0, **CONFIG
        )
    with pytest.raises(ValueError, match="same number of columns"):
        run_er_mlp(
            train_x, train_y, test_x[:, :3], test_y, tasks, memory, seed=0, **CONFIG
        )
    with pytest.raises(TypeError):
        run_er_mlp(
            train_x, train_y, test_x, test_y, tasks, memory, seed=0
        )  # no defaults


# ------------------------------------------------------------------ seeds


def test_seeds_reach_the_plan_the_initialisation_and_every_experience(
    data, monkeypatch
):
    train_x, train_y, test_x, test_y = data
    seen = {"fit": [], "init": []}
    real_fit, real_init = er_mlp_module.fit_task_mlp, er_mlp_module.init_params

    def fit_spy(params, *args, **kw):
        seen["fit"].append(kw["seed"])
        return real_fit(params, *args, **kw)

    def init_spy(hidden, seed, **kw):
        seen["init"].append(seed)
        return real_init(hidden, seed, **kw)

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", fit_spy)
    monkeypatch.setattr(er_mlp_module, "init_params", init_spy)
    tasks, memory = make_task_plan(train_y, 7, MEMORY)
    run_er_mlp(train_x, train_y, test_x, test_y, tasks, memory, seed=7, **CONFIG)
    assert seen["init"] == [7]
    assert seen["fit"] == [
        7,
        8,
        9,
        10,
        11,
    ]  # seed + experience, as for the polynomial head


def test_the_initialisation_does_not_depend_on_batching(data, monkeypatch):
    initial = {}
    real = er_mlp_module.fit_task_mlp

    def spy(params, *args, **kw):
        initial.setdefault(kw["epoch_sampler"], copy.deepcopy(params))
        return real(params, *args, **kw)

    monkeypatch.setattr(er_mlp_module, "fit_task_mlp", spy)
    run(data, seed=2, sampling="shuffled")
    run(data, seed=2, sampling="class_balanced")
    shuffled, balanced = (
        initial.values()
    )  # sampler None, and the class-balanced callable
    assert all(
        np.array_equal(a, b) for a, b in zip(shuffled.arrays(), balanced.arrays())
    )


# ------------------------------------------------------------------ experiment integration


def test_record_structure_and_json_compatibility(data):
    import json

    record = run(data)
    expected = {
        "method",
        "api_generation",
        "replay",
        "seed",
        "diagnostics",
        "hidden",
        "learning_rate",
        "n_parameters",
        "spectral_bound_by_task",
        "accuracy_matrix",
        "final_mean_accuracy",
        "final_current_accuracy",
        "forgetting_by_task",
        "sampling",
        "sampling_by_task",
        "replay_examples_by_task",
        "current_accuracy_by_task",
        "mean_old_accuracy_by_task",
        "mean_accuracy_by_task",
        "mean_forgetting",
    }
    assert set(record) == expected
    assert record["method"] == "er_mlp" and record["hidden"] == [12]
    assert record["spectral_bound_by_task"] is None  # no null-space restriction
    assert record["diagnostics"] is False
    json.dumps(record, allow_nan=False)  # serialisable, no NaN


def test_timings_have_the_keys_of_the_polynomial_run_and_are_opt_in(data):
    train_x, train_y, test_x, test_y = data
    tasks, memory = make_task_plan(train_y, 0, MEMORY)
    timings = {}
    with_timings = run_er_mlp(
        train_x,
        train_y,
        test_x,
        test_y,
        tasks,
        memory,
        seed=0,
        timings=timings,
        **CONFIG,
    )
    assert with_timings == run(data)  # timings never enter the record
    assert set(timings) == {
        "training_seconds",
        "evaluation_seconds",
        "diagnostics_seconds",
        "other_seconds",
        "total_seconds",
    }
    assert timings["diagnostics_seconds"] == 0.0
    assert timings["total_seconds"] >= timings["training_seconds"] > 0


def test_summaries_use_the_existing_aggregation(data):
    rows = [run(data, seed=s) for s in (0, 1, 2)]
    summary = mean_std_by_condition(rows, SUMMARY_METRICS, key="method")
    assert list(summary) == ["er_mlp"]
    assert set(summary["er_mlp"]) == set(SUMMARY_METRICS)
    mean = np.mean([r["final_mean_accuracy"] for r in rows])
    assert summary["er_mlp"]["final_mean_accuracy"]["mean"] == pytest.approx(mean)


def test_run_entries_are_valid_schema_2_0_run_entries(data, tmp_path):
    """The run entry of a study is built from the record by the study's own helper.

    A manifest's ``method`` group cannot describe ER-MLP yet (``schema.METHODS`` is closed), so
    this test makes no claim about it: the bundle below carries the ``ordinary`` method group,
    which is the one whose runs hold ``spectral_bound: null``, and only the *runs* are ER-MLP's.
    """
    manifest = valid_manifest("ordinary")
    entries = []
    for role, seed in [("selection", 0), ("selection", 1), ("test", 2), ("test", 3)]:
        timings = {}
        train_x, train_y, test_x, test_y = data
        tasks, memory = make_task_plan(train_y, seed, MEMORY)
        record = run_er_mlp(
            train_x,
            train_y,
            test_x,
            test_y,
            tasks,
            memory,
            seed=seed,
            timings=timings,
            **CONFIG,
        )
        entries.append(_run_entry(role, seed, record, timings["total_seconds"]))
    assert all(tuple(entry) == schema.RUN_KEYS for entry in entries)
    manifest["runs"] = entries
    root = make_bundle(tmp_path, manifest)
    assert validate_bundle(root) == []
    check_bundle(root, check_directory_name=True)


def test_existing_methods_and_the_artifact_schema_are_untouched():
    assert METHODS == ("ordinary", "relaxed")
    assert schema.METHODS == ("ordinary", "relaxed")
    assert schema.SCHEMA_VERSION == "2.0"
    assert schema.RUN_KEYS == (
        "seed",
        "role",
        "accuracy_matrix",
        "spectral_bound",
        "time_s",
    )
