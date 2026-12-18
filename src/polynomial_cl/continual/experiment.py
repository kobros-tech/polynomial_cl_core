# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Matched class-incremental comparison of polynomial feature expansion.

Ten classes arrive in five two-class experiences. A single softmax head with ten outputs is
trained on the current experience plus a fixed per-class replay memory; training and
evaluation only let classes introduced so far compete, so the output weights of future
classes are never trained. Three conditions are compared on the *same* task order, replay
indices, seed, optimiser and number of epochs; they differ only in polynomial degree:

* ``fixed_linear``:   degree 1 throughout (no expansion).
* ``expanding``:      degree 1, 2, then 3 from experience 3 on; new coefficients start at zero.
* ``fixed_capacity``: degree 3 from experience 1 (same final capacity, no gradual growth).
"""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np

from ..metrics import forgetting as forgetting_from_matrix
from ..metrics import mean_std_by_condition
from ..models.multiclass import expand_weights, logits, predict
from ..training.multiclass import (
    cross_entropy,
    fit_task,
)
from .degree_rates import (
    N_DEGREE_GROUPS,
    apply_degree_control,
    as_degree_control,
    as_degree_rates,
    degree_of_feature,
    is_identity_control,
    step_scale_for,
)
from .experiences import (
    CONDITIONS,
    LEGACY_DEGREES,
    LEGACY_SIZES,
    check_degrees,
    check_task_order,
    derive_task_order,
    seen_counts,
)
from .experiences import (
    n_classes as count_classes,
)
from .features import (
    MAX_DEGREE,
    n_polynomial_features,
    scaled_polynomial_features,
)
from .replay import select_memory, stored_indices
from .sampling import DEFAULT_SAMPLING, epoch_sampler
from .strategies import (
    METHODS,
    N_REF_PER_CLASS,
    achieved_spectral_bound,
    check_beta,
    check_method,
    update_restrictions,
)

# The default protocol: ten classes arrive in five two-class experiences, in this order
# (``((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))``). Any other protocol passes its own
# ``task_order`` (see ``experiences``); every function below defaults to this one.
TASK_ORDER = derive_task_order(LEGACY_SIZES)
DEGREES = LEGACY_DEGREES  # the degrees of the default protocol only
SUMMARY_METRICS = ("final_mean_accuracy", "final_current_accuracy", "mean_forgetting")

STRATEGY_METRICS = (
    *SUMMARY_METRICS,
    "mean_old_logit_change",
    "mean_old_flip_fraction",
    "mean_old_takeover_fraction",
    "mean_loss_reduction",
)

# Defaults shared by the command line tool and the notebook.
EPOCHS = 3
LEARNING_RATE = 0.1
BATCH_SIZE = 128
MEMORY_PER_CLASS = 200

# Largest allowed change of any logit when zero coefficients are appended (float32 rounding).
EXPANSION_TOLERANCE = 1e-5


def expansion_tolerance(class_logits):
    """Allowed logit change when zero coefficients are appended.

    Appending zeros is exact in real arithmetic; in float32 the same logits are summed with a
    different matrix shape, so rounding grows with their magnitude (large learning rates give
    large logits). The bound is EXPANSION_TOLERANCE for logits of order 1 and relative above
    that, which still rejects any non-zero new coefficient.
    """
    return EXPANSION_TOLERANCE * max(1.0, float(np.max(np.abs(class_logits))))


class FeatureData(NamedTuple):
    """Degree-``MAX_DEGREE`` design matrices; lower degrees are column prefixes of these."""

    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    n_components: int


def make_feature_data(train_x, train_y, test_x, test_y) -> FeatureData:
    """Compute the polynomial features once; every condition and seed reuses them."""
    return FeatureData(
        scaled_polynomial_features(train_x, MAX_DEGREE),
        np.asarray(train_y),
        scaled_polynomial_features(test_x, MAX_DEGREE),
        np.asarray(test_y),
        np.shape(train_x)[1],
    )


def holdout_split(train_x, train_y, fraction, seed=123):
    """Random split of the training data into (train, validation) arrays.

    Use the validation part, never the test set, to choose hyper-parameters.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    order = np.random.default_rng(seed).permutation(len(train_x))
    cut = len(train_x) - round(fraction * len(train_x))
    fit, held = order[:cut], order[cut:]
    for part, name in ((fit, "training"), (held, "validation")):
        if len(np.unique(train_y[part])) != len(np.unique(train_y)):
            raise ValueError(
                f"the {name} part is missing a class; use more data or another fraction"
            )
    return train_x[fit], train_y[fit], train_x[held], train_y[held]


def make_task_plan(labels, seed, memory_per_class, task_order=TASK_ORDER):
    """Shuffled training indices per experience, and one fixed replay memory per class."""
    if memory_per_class < 1:
        raise ValueError("memory_per_class must be positive")
    rng = np.random.default_rng(seed)
    tasks, memory = [], {}
    for classes in check_task_order(task_order):
        indices = np.flatnonzero(np.isin(labels, classes))
        if len(indices) == 0:
            raise ValueError(f"training data is missing task classes {classes}")
        tasks.append(indices[rng.permutation(len(indices))])
        for class_id in classes:
            memory[class_id] = select_memory(labels, class_id, memory_per_class, rng)
    return tasks, memory


def accuracy_by_task(
    weights, test_x, test_y, n_tasks_seen, by_class=None, task_order=TASK_ORDER
):
    """Accuracy on every experience seen so far (NaN for later ones).

    Predictions are the argmax over the classes introduced so far only. If ``by_class`` (an
    array with one NaN per class) is given, it is filled with the per-class accuracy from the
    same predictions (no extra forward pass); classes not introduced yet stay NaN.
    """
    accuracy = np.full(len(task_order), np.nan)
    n_seen = seen_counts(task_order)[n_tasks_seen - 1]
    for task, classes in enumerate(task_order[:n_tasks_seen]):
        rows = np.flatnonzero(np.isin(test_y, classes))
        predictions = predict(logits(weights, test_x[rows]), n_seen)
        accuracy[task] = np.mean(predictions == test_y[rows])
        if by_class is not None:
            for c in classes:
                of_class = test_y[rows] == c
                by_class[c] = np.mean(predictions[of_class] == c)
    return accuracy


INDICATORS = (
    "train_loss_by_task",  # [loss before, loss after] on this experience's training set (+ replay)
    "l1_update_by_task",  # sum |w_after - w_before| over the coefficients used this experience
    "n_trainable_by_task",  # coefficients that may change (B: rank of sqrt(D) N, x classes)
    # Strategy B variants only. Dimension of the null-space basis that constrains the OLD-class
    # output columns (one shared basis for every column of the relaxed method; per-group bases
    # when ``fit_task`` is given ``null_groups``) and the NEW-class columns. None in
    # experience 1 (nothing to preserve) and for the ordinary method.
    "null_dim_by_task",
    "null_dim_new_class_columns_by_task",
    "old_logit_change_by_task",  # max change of old-class logits on old-class test inputs
    "old_flip_fraction_by_task",  # old-class test inputs whose prediction among old classes changed
    "old_takeover_fraction_by_task",  # old-class test inputs now predicted as a NEW class
    "ref_logit_change_by_task",  # relaxed method: max logit change at the reference inputs
)


def require_diagnostics(run, what="this"):
    """Raise a clear error if ``run`` was made without diagnostics (the default).

    Records written before the ``diagnostics`` key existed are full records.
    """
    if not run.get("diagnostics", True):
        raise ValueError(
            f"{what} needs the diagnostics of a run, but this run was made without "
            "them (diagnostics=False, the default); re-run with diagnostics=True"
        )


def recorded_metrics(runs, metrics):
    """The ``metrics`` every run in ``runs`` actually recorded.

    A run made without diagnostics has no diagnostic metrics (they are absent from its record,
    not ``None``), so for such runs only the ``SUMMARY_METRICS`` among ``metrics`` are
    returned. Summaries use this to stay valid for both kinds of run.
    """
    if all(run.get("diagnostics", True) for run in runs):
        return metrics
    return tuple(dict.fromkeys(m for m in metrics if m in SUMMARY_METRICS))


def _mean_after_first(values):
    """Mean over experiences 2..5 (experience 1 has no old function to preserve)."""
    return float(np.mean([v for v in values[1:] if v is not None]))


def _record_indicators(
    out,
    weights,
    before,
    data,
    count,
    task,
    old_test,
    refs,
    scale,
    null_basis,
    loss_before,
    loss_after,
    step_scale=None,
    null_groups=None,
    n_seen=None,
    old_classes=None,
):
    if n_seen is None:  # the default protocol: two classes per experience
        n_seen, old_classes = 2 * (task + 1), 2 * task
    used = (slice(None, count), slice(None, n_seen))
    out["train_loss_by_task"].append([loss_before, loss_after])
    out["l1_update_by_task"].append(float(np.abs(weights - before)[used].sum()))
    if null_groups is not None:
        root = (
            None if step_scale is None else np.sqrt(np.asarray(step_scale, np.float64))
        )
        trainable = 0
        for columns, basis in null_groups:
            free = basis if root is None else root[:, None] * basis
            rank = int(np.linalg.matrix_rank(free)) if free.size else 0
            trainable += rank * len(range(*columns.indices(n_seen)))
    elif null_basis is not None:
        # The step is sqrt(D) N N^T sqrt(D) g, so the directions that can actually move are the
        # column space of sqrt(D) N (rank), not all columns of N: a zero-rate feature group
        # contributes null-space directions that are multiplied by 0.
        free = null_basis
        if step_scale is not None:
            free = np.sqrt(np.asarray(step_scale, np.float64))[:, None] * null_basis
        effective = int(np.linalg.matrix_rank(free)) if free.size else 0
        trainable = effective * n_seen
    else:
        # coefficient is trainable if neither its update mask nor its rate (row) is zero
        allowed = np.ones((count, n_seen), bool)
        if scale is not None:
            allowed &= scale[used] > 0
        if step_scale is not None:
            allowed &= (np.asarray(step_scale)[:count] > 0)[:, None]
        trainable = int(allowed.sum())
    out["n_trainable_by_task"].append(int(trainable))
    if null_groups is not None:  # separate bases per column group (direct fit_task use)
        old_dim, new_dim = (int(basis.shape[1]) for _, basis in null_groups)
    elif null_basis is not None:  # relaxed method: one basis shared by every column
        old_dim = new_dim = int(null_basis.shape[1])
    else:
        old_dim = new_dim = None
    out["null_dim_by_task"].append(old_dim)
    out["null_dim_new_class_columns_by_task"].append(new_dim)
    if task:
        x = data.test_x[old_test, :count]
        old_before, old_after = (
            logits(before, x, old_classes),
            logits(weights, x, old_classes),
        )
        out["old_logit_change_by_task"].append(
            float(np.max(np.abs(old_after - old_before)))
        )
        flips = predict(old_before) != predict(old_after)
        out["old_flip_fraction_by_task"].append(float(flips.mean()))
        # The flip diagnostic above only lets old classes compete, so it cannot see a new
        # class taking over an old example while the old logits barely move. Here every
        # class seen so far competes, exactly as in the accuracy matrix.
        predicted = predict(logits(weights, x, n_seen))
        out["old_takeover_fraction_by_task"].append(
            float((predicted >= old_classes).mean())
        )
    else:
        out["old_logit_change_by_task"].append(None)
        out["old_flip_fraction_by_task"].append(None)
        out["old_takeover_fraction_by_task"].append(None)
    if refs is None:
        out["ref_logit_change_by_task"].append(None)
    else:
        ref_x = data.train_x[refs, :count]
        change = np.abs(ref_x @ weights[:, :n_seen] - ref_x @ before[:, :n_seen])
        out["ref_logit_change_by_task"].append(float(change.max()))


DEGREE_DIAGNOSTICS = (
    "lr",  # rate applied to the group in this experience (0 = frozen)
    "n_coefficients",  # rows in the group x classes seen so far
    "n_trainable",  # of those, positive rate and update scale (Strategy B: upper bound)
    "mean_gradient_l1",  # mean over updates of the raw gradient L1 (before any scaling)
    "mean_step_l1",  # mean over updates of the applied step L1 (after rates and masks)
    "coef_change_l1",  # sum |w_after - w_before| over the group's seen-class coefficients
    "relative_change",  # ||w_after - w_before||_2 / ||w_after||_2
    "logit_contribution",  # mean |x_g . w_g| over seen-class test inputs, seen classes
    "logit_change",  # mean |x_g . dw_g| over old-class test inputs, old classes (task > 0)
)


def _stat(stats, key, group):
    """Trainer statistic of one group, or None if the trainer did not report it."""
    return stats[key][group] if key in stats else None


def _degree_diagnostics(
    weights,
    before,
    data,
    count,
    task,
    group_index,
    n_active,
    rates,
    scale,
    stats,
    n_seen=None,
    old_classes=None,
):
    """Per-degree-group diagnostics for one experience (None for inactive degree groups)."""
    if n_seen is None:  # the default protocol: two classes per experience
        n_seen, old_classes = 2 * (task + 1), 2 * task
    seen_test = np.flatnonzero(data.test_y < n_seen)
    old_test = np.flatnonzero(data.test_y < old_classes)
    out = {k: [None] * N_DEGREE_GROUPS for k in DEGREE_DIAGNOSTICS}
    for g in range(n_active):
        rows = np.flatnonzero(group_index == g)
        delta = (weights - before)[rows][:, :n_seen].astype(np.float64)
        after = weights[rows][:, :n_seen].astype(np.float64)
        rate = float(rates[g])
        if scale is None:
            trainable = len(rows) * n_seen if rate > 0 else 0
        else:
            trainable = int((scale[rows][:, :n_seen] > 0).sum()) if rate > 0 else 0
        out["lr"][g] = rate
        out["n_coefficients"][g] = len(rows) * n_seen
        out["n_trainable"][g] = int(trainable)
        out["mean_gradient_l1"][g] = _stat(stats, "mean_gradient_l1_by_group", g)
        out["mean_step_l1"][g] = _stat(stats, "mean_step_l1_by_group", g)
        out["coef_change_l1"][g] = float(np.abs(delta).sum())
        out["relative_change"][g] = float(
            np.linalg.norm(delta) / (np.linalg.norm(after) + 1e-12)
        )
        x_seen = data.test_x[seen_test][:, rows].astype(np.float64)
        out["logit_contribution"][g] = float(np.abs(x_seen @ after).mean())
        if task:
            x_old = data.test_x[old_test][:, rows].astype(np.float64)
            out["logit_change"][g] = float(
                np.abs(x_old @ delta[:, :old_classes]).mean()
            )
    return out


def run_condition(
    condition,
    data: FeatureData,
    task_indices,
    memory_indices,
    *,
    seed,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    method="ordinary",
    beta=0.0,
    replay=True,
    n_ref_per_class=N_REF_PER_CLASS,
    feature_power=0.0,
    sampling=DEFAULT_SAMPLING,
    degree_control_factors=None,
    diagnostics=False,
    timings=None,
    task_order=TASK_ORDER,
    degrees=None,
):
    """Run one condition; returns a JSON-serialisable record with the accuracy matrix.

    ``task_order`` is the protocol (``experiences``): the classes of every experience, as
    internal labels. The output width, the accuracy matrix and the class masking follow from
    it. The default is the five two-class experiences. ``degrees`` is the polynomial degree
    active in each experience; omitted, it is the default protocol's table for ``condition``
    and a ``ValueError`` for any other ``task_order``: a schedule is never inferred.

    ``method`` selects the update rule (``METHODS``): ``"ordinary"`` (default, plain
    rate-weighted steps) or ``"relaxed"`` (relaxed null-space steps with relaxation ``beta``
    in [0, 1], default 0; ``beta = 1`` is the ordinary update). ``beta`` belongs to the relaxed
    method; ``method="ordinary"`` rejects a nonzero ``beta``. ``replay`` (default True) is a
    protocol choice, not a method: with ``replay=False`` the stored examples of old classes
    are not added to the training set (the reference inputs of the relaxed method are still
    taken from the stored memory). With ``diagnostics=True`` the record also carries indicators of whether the model
    is learning (loss before/after, size of the update, trainable coefficients) and how much
    the old function moved (change of old-class logits on old-class test inputs).

    ``feature_power`` p > 0 gives every feature its own step size
    ``learning_rate * (max_rms / rms_i) ** p`` (rms of feature i on the experience's training
    set): p = 0 is one shared rate, p = 1 diagonal preconditioning.

    ``degree_control_factors`` (one factor in [0, 1] per degree group, default None = all
    ones) multiplies the per-degree rates: the effective rate of degree d is ``rates[d] *
    factors[d]`` (``degree_rates.diagonal_learning_rates``). A control that changes anything
    (some factor below 1) cannot be combined with ``feature_power > 0`` and raises
    ``ValueError``; an all-ones control is the identity, is treated as no control, and is
    accepted together with ``feature_power``.

    ``diagnostics`` is off by default: a run then does only the work that learning and the
    accuracy matrix need. ``diagnostics=True`` additionally observes the run: the two full
    training-set loss passes, the per-degree-group statistics, the old-class logit, flip and
    take-over indicators and the null-space rank bookkeeping. Observation never feeds back:
    the task plan, replay, sampling, update rule, number of updates and the evaluation after
    every experience are the same either way, so the accuracy matrix, forgetting and sampling
    accounting are bit-for-bit identical.

    The record carries ``"diagnostics": <bool>``. The observation fields
    (``degree_diagnostics``, every entry of ``INDICATORS``, ``mean_old_logit_change``,
    ``mean_old_flip_fraction``, ``mean_old_takeover_fraction`` and ``mean_loss_reduction``)
    are present only when ``diagnostics=True``: a field that was not measured is absent, so
    reading it fails loudly instead of yielding ``None``.

    ``timings`` (an optional dict, filled in place so the returned record stays
    deterministic) receives the wall-clock seconds of this call, measured from just after
    argument validation until the record is complete: ``training_seconds`` (``fit_task``),
    ``evaluation_seconds`` (the accuracy matrix), ``diagnostics_seconds`` (all observation
    work, including the stacked training set when only the loss passes need it and the
    aggregation of the indicators; 0.0 without diagnostics), ``other_seconds`` (everything
    else: allocation, expansion check, update restrictions, forgetting, building the record)
    and their sum ``total_seconds``.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    check_method(method)
    beta = check_beta(beta, method)
    use_replay = bool(replay)
    sampler = epoch_sampler(sampling)
    per_degree = np.ndim(learning_rate) > 0
    if per_degree and feature_power:
        raise ValueError(
            "a per-degree learning-rate vector cannot be combined with feature_power"
        )
    spent = {"training": 0.0, "evaluation": 0.0, "diagnostics": 0.0}
    run_started = time.perf_counter()  # everything below is part of the timed call
    rate_vector = as_degree_rates(learning_rate)
    control = None
    if degree_control_factors is not None:
        control = as_degree_control(degree_control_factors)
        if is_identity_control(control):
            control = None
        elif feature_power:
            raise ValueError(
                "degree-control factors cannot be combined with feature_power"
            )
    if control is not None:
        per_degree = True
    effective_rates = (
        rate_vector if control is None else apply_degree_control(rate_vector, control)
    )
    task_order = check_task_order(task_order)
    n_tasks = len(task_order)
    seen_after = seen_counts(task_order)
    n_cls = count_classes(task_order)
    if degrees is None:
        if task_order != TASK_ORDER:
            raise ValueError(
                "degrees must be given explicitly for a task_order other than the default"
            )
        degrees = DEGREES[condition]
    degrees = check_degrees(degrees, n_tasks)
    if len(task_indices) != n_tasks:
        raise ValueError("task_indices must have one entry per experience")
    weights = np.zeros(
        (n_polynomial_features(data.n_components, degrees[0]), n_cls), np.float32
    )
    matrix = np.full((n_tasks, n_tasks), np.nan)
    class_matrix = np.full(
        (n_tasks, n_cls), np.nan
    )  # accuracy of each class after each experience
    feature_counts, expansion_changes, spectral_bounds = [], [], []
    indicators = {k: [] for k in INDICATORS}
    degree_diag = {k: [] for k in DEGREE_DIAGNOSTICS}
    sampling_log = []
    group_index_full = degree_of_feature(data.n_components, MAX_DEGREE)

    for task, indices in enumerate(task_indices):
        count = n_polynomial_features(data.n_components, degrees[task])
        if count > weights.shape[0]:
            # Expansion invariant: appending zero coefficients must not change any logit.
            probe = data.test_x[:256, :count]
            before = probe[:, : weights.shape[0]] @ weights
            weights = expand_weights(weights, count)
            change = float(np.max(np.abs(probe @ weights - before)))
            if change > expansion_tolerance(before):
                raise RuntimeError(
                    f"zero-initialized expansion changed logits by {change}"
                )
            expansion_changes.append(change)
        feature_counts.append(count)

        old_classes = seen_after[task - 1] if task else 0
        n_seen = seen_after[task]
        if task and use_replay:
            replay = stored_indices(memory_indices, old_classes)
        else:
            replay = np.empty(0, dtype=np.int64)
        # The stacked training set is read only by the feature rescaling and by the
        # diagnostics' loss passes; fit_task takes the current and replay parts separately.
        if diagnostics or feature_power:
            stacking_started = time.perf_counter()
            train_x = np.concatenate(
                [data.train_x[indices, :count], data.train_x[replay, :count]]
            )
            train_y = data.train_y[np.concatenate([indices, replay])].astype(
                np.int64, copy=False
            )
            if not feature_power:  # built only for the diagnostics' loss passes
                spent["diagnostics"] += time.perf_counter() - stacking_started
        feature_scale = None
        if feature_power:
            rms = np.sqrt(np.mean(train_x.astype(np.float64) ** 2, axis=0))
            feature_scale = (
                (rms.max() / np.maximum(rms, 1e-12)) ** feature_power
            ).astype(np.float32)
        group_index = group_index_full[:count]
        n_active = int(group_index.max()) + 1
        base_rate, group_scale = learning_rate, None
        trains = True
        if per_degree:
            if np.any(effective_rates[:n_active] > 0):
                base_rate, group_scale = step_scale_for(effective_rates, group_index)
            elif control is not None:
                # Degree control zeroes every currently active group: a valid no-op
                # experience. Later experiences that activate a group with a positive
                # effective rate train normally.
                trains = False
                base_rate = 1.0
                group_scale = np.zeros(count, np.float32)
            else:
                # Keep the existing contract: raises when no active group has a positive rate.
                base_rate, group_scale = step_scale_for(effective_rates, group_index)
        step_scale = feature_scale
        if group_scale is not None:
            step_scale = (
                group_scale if feature_scale is None else feature_scale * group_scale
            )
        restrictions = update_restrictions(
            method,
            old_classes=old_classes,
            count=count,
            task=task,
            train_x=data.train_x,
            memory_indices=memory_indices,
            n_ref_per_class=n_ref_per_class,
            step_scale=step_scale,
            base_rate=base_rate,
        )
        scale, null_basis, refs, null_groups = restrictions
        if method == "relaxed":
            spectral_bounds.append(
                achieved_spectral_bound(
                    restrictions,
                    train_x=data.train_x,
                    count=count,
                    base_rate=base_rate,
                    step_scale=step_scale,
                )
            )
        if diagnostics:
            mark = time.perf_counter()
            old_test = np.flatnonzero(data.test_y < old_classes)
            before = weights.copy()
            loss_before = cross_entropy(weights, train_x, train_y, n_seen)
            spent["diagnostics"] += time.perf_counter() - mark
        fit_stats = {}
        mark = time.perf_counter()
        if trains:
            weights = fit_task(
                weights,
                data.train_x[indices, :count],
                data.train_y[indices].astype(np.int64, copy=False),
                data.train_x[replay, :count],
                data.train_y[replay].astype(np.int64, copy=False),
                epochs=epochs,
                learning_rate=base_rate,
                batch_size=batch_size,
                seed=seed + task,
                eligible_classes=np.arange(n_seen),
                update_scale=scale,
                null_basis=null_basis,
                null_groups=null_groups,
                beta=beta,
                feature_scale=feature_scale,
                group_scale=group_scale,
                group_index=group_index if diagnostics else None,
                epoch_sampler=sampler,
                stats=fit_stats,
            )
        spent["training"] += time.perf_counter() - mark
        if diagnostics:
            mark = time.perf_counter()
            effective = (
                effective_rates
                if per_degree
                else np.full(N_DEGREE_GROUPS, float(learning_rate))
            )
            if feature_scale is not None:  # report the mean step size of each group
                sums = np.bincount(group_index, feature_scale, N_DEGREE_GROUPS)
                sizes = np.maximum(
                    np.bincount(group_index, minlength=N_DEGREE_GROUPS), 1
                )
                effective = effective * sums / sizes
            diag = _degree_diagnostics(
                weights,
                before,
                data,
                count,
                task,
                group_index,
                n_active,
                effective,
                scale,
                fit_stats,
                n_seen=n_seen,
                old_classes=old_classes,
            )
            for key in DEGREE_DIAGNOSTICS:
                degree_diag[key].append(diag[key])
            spent["diagnostics"] += time.perf_counter() - mark
        sampling_log.append(
            {"policy": sampling}
            | {
                k: fit_stats.get(k)
                for k in (
                    "pool_sizes_by_class",
                    "samples_drawn_by_class",
                    "n_updates",
                    "examples_processed",
                    "examples_available",
                    "mean_batch_composition",
                )
            }
        )
        if diagnostics:
            mark = time.perf_counter()
            _record_indicators(
                indicators,
                weights,
                before,
                data,
                count,
                task,
                old_test,
                refs,
                scale,
                null_basis,
                loss_before,
                cross_entropy(weights, train_x, train_y, n_seen),
                step_scale=step_scale,
                null_groups=null_groups,
                n_seen=n_seen,
                old_classes=old_classes,
            )
            spent["diagnostics"] += time.perf_counter() - mark
        mark = time.perf_counter()
        matrix[task, : task + 1] = accuracy_by_task(
            weights,
            data.test_x[:, :count],
            data.test_y,
            task + 1,
            by_class=class_matrix[task],
            task_order=task_order,
        )[: task + 1]
        spent["evaluation"] += time.perf_counter() - mark

    # Forgetting of an experience: best accuracy it ever had minus its final accuracy
    # (shared definition from polynomial_cl.metrics; the lower triangle has no NaN).
    forgetting = [float(v) for v in forgetting_from_matrix(matrix, n_tasks - 1)]
    observed_degree, observed = {}, {}
    if diagnostics:
        mark = time.perf_counter()
        observed_degree = {"degree_diagnostics": degree_diag}
        observed = {
            **indicators,
            "mean_old_logit_change": _mean_after_first(
                indicators["old_logit_change_by_task"]
            ),
            "mean_old_flip_fraction": _mean_after_first(
                indicators["old_flip_fraction_by_task"]
            ),
            "mean_old_takeover_fraction": _mean_after_first(
                indicators["old_takeover_fraction_by_task"]
            ),
            "mean_loss_reduction": float(
                np.mean([b - a for b, a in indicators["train_loss_by_task"]])
            ),
        }
        spent["diagnostics"] += time.perf_counter() - mark
    record = {
        "condition": condition,
        "api_generation": "current",
        "method": method,
        "beta": beta if method == "relaxed" else None,
        "replay": use_replay,
        "seed": seed,
        "diagnostics": bool(diagnostics),
        "active_degree_by_task": list(degrees),
        "feature_count_by_task": feature_counts,
        # ||A N||_2 of the null basis used at each experience (relaxed only; 0.0 where there is
        # no restriction, i.e. the first experience); None for the ordinary method.
        "spectral_bound_by_task": spectral_bounds if method == "relaxed" else None,
        "expansion_max_logit_changes": expansion_changes,
        "accuracy_matrix": [
            [float(v) if np.isfinite(v) else None for v in row] for row in matrix
        ],
        "accuracy_by_class_matrix": [
            [float(v) if np.isfinite(v) else None for v in row] for row in class_matrix
        ],
        "final_mean_accuracy": float(np.nanmean(matrix[-1])),
        "final_current_accuracy": float(matrix[-1, -1]),
        "forgetting_by_task": forgetting,
        "learning_rate": [float(v) for v in rate_vector]
        if per_degree
        else float(learning_rate),
        "degree_learning_rates": [float(v) for v in rate_vector],
        "degree_control_factors": [
            float(v) for v in (np.ones(N_DEGREE_GROUPS) if control is None else control)
        ],
        "effective_degree_learning_rates": [float(v) for v in effective_rates],
        "per_degree_rates": bool(per_degree),
        "sampling": sampling,
        "sampling_by_task": sampling_log,
        **observed_degree,
        "current_accuracy_by_task": [float(matrix[t, t]) for t in range(n_tasks)],
        "mean_old_accuracy_by_task": [None]
        + [float(np.mean(matrix[t, :t])) for t in range(1, n_tasks)],
        "mean_accuracy_by_task": [
            float(np.mean(matrix[t, : t + 1])) for t in range(n_tasks)
        ],
        # The last experience has no later evaluation, so it is excluded from the mean.
        "mean_forgetting": float(np.mean(forgetting[:-1])),
        **observed,
    }
    if timings is not None:  # last, so the whole call is inside the total
        total = time.perf_counter() - run_started
        timings.update(
            training_seconds=spent["training"],
            evaluation_seconds=spent["evaluation"],
            diagnostics_seconds=spent["diagnostics"],
            other_seconds=total - sum(spent.values()),
            total_seconds=total,
        )
    return record


def summarize_runs(runs):
    """Mean and sample standard deviation over seeds, per condition."""
    return mean_std_by_condition(runs, SUMMARY_METRICS)


def run_comparison(
    data: FeatureData,
    seeds,
    *,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    memory_per_class=MEMORY_PER_CLASS,
    feature_power=0.0,
    sampling=DEFAULT_SAMPLING,
    diagnostics=False,
):
    """Run all three conditions for every seed; within a seed they share task order and replay.

    ``data`` comes from ``make_feature_data`` (computed once, reusable across calls).
    ``diagnostics`` is passed to every ``run_condition`` (off by default); the summary covers
    accuracy and forgetting either way.
    """
    if not len(seeds):
        raise ValueError("at least one seed is required")
    runs = []
    for seed in seeds:
        tasks, memory = make_task_plan(data.train_y, seed, memory_per_class)
        for condition in CONDITIONS:
            runs.append(
                run_condition(
                    condition,
                    data,
                    tasks,
                    memory,
                    seed=seed,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    feature_power=feature_power,
                    sampling=sampling,
                    diagnostics=diagnostics,
                )
            )
    return {"runs": runs, "summary": summarize_runs(runs)}


def run_strategy_comparison(
    data: FeatureData,
    seeds,
    *,
    methods=METHODS,
    beta=0.0,
    replay=True,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    memory_per_class=MEMORY_PER_CLASS,
    n_ref_per_class=N_REF_PER_CLASS,
    feature_power=0.0,
    sampling=DEFAULT_SAMPLING,
    diagnostics=False,
):
    """Compare update methods on the ``expanding`` schedule; same task order and replay per seed.

    ``beta`` applies to the relaxed method only (the ordinary method runs with its own default);
    ``replay`` is the protocol option of ``run_condition``.

    ``diagnostics`` is passed to every ``run_condition`` (off by default). The summary adds the
    diagnostic metrics of ``STRATEGY_METRICS`` only when the runs recorded them.
    """
    if not len(seeds):
        raise ValueError("at least one seed is required")
    runs = []
    for seed in seeds:
        tasks, memory = make_task_plan(data.train_y, seed, memory_per_class)
        for method in methods:
            runs.append(
                run_condition(
                    "expanding",
                    data,
                    tasks,
                    memory,
                    seed=seed,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    method=method,
                    beta=beta if method == "relaxed" else 0.0,
                    replay=replay,
                    n_ref_per_class=n_ref_per_class,
                    feature_power=feature_power,
                    sampling=sampling,
                    diagnostics=diagnostics,
                )
            )
    return {
        "runs": runs,
        "summary": mean_std_by_condition(
            runs, recorded_metrics(runs, STRATEGY_METRICS), key="method"
        ),
    }


def run_joint_reference(
    data: FeatureData,
    *,
    degree=MAX_DEGREE,
    seed=0,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    n_classes=10,
):
    """Conventional shuffled joint training on all classes (not a continual-learning run).

    One softmax head sees every training example of every class at once, with the same
    features, optimiser, rate and batch size as the continual runs; ``epochs`` here counts
    passes over the *whole* training set. Accuracy is argmax over all ten classes on the
    independent test set. There is no sequence of experiences, so no forgetting is reported.
    """
    if not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"degree must be between 1 and {MAX_DEGREE}")
    count = n_polynomial_features(data.n_components, degree)
    weights = np.zeros((count, n_classes), np.float32)
    labels = data.train_y.astype(np.int64, copy=False)
    empty = np.empty((0, count), np.float32)
    loss_before = cross_entropy(weights, data.train_x[:, :count], labels, n_classes)
    fit_task(
        weights,
        data.train_x[:, :count],
        labels,
        empty,
        np.empty(0, np.int64),
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        seed=seed,
    )
    predictions = predict(logits(weights, data.test_x[:, :count]))
    per_class = [
        float(np.mean(predictions[data.test_y == c] == c)) for c in range(n_classes)
    ]
    return {
        "degree": degree,
        "seed": seed,
        "epochs": epochs,
        "learning_rate": float(learning_rate),
        "n_features": count,
        "test_accuracy": float(np.mean(predictions == data.test_y)),
        "per_class_accuracy": per_class,
        "train_loss": [
            loss_before,
            cross_entropy(weights, data.train_x[:, :count], labels, n_classes),
        ],
    }


def run_joint_comparison(
    data: FeatureData, degrees, epochs_list, seeds, learning_rate=LEARNING_RATE
):
    """``run_joint_reference`` over degrees x epochs x seeds, summarised over the seeds.

    A reference condition, not a continual-learning strategy: no forgetting is computed.
    """
    rows = []
    for degree in degrees:
        for epochs in epochs_list:
            runs = [
                run_joint_reference(
                    data,
                    degree=degree,
                    seed=s,
                    epochs=epochs,
                    learning_rate=learning_rate,
                )
                for s in seeds
            ]
            accs = [r["test_accuracy"] for r in runs]
            rows.append(
                {
                    "degree": degree,
                    "epochs": epochs,
                    "learning_rate": float(learning_rate),
                    "n_features": runs[0]["n_features"],
                    "seeds": list(seeds),
                    "test_accuracy_by_seed": accs,
                    "test_accuracy_mean": float(np.mean(accs)),
                    "test_accuracy_std": float(np.std(accs, ddof=1))
                    if len(accs) > 1
                    else None,
                    "per_class_accuracy_mean": [
                        float(v)
                        for v in np.mean(
                            [r["per_class_accuracy"] for r in runs], axis=0
                        )
                    ],
                }
            )
    return rows


# ---------------------------------------------------------------- reporting helpers
def summary_rows(result, key="condition", metric_names=None):
    """Table rows (mean +/- std over seeds) from the ``summary`` of a comparison result."""
    rows = []
    for name, stats in result["summary"].items():
        chosen = metric_names or tuple(stats)
        rows.append(
            {
                key: name,
                **{
                    m: f"{stats[m]['mean']:.3f}+/-{stats[m]['std']:.3f}" for m in chosen
                },
            }
        )
    return rows


def old_class_rows(run):
    """Per experience (from the 2nd on): how training affected the old classes' test inputs."""
    require_diagnostics(run, "old_class_rows")
    return [
        {
            "after_experience": t + 1,
            "taken_by_new_class": f"{run['old_takeover_fraction_by_task'][t]:.3f}",
            "flipped_among_old": f"{run['old_flip_fraction_by_task'][t]:.3f}",
            "max_old_logit_change": f"{run['old_logit_change_by_task'][t]:.2f}",
        }
        for t in range(1, len(run["accuracy_matrix"]))
    ]


def _dash(value):
    return "-" if value is None else value


def strategy_diagnostic_rows(run):
    """Per experience: loss, trainable coefficients and relaxed-method null-space sizes of one run (relaxed method).

    ``null_dim`` is the dimension of the allowed update space for the old-class columns and
    ``null_dim_new`` for the new-class columns (``-`` where the method has no null-space constraint).
    """
    require_diagnostics(run, "strategy_diagnostic_rows")
    return [
        {
            "experience": t + 1,
            "loss_before": f"{before:.2f}",
            "loss_after": f"{after:.2f}",
            "n_trainable": run["n_trainable_by_task"][t],
            "null_dim": _dash(run["null_dim_by_task"][t]),
            "null_dim_new": _dash(run["null_dim_new_class_columns_by_task"][t]),
            "l1_update": f"{run['l1_update_by_task'][t]:.2f}",
        }
        for t, (before, after) in enumerate(run["train_loss_by_task"])
    ]


def sampling_rows(sampling):
    """Examples processed and repetition per sampling policy and method (mean over seeds).

    ``sampling`` is the output of ``run_sampling_comparison``. ``draws_per_example`` is, for
    the last experience, how often each stored example of the least- and most-drawn class was
    used (1 per epoch for ``shuffled``); classes with an empty pool are ignored.
    """
    rows = []
    for policy, result in sampling.items():
        for method in result["summary"]:
            runs = [r for r in result["runs"] if r["method"] == method]
            last = [r["sampling_by_task"][-1] for r in runs]
            per_example = []
            for log in last:
                pool = np.array(log["pool_sizes_by_class"], dtype=float)
                drawn = np.array(log["samples_drawn_by_class"], dtype=float)
                per_example.append(drawn[pool > 0] / pool[pool > 0])
            rows.append(
                {
                    "sampling": policy,
                    "method": method,
                    "examples_processed": int(
                        np.mean(
                            [
                                sum(
                                    t["examples_processed"]
                                    for t in r["sampling_by_task"]
                                )
                                for r in runs
                            ]
                        )
                    ),
                    "examples_available": int(
                        np.mean(
                            [
                                sum(
                                    t["examples_available"]
                                    for t in r["sampling_by_task"]
                                )
                                for r in runs
                            ]
                        )
                    ),
                    "updates": int(
                        np.mean(
                            [
                                sum(t["n_updates"] for t in r["sampling_by_task"])
                                for r in runs
                            ]
                        )
                    ),
                    "draws_per_example_min": f"{np.mean([v.min() for v in per_example]):.2f}",
                    "draws_per_example_max": f"{np.mean([v.max() for v in per_example]):.2f}",
                }
            )
    return rows


def per_seed_rows(runs_by_label, key="method"):
    """One row per (label, seed): final mean accuracy, newest-experience accuracy, forgetting."""
    return [
        {
            key: label,
            "seed": run["seed"],
            "final_mean_accuracy": f"{run['final_mean_accuracy']:.3f}",
            "final_current_accuracy": f"{run['final_current_accuracy']:.3f}",
            "mean_forgetting": f"{run['mean_forgetting']:.3f}",
        }
        for label, runs in runs_by_label.items()
        for run in runs
    ]
