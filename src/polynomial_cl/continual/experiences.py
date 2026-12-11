# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The structure of a class-incremental protocol: which classes arrive in which experience.

A protocol is one object, ``task_order``: a tuple with one tuple of class ids per experience.
Everything else follows from it: the number of classes (the output width), the classes seen
after each experience (the width of the softmax that competes), the classes that are old at each
experience and the size of the accuracy matrix.

**Invariant.** The class ids are *internal labels*: experience ``t`` holds the consecutive ids
that follow those of experience ``t - 1``, starting at 0. A model's output columns, the class
masking (``eligible_classes = arange(n_seen)``), ``replay.stored_indices(memory, n_old)`` and
``models.multiclass.predict(logits, n_seen)`` all rely on exactly this, and no other code
re-derives it. Datasets whose original labels come in another order are relabelled once, in the
data layer (``study.protocol``); a ``task_order`` is therefore never written by hand for such a
dataset, it is derived from the experience sizes with ``derive_task_order``.

The default protocol is the original Split MNIST one (five experiences of two classes). Its
tables live here so that code with no dataset in mind keeps working unchanged; they are the
*only* source of default degrees. ``legacy_degrees`` refuses any other structure: a degree
schedule for another protocol is always an explicit choice (``check_degrees``), never inferred.
"""

from __future__ import annotations

from .features import MAX_DEGREE

LEGACY_SIZES = (2, 2, 2, 2, 2)
CONDITIONS = ("fixed_linear", "expanding", "fixed_capacity")
LEGACY_DEGREES = {
    "fixed_linear": (1, 1, 1, 1, 1),
    "expanding": (1, 2, 3, 3, 3),
    "fixed_capacity": (MAX_DEGREE,) * 5,
}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def derive_task_order(sizes):
    """Consecutive internal class ids grouped by ``sizes`` (classes per experience)."""
    try:
        sizes = tuple(sizes)
    except TypeError:
        raise ValueError(
            "experience sizes must be a sequence of positive integers"
        ) from None
    if not sizes or not all(_is_int(s) and s >= 1 for s in sizes):
        raise ValueError(
            "experience sizes must be a non-empty sequence of positive integers"
        )
    order, start = [], 0
    for size in sizes:
        order.append(tuple(range(start, start + size)))
        start += size
    return tuple(order)


def check_task_order(task_order):
    """The ``task_order`` as a tuple of tuples, or ``ValueError`` if it breaks the invariant."""
    try:
        order = tuple(tuple(classes) for classes in task_order)
    except TypeError:
        raise ValueError(
            "task_order must be a sequence of class-id sequences"
        ) from None
    if not order or any(len(classes) == 0 for classes in order):
        raise ValueError("task_order needs at least one experience, each with a class")
    flat = [c for classes in order for c in classes]
    if not all(_is_int(c) for c in flat):
        raise ValueError("task_order must contain integer class ids")
    if flat != list(range(len(flat))):
        raise ValueError(
            "task_order must hold each class id 0..n-1 exactly once, in order of introduction"
        )
    return order


def seen_counts(task_order):
    """Number of classes seen after each experience (the softmax width at that point)."""
    counts, total = [], 0
    for classes in check_task_order(task_order):
        total += len(classes)
        counts.append(total)
    return tuple(counts)


def n_classes(task_order):
    """Total number of classes: the width of the output layer."""
    return seen_counts(task_order)[-1]


def legacy_degrees(condition):
    """The degrees of the original five-experience protocol; ``ValueError`` for an unknown one.

    This is the only inferred schedule there is: it exists for ``LEGACY_SIZES`` alone.
    """
    if condition not in LEGACY_DEGREES:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")
    return LEGACY_DEGREES[condition]


def check_degrees(degrees, n_experiences):
    """Validate an explicit degree schedule for the polynomial head.

    These are constraints of the polynomial head, not of the protocol: features exist for
    degrees ``0..MAX_DEGREE`` and the head grows by zero-padding, so a schedule can never
    shrink. ER-MLP ignores degrees altogether.
    """
    try:
        degrees = tuple(degrees)
    except TypeError:
        raise ValueError("degrees must be a sequence of integers") from None
    if len(degrees) != n_experiences:
        raise ValueError(
            f"degrees needs one entry per experience ({n_experiences}), got {len(degrees)}"
        )
    if not all(_is_int(d) and 0 <= d <= MAX_DEGREE for d in degrees):
        raise ValueError(f"every degree must be an integer in 0..{MAX_DEGREE}")
    if any(b < a for a, b in zip(degrees, degrees[1:])):
        raise ValueError(
            "degrees must not decrease: the polynomial head grows by zero-padding and cannot shrink"
        )
    return degrees


def pool_class_counts(task_order, replay=True):
    """Classes that have examples in the training pool of each experience.

    With replay the pool holds every class seen so far, without it only the current ones.
    """
    order = check_task_order(task_order)
    if replay:
        return seen_counts(order)
    return tuple(len(classes) for classes in order)


def check_balanced_batch_size(batch_size, task_order, replay=True):
    """``class_balanced`` gives every class in the pool ``batch_size // classes`` slots.

    Below one slot per class, classes are silently left out of batches. The sampler itself
    keeps that behaviour (tests rely on tiny batches), so protocols that must not drop classes
    call this guard first. ``shuffled`` sampling has no such requirement.
    """
    widest = max(pool_class_counts(task_order, replay))
    if batch_size < widest:
        raise ValueError(
            f"class_balanced sampling needs batch_size >= {widest} (the most classes in one "
            f"experience's training pool), got {batch_size}"
        )
