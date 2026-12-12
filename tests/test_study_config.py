# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT
"""Study configurations: schema, validation by the shared rules, expansion, shipped studies."""

import json
from pathlib import Path

import pytest
import stable_cl
from study_support import fresh, tiny_config

from polynomial_cl.continual.degree_control import (
    BASELINES,
    EXAMPLE_VECTORS,
    FACTORS,
    SAMPLING,
    individual_candidates,
)
from polynomial_cl.continual.degree_study import SHARED_RATE_GRID
from polynomial_cl.continual.experiment import BATCH_SIZE, EPOCHS, MEMORY_PER_CLASS
from polynomial_cl.continual.strategies import METHODS
from polynomial_cl.data.mnist import FILES
from polynomial_cl.study import ConfigError, load_config, parse_config
from polynomial_cl.study import config as config_module

CONFIGS = Path(__file__).parents[1] / "configs"
SUMS = dict.fromkeys(FILES.values(), "ab" * 32)


@pytest.fixture
def raw():
    return fresh(tiny_config(SUMS))


def rejected(raw, *needles):
    with pytest.raises(ConfigError) as caught:
        parse_config(raw)
    for needle in needles:
        assert needle in str(caught.value), str(caught.value)


# ------------------------------------------------------------------ expansion


def test_a_valid_study_expands_to_the_product_of_methods_candidates_and_controls(raw):
    config = parse_config(raw)
    assert len(config.cells) == 2 * 2 * 2
    assert config.runs_per_cell == 3
    assert len(set(config.cell_ids)) == len(config.cells)
    assert config.cell_ids == parse_config(fresh(raw)).cell_ids  # deterministic


def test_cells_carry_the_recorded_beta_rates_and_control(raw):
    config = parse_config(raw)
    ordinary = config.cell("ordinary-lr0.1-c1_1_1_1")
    assert (ordinary.method, ordinary.beta) == ("ordinary", 0.0)
    assert ordinary.base_rates == (0.1,) * 4
    assert ordinary.control == (1.0,) * 4
    relaxed = config.cell("relaxed-b0-lr1-c1_0.5_1_1")
    assert (relaxed.method, relaxed.beta) == ("relaxed", 0.0)
    assert relaxed.base_rates == (1.0,) * 4
    assert relaxed.control == (1.0, 0.5, 1.0, 1.0)


def test_the_all_ones_control_is_an_ordinary_candidate(raw):
    config = parse_config(raw)
    ones = [c for c in config.cells if c.control == (1.0, 1.0, 1.0, 1.0)]
    assert len(ones) == len(config.cells) // 2
    assert all(c.id.endswith("-c1_1_1_1") for c in ones)


def test_every_method_gets_the_same_candidates_and_seeds(raw):
    config = parse_config(raw)
    per_method = {}
    for cell in config.cells:
        per_method.setdefault((cell.method, cell.beta), []).append(
            (cell.base_rates, cell.control)
        )
    first, second = per_method.values()
    assert first == second


def test_unknown_cells_are_rejected(raw):
    with pytest.raises(ConfigError, match="unknown cell"):
        parse_config(raw).cell("ordinary-lr7-c1_1_1_1")


def test_beta_values_make_separate_cells(raw):
    raw["methods"] = [
        {"name": "relaxed", "beta": 0.0},
        {"name": "relaxed", "beta": 0.5},
    ]
    ids = parse_config(raw).cell_ids
    assert any("relaxed-b0-" in i for i in ids) and any(
        "relaxed-b0.5-" in i for i in ids
    )


def test_per_method_rates_give_each_method_one_vector(raw):
    raw["rates"] = {
        "kind": "per_method",
        "vectors": {"ordinary": [3, 3, 3, 3], "relaxed": [3, 3, 0.75, 3]},
    }
    config = parse_config(raw)
    assert len(config.cells) == 2 * 2
    relaxed = [c for c in config.cells if c.method == "relaxed"]
    assert {c.base_rates for c in relaxed} == {(3.0, 3.0, 0.75, 3.0)}


# ------------------------------------------------------------------ top level


@pytest.mark.parametrize("value", ["2.0", "1.1", 1.0, None])
def test_config_version(raw, value):
    raw["config_version"] = value
    rejected(raw, "config_version")


@pytest.mark.parametrize("name", ["", "Has-Caps", "-leading", "with space", "a_b", 5])
def test_study_name(raw, name):
    raw["name"] = name
    rejected(raw, "name")


@pytest.mark.parametrize("key", list(tiny_config(SUMS)))
def test_every_top_level_key_is_required(raw, key):
    del raw[key]
    rejected(raw, f"missing key '{key}'")


def test_unknown_keys_are_rejected_at_every_level(raw):
    for path in (
        [],
        ["protocol"],
        ["dataset"],
        ["seeds"],
        ["training"],
        ["replay"],
        ["methods", 0],
    ):
        broken = fresh(raw)
        target = broken
        for step in path:
            target = target[step]
        target["extra"] = 1
        rejected(broken, "unexpected key 'extra'")


# ------------------------------------------------------------------ methods


@pytest.mark.parametrize(
    "name",
    [
        "strategy_b",
        "strategy_b_new",
        "frozen_old",
        "small_old_lr",
        "ordinary_no_replay",
    ],
)
def test_earlier_strategy_names_are_not_methods(raw, name):
    raw["methods"] = [{"name": name}]
    rejected(raw, "methods[0]")


def test_methods_are_the_current_ones_only():
    assert METHODS == ("ordinary", "relaxed")


@pytest.mark.parametrize("beta", [-0.1, 1.1, True, False, "0", None, float("nan")])
def test_beta_must_be_a_number_in_the_unit_interval(raw, beta):
    raw["methods"] = [{"name": "relaxed", "beta": beta}]
    rejected(raw, "methods[0]")


@pytest.mark.parametrize("beta", [0, 0.5, 1, 1.0])
def test_beta_boundaries_are_valid(raw, beta):
    raw["methods"] = [{"name": "relaxed", "beta": beta}]
    assert parse_config(raw).methods == (("relaxed", float(beta)),)


def test_ordinary_has_no_beta_and_relaxed_needs_one(raw):
    raw["methods"] = [{"name": "ordinary", "beta": 0.0}]
    rejected(raw, "no beta")
    raw["methods"] = [{"name": "relaxed"}]
    rejected(raw, "needs a beta")


def test_methods_must_be_unique_and_non_empty(raw):
    raw["methods"] = [{"name": "ordinary"}, {"name": "ordinary"}]
    rejected(raw, "duplicate method")
    raw["methods"] = []
    rejected(raw, "methods")


# ------------------------------------------------------------------ seeds


@pytest.mark.parametrize(
    ("seeds", "needle"),
    [
        ({"selection": [0, 1], "test": [1, 2]}, "disjoint"),
        ({"selection": [0, 0], "test": [1]}, "seeds"),
        ({"selection": [], "test": [1]}, "seeds"),
        ({"selection": [0], "test": []}, "seeds"),
        ({"selection": [-1], "test": [1]}, "seeds.selection"),
        ({"selection": [0.0], "test": [1]}, "seeds.selection"),
        ({"selection": [True], "test": [1]}, "seeds.selection"),
        ({"selection": [0], "test": ["1"]}, "seeds.test"),
        ({"selection": 0, "test": [1]}, "seeds.selection"),
    ],
)
def test_seed_lists(raw, seeds, needle):
    raw["seeds"] = seeds
    rejected(raw, needle)


# ------------------------------------------------------------------ rates and controls


@pytest.mark.parametrize(
    "values",
    [[], [1.0, 1.0], [2.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [True, 2.0], [1.0, "2"], 1.0],
)
def test_grid_must_be_positive_finite_and_strictly_increasing(raw, values):
    raw["rates"] = {"kind": "grid", "values": values}
    rejected(raw, "rates.values")


def test_rate_kind(raw):
    raw["rates"] = {"kind": "random", "values": [1.0]}
    rejected(raw, "rates")


@pytest.mark.parametrize(
    "vectors",
    [
        {"ordinary": [3, 3, 3, 3]},
        {"ordinary": [3, 3, 3, 3], "relaxed": [3, 3, 3, 3], "extra": [1, 1, 1, 1]},
        {"ordinary": [0, 0, 0, 0], "relaxed": [3, 3, 3, 3]},
        {"ordinary": [3, 3, 3, -1], "relaxed": [3, 3, 3, 3]},
        {"ordinary": [3, 3, 3], "relaxed": [3, 3, 3, 3]},
        {"ordinary": [3, 3, 3, True], "relaxed": [3, 3, 3, 3]},
        {"ordinary": [3, 3, 3, "3"], "relaxed": [3, 3, 3, 3]},
    ],
)
def test_per_method_vectors_follow_the_shared_rules(raw, vectors):
    raw["rates"] = {"kind": "per_method", "vectors": vectors}
    rejected(raw, "rates.vectors")


@pytest.mark.parametrize(
    "control",
    [
        [1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1.5],
        [1, 1, 1, -0.1],
        [1, 1, 1, True],
        [1, 1, 1, None],
        [1, 1, 1, "1"],
        [1, 1, 1, float("nan")],
        1,
    ],
)
def test_controls_follow_the_shared_rules(raw, control):
    raw["controls"] = [control]
    rejected(raw, "controls[0]")


def test_zero_and_one_controls_are_valid_and_the_all_ones_control_is_not_special(raw):
    raw["controls"] = [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 1]]
    assert len(parse_config(raw).cells) == 2 * 2 * 3


def test_controls_must_be_unique_and_non_empty(raw):
    raw["controls"] = [[1, 1, 1, 1], [1.0, 1.0, 1.0, 1.0]]
    rejected(raw, "duplicate control")
    raw["controls"] = []
    rejected(raw, "controls")


def test_rates_and_controls_are_judged_by_stable_not_by_a_copy(raw, monkeypatch):
    seen = []

    def refuse(*args, **kwargs):
        seen.append(args)
        raise ValueError("refused by stable")

    monkeypatch.setattr(stable_cl, "diagonal_rates", refuse)
    rejected(raw, "rejected by the shared update rules", "refused by stable")
    assert seen  # the controls (or rates) were sent to stable


# ------------------------------------------------------------------ dataset, protocol, settings


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(id="cifar-100"),
        lambda d: d.update(projection_seed=-1),
        lambda d: d.update(projection_seed=True),
        lambda d: d.update(sha256={}),
        lambda d: d.update(sha256={**SUMS, "extra.gz": "ab" * 32}),
        lambda d: d["sha256"].pop(FILES["train_images"]),
        lambda d: d["sha256"].update({FILES["train_images"]: "AB" * 32}),
        lambda d: d["sha256"].update({FILES["train_images"]: "ab" * 31}),
        lambda d: d["sha256"].update({FILES["train_images"]: 5}),
    ],
)
def test_dataset_group(raw, change):
    change(raw["dataset"])
    rejected(raw, "dataset")


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(id=""),
        lambda p: p.update(version=1),
        lambda p: p.update(condition="strategy_b"),
        lambda p: p.update(validation_fraction=0),
        lambda p: p.update(validation_fraction=1),
        lambda p: p.update(validation_fraction=True),
    ],
)
def test_protocol_group(raw, change):
    change(raw["protocol"])
    rejected(raw, "protocol")


@pytest.mark.parametrize("group", ["training", "replay"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "3", None])
def test_integer_settings(raw, group, value):
    key = {"training": "epochs", "replay": "memory_per_class"}[group]
    raw[group][key] = value
    rejected(raw, f"{group}.{key}")


def test_batch_size_n_ref_and_sampling(raw):
    raw["training"]["batch_size"] = 0
    rejected(raw, "training.batch_size")
    raw = fresh(tiny_config(SUMS))
    raw["n_ref_per_class"] = 0
    rejected(raw, "n_ref_per_class")
    raw = fresh(tiny_config(SUMS))
    raw["replay"]["sampling"] = "weighted"
    rejected(raw, "replay.sampling")


# ------------------------------------------------------------------ files


def test_load_config_reads_strict_json(tmp_path, raw):
    path = tmp_path / "study.json"
    path.write_text(json.dumps(raw))
    assert load_config(path).name == "tiny-study"
    path.write_text(
        json.dumps(raw).replace('"name": "tiny-study"', '"name": "a", "name": "b"')
    )
    with pytest.raises(ConfigError, match="duplicate key"):
        load_config(path)
    path.write_text('{"config_version": NaN}')
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)
    path.write_text("[1]")
    with pytest.raises(ConfigError, match="must be an object"):
        load_config(path)


def test_errors_name_the_file(tmp_path, raw):
    raw["seeds"]["test"] = [0]
    path = tmp_path / "bad-study.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="bad-study.json"):
        load_config(path)


def test_canonical_json_is_deterministic():
    one = config_module.canonical_json({"b": 1, "a": [1.5, 2]})
    two = config_module.canonical_json({"a": [1.5, 2], "b": 1})
    assert one == two == '{"a":[1.5,2],"b":1}'


# ------------------------------------------------------------------ the shipped studies


SHIPPED = sorted(CONFIGS.glob("*.json"))


def test_the_expected_studies_are_shipped():
    assert [p.stem for p in SHIPPED] == ["degree-control", "primary-comparison"]


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_studies_are_valid_and_named_after_their_files(path):
    config = load_config(path)
    assert config.name == path.stem
    assert len(set(config.cell_ids)) == len(config.cells)
    assert {m for m, _ in config.methods} == {"ordinary", "relaxed"}


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_studies_have_equal_budget_per_method(path):
    config = load_config(path)
    counts = {}
    for cell in config.cells:
        counts[(cell.method, cell.beta)] = counts.get((cell.method, cell.beta), 0) + 1
    assert len(set(counts.values())) == 1, counts
    assert config.runs_per_cell == len(config.seeds["selection"]) + len(
        config.seeds["test"]
    )


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_studies_keep_selection_and_test_seeds_apart_and_use_the_protocol(path):
    config = load_config(path)
    assert not set(config.seeds["selection"]) & set(config.seeds["test"])
    assert config.seeds == {"selection": [0, 1, 2], "test": [3, 4, 5, 6, 7, 8, 9]}
    assert config.training == {"epochs": EPOCHS, "batch_size": BATCH_SIZE}
    assert config.replay == {"memory_per_class": MEMORY_PER_CLASS, "sampling": SAMPLING}
    assert config.protocol["condition"] == "expanding"


def test_the_primary_grid_is_wider_than_the_old_grid_and_contains_it():
    grid = load_config(CONFIGS / "primary-comparison.json").rates["values"]
    assert all(b > a for a, b in zip(grid, grid[1:]))
    assert set(SHARED_RATE_GRID) <= set(grid)
    assert grid[0] < min(SHARED_RATE_GRID) and grid[-1] > max(SHARED_RATE_GRID)


def test_the_primary_study_compares_ordinary_and_relaxed_over_the_same_grid():
    config = load_config(CONFIGS / "primary-comparison.json")
    assert config.methods == (("ordinary", 0.0), ("relaxed", 0.0))
    assert config.controls == ((1.0, 1.0, 1.0, 1.0),)
    assert len(config.cells) == 2 * len(config.rates["values"])


def test_the_degree_control_study_uses_the_existing_candidates_and_baselines():
    config = load_config(CONFIGS / "degree-control.json")
    expected = {tuple(v) for v in individual_candidates(FACTORS).values()}
    expected |= {tuple(float(x) for x in v) for v in EXAMPLE_VECTORS}
    assert set(config.controls) == expected
    assert len(config.controls) == len(expected)  # no duplicates
    assert (
        config.controls[0] == (1.0,) * 4
    )  # the baseline is a candidate like any other
    for method in ("ordinary", "relaxed"):
        assert list(config.rates["vectors"][method]) == BASELINES[method]["rates"]
    assert len(config.cells) == 2 * len(expected)
