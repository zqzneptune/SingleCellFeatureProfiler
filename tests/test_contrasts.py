"""Unit tests for contrast definitions and resolution."""

import numpy as np
import pytest

from scfeatureprofiler.contrasts import Contrast, resolve_contrasts
from scfeatureprofiler.profiles import profile_features
from scfeatureprofiler.resampling import resample_profile_cells

LABELS = np.array(["B", "A", "C", "A", "B"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"contrast_type": "pairwise"}, "contrast_type"),
        (
            {"contrast_type": "target_vs_all", "alternatives": ("B",)},
            "cannot name alternatives",
        ),
        ({"contrast_type": "target_vs_one"}, "requires one alternative"),
        (
            {"contrast_type": "target_vs_one", "alternatives": ("B", "C")},
            "requires one alternative",
        ),
        ({"contrast_type": "target_vs_set"}, "requires alternatives"),
        (
            {"contrast_type": "target_vs_set", "alternatives": ("A", "B")},
            "cannot also be an alternative",
        ),
        (
            {"contrast_type": "target_vs_set", "alternatives": ("B", "B")},
            "must be unique",
        ),
    ],
)
def test_contrast_rejects_inconsistent_definitions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Contrast(target="A", **kwargs)


def test_target_vs_set_rejects_bare_string():
    with pytest.raises(TypeError, match="iterable of group labels"):
        Contrast.target_vs_set("A", "BC")


def test_target_vs_set_orders_sets_but_preserves_sequence_order():
    assert Contrast.target_vs_set("A", {"D", "B", "C"}).alternatives == ("B", "C", "D")
    assert Contrast.target_vs_set("A", ["D", "B"]).alternatives == ("D", "B")


def test_default_resolution_covers_every_group_in_sorted_order():
    resolved = resolve_contrasts(LABELS)
    assert [(c.target, c.alternative_groups) for c in resolved] == [
        ("A", ("B", "C")),
        ("B", ("A", "C")),
        ("C", ("A", "B")),
    ]
    assert {c.contrast_type for c in resolved} == {"target_vs_all"}


@pytest.mark.parametrize("targets", ["B", ["B"], np.array("B")])
def test_scalar_and_sequence_targets_are_equivalent(targets):
    (resolved,) = resolve_contrasts(LABELS, targets=targets)
    assert resolved.target == "B"
    assert resolved.alternative_groups == ("A", "C")


def test_explicit_contrasts_keep_order_and_alternatives():
    resolved = resolve_contrasts(
        LABELS,
        contrasts=[
            Contrast.target_vs_set("C", ["B", "A"]),
            Contrast.target_vs_one("A", "B"),
        ],
    )
    assert [(c.target, c.alternative_groups) for c in resolved] == [
        ("C", ("B", "A")),
        ("A", ("B",)),
    ]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"targets": []}, ValueError, "`targets` cannot be empty"),
        ({"targets": ["A", "A"]}, ValueError, "must be unique"),
        ({"targets": "Z"}, ValueError, "'Z' is not present"),
        ({"contrasts": []}, ValueError, "`contrasts` cannot be empty"),
        ({"contrasts": ["A"]}, TypeError, "Contrast object"),
        (
            {"contrasts": [Contrast.target_vs_one("A", "Z")]},
            ValueError,
            "Alternative groups are not present",
        ),
        (
            {"targets": "A", "contrasts": [Contrast.target_vs_all("A")]},
            ValueError,
            "not both",
        ),
    ],
)
def test_resolution_rejects_invalid_requests(kwargs, error, message):
    with pytest.raises(error, match=message):
        resolve_contrasts(LABELS, **kwargs)


def test_resolution_requires_two_groups():
    with pytest.raises(ValueError, match="at least two observed groups"):
        resolve_contrasts(np.array(["A", "A"]))


def test_mixed_type_groups_keep_every_alternative_cell():
    """Regression: np.isin coerced (1, "a") to strings and dropped group 1."""
    labels = np.array(["b", "b", 1, 1, "a", "a"], dtype=object)
    matrix = np.array([[5.0], [5.0], [1.0], [1.0], [3.0], [3.0]])
    options = {"feature_names": ["f"], "targets": ["b"]}

    profile = profile_features(matrix, labels, **options).iloc[0]
    assert profile["alternative_groups"] == (1, "a")
    assert profile["n_alternative_cells"] == 4
    assert profile["alternative_mean_expression"] == pytest.approx(2.0)

    draws = resample_profile_cells(
        matrix, labels, iterations=50, seed=0, **options
    ).distributions
    # Group 1 (value 1.0) must be drawn, so differences above 5 - 3 must occur.
    assert draws["mean_difference"].max() > 2.0
