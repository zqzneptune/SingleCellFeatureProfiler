"""Unit tests for rule-based selection and resampled selection."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scfeatureprofiler._selection_marker import select_marker_candidates
from scfeatureprofiler.models import ResamplingResult
from scfeatureprofiler.selection import (
    RankingCriterion,
    SelectionCriteria,
    select_profile_features,
    summarize_resampled_selection,
)

BY_AUC = [RankingCriterion("roc_auc")]
PERMISSIVE = SelectionCriteria(min_roc_auc=0.0)


def make_profiles(auc, **columns):
    """Two features for target A followed by two features for target B."""
    return pd.DataFrame(
        {
            "feature_id": ["f1", "f2", "f1", "f2"],
            "target_group": ["A", "A", "B", "B"],
            "contrast_type": "target_vs_all",
            "alternative_groups": [("B",), ("B",), ("A",), ("A",)],
            "roc_auc": auc,
            **columns,
        }
    )


def make_resampling(*draws):
    distributions = pd.concat(
        [make_profiles(auc).assign(iteration=i) for i, auc in enumerate(draws)],
        ignore_index=True,
    )
    return ResamplingResult(
        profiles=pd.DataFrame(),
        summaries=pd.DataFrame(),
        distributions=distributions,
        resampling_unit="cell",
        iterations=len(draws),
        seed=7,
        confidence_level=0.95,
    )


def test_criteria_require_at_least_one_rule():
    with pytest.raises(ValueError, match="At least one"):
        SelectionCriteria()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_roc_auc": 1.1},
        {"min_roc_auc": -0.1},
        {"min_roc_auc": float("nan")},
        {"min_roc_auc": True},
        {"min_roc_auc": "0.5"},
        {"min_mean_difference": float("inf")},
        {"min_log2_mean_ratio": False},
        {"min_biological_samples_evaluated": 0},
        {"min_biological_samples_evaluated": 1.5},
        {"min_biological_samples_evaluated": True},
    ],
)
def test_criteria_reject_invalid_thresholds(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        SelectionCriteria(**kwargs)


def test_zero_threshold_is_an_active_rule():
    assert [rule[0] for rule in PERMISSIVE.active_rules()] == ["min_roc_auc"]


def test_ranking_criterion_validation():
    with pytest.raises(ValueError, match="non-empty"):
        RankingCriterion("")
    with pytest.raises(TypeError, match="boolean"):
        RankingCriterion("roc_auc", ascending=1)


def test_thresholds_are_inclusive_combined_and_fail_on_missing():
    profiles = make_profiles(
        [0.8, 0.79, np.nan, 0.9],
        alternative_detection_fraction=[0.2, 0.1, 0.1, 0.21],
    )
    original = profiles.copy()
    result = select_profile_features(
        profiles,
        SelectionCriteria(min_roc_auc=0.8, max_alternative_detection_fraction=0.2),
    )
    evaluated = result.evaluated_profiles
    assert evaluated["passes_roc_auc"].tolist() == [True, False, False, True]
    assert evaluated["passes_alternative_detection_fraction"].tolist() == [
        True,
        True,
        True,
        False,
    ]
    assert evaluated["selected"].tolist() == [True, False, False, False]
    assert evaluated["selection_rank"].isna().all()
    assert len(result.selected_profiles) == 1
    pd.testing.assert_frame_equal(profiles, original)


def test_top_n_ranks_passing_rows_within_each_relationship():
    result = select_profile_features(
        make_profiles([0.7, 0.9, 0.95, 0.4]),
        SelectionCriteria(min_roc_auc=0.5),
        ranking=BY_AUC,
        top_n_per_relationship=1,
    )
    assert result.evaluated_profiles["selection_rank"].tolist() == [2, 1, 1, pd.NA]
    assert result.selected_profiles["feature_id"].tolist() == ["f2", "f1"]


def test_ranking_uses_secondary_column_then_feature_id_for_ties():
    profiles = make_profiles([0.9] * 4, p=[0.2, 0.1, 0.3, 0.3])
    result = select_profile_features(
        profiles,
        PERMISSIVE,
        ranking=BY_AUC + [RankingCriterion("p", ascending=True)],
    )
    assert result.evaluated_profiles["selection_rank"].tolist() == [2, 1, 1, 2]


def test_ranking_supports_repeated_index_labels():
    """Regression: concatenated profile tables raised during ranking."""
    profiles = make_profiles([0.7, 0.9, 0.95, 0.4])
    profiles.index = [0, 1, 0, 1]
    result = select_profile_features(
        profiles, PERMISSIVE, ranking=BY_AUC, top_n_per_relationship=1
    )
    assert result.evaluated_profiles.index.tolist() == [0, 1, 0, 1]
    assert result.evaluated_profiles["selection_rank"].tolist() == [2, 1, 1, 2]
    assert result.selected_profiles["feature_id"].tolist() == ["f2", "f1"]


def test_numeric_strings_are_ranked_as_numbers():
    """Regression: "9" used to outrank "10" although rules compare numbers."""
    result = select_profile_features(
        make_profiles([0.9] * 4, score=["9", "10", "10", "9"]),
        PERMISSIVE,
        ranking=[RankingCriterion("score")],
    )
    assert result.evaluated_profiles["selection_rank"].tolist() == [2, 1, 1, 2]


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"top_n_per_relationship": 1}, ValueError, "requires explicit ranking"),
        (
            {"ranking": BY_AUC, "top_n_per_relationship": 0},
            ValueError,
            "at least 1",
        ),
        ({"ranking": BY_AUC * 2}, ValueError, "must be unique"),
        ({"ranking": ["roc_auc"]}, TypeError, "RankingCriterion"),
        ({"ranking": [RankingCriterion("absent")]}, ValueError, "'absent' is missing"),
        ({"ranking": [RankingCriterion("gap")]}, ValueError, "missing values"),
        ({"ranking": [RankingCriterion("feature_id")]}, TypeError, "must be numeric"),
    ],
)
def test_invalid_ranking_requests(options, error, message):
    profiles = make_profiles([0.9] * 4, gap=[1.0, np.nan, 1.0, 1.0])
    with pytest.raises(error, match=message):
        select_profile_features(profiles, PERMISSIVE, **options)


def test_profile_identity_validation():
    profiles = make_profiles([0.9] * 4)
    with pytest.raises(ValueError, match="missing identity columns"):
        select_profile_features(profiles.drop(columns="feature_id"), PERMISSIVE)
    with pytest.raises(ValueError, match="duplicate"):
        select_profile_features(pd.concat([profiles, profiles]), PERMISSIVE)
    with pytest.raises(ValueError, match="must not contain missing"):
        select_profile_features(
            profiles.assign(target_group=[None, "A", "B", "B"]), PERMISSIVE
        )


def test_resampled_selection_summarizes_frequency_and_ranks():
    result = make_resampling([0.9, 0.8, 0.9, 0.3], [0.7, 0.8, 0.9, 0.2])
    summary = summarize_resampled_selection(
        result,
        SelectionCriteria(min_roc_auc=0.5),
        ranking=BY_AUC,
        top_n_per_relationship=1,
    )
    assert summary["selection_frequency"].tolist() == [0.5, 0.5, 1.0, 0.0]
    assert summary["n_ranked_iterations"].tolist() == [2, 2, 2, 0]
    assert summary["mean_rank"].tolist()[:3] == [1.5, 1.5, 1.0]
    assert summary["rank_standard_deviation"][0] == pytest.approx(np.sqrt(0.5))
    assert np.isnan(summary["mean_rank"][3])
    assert set(summary["seed"]) == {7}


def test_resampled_selection_supports_repeated_index_labels():
    """Regression: per-draw tables concatenated without reindexing raised."""
    result = make_resampling([0.9, 0.8, 0.9, 0.3], [0.7, 0.8, 0.9, 0.2])
    expected = summarize_resampled_selection(result, PERMISSIVE, ranking=BY_AUC)
    result.distributions.index = [0, 1, 2, 3] * 2
    observed = summarize_resampled_selection(result, PERMISSIVE, ranking=BY_AUC)
    pd.testing.assert_frame_equal(observed, expected)


def test_resampled_selection_rejects_incomplete_draws():
    result = make_resampling([0.9] * 4, [0.8] * 4)
    result.distributions.drop(index=7, inplace=True)
    with pytest.raises(ValueError, match="iterations 0 through 1"):
        summarize_resampled_selection(result, PERMISSIVE)


def marker_matrix():
    """Features whose low values change the distribution-shape filters."""
    columns = {
        "constant": [1.0] * 100,
        # Passes at both thresholds, unless sub-threshold values are retained.
        "marker": [0.1] * 10 + [1.0] * 24 + [20.0] * 6,
        # The single low value keeps the median at 1; without it the tail fails.
        "median_shift": [0.1] + [1.0] * 9 + [10.0] * 9,
    }
    matrix = np.zeros((100, len(columns)))
    for i, values in enumerate(columns.values()):
        matrix[: len(values), i] = values
    return matrix, list(columns)


@pytest.mark.parametrize("convert", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(0.0, ["marker", "median_shift"]), (0.5, ["marker"])],
)
def test_marker_candidates_match_for_dense_and_sparse(convert, threshold, expected):
    """Regression: sparse shape filters ignored the expression threshold."""
    matrix, names = marker_matrix()
    options = {"expression_threshold": threshold, "verbose": False}
    dense = select_marker_candidates(matrix, names, **options)
    assert dense == expected
    assert select_marker_candidates(convert(matrix), names, **options) == dense


def test_marker_candidates_ignore_explicitly_stored_zeros():
    """Regression: stored zeros counted as expressed at the default threshold."""
    matrix, names = marker_matrix()
    stored = sparse.csr_matrix(np.ones_like(matrix))
    stored.data = matrix.ravel().copy()
    assert stored.nnz == matrix.size
    dense = select_marker_candidates(matrix, names, verbose=False)
    assert dense == ["marker", "median_shift"]
    assert select_marker_candidates(stored, names, verbose=False) == dense


@pytest.mark.parametrize(("dtype", "high"), [(np.uint8, 16), (np.int32, 65536)])
def test_marker_candidates_do_not_overflow_integer_counts(dtype, high):
    """Regression: sparse variance squared counts in their own integer dtype."""
    matrix = np.zeros((100, 2), dtype=dtype)
    matrix[:30, 1] = [1] * 24 + [high] * 6
    names = ["empty", "marker"]
    dense = select_marker_candidates(matrix, names, verbose=False)
    assert dense == ["marker"]
    sparse_matrix = sparse.csr_matrix(matrix)
    assert select_marker_candidates(sparse_matrix, names, verbose=False) == dense


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix])
def test_marker_candidates_keep_a_lone_first_feature(convert):
    """Regression: index 0 was mistaken for an empty Tier 1 result."""
    matrix = np.zeros((100, 2))
    matrix[:30, 0] = [1.0] * 24 + [20.0] * 6
    selected = select_marker_candidates(
        convert(matrix), ["marker", "empty"], verbose=False
    )
    assert selected == ["marker"]


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix])
def test_marker_candidates_are_empty_when_nothing_passes_tier_one(convert):
    matrix = convert(np.zeros((100, 2)))
    assert select_marker_candidates(matrix, ["f1", "f2"], verbose=False) == []
