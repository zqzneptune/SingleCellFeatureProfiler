"""Unit tests for biological-replicate-aware profiling."""

import numpy as np
import pytest

from scfeatureprofiler.profiles import profile_features
from scfeatureprofiler.replicates import profile_features_by_sample

# Sample effects (A minus B): s1 = +4, s2 = -1, s3 = 0; s4 has no B cells.
VALUES = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 9.0])[:, None]
GROUPS = np.array(["A", "A", "B", "B", "A", "B", "A", "B", "A"])
SAMPLES = np.array(["s1"] * 4 + ["s2"] * 2 + ["s3"] * 2 + ["s4"])


def run(**options):
    options = {"feature_names": ["f"], "targets": "A", **options}
    return profile_features_by_sample(VALUES, GROUPS, SAMPLES, **options)


def test_sample_rows_contain_within_sample_measurements():
    rows = run().sample_profiles.set_index("sample_id")
    assert rows.index.tolist() == ["s1", "s2", "s3", "s4"]
    assert rows["sample_evaluable"].tolist() == [True, True, True, False]
    assert rows["sample_mean_difference"].tolist()[:3] == [4.0, -1.0, 0.0]
    assert rows.loc["s1", "sample_n_target_cells"] == 2
    assert rows.loc["s1", "sample_log2_mean_ratio"] == pytest.approx(np.log2(5))
    assert rows.loc["s4", "sample_n_alternative_cells"] == 0
    assert np.isnan(rows.loc["s4", "sample_mean_difference"])


def test_summary_counts_directions_and_dominance():
    profile = run().profiles.iloc[0]
    assert profile["n_biological_samples_available"] == 4
    assert profile["n_biological_samples_evaluated"] == 3
    assert profile["n_biological_samples_insufficient_cells"] == 1
    assert profile["n_samples_positive_effect"] == 1
    assert profile["n_samples_negative_effect"] == 1
    assert profile["n_samples_zero_effect"] == 1
    assert profile["effect_recurrence_fraction"] == pytest.approx(1 / 3)
    assert profile["directional_consistency_fraction"] == pytest.approx(1 / 3)
    assert profile["sample_mean_difference_mean"] == pytest.approx(1.0)
    assert profile["sample_mean_difference_median"] == 0.0
    assert profile["sample_mean_difference_standard_deviation"] == pytest.approx(
        np.std([4, -1, 0], ddof=1)
    )
    assert profile["sample_effect_dominance"] == pytest.approx(0.8)
    assert profile["dominant_sample_id"] == "s1"


def test_tolerance_reclassifies_small_effects_as_zero():
    profile = run(effect_direction_tolerance=1.0).profiles.iloc[0]
    # The boundary is exclusive: an effect of exactly -1 counts as zero.
    assert profile["n_samples_positive_effect"] == 1
    assert profile["n_samples_negative_effect"] == 0
    assert profile["n_samples_zero_effect"] == 2


def test_minimum_cells_controls_evaluable_samples():
    profile = run(minimum_cells_per_group=2).profiles.iloc[0]
    assert profile["n_biological_samples_evaluated"] == 1
    assert profile["sample_effect_dominance"] == 1.0
    assert np.isnan(profile["sample_mean_difference_standard_deviation"])

    profile = run(minimum_cells_per_group=3).profiles.iloc[0]
    assert profile["n_biological_samples_evaluated"] == 0
    assert np.isnan(profile["effect_recurrence_fraction"])
    assert profile["dominant_sample_id"] is None or np.isnan(
        profile["dominant_sample_id"]
    )


def test_all_zero_effects_have_undefined_dominance():
    profile = profile_features_by_sample(
        np.ones((4, 1)),
        ["A", "B", "A", "B"],
        ["s1", "s1", "s2", "s2"],
        feature_names=["f"],
        targets="A",
    ).profiles.iloc[0]
    assert profile["n_samples_zero_effect"] == 2
    assert profile["directional_consistency_fraction"] == 1.0
    assert np.isnan(profile["sample_effect_dominance"])


def test_pooled_columns_match_profile_features_for_every_contrast():
    matrix = np.random.default_rng(0).poisson(1.0, size=(60, 3)).astype(float)
    groups = np.tile(["A", "B", "C"], 20)
    samples = np.repeat(["s1", "s2"], 30)
    names = ["f1", "f2", "f3"]
    pooled = profile_features(matrix, groups, feature_names=names)
    result = profile_features_by_sample(matrix, groups, samples, feature_names=names)
    assert len(result.profiles) == 9
    assert len(result.sample_profiles) == 18
    assert result.profiles[pooled.columns].equals(pooled)


def test_mixed_type_groups_keep_every_alternative_cell_per_sample():
    """Regression: per-sample masks dropped non-string alternative groups."""
    rows = profile_features_by_sample(
        np.array([[5.0], [1.0], [3.0]]),
        np.array(["b", 1, "a"], dtype=object),
        ["s1"] * 3,
        feature_names=["f"],
        targets=["b"],
    ).sample_profiles
    assert rows["sample_n_alternative_cells"].tolist() == [2]
    assert rows["sample_mean_difference"].tolist() == [3.0]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"minimum_cells_per_group": 0}, "minimum_cells_per_group"),
        ({"minimum_cells_per_group": True}, "minimum_cells_per_group"),
        ({"effect_direction_tolerance": -1.0}, "effect_direction_tolerance"),
        ({"effect_direction_tolerance": np.nan}, "effect_direction_tolerance"),
        ({"fold_change_pseudocount": 0.0}, "fold_change_pseudocount"),
        ({"features": ["absent"]}, "not present"),
    ],
)
def test_invalid_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        run(**options)


def test_sample_labels_are_required():
    with pytest.raises(ValueError, match="`sample_by` is required"):
        profile_features_by_sample(VALUES, GROUPS, None, feature_names=["f"])
