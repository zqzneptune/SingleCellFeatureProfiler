"""Unit tests for comparing completed profile tables."""

import numpy as np
import pandas as pd
import pytest

from scfeatureprofiler.comparison import compare_feature_profiles


def make_profiles(features, **columns):
    return pd.DataFrame(
        {
            "feature_id": features,
            "target_group": "A",
            "contrast_type": "target_vs_all",
            "alternative_groups": [("B",)] * len(features),
            **columns,
        }
    )


def test_relationships_cover_the_union_of_both_profiles():
    result = compare_feature_profiles(
        make_profiles(["f2", "f1"], roc_auc=[0.6, 0.5]),
        make_profiles(["f3", "f2"], roc_auc=[0.7, 0.9]),
    )
    relationships = result.relationships.set_index("feature_id")
    assert relationships["relationship_status"].to_dict() == {
        "f1": "reference_only",
        "f2": "both",
        "f3": "comparison_only",
    }
    assert relationships.index.tolist() == ["f1", "f2", "f3"]


def test_difference_is_comparison_minus_reference():
    result = compare_feature_profiles(
        make_profiles(["f1", "f2"], roc_auc=[0.9, 0.5]),
        make_profiles(["f1", "f3"], roc_auc=[0.6, 0.5]),
    )
    rows = result.measurements.set_index("feature_id")
    assert rows.loc["f1", "difference"] == pytest.approx(-0.3)
    assert rows.loc["f1", "absolute_difference"] == pytest.approx(0.3)
    assert rows["difference_available"].tolist() == [True, False, False]
    assert rows.loc["f2", "comparison_value_status"] == "relationship_missing"
    assert np.isnan(rows.loc["f2", "difference"])


def test_missing_value_and_missing_column_have_distinct_statuses():
    result = compare_feature_profiles(
        make_profiles(["f1"], roc_auc=[np.nan], mean_difference=[1.0]),
        make_profiles(["f1"], roc_auc=[0.5]),
    )
    rows = result.measurements.set_index("measurement")
    assert rows.loc["roc_auc", "reference_value_status"] == "value_missing"
    assert (
        rows.loc["mean_difference", "comparison_value_status"]
        == "measurement_unavailable"
    )
    assert not rows["difference_available"].any()


def test_configuration_status():
    result = compare_feature_profiles(
        make_profiles(
            ["f1"],
            roc_auc=[0.5],
            expression_source="X",
            detection_threshold=0.0,
            minimum_cells_per_group=3,
        ),
        make_profiles(
            ["f1"], roc_auc=[0.5], expression_source="raw", detection_threshold=0
        ),
    )
    rows = result.configurations.set_index("configuration_field")
    assert rows["configuration_status"].to_dict() == {
        "expression_source": "mismatch",
        "detection_threshold": "match",
        "minimum_cells_per_group": "incomplete",
    }


def test_explicit_measurements_and_inputs_are_preserved():
    reference = make_profiles(["f1"], custom=["1.5"], roc_auc=[0.5])
    comparison = make_profiles(["f1"], custom=[2.0], roc_auc=[0.5])
    original = reference.copy()
    result = compare_feature_profiles(
        reference,
        comparison,
        reference_name="ref",
        comparison_name="new",
        measurements=["custom"],
    )
    assert (result.reference_name, result.comparison_name) == ("ref", "new")
    assert result.compared_measurements == ("custom",)
    assert result.measurements["difference"].tolist() == [0.5]
    pd.testing.assert_frame_equal(reference, original)


@pytest.mark.parametrize(
    ("measurements", "error", "message"),
    [
        ("roc_auc", TypeError, "sequence of column names"),
        ([], ValueError, "at least one"),
        (["roc_auc", "roc_auc"], ValueError, "must be unique"),
        (["feature_id"], ValueError, "Identity columns"),
        (["absent"], ValueError, "absent from both"),
        ([""], ValueError, "non-empty string"),
        (["text"], TypeError, "must be numeric"),
        (["infinite"], ValueError, "finite or missing"),
    ],
)
def test_invalid_measurement_requests(measurements, error, message):
    profiles = make_profiles(["f1"], roc_auc=[0.5], text=["x"], infinite=[np.inf])
    with pytest.raises(error, match=message):
        compare_feature_profiles(profiles, profiles, measurements=measurements)


def test_invalid_profiles_and_names():
    valid = make_profiles(["f1"], roc_auc=[0.5])
    with pytest.raises(TypeError, match="`comparison_profiles` must be a pandas"):
        compare_feature_profiles(valid, None)
    with pytest.raises(ValueError, match="duplicate"):
        compare_feature_profiles(make_profiles(["f1", "f1"], roc_auc=0.5), valid)
    with pytest.raises(TypeError, match="should be tuples"):
        compare_feature_profiles(valid.assign(alternative_groups=[["B"]]), valid)
    with pytest.raises(ValueError, match="must be distinct"):
        compare_feature_profiles(
            valid, valid, reference_name="x", comparison_name="x"
        )
    with pytest.raises(ValueError, match="reference_name"):
        compare_feature_profiles(valid, valid, reference_name=" ")
    with pytest.raises(ValueError, match="supported default"):
        compare_feature_profiles(make_profiles(["f1"]), make_profiles(["f1"]))
