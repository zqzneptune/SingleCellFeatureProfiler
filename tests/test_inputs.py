"""Unit tests for input and expression-source resolution."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scfeatureprofiler.inputs import resolve_expression_input
from scfeatureprofiler.models import ExpressionSource

MATRIX = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])
GROUPS = ["A", "B", "A"]
CELLS = ["c1", "c2", "c3"]


@pytest.fixture
def adata():
    data = ad.AnnData(
        X=MATRIX.copy(),
        obs=pd.DataFrame(
            {
                "group": pd.Categorical(GROUPS),
                "donor": ["d1", "d1", "d2"],
                "partial": ["x", None, "y"],
            },
            index=CELLS,
        ),
        var=pd.DataFrame(index=["f1", "f2"]),
    )
    data.raw = ad.AnnData(
        X=np.hstack([MATRIX * 10, np.ones((3, 1))]),
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame(index=["f1", "f2", "f3"]),
    )
    data.layers["scaled"] = sparse.csr_matrix(MATRIX * 2)
    return data


@pytest.mark.parametrize(
    ("source", "features", "first_column", "is_sparse"),
    [
        ("X", ["f1", "f2"], [1, 0, 3], False),
        ("raw", ["f1", "f2", "f3"], [10, 0, 30], False),
        ("layer:scaled", ["f1", "f2"], [2, 0, 6], True),
        (ExpressionSource("layer", "scaled"), ["f1", "f2"], [2, 0, 6], True),
    ],
)
def test_anndata_sources(adata, source, features, first_column, is_sparse):
    resolved = resolve_expression_input(
        adata, "group", sample_by="donor", expression_source=source
    )
    assert resolved.feature_ids.tolist() == features
    assert resolved.extract_feature("f1").tolist() == first_column
    assert resolved.is_sparse is is_sparse
    assert resolved.group_labels.tolist() == GROUPS
    assert resolved.sample_labels.tolist() == ["d1", "d1", "d2"]
    assert resolved.condition_labels is None
    assert not resolved.is_backed


def test_backed_anndata(adata, tmp_path):
    path = tmp_path / "data.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        resolved = resolve_expression_input(
            backed, "group", expression_source="layer:scaled"
        )
        assert resolved.is_backed
        assert resolved.backing_path == path
        assert resolved.extract_feature("f2").tolist() == [0, 4, 0]
    finally:
        backed.file.close()


@pytest.mark.parametrize(
    ("group_by", "options", "message"),
    [
        ("absent", {}, "not found in observation metadata"),
        ("partial", {}, "missing values"),
        ("group", {"feature_names": ["f1", "f2"]}, "Do not provide `feature_names`"),
        ("group", {"expression_source": "layer:absent"}, "'absent' was not found"),
        ("group", {"expression_source": "counts"}, "must be 'X', 'raw'"),
        ("group", {"expression_source": "layer:"}, "non-empty layer name"),
    ],
)
def test_invalid_anndata_requests(adata, group_by, options, message):
    with pytest.raises(ValueError, match=message):
        resolve_expression_input(adata, group_by, **options)


def test_missing_raw_is_reported(adata):
    del adata.raw
    with pytest.raises(ValueError, match="no `.raw`"):
        resolve_expression_input(adata, "group", expression_source="raw")


def test_dataframe_input_keeps_identifiers():
    frame = pd.DataFrame(MATRIX, index=CELLS, columns=["f1", "f2"])
    resolved = resolve_expression_input(frame, GROUPS, condition_by=["x", "x", "y"])
    assert resolved.cell_ids.tolist() == CELLS
    assert resolved.feature_ids.tolist() == ["f1", "f2"]
    assert resolved.condition_labels.tolist() == ["x", "x", "y"]
    assert resolved.source_descriptor == "X"


def test_sparse_dataframe_stays_sparse():
    frame = pd.DataFrame.sparse.from_spmatrix(
        sparse.csr_matrix(MATRIX), columns=["f1", "f2"]
    )
    resolved = resolve_expression_input(frame, GROUPS)
    assert resolved.is_sparse
    assert resolved.extract_feature("f2").tolist() == [0, 2, 0]


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_array_inputs(convert):
    resolved = resolve_expression_input(
        convert(MATRIX), GROUPS, feature_names=["f1", "f2"]
    )
    assert resolved.shape == (3, 2)
    assert resolved.extract_feature("f1").tolist() == [1, 0, 3]
    with pytest.raises(KeyError, match="'absent' is not present"):
        resolved.extract_feature("absent")


def test_integer_feature_identifiers_are_names_not_positions():
    resolved = resolve_expression_input(MATRIX, GROUPS, feature_names=[1, 0])
    assert resolved.extract_feature(1).tolist() == [1, 0, 3]


@pytest.mark.parametrize(
    ("group_by", "options", "message"),
    [
        (GROUPS, {}, "`feature_names` must be provided"),
        (GROUPS, {"feature_names": ["f1"]}, "does not match the number of features"),
        (GROUPS, {"feature_names": ["f1", "f1"]}, "must be unique"),
        (GROUPS, {"feature_names": ["f1", "f2"], "expression_source": "raw"}, "only"),
        (["A", "B"], {"feature_names": ["f1", "f2"]}, "Length of `group_by`"),
        ([["A"], ["B"], ["A"]], {"feature_names": ["f1", "f2"]}, "1D"),
        (["A", np.nan, "B"], {"feature_names": ["f1", "f2"]}, None),
        (None, {"feature_names": ["f1", "f2"]}, "cannot be None"),
    ],
)
def test_invalid_array_requests(group_by, options, message):
    if message is None:
        group_by = np.array(group_by, dtype=object)
        message = "missing values"
    with pytest.raises(ValueError, match=message):
        resolve_expression_input(MATRIX, group_by, **options)


def test_unsupported_shapes_and_types():
    with pytest.raises(ValueError, match="two-dimensional"):
        resolve_expression_input(np.ones(3), GROUPS, feature_names=["f1"])
    with pytest.raises(TypeError, match="Unsupported type"):
        resolve_expression_input([[1.0]], ["A"])


@pytest.fixture(params=["dataframe", "anndata"])
def labeled_data(request, adata):
    if request.param == "anndata":
        return adata
    return pd.DataFrame(MATRIX, index=CELLS, columns=["f1", "f2"])


@pytest.mark.parametrize("argument", ["group_by", "condition_by", "sample_by"])
@pytest.mark.parametrize("order", [["c1", "c2", "c3"], ["c3", "c1", "c2"]])
def test_label_series_is_aligned_by_index(labeled_data, argument, order):
    """Regression: a reordered Series used to be matched by position."""
    labels = pd.Series(["x", "y", "z"], index=CELLS).loc[order]
    resolved = resolve_expression_input(
        labeled_data, **{"group_by": GROUPS, argument: labels}
    )
    observed = getattr(resolved, argument.replace("_by", "_labels"))
    assert observed.tolist() == ["x", "y", "z"]


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (["c1", "c2", "other"], "does not match the cell identifiers"),
        (None, "does not match the cell identifiers"),
        (["c1", "c2", "c2"], "duplicate cell identifiers"),
    ],
)
def test_label_series_with_mismatched_index_is_rejected(labeled_data, index, message):
    with pytest.raises(ValueError, match=message):
        resolve_expression_input(labeled_data, pd.Series(GROUPS, index=index))


def test_label_series_with_duplicate_cell_identifiers():
    frame = pd.DataFrame(MATRIX, index=["c1", "c1", "c2"], columns=["f1", "f2"])
    identical = pd.Series(GROUPS, index=frame.index)
    resolved = resolve_expression_input(frame, identical)
    assert resolved.group_labels.tolist() == GROUPS
    for index in (["c1", "c2", "c1"], CELLS):
        with pytest.raises(ValueError, match="`data` has|`group_by` has"):
            resolve_expression_input(frame, pd.Series(GROUPS, index=index))


def test_aligned_label_series_still_rejects_missing_values(labeled_data):
    labels = pd.Series(["A", None, "B"], index=CELLS[::-1])
    with pytest.raises(ValueError, match="missing values"):
        resolve_expression_input(labeled_data, labels)


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix])
def test_label_series_is_positional_without_cell_identifiers(convert):
    resolved = resolve_expression_input(
        convert(MATRIX), pd.Series(GROUPS, index=CELLS), feature_names=["f1", "f2"]
    )
    assert resolved.group_labels.tolist() == GROUPS
