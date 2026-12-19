"""Smoke tests for SingleCellFeatureProfiler public API and bundled example."""

from pathlib import Path

import anndata as ad
import pandas as pd

import scfeatureprofiler as sfp
from scfeatureprofiler.cli import app

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "example"


def test_version_and_cli_import() -> None:
    assert sfp.__version__ == "2.0.0"
    assert app is not None


def test_get_feature_profiles_on_bundled_example() -> None:
    expr = pd.read_csv(EXAMPLE_DIR / "expression.csv", index_col=0)
    groups = pd.read_csv(EXAMPLE_DIR / "cell_groups.csv", index_col=0)
    aligned = groups.loc[expr.index, "group"]

    result = sfp.get_feature_profiles(
        expr,
        group_by=aligned,
        n_jobs=1,
        verbose=False,
    )
    assert isinstance(result, pd.DataFrame)
    assert not result.empty


def test_resolve_expression_input_anndata() -> None:
    expr = pd.read_csv(EXAMPLE_DIR / "expression.csv", index_col=0)
    groups = pd.read_csv(EXAMPLE_DIR / "cell_groups.csv", index_col=0)
    adata = ad.AnnData(
        X=expr.to_numpy(dtype=float),
        obs=groups.loc[expr.index].copy(),
        var=pd.DataFrame(index=expr.columns),
    )

    resolved = sfp.resolve_expression_input(
        adata, group_by="group", expression_source="X"
    )
    assert resolved.expression_matrix.shape == adata.shape
    assert len(resolved.feature_ids) == adata.n_vars
