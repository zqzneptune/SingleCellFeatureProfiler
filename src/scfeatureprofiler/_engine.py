#!/usr/bin/env python

"""
Internal profiling engine for orchestrating parallel calculations.
"""

import logging
from typing import Optional, Union

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed, parallel_backend
from scipy.sparse import spmatrix
from statsmodels.stats.multitest import multipletests

from ._core import _analyze_one_feature
from ._logging import _log_and_print
from .inputs import _select_anndata_matrix
from .models import ExpressionSource, ResolvedExpression

try:
    from anndata import AnnData
    ANNDATA_AVAILABLE = True
except ImportError:
    AnnData = None

logger = logging.getLogger(__name__)


def _worker_function(
    feature_name: str,
    feature_index: int,
    expression_data: Union[np.ndarray, spmatrix, str],
    is_backed: bool,
    expression_source: str = "X",
    **kwargs
) -> pd.DataFrame:
    """
    Worker function that runs the per-condition analysis for one feature.
    """
    if is_backed:
        import anndata
        adata_backed = anndata.read_h5ad(expression_data, backed='r')
        try:
            matrix, _ = _select_anndata_matrix(
                adata_backed, ExpressionSource.parse(expression_source)
            )
            expression_vector = matrix[:, feature_index]
            if hasattr(expression_vector, "toarray"):
                expression_vector = expression_vector.toarray().flatten()
            expression_vector = np.asarray(expression_vector).flatten()
        finally:
            adata_backed.file.close()
    else:
        expression_vector = expression_data[:, feature_index]
        if hasattr(expression_vector, "toarray"):
            expression_vector = expression_vector.toarray().flatten()
        expression_vector = np.asarray(expression_vector).flatten()

    return _analyze_one_feature(
        expression_vector=expression_vector,
        feature_name=feature_name,
        **kwargs
    )


def _run_profiling_engine(
    expression_data: Union[np.ndarray, spmatrix, AnnData, ResolvedExpression],
    features_to_analyze: list[str],
    all_feature_names: list[str],
    group_labels: np.ndarray,
    condition_labels: Optional[np.ndarray] = None,
    specificity_metric: str = 'tau',
    background_rate: float = 0.01,
    n_jobs: int = -1,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Orchestrates analysis and returns the full per-condition table.
    FDR correction is done here, but aggregation is left to downstream functions.
    """
    feature_index_map = {name: i for i, name in enumerate(all_feature_names)}

    common_worker_kwargs = {
        'labels_vector': group_labels,
        'condition_vector': condition_labels,
        'specificity_metric': specificity_metric,
        'background_rate': background_rate
    }

    if isinstance(expression_data, ResolvedExpression):
        is_backed = expression_data.is_backed
        expression_source = expression_data.source_descriptor
        expr_data_for_worker = (
            str(expression_data.backing_path)
            if is_backed
            else expression_data.expression_matrix
        )
    else:
        is_backed = (
            ANNDATA_AVAILABLE
            and isinstance(expression_data, AnnData)
            and expression_data.isbacked
        )
        expression_source = "X"
        if is_backed:
            expr_data_for_worker = expression_data.filename
        elif ANNDATA_AVAILABLE and isinstance(expression_data, AnnData):
            expr_data_for_worker = expression_data.X
        else:
            expr_data_for_worker = expression_data

    actual_jobs = n_jobs if n_jobs > 0 else cpu_count()
    n_jobs_str = (
        f"{n_jobs} (resolved to {actual_jobs} workers)"
        if n_jobs == -1
        else str(actual_jobs)
    )
    msg = (
        f"\n--- Profiling {len(features_to_analyze)} features "
        f"across {len(np.unique(group_labels))} groups "
        f"and "
        f"{len(np.unique(condition_labels)) if condition_labels is not None else 1} "
        f"condition(s) ---\n"
        f"Starting parallel computation with n_jobs={n_jobs_str}..."
    )
    _log_and_print(msg, verbose)

    with parallel_backend('loky', n_jobs=n_jobs):
        list_of_per_condition_results = Parallel(verbose=0)(
            delayed(_worker_function)(
                feature_name=feature,
                feature_index=feature_index_map[feature],
                expression_data=expr_data_for_worker,
                is_backed=is_backed,
                expression_source=expression_source,
                **common_worker_kwargs
            ) for feature in features_to_analyze
        )

    _log_and_print("... Parallel computation complete.", verbose)

    if not list_of_per_condition_results:
        return pd.DataFrame()

    per_condition_df = pd.concat(list_of_per_condition_results, ignore_index=True)
    per_condition_df['expression_source'] = expression_source

    _log_and_print("\n--- Finalizing results ---", verbose)
    _log_and_print(
        f"  - Collected {len(per_condition_df)} per-condition observations.", verbose
    )

    _log_and_print("  - Applying FDR correction for presence...", verbose)
    per_condition_df['fdr_presence'] = multipletests(
        per_condition_df['p_val_presence'], method='fdr_bh'
    )[1]

    return per_condition_df
