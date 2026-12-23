"""
06_multiple_imputation.py
Multiple imputation for missing data (MICE / IterativeImputer), as described in the
Methods section.
"""

import numpy as np
import pandas as pd


def mice_impute_py(df_input, features, max_iter=10, random_state=0):
    """
    Multiple imputation (IterativeImputer, a simplified MICE implementation).

    df_input:     input DataFrame
    features:     list of feature columns to impute
    max_iter:     number of iterations
    random_state: random seed
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    df_temp = df_input[features]
    imp_ = IterativeImputer(max_iter=max_iter, random_state=random_state)
    df_temp_imputed = pd.DataFrame(
        data=imp_.fit_transform(df_temp),
        columns=features,
        index=df_temp.index,
    )

    df_result = df_input.copy()
    df_result[features] = df_temp_imputed[features]

    if df_result[features].isna().sum().sum() > 0 and \
            df_temp_imputed[features].isna().sum().sum() == 0:
        raise ValueError("Index alignment error during imputation merge.")

    return {
        "status": "success",
        "result_df": df_result,
        "missing_before": df_temp.isna().sum().to_dict(),
        "missing_after": df_result[features].isna().sum().to_dict(),
    }
