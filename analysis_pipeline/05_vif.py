"""
05_vif.py
Variance inflation factor (VIF) analysis for multicollinearity, as described in the
Methods section. In this study, VIF was used to assess multicollinearity among the
predictors included in the logistic regression model.
"""

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def get_var_vif(df_input, independent_variable=None, decimal_places=3, vif_threshold=10):
    """
    VIF analysis.

    df_input:              input DataFrame
    independent_variable:  list of feature names
    decimal_places:        number of decimal places
    vif_threshold:         VIF threshold
    """
    try:
        vif_threshold = float(vif_threshold)
    except (TypeError, ValueError):
        raise ValueError("VIF threshold must be a number >= 1.")
    if vif_threshold < 1:
        raise ValueError("VIF threshold must be >= 1.")

    decimal_places = int(decimal_places)
    if decimal_places < 0:
        raise ValueError("decimal_places must be a non-negative integer.")

    if independent_variable is not None:
        if isinstance(independent_variable, str):
            raise ValueError("independent_variable must be a list of column names.")
        independent_variable = [str(col) for col in independent_variable]
        independent_variable = list(dict.fromkeys(independent_variable))
        missing_cols = [c for c in independent_variable if c not in df_input.columns]
        if missing_cols:
            raise ValueError(f"Columns not found: {','.join(missing_cols)}")
        df_process = df_input[independent_variable].copy()
    else:
        df_process = df_input.select_dtypes(include=[np.number]).copy()

    if df_process.shape[1] == 0:
        raise ValueError("No numeric independent variable to analyze.")

    non_numeric_cols = [
        c for c in df_process.columns
        if not pd.api.types.is_numeric_dtype(df_process[c])
    ]
    if non_numeric_cols:
        raise ValueError(f"Non-numeric columns: {', '.join(non_numeric_cols)}")

    df_process = df_process.dropna()
    if df_process.shape[0] <= df_process.shape[1]:
        raise ValueError("Effective sample size must exceed the number of predictors.")

    var_names = list(df_process.columns)
    df_process["const_intercept"] = 1
    vif = [
        variance_inflation_factor(df_process.values, i)
        for i in range(df_process.shape[1] - 1)
    ]

    df_result = pd.DataFrame({"variable": var_names, "vif": vif})
    finite_mask = df_result["vif"].apply(np.isfinite)
    removed_var_names = df_result.loc[~finite_mask, "variable"].tolist()
    df_result = df_result[finite_mask].copy()

    df_result["above_threshold"] = df_result["vif"].apply(
        lambda x: "yes" if x > vif_threshold else "no"
    )
    df_result = df_result.sort_values("vif", ascending=False)
    df_result["vif"] = df_result["vif"].apply(lambda x: round(float(x), decimal_places))
    df_result.reset_index(drop=True, inplace=True)

    return {
        "result": df_result,
        "high_vif": df_result.loc[df_result["above_threshold"] == "yes", "variable"].tolist(),
        "removed": removed_var_names,
    }
