"""
02_baseline_comparison.py
Baseline characteristics comparison. The appropriate statistical test is selected
automatically based on normality (Shapiro-Wilk / Kolmogorov-Smirnov), variance
homogeneity (Levene), and sample size.
"""

import numpy as np
import pandas as pd
from scipy import stats


def check_normality(testData):
    testData = pd.Series(testData).dropna()
    if testData.shape[0] < 3:
        raise ValueError("Normality test requires at least 3 non-missing observations.")
    if testData.nunique() <= 1:
        if testData.shape[0] < 5000:
            return np.nan, 0.0, 'Shapiro-Wilk'
        return np.nan, 0.0, 'Kolmogorov-Smirnov'

    if testData.shape[0] < 5000:
        statistic, p_value = stats.shapiro(testData)
        return statistic, p_value, 'Shapiro-Wilk'

    sd = np.std(testData, ddof=1)
    if sd == 0 or np.isnan(sd):
        return np.nan, 0.0, 'Kolmogorov-Smirnov'
    z = (testData - np.mean(testData)) / sd
    statistic, p_value = stats.kstest(z, 'norm')
    return statistic, p_value, 'Kolmogorov-Smirnov'


def compare_two_groups_categorical(df, group, col, group_labels):
    df_cross = pd.crosstab(df[col], df[group])
    df_cross_exp = stats.contingency.expected_freq(df_cross)
    sample_size = df[[col, group]].dropna().shape[0]

    if sample_size >= 40 and np.all(df_cross_exp >= 5):
        return 'chi_square(yates=False)'
    elif df_cross.shape == (2, 2) and (sample_size < 40 or np.any(df_cross_exp < 1)):
        return 'fisher_exact'
    else:
        return 'chi_square(yates=True)'


def compare_two_groups_continuous(df, group, col, group_labels, relate=False):
    if relate:
        wide = df.pivot_table(index='pair_id', columns=group, values=col)
        diff = wide[group_labels[0]] - wide[group_labels[1]]
        is_norm = False if diff.dropna().shape[0] < 3 else (
            check_normality(diff)[1] >= 0.05
        )
        return 'paired_t_test' if is_norm else 'wilcoxon'

    is_norm = True
    for label in group_labels:
        sub = df[df[group] == label][col].dropna()
        if len(sub) < 3:
            raise ValueError(
                f"Group {label} of {group} has fewer than 3 non-missing values for {col}."
            )
        if check_normality(sub)[1] < 0.05:
            is_norm = False
            break
    if not is_norm:
        return 'mannwhitney_u'

    samples = [df[df[group] == l][col].dropna().astype(float) for l in group_labels]
    lev_p = stats.levene(*samples)[1]
    return 't_test(equal_var=True)' if lev_p >= 0.05 else 't_test(equal_var=False)'


def compare_multi_groups_continuous(df, group, col, group_labels):
    is_norm = True
    for label in group_labels:
        sub = df[df[group] == label][col].dropna()
        if len(sub) < 3:
            raise ValueError(f"Variable {col} has fewer than 3 observations in group {label}.")
        if check_normality(sub)[1] < 0.05:
            is_norm = False
            break
    if not is_norm:
        return 'kruskal_wallis'

    samples = [[float(i) for i in df.loc[df[group] == l][col]] for l in group_labels]
    lev_p = stats.levene(*samples)[1]
    return 'one_way_anova' if lev_p >= 0.05 else 'kruskal_wallis'


def compare_multi_groups_categorical(df, group, col):
    df_cross = pd.crosstab(df[col], df[group])
    df_cross_exp = stats.contingency.expected_freq(df_cross)
    ratio = df_cross_exp.size * 0.2
    if np.all(df_cross_exp >= 1) and np.sum(df_cross_exp < 5) <= ratio:
        return 'chi_square'
    return 'chi_square(caution: sparse expected counts)'
