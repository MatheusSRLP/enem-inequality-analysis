import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

logger = logging.getLogger(__name__)


@dataclass
class TTestResult:
    statistic: float
    p_value: float
    cohens_d: float
    ci_lower: float
    ci_upper: float
    n_group1: int
    n_group2: int
    mean_group1: float
    mean_group2: float


@dataclass
class AnovaResult:
    statistic: float
    p_value: float
    eta_squared: float
    group_stats: pd.DataFrame


@dataclass
class KruskalResult:
    statistic: float
    p_value: float
    eta_squared_approx: float
    group_stats: pd.DataFrame


def welch_ttest(
    group1: pd.Series,
    group2: pd.Series,
    confidence: float = 0.95,
) -> TTestResult:
    """Welch's t-test between two independent groups with Cohen's d and CI.

    Uses Welch's variant (unequal variances) — safer default for observational data.

    Args:
        group1: Numeric values for the first group (NaNs dropped automatically).
        group2: Numeric values for the second group.
        confidence: Confidence level for the mean-difference interval (default 0.95).

    Returns:
        TTestResult with test statistic, p-value, effect size, and CI.
    """
    g1 = group1.dropna().values
    g2 = group2.dropna().values

    t_stat, p_value = stats.ttest_ind(g1, g2, equal_var=False)
    d = _cohens_d(g1, g2)
    ci_lower, ci_upper = _mean_diff_ci(g1, g2, confidence)

    logger.info(
        "Welch t-test: t=%.3f, p=%.4f, d=%.3f, n1=%d, n2=%d",
        t_stat, p_value, d, len(g1), len(g2),
    )
    return TTestResult(
        statistic=t_stat,
        p_value=p_value,
        cohens_d=d,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        n_group1=len(g1),
        n_group2=len(g2),
        mean_group1=g1.mean(),
        mean_group2=g2.mean(),
    )


def one_way_anova(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
) -> AnovaResult:
    """One-way ANOVA with eta-squared effect size.

    Args:
        df: DataFrame containing value and group columns.
        value_col: Name of the numeric outcome column.
        group_col: Name of the categorical grouping column.

    Returns:
        AnovaResult with F-statistic, p-value, eta², and per-group descriptives.
    """
    groups = [
        grp[value_col].dropna().values
        for _, grp in df.groupby(group_col)
        if len(grp[value_col].dropna()) > 1
    ]

    f_stat, p_value = stats.f_oneway(*groups)
    eta2 = _eta_squared(df[value_col], df[group_col])

    group_stats = (
        df.groupby(group_col)[value_col]
        .agg(n="count", mean="mean", std="std", median="median")
        .reset_index()
        .round(2)
    )

    logger.info(
        "One-way ANOVA: F=%.3f, p=%.4f, eta²=%.3f",
        f_stat, p_value, eta2,
    )
    return AnovaResult(
        statistic=f_stat,
        p_value=p_value,
        eta_squared=eta2,
        group_stats=group_stats,
    )


def kruskal_wallis(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
) -> KruskalResult:
    """Kruskal-Wallis test (non-parametric ANOVA alternative) with approximate eta².

    Use when ANOVA normality assumption is clearly violated and groups are small.
    For large n (>1000 per group), ANOVA is robust to non-normality by CLT.

    Args:
        df: DataFrame containing value and group columns.
        value_col: Name of the numeric outcome column.
        group_col: Name of the categorical grouping column.

    Returns:
        KruskalResult with H-statistic, p-value, and approximate effect size.
    """
    groups = [
        grp[value_col].dropna().values
        for _, grp in df.groupby(group_col)
        if len(grp[value_col].dropna()) > 1
    ]

    h_stat, p_value = stats.kruskal(*groups)

    n = df[value_col].notna().sum()
    k = len(groups)
    eta2_approx = (h_stat - k + 1) / (n - k)

    group_stats = (
        df.groupby(group_col)[value_col]
        .agg(n="count", mean="mean", std="std", median="median")
        .reset_index()
        .round(2)
    )

    logger.info(
        "Kruskal-Wallis: H=%.3f, p=%.4f, eta²≈%.3f",
        h_stat, p_value, eta2_approx,
    )
    return KruskalResult(
        statistic=h_stat,
        p_value=p_value,
        eta_squared_approx=eta2_approx,
        group_stats=group_stats,
    )


def tukey_hsd(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
) -> pd.DataFrame:
    """Tukey HSD post-hoc test for pairwise group comparisons.

    Args:
        df: DataFrame containing value and group columns.
        value_col: Name of the numeric outcome column.
        group_col: Name of the categorical grouping column.

    Returns:
        DataFrame with pairwise comparisons, mean differences, and adjusted p-values.
    """
    clean = df[[value_col, group_col]].dropna()
    result = pairwise_tukeyhsd(
        endog=clean[value_col],
        groups=clean[group_col],
        alpha=0.05,
    )
    summary_df = pd.DataFrame(
        data=result._results_table.data[1:],
        columns=result._results_table.data[0],
    )
    return summary_df


def levene_test(groups: list[pd.Series]) -> tuple[float, float]:
    """Levene's test for equality of variances.

    Args:
        groups: List of Series, one per group (NaNs dropped automatically).

    Returns:
        Tuple of (statistic, p_value).
    """
    clean_groups = [g.dropna().values for g in groups]
    stat, p = stats.levene(*clean_groups)
    logger.info("Levene test: W=%.3f, p=%.4f", stat, p)
    return stat, p


def normality_test(series: pd.Series, label: str = "") -> tuple[float, float]:
    """D'Agostino K² test for normality (preferred over Shapiro for n > 5000).

    Args:
        series: Numeric values to test (NaNs dropped).
        label: Optional label for logging.

    Returns:
        Tuple of (statistic, p_value).
    """
    clean = series.dropna().values
    stat, p = stats.normaltest(clean)
    logger.info("Normality test%s: K²=%.3f, p=%.4f (n=%d)", f" [{label}]" if label else "", stat, p, len(clean))
    return stat, p


def _cohens_d(g1: np.ndarray, g2: np.ndarray) -> float:
    """Cohen's d using pooled standard deviation."""
    n1, n2 = len(g1), len(g2)
    pooled_std = np.sqrt(((n1 - 1) * g1.std(ddof=1) ** 2 + (n2 - 1) * g2.std(ddof=1) ** 2) / (n1 + n2 - 2))
    return (g1.mean() - g2.mean()) / pooled_std


def _mean_diff_ci(g1: np.ndarray, g2: np.ndarray, confidence: float) -> tuple[float, float]:
    """95% CI for the difference between two means (Welch-Satterthwaite)."""
    se = np.sqrt(g1.var(ddof=1) / len(g1) + g2.var(ddof=1) / len(g2))
    df_w = (g1.var(ddof=1) / len(g1) + g2.var(ddof=1) / len(g2)) ** 2 / (
        (g1.var(ddof=1) / len(g1)) ** 2 / (len(g1) - 1)
        + (g2.var(ddof=1) / len(g2)) ** 2 / (len(g2) - 1)
    )
    t_crit = stats.t.ppf((1 + confidence) / 2, df=df_w)
    diff = g1.mean() - g2.mean()
    return diff - t_crit * se, diff + t_crit * se


def _eta_squared(values: pd.Series, groups: pd.Series) -> float:
    """Eta-squared: proportion of variance explained by group membership."""
    clean = pd.DataFrame({"v": values, "g": groups}).dropna()
    grand_mean = clean["v"].mean()
    ss_between = sum(
        len(grp) * (grp["v"].mean() - grand_mean) ** 2
        for _, grp in clean.groupby("g")
    )
    ss_total = ((clean["v"] - grand_mean) ** 2).sum()
    return ss_between / ss_total if ss_total > 0 else 0.0
