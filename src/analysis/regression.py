import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

logger = logging.getLogger(__name__)


def build_municipal_dataset(
    df: pd.DataFrame,
    min_candidates: int = 30,
) -> pd.DataFrame:
    """Agrega microdados individuais para o nível municipal.

    Cria indicadores socioeconômicos composicionais por município,
    derivados da própria base ENEM.

    Args:
        df: DataFrame limpo com colunas do ENEM (output de cleaner.clean_enem_data).
        min_candidates: Número mínimo de candidatos para incluir o município.
            Municípios abaixo desse threshold têm estimativas instáveis.

    Returns:
        DataFrame com uma linha por município e indicadores agregados.
    """
    income_rank_map = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQ")}
    df = df.copy()
    df["income_rank"] = df["Q006"].map(income_rank_map)

    # TP_ESCOLA in 2022: 2=public, 3=private
    df["is_private"] = (df["TP_ESCOLA"] == 3).astype(float)
    df["is_white_asian"] = df["TP_COR_RACA"].isin([1, 4]).astype(float)
    df["is_high_income"] = (df["income_rank"] >= 8).astype(float)  # >= 4.5 MW

    score_cols = ["NU_NOTA_MT", "NU_NOTA_LC", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_REDACAO"]

    agg = df.groupby("CO_MUNICIPIO_ESC").agg(
        n_candidates=("NU_NOTA_MT", "count"),
        mean_score_mt=("NU_NOTA_MT", "mean"),
        mean_score_lc=("NU_NOTA_LC", "mean"),
        mean_score_cn=("NU_NOTA_CN", "mean"),
        mean_score_ch=("NU_NOTA_CH", "mean"),
        mean_score_redacao=("NU_NOTA_REDACAO", "mean"),
        pct_private=("is_private", "mean"),
        mean_income_rank=("income_rank", "mean"),
        pct_white_asian=("is_white_asian", "mean"),
        pct_high_income=("is_high_income", "mean"),
    ).reset_index()

    agg["mean_score_mt"] = agg["mean_score_mt"].round(2)
    agg["log_n_candidates"] = np.log1p(agg["n_candidates"])

    # Scale percentages to 0–100 for interpretability
    for col in ["pct_private", "pct_white_asian", "pct_high_income"]:
        agg[col] = (agg[col] * 100).round(2)

    before = len(agg)
    agg = agg[agg["n_candidates"] >= min_candidates].reset_index(drop=True)
    logger.info(
        "Municipal dataset: %d municipalities (filtered %d with < %d candidates).",
        len(agg), before - len(agg), min_candidates,
    )
    return agg


def compute_vif(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Calcula o Variance Inflation Factor para cada preditor.

    VIF > 10 indica multicolinearidade severa que pode distorcer os coeficientes.

    Args:
        df: DataFrame contendo as colunas dos features.
        features: Lista de nomes de colunas para verificar.

    Returns:
        DataFrame com colunas 'feature' e 'VIF', ordenado decrescente.
    """
    X = df[features].dropna()
    X_const = sm.add_constant(X)
    vif_values = [
        variance_inflation_factor(X_const.values, i + 1)
        for i in range(len(features))
    ]
    result = pd.DataFrame({"feature": features, "VIF": vif_values}).sort_values(
        "VIF", ascending=False
    )
    logger.info("VIF computed for %d features. Max VIF: %.2f", len(features), result["VIF"].max())
    return result.reset_index(drop=True)


def fit_ols(
    df: pd.DataFrame,
    outcome: str,
    features: list[str],
    add_constant: bool = True,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Ajusta uma regressão OLS e loga os resultados principais.

    Args:
        df: DataFrame com outcome e features.
        outcome: Nome da coluna dependente.
        features: Lista de nomes das colunas independentes.
        add_constant: Se True, adiciona intercepto ao modelo.

    Returns:
        Objeto RegressionResultsWrapper do statsmodels com todos os resultados.
    """
    data = df[[outcome] + features].dropna()
    y = data[outcome]
    X = data[features]
    if add_constant:
        X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()
    logger.info(
        "OLS fitted: R²=%.3f, Adj R²=%.3f, AIC=%.1f, BIC=%.1f, n=%d",
        model.rsquared, model.rsquared_adj, model.aic, model.bic, int(model.nobs),
    )
    return model


def model_comparison_table(
    models: dict[str, sm.regression.linear_model.RegressionResultsWrapper],
) -> pd.DataFrame:
    """Tabela comparativa de modelos com R², AIC e BIC.

    Args:
        models: Dicionário {nome_do_modelo: resultado_OLS}.

    Returns:
        DataFrame com métricas de comparação, ordenado por AIC crescente.
    """
    rows = []
    for name, m in models.items():
        rows.append({
            "Model": name,
            "N predictors": int(m.df_model),
            "R²": round(m.rsquared, 4),
            "Adj R²": round(m.rsquared_adj, 4),
            "AIC": round(m.aic, 1),
            "BIC": round(m.bic, 1),
            "N obs": int(m.nobs),
        })
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def coef_table(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    feature_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Tabela de coeficientes com IC 95% e interpretação de significância.

    Args:
        model: Resultado OLS do statsmodels.
        feature_labels: Dicionário opcional {nome_técnico: rótulo_legível}.

    Returns:
        DataFrame com coeficiente, erro padrão, IC 95%, p-valor e significância.
    """
    param_index = model.params.index if hasattr(model.params, "index") else None
    params = np.asarray(model.params)
    bse = np.asarray(model.bse)
    pvalues = np.asarray(model.pvalues)
    conf = np.asarray(model.conf_int())
    table = pd.DataFrame(
        {
            "Coefficient": params,
            "Std Error": bse,
            "CI lower (95%)": conf[:, 0],
            "CI upper (95%)": conf[:, 1],
            "p-value": pvalues,
        },
        index=param_index,
    )
    table["Significant"] = table["p-value"].apply(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    )
    if feature_labels:
        table.index = [feature_labels.get(i, i) for i in table.index]
    return table.round(4)
