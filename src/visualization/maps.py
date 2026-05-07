import logging

import pandas as pd

logger = logging.getLogger(__name__)

REGION_MAP: dict[str, str] = {
    "AM": "Norte", "RR": "Norte", "AP": "Norte", "PA": "Norte",
    "TO": "Norte", "RO": "Norte", "AC": "Norte",
    "MA": "Nordeste", "PI": "Nordeste", "CE": "Nordeste", "RN": "Nordeste",
    "PB": "Nordeste", "PE": "Nordeste", "AL": "Nordeste", "SE": "Nordeste",
    "BA": "Nordeste",
    "MG": "Sudeste", "ES": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "SC": "Sul", "RS": "Sul",
    "MT": "Centro-Oeste", "MS": "Centro-Oeste", "GO": "Centro-Oeste", "DF": "Centro-Oeste",
}

REGION_ORDER = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]

SCORE_COLS = ["NU_NOTA_MT", "NU_NOTA_LC", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_REDACAO"]
SCORE_LABELS = {
    "NU_NOTA_MT": "Mathematics",
    "NU_NOTA_LC": "Languages",
    "NU_NOTA_CN": "Natural Sciences",
    "NU_NOTA_CH": "Human Sciences",
    "NU_NOTA_REDACAO": "Essay",
}


def aggregate_by_state(df: pd.DataFrame, min_candidates: int = 100) -> pd.DataFrame:
    """Agrega microdados individuais para o nível estadual.

    Args:
        df: DataFrame limpo com coluna SG_UF_ESC.
        min_candidates: Threshold mínimo de candidatos para incluir o estado.

    Returns:
        DataFrame com uma linha por estado e indicadores agregados.
    """
    income_rank_map = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQ")}
    df = df.copy()
    df["income_rank"] = df["Q006"].map(income_rank_map)
    df["is_private"] = (df["TP_ESCOLA"] == 3).astype(float)
    df["is_white_asian"] = df["TP_COR_RACA"].isin([1, 4]).astype(float)

    agg_dict = {col: "mean" for col in SCORE_COLS}
    agg_dict.update({
        "NU_NOTA_MT": ["mean", "count"],
        "income_rank": "mean",
        "is_private": "mean",
        "is_white_asian": "mean",
    })

    state = (
        df.groupby("SG_UF_ESC")
        .agg(
            n_candidates=("NU_NOTA_MT", "count"),
            mean_score_mt=("NU_NOTA_MT", "mean"),
            mean_score_lc=("NU_NOTA_LC", "mean"),
            mean_score_cn=("NU_NOTA_CN", "mean"),
            mean_score_ch=("NU_NOTA_CH", "mean"),
            mean_score_redacao=("NU_NOTA_REDACAO", "mean"),
            mean_income_rank=("income_rank", "mean"),
            pct_private=("is_private", "mean"),
            pct_white_asian=("is_white_asian", "mean"),
        )
        .reset_index()
    )

    state["pct_private"] = (state["pct_private"] * 100).round(1)
    state["pct_white_asian"] = (state["pct_white_asian"] * 100).round(1)

    state = state[state["n_candidates"] >= min_candidates].copy()
    state["region"] = state["SG_UF_ESC"].map(REGION_MAP)
    state["region"] = pd.Categorical(state["region"], categories=REGION_ORDER, ordered=True)

    logger.info("State dataset: %d states aggregated.", len(state))
    return state.sort_values("mean_score_mt", ascending=False).reset_index(drop=True)


def assign_region(df: pd.DataFrame, state_col: str = "SG_UF_ESC") -> pd.DataFrame:
    """Adiciona coluna 'region' ao DataFrame individual.

    Args:
        df: DataFrame com coluna de estado.
        state_col: Nome da coluna com sigla do estado.

    Returns:
        Cópia do DataFrame com coluna 'region' adicionada.
    """
    out = df.copy()
    out["region"] = out[state_col].map(REGION_MAP)
    return out
